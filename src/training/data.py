import json
import random
from hashlib import sha256
from zipfile import ZipFile

import yaml

from src.config import load_config, project_path
from src.data.dedup import digest
from src.data.ingest import REVISION_KEYS, phase1_config
from src.prompting.chat import supervised_example, verify_masks
from src.repro import checksum, write_json


def training_config():
    config = load_config()
    config["data"] = phase1_config()
    config["revisions"] = {key: config["data"][key] for key in REVISION_KEYS}
    config["experiment"] = yaml.safe_load(
        project_path("configs/training/phase3.yaml").read_text(encoding="utf-8")
    )
    settings = config["training"]
    count = config["experiment"]["frozen"]["train"]["selected"]
    if (
        count % settings["accumulation"]
        or count * settings["epochs"] // settings["accumulation"]
        != config["experiment"]["optimizer_steps"]
    ):
        raise ValueError("Training must have complete effective batches and the pinned schedule")
    return config


def _read_transfer(read, config):
    manifest = json.loads(read("transfer_manifest.json"))
    if (
        manifest["revisions"] != config["revisions"]
        or manifest["prompt_version"] != config["prompt_version"]
        or set(manifest["splits"]) != {"train", "validation"}
    ):
        raise ValueError("Expected the pinned Phase 1 train/validation transfer")
    data = {}
    for split, pin in config["experiment"]["frozen"].items():
        info = manifest["splits"][split]
        if info["selected"] != pin["selected"]:
            raise ValueError(f"Wrong selected count for {split}")
        files = {}
        for key, filename in (("records", "selected.jsonl"), ("ids", "selected_ids.jsonl")):
            name = f"private/{split}/{filename}"
            field = "selected_records" if key == "records" else "selected_ids"
            if info[field] != name:
                raise ValueError("Unexpected private transfer member")
            content = read(name)
            if sha256(content).hexdigest() != pin[key] or manifest["checksums"][name] != pin[key]:
                raise ValueError(f"Frozen {split} {key} checksum mismatch")
            files[key] = [json.loads(line) for line in content.splitlines()]
        rows, ids = files["records"], files["ids"]
        if (
            len(rows) != pin["selected"]
            or len({row["example_id"] for row in rows}) != len(rows)
            or ids != [{k: row[k] for k in ("example_id", "duplicate_group")} for row in rows]
        ):
            raise ValueError("Selected records do not match unique selected IDs")
        for row in rows:
            if (
                row["split"] != split
                or row["source_revision"] != config["revisions"]["dataset_revision"]
                or row["example_id"] != digest([row["query"], row["tools"]])
            ):
                raise ValueError("Selected record has an invalid split, revision or canonical ID")
        data[split] = rows
    for key in ("example_id", "duplicate_group"):
        if {row[key] for row in data["train"]} & {row[key] for row in data["validation"]}:
            raise ValueError(f"Training and validation share {key}")
    return data


def transfer(path, config):
    if path.is_dir():
        return _read_transfer(lambda name: (path / name).read_bytes(), config)
    with ZipFile(path) as bundle:
        if len(bundle.namelist()) != len(set(bundle.namelist())):
            raise ValueError("Duplicate ZIP members")
        return _read_transfer(bundle.read, config)


def epoch_order(count, seed, epochs):
    order = []
    for epoch in range(epochs):
        sequence = list(range(count))
        random.Random(seed + epoch).shuffle(sequence)
        order.extend(sequence)
    return order


def prepare(path, directory, config, tokenizer):
    data = transfer(path, config)
    directory.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        features = []
        for row in rows:
            if len(row["tools"]) > config["data"]["limits"]["tools"]:
                raise ValueError("Too many tools in the frozen record")
            feature = supervised_example(
                tokenizer, row, config["limits"], config["training"]["sequence_length"]
            )
            if any(feature[key] != row[key] for key in ("prompt_tokens", "target_tokens")):
                raise ValueError("Native template token counts differ from the frozen split")
            features.append({"example_id": row["example_id"], **feature})
        for start in range(0, len(features), 32):
            verify_masks(features[start : start + 32], tokenizer)
        write_json(directory / f"{split}.json", features)
    order = epoch_order(len(data["train"]), config["seed"], config["training"]["epochs"])
    write_json(directory / "order.json", order)
    write_json(
        directory / "data_manifest.json",
        {
            "protocol": config["experiment"]["protocol"],
            "frozen": config["experiment"]["frozen"],
            "revisions": config["revisions"],
            "seed": config["seed"],
            "prompt_version": config["prompt_version"],
            "limits": config["limits"],
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "effective_batch": config["training"]["accumulation"],
            "files": {
                name: checksum(directory / name)
                for name in ("train.json", "validation.json", "order.json")
            },
        },
    )


def read_prepared(directory, config):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    manifest = read("data_manifest.json")
    if (
        manifest["protocol"] != config["experiment"]["protocol"]
        or manifest["frozen"] != config["experiment"]["frozen"]
        or manifest["revisions"] != config["revisions"]
        or manifest["seed"] != config["seed"]
        or manifest["prompt_version"] != config["prompt_version"]
        or manifest["limits"] != config["limits"]
        or manifest["effective_batch"] != config["training"]["accumulation"]
    ):
        raise ValueError("Token cache identity mismatch")
    for name in ("train.json", "validation.json", "order.json"):
        if checksum(directory / name) != manifest["files"][name]:
            raise ValueError(f"Token cache checksum mismatch for {name}")
    train, validation, order = (
        read(name) for name in ("train.json", "validation.json", "order.json")
    )
    if (
        len(train) != config["experiment"]["frozen"]["train"]["selected"]
        or len(validation) != config["experiment"]["frozen"]["validation"]["selected"]
        or order != epoch_order(len(train), config["seed"], config["training"]["epochs"])
    ):
        raise ValueError("Token cache split counts or epoch ordering differ")
    return train, validation, order, manifest
