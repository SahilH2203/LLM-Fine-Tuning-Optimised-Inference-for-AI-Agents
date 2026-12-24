import hashlib
import json
import random
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from src.config import project_path
from src.data.dedup import digest
from src.data.ingest import REVISION_KEYS, phase1_config
from src.prompting.chat import prompt_ids, supervised_example
from src.repro import canonical

RECORDS = "private/validation/selected.jsonl"
IDS = "private/validation/selected_ids.jsonl"
TRANSFER = "transfer_manifest.json"
MAX_ARCHIVE_MEMBER = 16 * 1024 * 1024


def baseline_config(path="configs/evaluation/baseline_v1.yaml"):
    config = yaml.safe_load(project_path(path).read_text(encoding="utf-8"))
    data = phase1_config(config["data_config"])
    serving = yaml.safe_load(project_path(config["serving_config"]).read_text(encoding="utf-8"))
    if (
        config["generation"]
        != {
            "temperature": 0.0,
            "n": 1,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "max_tokens": data["limits"]["output"],
            "seed": data["seed"],
            "skip_special_tokens": True,
            "ignore_eos": False,
        }
        or config["structured_backend"] != "xgrammar"
        or config["full_count"] != data["selection_caps"]["validation"]
        or {
            key: serving[key]
            for key in (
                "dtype",
                "tensor_parallel_size",
                "max_model_len",
                "gpu_memory_utilization",
                "max_num_seqs",
                "max_num_batched_tokens",
            )
        }
        != {
            "dtype": "float16",
            "tensor_parallel_size": 1,
            "max_model_len": 2048,
            "gpu_memory_utilization": 0.80,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 2048,
        }
    ):
        raise ValueError("Configuration differs from the frozen FP16 greedy baseline protocol")
    return {
        **config,
        "data": data,
        "serving": serving,
        "seed": data["seed"],
        "prompt_version": data["prompt_version"],
        "limits": data["limits"],
        "revisions": {key: data[key] for key in REVISION_KEYS},
    }


def validation_members(path, config):
    with ZipFile(path) as bundle:
        names = bundle.namelist()
        for name in names:
            if name not in {
                RECORDS,
                IDS,
                TRANSFER,
                "dataset_card.md",
                "private/train/selected.jsonl",
                "private/train/selected_ids.jsonl",
            }:
                raise ValueError(
                    "Transfer contains a member outside the approved train/validation layout"
                )
        if len(names) != len(set(names)):
            raise ValueError("Duplicate transfer archive member")
        files = {}
        for name in (TRANSFER, RECORDS, IDS):
            if bundle.getinfo(name).file_size > MAX_ARCHIVE_MEMBER:
                raise ValueError("Validation transfer member exceeds size limit")
            files[name] = bundle.read(name)
    manifest = json.loads(files[TRANSFER])
    if not set(manifest["splits"]) <= {"train", "validation"}:
        raise ValueError("Only train/validation transfer manifests are accepted")
    if (
        manifest["revisions"] != config["revisions"]
        or manifest["prompt_version"] != config["prompt_version"]
    ):
        raise ValueError("Validation transfer revision or prompt mismatch")
    split = manifest["splits"]["validation"]
    if (
        split["selected"] != config["full_count"]
        or split["selected_records"] != RECORDS
        or split["selected_ids"] != IDS
    ):
        raise ValueError("Validation transfer layout or selection count mismatch")
    for name, key in ((RECORDS, "records"), (IDS, "ids")):
        actual = hashlib.sha256(files[name]).hexdigest()
        if actual != manifest["checksums"][name] or actual != config["validation_sha256"][key]:
            raise ValueError(f"Frozen validation checksum mismatch for {key}")
    return files


def load_validation(path, config):
    files = validation_members(path, config)
    rows = [json.loads(line) for line in files[RECORDS].splitlines()]
    ids = [json.loads(line) for line in files[IDS].splitlines()]
    expected = [
        {"example_id": row["example_id"], "duplicate_group": row["duplicate_group"]} for row in rows
    ]
    if len(rows) != config["full_count"] or ids != expected:
        raise ValueError("Validation records and IDs disagree")
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation example IDs")
    for row in rows:
        if (
            row["split"] != "validation"
            or row["source_revision"] != config["revisions"]["dataset_revision"]
        ):
            raise ValueError("Record does not belong to the frozen validation split")
        if row["example_id"] != digest([row["query"], row["tools"]]):
            raise ValueError("Validation example ID differs from its canonical input")
    return rows


def validation_archive(source, output, config):
    load_validation(source, config)
    files = validation_members(source, config)
    manifest = json.loads(files[TRANSFER])
    manifest["splits"] = {"validation": manifest["splits"]["validation"]}
    manifest["checksums"] = {name: manifest["checksums"][name] for name in (RECORDS, IDS)}
    files[TRANSFER] = (canonical(manifest) + "\n").encode()
    with ZipFile(output, "x", ZIP_DEFLATED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)


def select_rows(rows, scope, config):
    if scope == "full":
        return rows
    indices = sorted(random.Random(config["seed"]).sample(range(len(rows)), config["smoke_count"]))
    return [rows[index] for index in indices]


def prepare_prompts(rows, tokenizer, config, *, verify_training_prefix=False):
    prompts = []
    limits = config["limits"]
    for row in rows:
        case = {"query": row["query"], "tools": row["tools"]}
        tokens = prompt_ids(tokenizer, case)
        if len(tokens) != row["prompt_tokens"] or len(tokens) > limits["input"]:
            raise ValueError("Native prompt length differs from the frozen record")
        if len(tokens) + limits["output"] > limits["context"]:
            raise ValueError("Prompt and generation budget exceed the context")
        if verify_training_prefix:
            example = supervised_example(tokenizer, row, limits, limits["context"])
            if (
                example["input_ids"][: len(tokens)] != tokens
                or example["target_tokens"] != row["target_tokens"]
            ):
                raise ValueError("Inference prefix or completion length differs from training")
        prompts.append({"prompt_token_ids": tokens})
    return prompts
