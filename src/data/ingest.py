import json

import yaml

from src.config import DATASET, MODEL, REVISION, project_path
from src.data.access import resolve_revisions
from src.repro import Pending, checksum

REVISION_KEYS = ("model_revision", "tokenizer_revision", "dataset_revision")


def phase1_config(path="configs/data/phase1.yaml"):
    with project_path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Expected a Phase 1 YAML mapping")
    if (config["model"], config["dataset"]) != (MODEL, DATASET):
        raise ValueError("Phase 1 requires the official Qwen and Salesforce sources")
    for key in REVISION_KEYS:
        if not isinstance(config[key], str) or not REVISION.fullmatch(config[key]):
            raise ValueError(f"An immutable commit is required for {key}")
    expected = {
        "model_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "tokenizer_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "dataset_revision": "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
        "source_file": "xlam_function_calling_60k.json",
        "source_sha256": "4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6",
        "seed": 42,
        "prompt_version": "v1",
        "limits": {"input": 1536, "output": 512, "context": 2048, "tools": 16},
        "split_weights": {"train": 8, "validation": 1, "test": 1},
        "selection_caps": {"train": 10000, "validation": 1000},
    }
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"Fixed Phase 1 policy differs for {key}")
    return config


def acquire(config, offline=False):
    from huggingface_hub import hf_hub_download

    revisions = {key: config[key] for key in REVISION_KEYS}
    if not offline and resolve_revisions(config) != revisions:
        raise ValueError("Registry revisions differ from the Phase 1 pins")
    params = {
        "repo_id": config["dataset"],
        "repo_type": "dataset",
        "revision": config["dataset_revision"],
        "cache_dir": project_path(config["paths"]["hub_cache"]),
        "local_files_only": offline,
        "token": not offline,
    }
    try:
        card = project_path(hf_hub_download(filename="README.md", **params))
        raw = project_path(hf_hub_download(filename=config["source_file"], **params))
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", None)
        raise Pending(
            f"Pinned dataset files unavailable ({code or type(error).__name__}). "
            "Use the authorized Hub login or an existing complete pinned cache."
        ) from None
    source_sha256 = checksum(raw)
    if source_sha256 != config["source_sha256"]:
        raise ValueError("Pinned Salesforce source file failed checksum validation")
    metadata = yaml.safe_load(card.read_text(encoding="utf-8").split("---", 2)[1])
    source = {
        "repository": config["dataset"],
        "revision": config["dataset_revision"],
        "source_file": config["source_file"],
        "source_sha256": source_sha256,
        "source_card_sha256": checksum(card),
        "license": metadata["license"],
        "access_terms": metadata["extra_gated_heading"],
        "source_card": f"https://huggingface.co/datasets/{config['dataset']}/blob/"
        f"{config['dataset_revision']}/README.md",
        "attribution": "Salesforce AI Research. Zuxin Liu et al., APIGen (2024).",
        "citation": "https://arxiv.org/abs/2406.18518",
        "access_mode": "offline_pinned_cache" if offline else "authenticated_hub",
    }
    return raw, source, revisions


def rows(path):
    # The pinned source is a ~96 MB JSON array. Load it once and release its entries
    # as the normalizer consumes them to bound coexistence with processed records.
    with path.open(encoding="utf-8") as stream:
        items = json.load(stream)
    if not isinstance(items, list):
        raise ValueError("Expected the pinned Salesforce JSON array")
    for index, item in enumerate(items):
        items[index] = None
        yield index, item
