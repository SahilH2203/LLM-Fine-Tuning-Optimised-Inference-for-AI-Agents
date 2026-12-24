import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REVISION = re.compile(r"[0-9a-f]{40}")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET = "Salesforce/xlam-function-calling-60k"
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def project_path(value, root=ROOT):
    path = Path(value).expanduser()
    return (root / path).resolve()


def load_config(path="configs/phase0.yaml", sequence_length=None):
    def read(name):
        with project_path(name).open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Expected a YAML mapping in {name}")
        return data

    config = read(path)
    try:
        for section in ("data", "training", "serving"):
            config[section] = read(config.pop(f"{section}_config"))
        if sequence_length is not None:
            config["training"]["sequence_length"] = sequence_length
        validate(config)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Missing or malformed Phase 0 configuration field") from error
    return config


def validate(config):
    data, train, serve = (config[key] for key in ("data", "training", "serving"))
    if (data["model"], data["dataset"]) != (MODEL, DATASET):
        raise ValueError("Phase 0 requires the specified Qwen and Salesforce repositories")
    for key in ("model_revision", "tokenizer_revision", "dataset_revision"):
        if data[key] is not None and not REVISION.fullmatch(data[key]):
            raise ValueError(f"{key} must be a full immutable revision")
    if config["seed"] != 42 or config["prompt_version"] != "v1":
        raise ValueError("Phase 0 requires seed 42 and prompt v1")
    if config["limits"] != {"context": 2048, "input": 1536, "output": 512}:
        raise ValueError("Invalid shared token limits")
    if not isinstance(config["paths"]["artifacts"], str) or not config["paths"]["artifacts"]:
        raise ValueError("An artifact output path is required")
    fixed = {
        "dtype": "float16",
        "epochs": 2,
        "microbatch": 1,
        "accumulation": 16,
        "learning_rate": 0.0001,
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "optimizer": "adamw_torch",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
        "packing": False,
        "use_cache": False,
        "smoke_steps": 2,
        "pilot_steps": 50,
        "save_steps": 100,
        "projection_examples": 10000,
        "projection_validation_examples": 1000,
    }
    for key, expected in fixed.items():
        if type(train[key]) is not type(expected) or train[key] != expected:
            raise ValueError(f"Invalid training value for {key}")
    if train["sequence_length"] not in (1024, 2048):
        raise ValueError("Training sequence length must be 2048 or the shared 1024 fallback")
    adapter = train["adapter"]
    if (
        set(adapter["target_modules"]) != TARGETS
        or len(adapter["target_modules"]) != len(TARGETS)
        or {k: v for k, v in adapter.items() if k != "target_modules"}
        != {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none"}
    ):
        raise ValueError("Invalid LoRA adapter settings")
    if train["quantization"] != {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    }:
        raise ValueError("Invalid QLoRA quantization settings")
    expected_serving = {
        "dtype": "float16",
        "tensor_parallel_size": 1,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.80,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 2048,
        "quantization": "bitsandbytes",
        "backend_image": "phase0-vllm:0.10.2-py311",
    }
    if any(serve[key] != value for key, value in expected_serving.items()):
        raise ValueError("Invalid initial serving profile")
    digest = serve["backend_image_digest"]
    if digest is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid serving image digest")
