import os
import platform
from pathlib import Path

from src.repro import Pending, seed_everything


def single_gpu(config, run_dir, minimum=(7, 5)):
    if platform.system() != "Linux":
        raise Pending("Phase 0 GPU execution requires a compatible Linux environment.")
    if any(os.getenv(key, "1") != "1" for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        raise Pending("Phase 0 requires a single training or serving process group.")
    try:
        import torch
    except ImportError:
        raise Pending("PyTorch is missing from this GPU environment.") from None
    if not torch.cuda.is_available():
        raise Pending("CUDA is unavailable in this environment.")
    if torch.cuda.device_count() != 1:
        raise Pending(
            "Expose exactly one GPU with CUDA_VISIBLE_DEVICES before CUDA initialization."
        )
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) < minimum:
        raise Pending(f"GPU compute capability {device.major}.{device.minor} is below {minimum}.")
    from src.repro import write_json

    write_json(
        Path(run_dir) / "cuda.json",
        {
            "name": device.name,
            "vram_bytes": device.total_memory,
            "compute_capability": [device.major, device.minor],
            "visible_gpu_count": 1,
            "torch_cuda_runtime": torch.version.cuda,
            "torch_arch_list": torch.cuda.get_arch_list(),
            "bf16_native_supported": torch.cuda.is_bf16_supported(including_emulation=False),
        },
    )
    try:
        seed_everything(config["seed"], torch)
    except ImportError:
        raise Pending("Transformers is missing from this GPU environment.") from None
    return torch


def tokenizer_for(config, **options):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        config["data"]["model"],
        revision=config["revisions"]["tokenizer_revision"],
        trust_remote_code=False,
        **options,
    )


def load_model(config, torch, method=None):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    options = {
        "torch_dtype": torch.float16,
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
    }
    if method == "qlora":
        options["quantization_config"] = BitsAndBytesConfig(
            **config["training"]["quantization"],
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(
        config["data"]["model"],
        revision=config["revisions"]["model_revision"],
        **options,
    )


def load_training_model(config, torch, method):
    from peft import LoraConfig, get_peft_model

    model = load_model(config, torch, method)
    settings = config["training"]
    targets = settings["adapter"]["target_modules"]
    found = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    if not set(targets) <= found:
        raise RuntimeError(f"Missing adapter modules: {sorted(set(targets) - found)}")
    model.config.use_cache = settings["use_cache"]
    adapter_config = LoraConfig(**settings["adapter"], task_type="CAUSAL_LM")
    if method == "qlora":
        # TRL 0.22.2 freezes the quantized base before attaching the adapters.
        return model, adapter_config
    return get_peft_model(model, adapter_config), None
