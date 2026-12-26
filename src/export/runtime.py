import gc
import os
import shutil
from importlib.metadata import version
from time import perf_counter

from src.data.dedup import digest
from src.evaluation.baseline import read_json
from src.evaluation.validation import prepare_prompts
from src.export.artifacts import ADAPTER_FILES
from src.repro import Pending, checksum, git_state, inventory, timestamp, write_json
from src.serving.offline import engine_options, generate_batch, sampling_options, sampling_params
from src.training.model import load_model, single_gpu, tokenizer_for

NATIVE_PINS = {
    "torch": "2.7.1+cu126",
    "transformers": "4.55.4",
    "peft": "0.17.1",
    "bitsandbytes": "0.47.0",
    "accelerate": "1.10.1",
}
SERVING_PINS = {"torch": "2.8.0+cu128", "vllm": "0.10.2", "transformers": "4.55.4"}
EXPORT_LEDGER = "export_checksums.json"


def setup_gpu(config, directory, backend):
    import sys
    from importlib.metadata import PackageNotFoundError

    from scripts.phase2 import package_freeze

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if backend == "vllm":
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    pins = SERVING_PINS if backend == "vllm" else NATIVE_PINS
    if sys.version_info[:2] != (3, 11):
        raise Pending("Use the isolated Python 3.11 environment")
    for name, pin in pins.items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        if installed != pin:
            raise Pending(f"{backend} requires {name}=={pin}")
    directory.mkdir(parents=True, exist_ok=True)
    torch = single_gpu(config, directory)
    hardware = read_json(directory / "cuda.json")
    if "T4" not in hardware["name"]:
        raise Pending("Phase 4 requires a Tesla T4")
    _, freeze = package_freeze()
    hardware["physical_gpu"] = inventory(directory)["gpus"][:1]
    return torch, {
        "backend": backend,
        "pins": pins,
        "package_freeze": freeze,
        "environment_sha256": digest(freeze),
        "hardware": hardware,
    }


def verify_adapter(model, name, path, torch):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    if model.active_adapters != [name] or set(model.peft_config) != {name}:
        raise RuntimeError("Unexpected active or retained adapter")
    expected = load_file(path / "adapter_model.safetensors")
    actual = get_peft_model_state_dict(model, adapter_name=name)
    if actual.keys() != expected.keys() or any(
        not torch.equal(actual[key].detach().cpu(), value) for key, value in expected.items()
    ):
        raise RuntimeError("Active adapter tensors differ from the verified checkpoint")


class AdapterModel:
    def __init__(self, config, torch, representation):
        self.torch = torch
        self.active = None
        quantized = representation == "nf4-adapter"
        self.model = load_model(config, torch, "qlora" if quantized else "lora")
        if quantized:
            import bitsandbytes as bnb
            from peft import prepare_model_for_kbit_training

            self.model = prepare_model_for_kbit_training(
                self.model, use_gradient_checkpointing=False
            )
            quant = [m for m in self.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
            if not quant or any(
                m.weight.quant_state is None
                or m.weight.quant_state.quant_type != "nf4"
                or not m.weight.quant_state.nested
                or m.compute_dtype != torch.float16
                for m in quant
            ):
                raise RuntimeError("Native QLoRA base differs from the training representation")

    def switch(self, name, path):
        from peft import PeftModel

        if self.active is None:
            self.model = PeftModel.from_pretrained(
                self.model, path, adapter_name=name, is_trainable=False
            )
        else:
            self.model.load_adapter(path, adapter_name=name, is_trainable=False)
            self.model.set_adapter(name)
            self.model.delete_adapter(self.active)
        self.model.set_adapter(name)
        self.model.requires_grad_(False)
        self.model.eval()
        verify_adapter(self.model, name, path, self.torch)
        self.active = name
        return self.model


def left_pad(prompts, pad):
    tokens = [prompt["prompt_token_ids"] for prompt in prompts]
    width = max(map(len, tokens))
    return (
        [[pad] * (width - len(row)) + row for row in tokens],
        [[0] * (width - len(row)) + [1] * len(row) for row in tokens],
        width,
    )


def generation_settings(config, tokenizer, stop_ids=None):
    if stop_ids is None:
        return sampling_options(config, tokenizer)
    if tokenizer.eos_token_id not in stop_ids:
        raise ValueError("Native EOS is absent from the export stop tokens")
    return {
        **config["generation"],
        "stop_token_ids": stop_ids,
        "truncate_prompt_tokens": None,
        "include_stop_str_in_output": False,
    }


def make_transformers_generator(model, tokenizer, config, torch, stop_ids=None):
    from transformers import GenerationConfig

    settings = generation_settings(config, tokenizer, stop_ids)
    stops = settings["stop_token_ids"]
    maximum = settings["max_tokens"]
    decoding = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=maximum,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stops,
        bos_token_id=tokenizer.bos_token_id,
    )
    model.eval()

    def infer(prompts):
        ids, mask, width = left_pad(prompts, tokenizer.pad_token_id)
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            outputs = model.generate(
                input_ids=torch.tensor(ids, device="cuda"),
                attention_mask=torch.tensor(mask, device="cuda"),
                generation_config=decoding,
            )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        rows = []
        for generated in outputs[:, width:].tolist():
            end = next((i for i, token in enumerate(generated) if token in stops), None)
            tokens = generated if end is None else generated[: end + 1]
            rows.append(
                {
                    "raw_text": tokenizer.decode(
                        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    ),
                    "generated_tokens": len(tokens),
                    "finish_reason": "stop" if end is not None else "length",
                    "stop_reason": None if end is None else tokens[-1],
                    "runtime_failure": None
                    if end is not None or len(tokens) == maximum
                    else "unexpected_stop",
                }
            )
        return rows, elapsed, torch.cuda.max_memory_allocated()

    return infer, settings


def verify_batch(infer, prompts):
    if len(prompts) < 2:
        raise ValueError("Batch check requires at least two distinct validation inputs")
    batched, _, _ = infer(prompts)
    singles = [infer([prompt])[0][0] for prompt in prompts]
    if batched != singles:
        raise RuntimeError("Batched generation differs from single-example decoding")


def export_hashes(directory):
    hashes = {}
    for file in directory.rglob("*"):
        if file.is_symlink():
            raise ValueError("Standalone export contains a symbolic link")
        if file.is_file() and file != directory / EXPORT_LEDGER:
            hashes[file.relative_to(directory).as_posix()] = checksum(file)
    return hashes


def standalone_integrity(directory, revisions):
    hashes = read_json(directory / EXPORT_LEDGER)
    if hashes != export_hashes(directory):
        raise ValueError("Standalone export checksum mismatch")
    required = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "export_provenance.json",
    }
    if not required <= hashes.keys() or not any(name.endswith(".safetensors") for name in hashes):
        raise ValueError("Standalone export lacks weights, config, tokenizer or provenance")
    if any(name in ADAPTER_FILES or name.endswith((".bin", ".pt", ".pth")) for name in hashes):
        raise ValueError("Standalone export has unexpected weight dependencies")
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        weights = set(read_json(index_path)["weight_map"].values())
        if (
            not weights
            or not weights <= hashes.keys()
            or any(not name.endswith(".safetensors") for name in weights)
        ):
            raise ValueError("Standalone export references unavailable safetensors shards")
    provenance = read_json(directory / "export_provenance.json")
    if provenance["revisions"] != revisions or provenance["merge_dtype"] != "float16":
        raise ValueError("Standalone export revision or dtype mismatch")
    model_config = read_json(directory / "config.json")
    if model_config.get("quantization_config") or model_config.get("peft_type"):
        raise ValueError("Standalone export configuration contains adapter or quantization state")
    return provenance, digest(hashes)


def merge_export(config, torch, source, key, adapter_path, directory, rows, context):
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory.parent).free < 4 * 2**30:
        raise Pending("Allow at least 4 GiB of free space for one FP16 export")
    staging = directory.with_name(directory.name + ".partial")
    staging.mkdir()
    tokenizer = tokenizer_for(config)
    adapter = AdapterModel(config, torch, "fp16-adapter")
    model = adapter.switch(key, adapter_path).merge_and_unload(safe_merge=True)
    if getattr(model, "is_loaded_in_4bit", False) or any(
        "lora_" in name or weight.dtype != torch.float16 or not torch.isfinite(weight).all().item()
        for name, weight in model.named_parameters()
    ):
        raise RuntimeError(
            "Merged model contains invalid weights, adapter tensors or non-FP16 parameters"
        )
    model.config.use_cache = True
    model.save_pretrained(staging, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(staging)
    write_json(
        staging / "export_provenance.json",
        {
            "candidate": key,
            "source": source,
            "revisions": config["revisions"],
            "model": config["data"]["model"],
            "merge_dtype": "float16",
            "git": git_state(),
            "environment": context,
            "timestamp": timestamp(),
            "chat_template_sha256": digest(tokenizer.chat_template),
            "prompt_ids_sha256": digest(prepare_prompts(rows, tokenizer, config)),
            "stop_token_ids": sampling_options(config, tokenizer)["stop_token_ids"],
            "base_representation": "original-unquantized-fp16",
        },
    )
    write_json(staging / EXPORT_LEDGER, export_hashes(staging))
    standalone_integrity(staging, config["revisions"])
    staging.rename(directory)


def local_tokenizer(directory, config, rows, provenance):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    if (
        digest(tokenizer.chat_template) != provenance["chat_template_sha256"]
        or digest(prepare_prompts(rows, tokenizer, config)) != provenance["prompt_ids_sha256"]
    ):
        raise ValueError("Standalone tokenizer changes the native template or prompt tokens")
    return tokenizer


def reload_model(directory, torch, provenance):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    if (
        getattr(model, "peft_config", None)
        or getattr(model, "is_loaded_in_4bit", False)
        or sorted(stops or []) != provenance["stop_token_ids"]
    ):
        raise RuntimeError("Independent reload changed weights or generation stop behaviour")
    return model.eval()


def make_vllm_generator(model_path, tokenizer, config, mode, torch, stop_ids=None):
    from vllm import LLM

    from src.serving.offline import check_xgrammar

    backend = config["structured_backend"]
    settings = generation_settings(config, tokenizer, stop_ids)
    options = engine_options(config, backend=backend)
    revision = None if model_path else config["revisions"]["model_revision"]
    engine = LLM(
        model=str(model_path or config["data"]["model"]),
        revision=revision,
        tokenizer_revision=None if model_path else config["revisions"]["tokenizer_revision"],
        trust_remote_code=False,
        seed=config["seed"],
        **options,
    )
    resolved = engine.llm_engine.vllm_config
    if (
        resolved.decoding_config.backend != backend
        or resolved.model_config.quantization is not None
    ):
        raise RuntimeError("vLLM resolved an unexpected backend or quantization")
    if mode == "constrained":
        check_xgrammar(tokenizer, resolved.model_config.hf_config.vocab_size)
    params = sampling_params(settings, backend if mode == "constrained" else None)

    def infer(prompts):
        rows, duration = generate_batch(engine, prompts, params)
        return rows, duration, torch.cuda.max_memory_allocated()

    return (
        infer,
        settings,
        {
            "engine_class": type(engine.llm_engine).__module__,
            "options": options,
            "structured_backend": backend if mode == "constrained" else None,
            "xgrammar_version": version("xgrammar"),
        },
    )


def release(torch):
    gc.collect()
    torch.cuda.empty_cache()
