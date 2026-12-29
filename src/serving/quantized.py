from importlib.metadata import version
from inspect import getsource

from src.repro import Pending

BNB_VERSION = "0.47.0"
BNB_OPTIONS = {"quantization": "bitsandbytes", "load_format": "bitsandbytes"}
WORKER_EVIDENCE = {"worker_extension_cls": "src.serving.quantized.Phase4WorkerEvidence"}
NO_PREFIX_CACHE = {"enable_prefix_caching": False}
WORKER_MEMORY = "worker torch.cuda.max_memory_allocated, inclusive of model and cache"
RUNTIME_STATISTICS = "decompressed_float32_absmax"
BNB_FORMAT = {
    "backend": "bitsandbytes",
    "version": BNB_VERSION,
    "source_format": "merged_fp16_safetensors",
    "method": "in-flight",
    "weight_type": "nf4",
    "double_quantization": True,
    "storage_dtype": "uint8",
    "engine_dtype": "float16",
    "linear_input_and_output_buffer_dtype": "bfloat16",
    "linear_return_dtype": "float16",
}


class Phase4WorkerEvidence:
    """Read-only worker RPCs using the pinned vLLM extension interface."""

    def phase4_quantization(self):
        from vllm.model_executor.layers.quantization.bitsandbytes import BitsAndBytesLinearMethod

        layers, block_sizes = 0, set()
        for module in self.get_model().modules():
            if not isinstance(getattr(module, "quant_method", None), BitsAndBytesLinearMethod):
                continue
            weight = module.weight
            states = getattr(weight, "bnb_quant_state", {})
            # vLLM decompresses the nested absmax statistics at load time.
            if (
                module.quant_method.quant_config.load_in_8bit
                or not states
                or str(weight.dtype) != "torch.uint8"
                or any(
                    state.quant_type != "nf4"
                    or state.nested
                    or state.state2 is not None
                    or str(state.absmax.dtype) != "torch.float32"
                    for state in states.values()
                )
            ):
                raise RuntimeError("Worker did not load packed NF4 with decompressed statistics")
            layers += 1
            block_sizes.update(state.blocksize for state in states.values())
        if not layers or not block_sizes:
            raise RuntimeError("No packed bitsandbytes linear weights were found")
        return {
            "packed_linear_layers": layers,
            "block_sizes": sorted(block_sizes),
            "runtime_statistics": RUNTIME_STATISTICS,
        }

    def phase4_peak_allocated(self):
        import torch

        return torch.cuda.max_memory_allocated()


def inspect_engine(engine, resolved, torch):
    from vllm.model_executor.layers.quantization.bitsandbytes import BitsAndBytesLinearMethod

    # 0.10.2's in-flight loader chooses NF4 with compressed statistics. The linear
    # method explicitly casts inside the FP16 engine, independently of HF config defaults.
    implementation = getsource(BitsAndBytesLinearMethod._apply_4bit_weight)
    if (
        version("bitsandbytes") != BNB_VERSION
        or resolved.load_config.load_format != "bitsandbytes"
        or getattr(resolved.model_config.hf_config, "quantization_config", None) is not None
        or resolved.model_config.dtype != torch.float16
        or resolved.decoding_config.disable_fallback is not True
        or "x.to(torch.bfloat16)" not in implementation
        or "out.to(original_type)" not in implementation
    ):
        raise Pending("The worker does not match the pinned in-flight bitsandbytes protocol")
    workers = engine.collective_rpc("phase4_quantization")
    if len(workers) != 1:
        raise RuntimeError("W-4 requires exactly one quantized worker")
    return {"quantization": {**BNB_FORMAT, **workers[0]}}
