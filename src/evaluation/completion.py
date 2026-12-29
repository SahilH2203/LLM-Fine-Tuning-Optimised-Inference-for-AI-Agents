from src.data.dedup import digest
from src.evaluation.ordering import run_schema
from src.serving.offline import engine_options, schema_identity
from src.serving.quantized import BNB_FORMAT, BNB_OPTIONS, RUNTIME_STATISTICS, WORKER_EVIDENCE

ORDER = "arguments-first"
GRAMMAR_VERSION = "0.1.23"
NATIVE_OVERLAY = {
    "annotated-types",
    "ninja",
    "pydantic",
    "pydantic_core",
    "typing-inspection",
    "xgrammar",
}
ARMS = {
    "lora-native-transformers-constrained-arguments-first": "lora-native-transformers-greedy",
    "qlora-native-transformers-constrained-arguments-first": "qlora-native-transformers-greedy",
    "w4-vllm-constrained-arguments-first": "qlora-merged-vllm-constrained-arguments-first",
    "w4-vllm-greedy": "qlora-merged-vllm-greedy",
}
NATIVE_ARMS = tuple(list(ARMS)[:2])
SERVING_ARMS = tuple(list(ARMS)[2:])
NATIVE_CONSTRAINT = {
    "schema": schema_identity(ORDER),
    "backend": "xgrammar",
    "version": GRAMMAR_VERSION,
    "integration": "xgrammar.contrib.hf.LogitsProcessor",
    "fallback": False,
}
PAIR_NAMES = {
    NATIVE_ARMS[0]: "lora_native_constrained_vs_greedy",
    NATIVE_ARMS[1]: "qlora_native_constrained_vs_greedy",
    SERVING_ARMS[0]: "w4_vs_wfp_arguments_first",
    SERVING_ARMS[1]: "w4_vs_wfp_greedy",
}


def overlay_lines(serving_freeze):
    lines = {line.split("==")[0]: line for line in serving_freeze}
    if not NATIVE_OVERLAY <= lines.keys() or lines["xgrammar"] != f"xgrammar=={GRAMMAR_VERSION}":
        raise ValueError("Missing the audited XGrammar overlay in the serving dependency lock")
    return sorted((lines[name] for name in NATIVE_OVERLAY), key=str.casefold)


def native_environment(runtime, overlay):
    freeze = runtime["package_freeze"]
    if not set(overlay) <= set(freeze) or digest(freeze) != runtime["environment_sha256"]:
        raise ValueError("Native runtime must use the exact audited constrained dependency lock")
    baseline = [line for line in freeze if line not in overlay]
    base = {k: v for k, v in runtime.items() if k != "native_constraint"}
    return {**base, "package_freeze": baseline, "environment_sha256": digest(baseline)}


def native_pair(left, right, overlay, *, between_adapters=False):
    if (
        left["backend"] != "transformers"
        or right["backend"] != "transformers"
        or right["mode"] != "constrained"
        or right["environment"].get("native_constraint") != NATIVE_CONSTRAINT
        or any(left[key] != right[key] for key in ("settings", "protocol", "scope", "plan_sha256"))
    ):
        raise ValueError("Native comparison differs in prompt, decoding protocol or token settings")
    if between_adapters:
        left_runtime = native_environment(left["environment"], overlay)
        if (
            left["mode"] != "constrained"
            or left["environment"].get("native_constraint") != NATIVE_CONSTRAINT
            or left["representation"] != "fp16-adapter"
            or right["representation"] != "nf4-adapter"
        ):
            raise ValueError("Native cross-adapter comparison requires both constrained methods")
    else:
        left_runtime = left["environment"]
        if (
            left["mode"] != "greedy"
            or left["source"] != right["source"]
            or left["representation"] != right["representation"]
        ):
            raise ValueError("Native decoding comparison requires the same selected adapter")
    if left_runtime != native_environment(right["environment"], overlay):
        raise ValueError("Native environment/GPU differs beyond the pinned XGrammar overlay")


def serving_pair(left, right, config):
    if (
        left["backend"] != "vllm"
        or right["backend"] != "vllm"
        or left["representation"] != "standalone-fp16"
        or right["representation"] != "standalone-bnb-nf4"
        or any(
            left[key] != right[key]
            for key in ("source", "settings", "mode", "protocol", "scope", "plan_sha256")
        )
    ):
        raise ValueError("W-4 requires an identical FP16 source, prompts and decoding settings")
    env = right["environment"]
    quant = env["quantization"]
    if (
        any(quant[key] != value for key, value in BNB_FORMAT.items())
        or quant["packed_linear_layers"] <= 0
        or not quant["block_sizes"]
        or quant["runtime_statistics"] != RUNTIME_STATISTICS
        or env["options"]
        != {**engine_options(config, backend="xgrammar", quantized=True), **WORKER_EVIDENCE}
        or env.get("schema") != run_schema(left, config)
        or f"bitsandbytes=={BNB_FORMAT['version']}" not in env["package_freeze"]
    ):
        raise ValueError("W-4 evidence does not match the verified in-flight NF4 profile")
    expected = {k: v for k, v in env.items() if k not in {"quantization", "memory_measurement"}}
    expected["options"] = {
        k: v for k, v in env["options"].items() if k not in BNB_OPTIONS | WORKER_EVIDENCE
    }
    if expected != left["environment"]:
        raise ValueError("W-4 requires the same vLLM engine, GPU and environment as W-FP")
