from src.data.dedup import digest
from src.evaluation.ordering import run_schema
from src.serving.offline import engine_options, schema_identity
from src.serving.quantized import (
    BNB_FORMAT,
    BNB_OPTIONS,
    NO_PREFIX_CACHE,
    RUNTIME_STATISTICS,
    WORKER_EVIDENCE,
    WORKER_MEMORY,
)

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
LEGACY_W4_REFERENCES = {
    "w4-vllm-constrained-arguments-first": "qlora-merged-vllm-constrained-arguments-first",
    "w4-vllm-greedy": "qlora-merged-vllm-greedy",
}
W4_REFERENCES = {f"{name}-no-prefix-cache": ref for name, ref in LEGACY_W4_REFERENCES.items()}
MATCHED_CONTROLS = {name: name.replace("w4-", "wfp-", 1) for name in W4_REFERENCES}
NATIVE_REFERENCES = {
    "lora-native-transformers-constrained-arguments-first": "lora-native-transformers-greedy",
    "qlora-native-transformers-constrained-arguments-first": "qlora-native-transformers-greedy",
}
ARMS = {
    **NATIVE_REFERENCES,
    **W4_REFERENCES,
    **{control: W4_REFERENCES[name] for name, control in MATCHED_CONTROLS.items()},
}
NATIVE_ARMS = tuple(NATIVE_REFERENCES)
W4_ARMS = tuple(W4_REFERENCES)
SERVING_ARMS = (*W4_ARMS, *MATCHED_CONTROLS.values())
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
    W4_ARMS[0]: "w4_vs_wfp_arguments_first",
    W4_ARMS[1]: "w4_vs_wfp_greedy",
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


def check_serving_inputs(left, right):
    if (
        left["backend"] != "vllm"
        or right["backend"] != "vllm"
        or left["representation"] != "standalone-fp16"
        or any(
            left[key] != right[key]
            for key in ("source", "settings", "mode", "protocol", "scope", "plan_sha256")
        )
    ):
        raise ValueError("W-4 requires an identical FP16 source, prompts and decoding settings")


def serving_environment(identity, config):
    env = identity["environment"]
    quantized = identity["representation"] == "standalone-bnb-nf4"
    expected_options = (
        engine_options(config, backend=config["structured_backend"], quantized=quantized)
        | WORKER_EVIDENCE
        | NO_PREFIX_CACHE
    )
    if (
        env.get("resolved_cache", {}).get("enable_prefix_caching") is not False
        or env["options"].get("enable_prefix_caching") is not False
    ):
        raise ValueError("A matched serving run requires explicit and resolved prefix caching off")
    if env["options"] != expected_options or env.get("memory_measurement") != WORKER_MEMORY:
        raise ValueError("Unexpected prefix-cache-disabled serving configuration")
    if not quantized:
        if identity["representation"] != "standalone-fp16" or "quantization" in env:
            raise ValueError("W-FP requires the original standalone FP16 representation")
        return env
    quant = env["quantization"]
    if (
        any(quant[key] != value for key, value in BNB_FORMAT.items())
        or quant["packed_linear_layers"] <= 0
        or not quant["block_sizes"]
        or quant["runtime_statistics"] != RUNTIME_STATISTICS
        or f"bitsandbytes=={BNB_FORMAT['version']}" not in env["package_freeze"]
    ):
        raise ValueError("W-4 evidence does not match the verified in-flight NF4 profile")
    return {
        **{k: v for k, v in env.items() if k != "quantization"},
        "options": {k: v for k, v in env["options"].items() if k not in BNB_OPTIONS},
    }


def check_serving_reference(archived, candidate, config, *, quantized):
    """Validate lineage against the audited FP16 run, with the declared cache override."""
    check_serving_inputs(archived, candidate)
    expected_representation = "standalone-bnb-nf4" if quantized else "standalone-fp16"
    expected = {
        **archived["environment"],
        "options": archived["environment"]["options"] | WORKER_EVIDENCE | NO_PREFIX_CACHE,
        "resolved_cache": NO_PREFIX_CACHE,
        "memory_measurement": WORKER_MEMORY,
    }
    if (
        candidate["representation"] != expected_representation
        or candidate["environment"].get("schema") != run_schema(archived, config)
        or serving_environment(candidate, config) != expected
    ):
        raise ValueError(
            "Serving run differs from the audited W-FP protocol beyond the declared changes"
        )


def serving_pair(left, right, config):
    check_serving_inputs(left, right)
    if right["representation"] != "standalone-bnb-nf4":
        raise ValueError("The W-4 side requires in-flight NF4")
    if serving_environment(left, config) != serving_environment(right, config):
        raise ValueError("W-4 requires the same vLLM engine, GPU and cache settings as W-FP")
