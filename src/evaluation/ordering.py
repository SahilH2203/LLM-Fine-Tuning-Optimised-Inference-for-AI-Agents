from collections import Counter

from src.data.dedup import digest
from src.evaluation.metrics import summarize
from src.evaluation.scoring import strict_json, valid_envelope
from src.serving.offline import SCHEMA_ORDERS, engine_options, schema_identity

MODELS = ("control", "lora-merged", "qlora-merged")
CONDITIONS = ("greedy", *SCHEMA_ORDERS)
TRANSFORMERS_RUNS = (
    "control-transformers-greedy",
    "control-nf4-transformers-greedy",
    "lora-native-transformers-greedy",
    "qlora-native-transformers-greedy",
    "qlora-fp16-adapter-transformers-greedy",
    "lora-merged-transformers-greedy",
    "qlora-merged-transformers-greedy",
)


def evaluation_name(label, backend, mode, schema_order=None):
    if schema_order is not None and (backend, mode) != ("vllm", "constrained"):
        raise ValueError("--schema-order is only valid with --backend vllm --mode constrained")
    if schema_order is not None and schema_order not in SCHEMA_ORDERS:
        raise ValueError(f"Unknown schema order: {schema_order}")
    name = f"{label}-{backend}-{mode}"
    return f"{name}-arguments-first" if schema_order == "arguments-first" else name


def vllm_run(label, condition):
    if condition == "greedy":
        return evaluation_name(label, "vllm", "greedy")
    return evaluation_name(label, "vllm", "constrained", condition)


def run_schema(identity, config):
    env = identity["environment"]
    if identity["mode"] == "greedy":
        if env.get("schema") is not None or env.get("structured_backend") is not None:
            raise ValueError("Greedy identity contains structured decoding")
        return None
    if identity["backend"] != "vllm" or identity["mode"] != "constrained":
        raise ValueError("Unknown constrained decoding protocol")
    schema = env.get("schema")
    if (
        env.get("structured_backend") != config["structured_backend"]
        or env.get("options") != engine_options(config, backend=config["structured_backend"])
        or not env.get("xgrammar_version")
    ):
        raise ValueError("Unexpected XGrammar engine options or fallback policy")
    if schema is None:
        if (
            identity.get("protocol") != config["phase4"]["protocol"]
            or identity.get("git_commit") not in config["phase4"]["legacy_ordering_revisions"]
        ):
            raise ValueError(
                "Missing order fingerprint at a revision without a verified name-first protocol"
            )
        return schema_identity()
    if schema != schema_identity(schema["order"]):
        raise ValueError("Schema ordering fingerprint differs from the current envelope protocol")
    return schema


def verify_evaluation_identity(name, identity, rows, plan, config):
    settings = identity["settings"]
    env = identity["environment"]
    if (
        identity["plan_sha256"] != digest(plan)
        or identity["scope"] != "full-validation"
        or identity["protocol"] != config["phase4"]["protocol"]
        or settings["ids_sha256"] != plan["full_ids_sha256"]
        or settings["revisions"] != config["revisions"]
        or settings["validation_sha256"] != config["validation_sha256"]
        or settings["prompt_version"] != config["prompt_version"]
        or settings["limits"] != config["limits"]
        or settings["generation"] != config["generation"]
        or settings["batch_size"] != config["batch_size"]
        or any(
            settings["sampling"].get(key) != value for key, value in config["generation"].items()
        )
        or settings["sampling"]
        != {
            **config["generation"],
            "stop_token_ids": [151643, 151645],
            "truncate_prompt_tokens": None,
            "include_stop_str_in_output": False,
        }
        or env["backend"] != identity["backend"]
        or digest(env["package_freeze"]) != env["environment_sha256"]
        or len(rows) != config["full_count"]
    ):
        raise ValueError(f"Evaluation identity differs from frozen validation protocol: {name}")
    if identity["backend"] != "vllm":
        return None
    schema = run_schema(identity, config)
    suffix = "greedy" if schema is None else schema["order"]
    if not any(name == vllm_run(label, suffix) for label in MODELS):
        raise ValueError(f"Evaluation directory disagrees with schema order: {name}")
    if (
        env["options"] != engine_options(config, backend=config["structured_backend"])
        or env["pins"] != {"torch": "2.8.0+cu128", "vllm": "0.10.2", "transformers": "4.55.4"}
        or not env.get("xgrammar_version")
        or f"xgrammar=={env['xgrammar_version']}" not in env["package_freeze"]
        or "T4" not in env["hardware"]["name"]
        or env["hardware"]["visible_gpu_count"] != 1
    ):
        raise ValueError(f"Incompatible serving runtime or GPU profile: {name}")
    return schema


def assert_ordering_pair(left, right, config, *, within_model):
    if left["backend"] != "vllm" or right["backend"] != "vllm":
        raise ValueError("Ordering comparisons require vLLM on both sides")
    if any(left[key] != right[key] for key in ("settings", "plan_sha256", "protocol", "scope")):
        raise ValueError("Unexpected differences in frozen prompts, validation IDs or sampling")
    environments = [
        {
            k: v
            for k, v in identity["environment"].items()
            if k not in {"schema", "structured_backend"}
        }
        for identity in (left, right)
    ]
    if environments[0] != environments[1]:
        raise ValueError(
            "Ordering comparisons require identical serving environments and GPU profiles"
        )
    schemas = [run_schema(identity, config) for identity in (left, right)]
    if within_model:
        if left["source"] != right["source"] or left["representation"] != right["representation"]:
            raise ValueError("Decoding ablation requires the same model or export")
        if schemas[0] == schemas[1]:
            raise ValueError("Decoding ablation requires two distinct conditions")
    elif left["mode"] != right["mode"] or schemas[0] != schemas[1]:
        raise ValueError("Cross-model comparison requires the same decoding mode and schema order")


def ablation_pairs():
    for label in MODELS:
        for a, b in (
            ("greedy", "name-first"),
            ("greedy", "arguments-first"),
            ("name-first", "arguments-first"),
        ):
            yield f"{label}_{b}_vs_{a}", vllm_run(label, a), vllm_run(label, b), True
    for condition in CONDITIONS:
        for a, b in (
            ("control", "lora-merged"),
            ("control", "qlora-merged"),
            ("qlora-merged", "lora-merged"),
        ):
            # Reuse the IDs of the existing control comparisons.
            old_mode = {"greedy": "greedy", "name-first": "constrained"}.get(condition)
            name = (
                f"{b.split('-')[0]}_merged_vs_vllm_control_{old_mode}"
                if a == "control" and old_mode
                else f"{b}_vs_{a}_{condition}"
            )
            yield name, vllm_run(a, condition), vllm_run(b, condition), False


def call_order_diagnostics(predictions):
    outputs, calls = Counter(), Counter()
    for row in predictions:
        if row.get("runtime_failure"):
            outputs["generation_failure"] += 1
            continue
        if row.get("truncated") or row.get("finish_reason") == "length":
            outputs["truncated"] += 1
            continue
        try:
            value = strict_json(row["raw_text"])
        except (ValueError, TypeError, RecursionError, OverflowError):
            outputs["invalid_json"] += 1
            continue
        if not valid_envelope(value):
            outputs["invalid_envelope"] += 1
            continue
        if not value["calls"]:
            outputs["empty_calls"] += 1
            continue
        orders = [
            "name-first" if next(iter(call)) == "name" else "arguments-first"
            for call in value["calls"]
        ]
        calls.update(orders)
        outputs[orders[0] if len(set(orders)) == 1 else "mixed_order"] += 1
    return {"predictions": len(predictions), "outputs": dict(outputs), "call_fields": dict(calls)}


def call_subgroups(predictions):
    return {
        label: summarize([row for row in predictions if predicate(row["reference_calls"])])
        for label, predicate in (("single", lambda n: n == 1), ("multiple", lambda n: n > 1))
    }
