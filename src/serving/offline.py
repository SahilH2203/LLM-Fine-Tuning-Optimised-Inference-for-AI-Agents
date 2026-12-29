import json
from copy import deepcopy
from hashlib import sha256
from time import perf_counter

from src.evaluation.scoring import ENVELOPE_SCHEMA
from src.repro import canonical

SCHEMA_ORDERS = ("name-first", "arguments-first")


def envelope_schema(order="name-first"):
    if order not in SCHEMA_ORDERS:
        raise ValueError(f"Unknown schema order: {order}")
    schema = deepcopy(ENVELOPE_SCHEMA)
    if order == "arguments-first":
        properties = schema["properties"]["calls"]["items"]["properties"]
        properties["name"] = properties.pop("name")
    return schema


def schema_serialization(order="name-first"):
    return json.dumps(envelope_schema(order), sort_keys=False)


def schema_identity(order="name-first"):
    return {
        "order": order,
        "serialization_sha256": sha256(schema_serialization(order).encode("utf-8")).hexdigest(),
        "semantic_sha256": sha256(canonical(ENVELOPE_SCHEMA).encode("utf-8")).hexdigest(),
    }


ENGINE_KEYS = (
    "dtype",
    "tensor_parallel_size",
    "max_model_len",
    "gpu_memory_utilization",
    "max_num_seqs",
    "max_num_batched_tokens",
)


def engine_options(config, *, quantized=False, backend=None):
    serving = config["serving"]
    options = {key: serving[key] for key in ENGINE_KEYS}
    options.update(generation_config="vllm", speculative_config=None)
    if quantized:
        options.update(quantization=serving["quantization"], load_format="bitsandbytes")
    if backend:
        options.update(guided_decoding_backend=backend, guided_decoding_disable_fallback=True)
    return options


def load_engine(config, options):
    from vllm import LLM

    return LLM(
        model=config["data"]["model"],
        revision=config["revisions"]["model_revision"],
        tokenizer_revision=config["revisions"]["tokenizer_revision"],
        trust_remote_code=False,
        seed=config["seed"],
        **options,
    )


def sampling_options(config, tokenizer):
    from transformers import GenerationConfig

    native = GenerationConfig.from_pretrained(
        config["data"]["model"],
        revision=config["revisions"]["model_revision"],
    )
    eos_ids = native.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
    if not eos_ids or tokenizer.eos_token_id not in eos_ids:
        raise ValueError("Pinned generation stop IDs and native tokenizer EOS disagree")
    return {
        **config["generation"],
        "stop_token_ids": sorted(set(eos_ids)),
        "truncate_prompt_tokens": None,
        "include_stop_str_in_output": False,
    }


def sampling_params(settings, backend=None, *, schema_json=None):
    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    options = dict(settings)
    if backend:
        options["guided_decoding"] = GuidedDecodingParams(
            json=ENVELOPE_SCHEMA if schema_json is None else schema_json,
            backend=backend,
            disable_fallback=True,
        )
    return SamplingParams(**options)


def check_xgrammar(
    tokenizer, vocab_size, order="name-first", *, verify_order=False, stop_token_ids=None
):
    import xgrammar

    info = xgrammar.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size, stop_token_ids=stop_token_ids
    )
    grammar = xgrammar.GrammarCompiler(info).compile_json_schema(
        schema_serialization(order), strict_mode=True
    )
    empty = {"name": "empty", "arguments": {}}
    sample = {"name": "example", "arguments": {"nested": [{"name": True}, 2]}}
    if order == "arguments-first":
        empty["name"] = empty.pop("name")
        sample["name"] = sample.pop("name")
    examples = (
        ("empty calls", '{"calls":[]}', True),
        ("empty arguments", json.dumps({"calls": [empty]}), True),
        ("multiple calls", json.dumps({"calls": [empty, sample]}), True),
        (
            "nested arguments",
            json.dumps({"calls": [sample]}, separators=(",", ":")),
            True,
        ),
        ("extra envelope field", '{"calls":[],"extra":0}', False),
        (
            "extra call field",
            json.dumps({"calls": [{**empty, "extra": 0}]}),
            False,
        ),
        ("missing arguments", '{"calls":[{"name":"example"}]}', False),
        ("invalid envelope", '{"calls":{}}', False),
    )
    if verify_order:
        reverse = dict(reversed(sample.items()))
        examples += (("reversed call properties", json.dumps({"calls": [reverse]}), False),)
    for case, text, expected in examples:
        matcher = xgrammar.GrammarMatcher(grammar, terminate_without_stop_token=True)
        accepted = matcher.accept_string(text) and matcher.is_terminated()
        if accepted != expected:
            raise RuntimeError(
                f"XGrammar compatibility case '{case}' failed "
                f"(expected accepted={expected}, actual accepted={accepted})"
            )
    if stop_token_ids is not None:
        empty_call_tokens = tokenizer.encode('{"calls":[]}', add_special_tokens=False)
        for stop in stop_token_ids:
            matcher = xgrammar.GrammarMatcher(grammar)
            if (
                matcher.accept_token(stop)
                or not all(matcher.accept_token(token) for token in empty_call_tokens)
                or not matcher.accept_token(stop)
                or not matcher.is_terminated()
            ):
                raise RuntimeError("XGrammar stop tokens do not enforce a complete envelope")
    return grammar


def generate_batch(engine, prompts, params, *, record_tokens=False):
    started = perf_counter()
    outputs = engine.generate(prompts, sampling_params=params, use_tqdm=False)
    elapsed = perf_counter() - started
    if len(outputs) != len(prompts):
        raise RuntimeError("vLLM output count differs from the input count")
    rows = []
    for request, prompt in zip(outputs, prompts, strict=True):
        if request.prompt_token_ids != prompt["prompt_token_ids"] or len(request.outputs) != 1:
            raise RuntimeError("vLLM output order, prompt tokens, or completion count differs")
        output = request.outputs[0]
        rows.append(
            {
                "raw_text": output.text,
                "generated_tokens": len(output.token_ids),
                "finish_reason": output.finish_reason,
                "stop_reason": output.stop_reason,
                "runtime_failure": None
                if request.finished and output.finish_reason in ("stop", "length")
                else "generation_not_completed",
                **({"generated_token_ids": list(output.token_ids)} if record_tokens else {}),
            }
        )
    return rows, elapsed
