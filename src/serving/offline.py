import json
from time import perf_counter

from src.evaluation.scoring import ENVELOPE_SCHEMA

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


def sampling_params(settings, backend=None):
    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    options = dict(settings)
    if backend:
        options["guided_decoding"] = GuidedDecodingParams(
            json=ENVELOPE_SCHEMA,
            backend=backend,
            disable_fallback=True,
        )
    return SamplingParams(**options)


def check_xgrammar(tokenizer, vocab_size):
    import xgrammar

    info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    grammar = xgrammar.GrammarCompiler(info).compile_json_schema(
        json.dumps(ENVELOPE_SCHEMA, sort_keys=False)
    )
    examples = (
        ("empty calls", '{"calls":[]}', True),
        (
            "nested arguments",
            '{"calls":[{"name":"example","arguments":{"nested":[{"enabled":true},2]}}]}',
            True,
        ),
        ("extra envelope field", '{"calls":[],"extra":0}', False),
        (
            "extra call field",
            '{"calls":[{"name":"example","arguments":{},"extra":0}]}',
            False,
        ),
    )
    for case, text, expected in examples:
        matcher = xgrammar.GrammarMatcher(grammar, terminate_without_stop_token=True)
        accepted = matcher.accept_string(text) and matcher.is_terminated()
        if accepted != expected:
            raise RuntimeError(
                f"XGrammar compatibility case '{case}' failed "
                f"(expected accepted={expected}, actual accepted={accepted})"
            )


def generate_batch(engine, prompts, params):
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
            }
        )
    return rows, elapsed
