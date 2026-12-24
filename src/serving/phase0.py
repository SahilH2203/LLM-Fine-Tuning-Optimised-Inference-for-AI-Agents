import os
from time import perf_counter

from src.data.fixtures import evaluation_cases
from src.evaluation.scoring import ENVELOPE_SCHEMA, strict_json, valid_envelope
from src.prompting.chat import prompt_ids
from src.repro import Pending
from src.serving.offline import check_xgrammar, engine_options, load_engine
from src.training.model import single_gpu, tokenizer_for


def check_serving(config, directory, stage):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    single_gpu(config, directory)
    try:
        from vllm import SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        raise Pending("The pinned vLLM serving environment is unavailable.") from None
    quantized = stage == "vllm-bnb"
    options = engine_options(config, quantized=quantized, backend="xgrammar")
    started = perf_counter()
    llm = load_engine(config, options)
    result = {
        "engine_loaded": True,
        "load_seconds": perf_counter() - started,
        "options": options,
        "engine_class": type(llm.llm_engine).__module__,
    }
    if quantized:
        engine_quantization = llm.llm_engine.model_config.quantization
        if engine_quantization != "bitsandbytes":
            raise RuntimeError("The serving engine did not activate bitsandbytes quantization")
        result["engine_quantization"] = engine_quantization
    if stage == "vllm-load":
        return result
    case = evaluation_cases()[0]
    tokenizer = tokenizer_for(config)
    tokens = prompt_ids(tokenizer, case)
    if len(tokens) > config["limits"]["input"]:
        raise ValueError("Serving prompt exceeds input budget")
    sampling = {"temperature": 0.0, "max_tokens": config["limits"]["output"]}
    if stage == "vllm-json":
        check_xgrammar(tokenizer, llm.llm_engine.model_config.get_vocab_size())
        sampling["guided_decoding"] = GuidedDecodingParams(
            json=ENVELOPE_SCHEMA,
            backend="xgrammar",
            disable_fallback=True,
        )
    started = perf_counter()
    output = llm.generate({"prompt_token_ids": tokens}, SamplingParams(**sampling), use_tqdm=False)[
        0
    ].outputs[0]
    if not output.text.strip():
        raise RuntimeError("vLLM produced an empty response")
    result.update(
        response=output.text,
        prompt_tokens=len(tokens),
        completion_tokens=len(output.token_ids),
        finish_reason=output.finish_reason,
        generation_seconds=perf_counter() - started,
    )
    if stage == "vllm-json":
        if not valid_envelope(strict_json(output.text)) or output.finish_reason == "length":
            raise RuntimeError("The constrained smoke did not return a complete tool-call envelope")
        result["json_schema_valid"] = True
        result["nested_grammar_check"] = True
        result["structured_backend"] = "xgrammar"
        result["schema"] = ENVELOPE_SCHEMA
    return result
