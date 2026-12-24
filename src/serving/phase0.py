import json
import os
from time import perf_counter

from src.data.fixtures import evaluation_cases
from src.prompting.chat import prompt_ids
from src.repro import Pending
from src.training.model import single_gpu, tokenizer_for


def check_serving(config, directory, stage):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    single_gpu(config, directory)
    try:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        raise Pending("The pinned vLLM serving environment is unavailable.") from None
    serving = config["serving"]
    options = {
        key: serving[key]
        for key in (
            "dtype",
            "tensor_parallel_size",
            "max_model_len",
            "gpu_memory_utilization",
            "max_num_seqs",
            "max_num_batched_tokens",
        )
    }
    quantized = stage == "vllm-bnb"
    if quantized:
        options.update(quantization=serving["quantization"], load_format="bitsandbytes")
    started = perf_counter()
    llm = LLM(
        model=config["data"]["model"],
        revision=config["revisions"]["model_revision"],
        tokenizer_revision=config["revisions"]["tokenizer_revision"],
        trust_remote_code=False,
        seed=config["seed"],
        generation_config="vllm",
        **options,
    )
    result = {"engine_loaded": True, "load_seconds": perf_counter() - started, "options": options}
    if quantized:
        engine_quantization = llm.llm_engine.model_config.quantization
        if engine_quantization != "bitsandbytes":
            raise RuntimeError("The serving engine did not activate bitsandbytes quantization")
        result["engine_quantization"] = engine_quantization
    if stage == "vllm-load":
        return result
    case = evaluation_cases()[0]
    tokens = prompt_ids(tokenizer_for(config), case)
    if len(tokens) > config["limits"]["input"]:
        raise ValueError("Serving prompt exceeds input budget")
    sampling = {"temperature": 0.0, "max_tokens": config["limits"]["output"]}
    if stage == "vllm-json":
        from jsonschema import validate

        tool = case["tools"][0]
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["calls"],
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "arguments"],
                        "properties": {
                            "name": {"type": "string", "enum": [tool["name"]]},
                            "arguments": tool["parameters"],
                        },
                    },
                }
            },
        }
        sampling["guided_decoding"] = GuidedDecodingParams(json=schema)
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
        validate(json.loads(output.text), schema)
        result["json_schema_valid"] = True
    return result
