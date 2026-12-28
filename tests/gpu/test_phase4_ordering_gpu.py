import os
from pathlib import Path

import pytest

from src.evaluation.ordering import call_order_diagnostics
from src.evaluation.selection import phase4_config, validation_rows
from src.evaluation.validation import prepare_prompts
from src.export.runtime import setup_gpu
from src.serving.offline import (
    SCHEMA_ORDERS,
    check_xgrammar,
    engine_options,
    generate_batch,
    load_engine,
    sampling_options,
    sampling_params,
    schema_serialization,
)
from src.training.model import tokenizer_for


@pytest.mark.gpu
@pytest.mark.skipif(
    not os.getenv("PHASE4_ORDERING_GPU_VALIDATION"), reason="Requires the T4 serving environment"
)
def test_vllm_emits_the_selected_call_property_order(tmp_path):
    config = phase4_config()
    setup_gpu(config, tmp_path, "vllm")
    rows = validation_rows(Path(os.environ["PHASE4_ORDERING_GPU_VALIDATION"]), config)
    rows = [row for row in rows if row["target"]["calls"]][:4]
    tokenizer = tokenizer_for(config)
    prompts = prepare_prompts(rows, tokenizer, config)
    backend = config["structured_backend"]
    engine = load_engine(config, engine_options(config, backend=backend))
    vocab = engine.llm_engine.vllm_config.model_config.hf_config.vocab_size
    for order in SCHEMA_ORDERS:
        check_xgrammar(tokenizer, vocab, order, verify_order=True)
        params = sampling_params(
            sampling_options(config, tokenizer), backend, schema_json=schema_serialization(order)
        )
        outputs, _ = generate_batch(engine, prompts, params)
        assert not any(row["runtime_failure"] for row in outputs)
        observed = call_order_diagnostics(outputs)["call_fields"]
        assert observed and set(observed) == {order}
