import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.phase4_completion import LABELS, SERVING_REPLAY_PROTOCOL, preflight_path


@pytest.mark.gpu
@pytest.mark.parametrize("arm", tuple(LABELS))
def test_completion_validation_preflight(arm):
    profile = "NATIVE" if arm.startswith("native") else "SERVING"
    interpreter = os.getenv(f"PHASE4_COMPLETION_{profile}_PYTHON")
    root = os.getenv("PHASE4_COMPLETION_GPU_ROOT")
    validation = os.getenv("PHASE4_COMPLETION_GPU_VALIDATION")
    source_option = "--adapters" if profile == "NATIVE" else "--models"
    source = os.getenv(f"PHASE4_COMPLETION_GPU_{source_option[2:].upper()}")
    if not all((interpreter, root, validation, source)):
        pytest.skip(
            "Requires one T4, recovered validation-only inputs and the exact completion lock"
        )
    subprocess.run(
        [
            interpreter,
            "-m",
            "scripts.phase4_completion",
            "--root",
            root,
            "preflight",
            "--arm",
            arm,
            "--validation",
            validation,
            source_option,
            source,
        ],
        check=True,
    )
    probe = preflight_path(Path(root), LABELS[arm])
    report = json.loads(probe.read_text(encoding="utf-8"))
    assert report["deterministic_replay"] and report["mixed_length_batch"]
    assert report["peak_allocated_bytes"] > 0
    assert report["paired_quality"]["b1"]["numerators"]["generation_failure_rate"] == 0
    if profile == "NATIVE":
        assert report["status"] == "PASS" and report["native_batch_matches_singles"]
    else:
        assert report["status"] in {"PASS", "REVIEW_REQUIRED"}
        environment = report["identity"]["environment"]
        assert environment["options"]["enable_prefix_caching"] is False
        assert environment["resolved_cache"]["enable_prefix_caching"] is False
        if arm.startswith("w4"):
            assert environment["quantization"]["packed_linear_layers"] > 0
        assert report["replay"]["protocol"] == SERVING_REPLAY_PROTOCOL
        assert report["replay"]["output_sha256"][0] == report["replay"]["output_sha256"][1]
        assert report["replay"]["ordered_batch_count"] == 8


@pytest.mark.gpu
def test_pinned_xgrammar_processor_handles_finished_and_live_rows_together():
    interpreter = os.getenv("PHASE4_COMPLETION_NATIVE_PYTHON")
    if not interpreter:
        pytest.skip("Requires the pinned XGrammar native environment and a T4")
    subprocess.run(
        [
            interpreter,
            "-c",
            """
import torch
from xgrammar.contrib.hf import LogitsProcessor
from src.evaluation.selection import phase4_config
from src.export.runtime import generation_settings
from src.serving.offline import check_xgrammar
from src.training.model import tokenizer_for

config = phase4_config()
tokenizer = tokenizer_for(config)
stops = generation_settings(config, tokenizer)['stop_token_ids']
vocab_size = 151936
grammar = check_xgrammar(
    tokenizer, vocab_size, 'arguments-first', verify_order=True, stop_token_ids=stops
)
short = tokenizer.encode('{"calls":[]}', add_special_tokens=False) + stops[:1]
long = tokenizer.encode(
    '{"calls":[{"arguments":{"nested":[{"name":true},2]},"name":"one"},'
    '{"arguments":{},"name":"two"}]}', add_special_tokens=False,
) + stops[1:]
pad = tokenizer.pad_token_id

def run():
    processor = LogitsProcessor(grammar)
    # One row already contains an EOS-valued left-pad token and a shorter prompt.
    rows = [[pad, 33], [44, 55]]
    for step in range(len(long)):
        logits = torch.zeros((2, vocab_size), device='cuda')
        wanted = [short[step] if step < len(short) else pad, long[step]]
        for idx, token in enumerate(wanted):
            logits[idx, token] = 10
        scored = processor(torch.tensor(rows, device='cuda'), logits)
        if step < len(short):
            assert scored[0].argmax().item() == wanted[0]
        assert scored[1].argmax().item() == wanted[1]
        if step == 0:
            assert all(torch.isneginf(scored[:, stop]).all().item() for stop in stops)
        for row, token in zip(rows, wanted, strict=True):
            row.append(token)
    return rows

assert run() == run()
            """,
        ],
        check=True,
    )
