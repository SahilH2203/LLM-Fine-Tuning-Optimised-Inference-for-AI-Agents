import hashlib
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.phase2 import export
from src.data.dedup import digest
from src.evaluation.baseline import generation_run, summarize_predictions
from src.evaluation.validation import (
    IDS,
    RECORDS,
    TRANSFER,
    load_validation,
    prepare_prompts,
    validation_archive,
)


def validation_fixture(path, split="validation", tamper=False):
    rows = [
        {
            "query": f"Lookup {i}",
            "tools": [],
            "target": {"calls": []},
            "split": split,
            "duplicate_group": str(i),
            "source_revision": "d",
            "prompt_tokens": 3,
        }
        for i in range(3)
    ]
    for row in rows:
        row["example_id"] = digest([row["query"], row["tools"]])
    files = {
        RECORDS: "\n".join(map(json.dumps, rows)).encode(),
        IDS: "\n".join(
            json.dumps({key: row[key] for key in ("example_id", "duplicate_group")}) for row in rows
        ).encode(),
    }
    sha = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
    cfg = {
        "revisions": {"dataset_revision": "d"},
        "prompt_version": "v1",
        "full_count": 3,
        "validation_sha256": {"records": sha[RECORDS], "ids": sha[IDS]},
        "limits": {"input": 1536, "output": 512, "context": 2048},
    }
    manifest = {
        "revisions": cfg["revisions"],
        "prompt_version": "v1",
        "splits": {"validation": {"selected": 3, "selected_ids": IDS, "selected_records": RECORDS}},
        "checksums": sha,
    }
    with ZipFile(path, "w") as z:
        z.writestr(TRANSFER, json.dumps(manifest))
        z.writestr("private/train/selected.jsonl", "intentionally not JSON")
        for name, value in files.items():
            z.writestr(name, value + b" " if tamper else value)
    return rows, cfg


def test_transfer_checksum_subset_and_reference_isolation(tmp_path):
    source = tmp_path / "source.zip"
    rows, cfg = validation_fixture(source)
    subset = tmp_path / "validation.zip"
    validation_archive(source, subset, cfg)
    with ZipFile(subset) as z:
        assert set(z.namelist()) == {TRANSFER, RECORDS, IDS}
    assert load_validation(subset, cfg) == rows

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            if add_generation_prompt:
                assert [message["role"] for message in messages] == ["system", "user"]
                assert '"calls"' not in messages[-1]["content"]
                return [1, 4, 5]
            return [1, 4, 5, *map(ord, messages[-1]["content"]), 2]

        def decode(self, tokens):
            return "".join(map(chr, tokens))

    for row in rows:
        row["target_tokens"] = len('{"calls":[]}') + 1
    prompts = prepare_prompts(rows, Tokenizer(), cfg, verify_training_prefix=True)
    assert prompts == [{"prompt_token_ids": [1, 4, 5]}] * 3
    altered = tmp_path / "altered.zip"
    _, cfg = validation_fixture(altered, tamper=True)
    with pytest.raises(ValueError, match="checksum"):
        load_validation(altered, cfg)
    test = tmp_path / "test.zip"
    _, cfg = validation_fixture(test, split="test")
    with pytest.raises(ValueError, match="validation split"):
        load_validation(test, cfg)


def test_atomic_resume_keeps_failed_attempt_and_frozen_order(tmp_path):
    rows, _ = validation_fixture(tmp_path / "source.zip")
    identity = {
        "run_id": "run",
        "mode": "B0",
        "settings": {
            "batch_size": 2,
            "prompt_version": "v1",
            "revisions": {"model_revision": "m", "tokenizer_revision": "t"},
        },
    }
    prompts = [{"prompt_token_ids": [n]} for n in range(3)]
    run = tmp_path / "run"

    def fail(batch):
        assert batch == prompts[:2]
        raise RuntimeError("mock interruption after dispatch")

    with pytest.raises(RuntimeError, match="recorded as failures"):
        generation_run(run, identity, rows, prompts, fail)
    partial, _, completion = summarize_predictions(run, identity, rows)
    assert completion["status"] == "PARTIAL" and all(row["runtime_failure"] for row in partial)

    def remaining(batch):
        assert batch == prompts[2:]
        return [
            {
                "raw_text": ' {"calls":[]} ',
                "finish_reason": "stop",
                "generated_tokens": 3,
                "runtime_failure": None,
            }
        ], 0.4

    generation_run(run, identity, rows, prompts, remaining)
    predictions, _, completion = summarize_predictions(run, identity, rows)
    assert completion["status"] == "PASS"
    assert [row["example_id"] for row in predictions] == [row["example_id"] for row in rows]
    assert predictions[-1]["exact_call_correct"] and predictions[-1]["raw_text"] == ' {"calls":[]} '
    with pytest.raises(ValueError, match="identity"):
        generation_run(run, {**identity, "mode": "B1"}, rows, prompts, remaining)
    with pytest.raises(ValueError, match="ordered run identity"):
        generation_run(run, identity, rows[::-1], prompts, remaining)


def test_interrupt_leaves_only_complete_batches_for_resume(tmp_path):
    rows, _ = validation_fixture(tmp_path / "source.zip")
    identity = {
        "run_id": "interrupt",
        "mode": "B0",
        "settings": {
            "batch_size": 2,
            "prompt_version": "v1",
            "revisions": {"model_revision": "m", "tokenizer_revision": "t"},
        },
    }
    prompts = [{"prompt_token_ids": [i]} for i in range(3)]
    run = tmp_path / "interrupt"

    def outputs(batch):
        return [
            {
                "raw_text": '{"calls":[]}',
                "finish_reason": "stop",
                "generated_tokens": 3,
                "runtime_failure": None,
            }
            for _ in batch
        ], 0.1

    def interrupt(batch):
        if batch == prompts[2:]:
            raise KeyboardInterrupt
        return outputs(batch)

    with pytest.raises(KeyboardInterrupt):
        generation_run(run, identity, rows, prompts, interrupt)
    assert [path.name for path in run.glob("batch-*.json")] == ["batch-000000.json"]

    def resume(batch):
        assert batch == prompts[2:]
        return outputs(batch)

    generation_run(run, identity, rows, prompts, resume)
    predictions, _, state = summarize_predictions(run, identity, rows)
    assert state["status"] == "PASS"
    assert all(row["exact_call_correct"] for row in predictions)


def test_compact_export_hashes_and_includes_verification(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "manifest.json").write_text('{"status":"PASS"}', encoding="utf-8")
    (source / "predictions.jsonl").write_text('{"raw_text":"private"}', encoding="utf-8")
    cpu = tmp_path / "cpu_checks.json"
    cpu.write_text(
        json.dumps(
            {
                "checks": {
                    name: {"status": "PASS"}
                    for name in ("pytest", "ruff_lint", "ruff_format", "pip_check")
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "export"
    export(SimpleNamespace(output=output, evidence=[source], cpu_checks=cpu))
    with ZipFile(output / "phase2_evidence.zip") as bundle:
        checksums = json.loads(bundle.read("evidence_checksums.json"))
        assert set(checksums) == {"run/manifest.json", "cpu_checks.json"}
        assert set(bundle.namelist()) == {*checksums, "evidence_checksums.json"}
        assert all(
            hashlib.sha256(bundle.read(name)).hexdigest() == value
            for name, value in checksums.items()
        )
