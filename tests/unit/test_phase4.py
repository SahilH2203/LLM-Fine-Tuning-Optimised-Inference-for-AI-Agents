import json
from contextlib import ExitStack
from importlib import import_module
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.phase4 import assert_comparable, restore_results
from src.data.dedup import digest
from src.evaluation.selection import (
    compare_outputs,
    ledger,
    ordered_rows,
    rank_candidates,
    run_batches,
    stratified,
    validation_rows,
)
from src.export.artifacts import Bundle, BundleCheck, checkpoints, compare_evidence, find_input
from src.export.runtime import AdapterModel, export_hashes, left_pad, standalone_integrity
from src.repro import checksum, write_json
from src.training.phase3 import CHECKPOINT_FILES


def references(count=10):
    return [
        {
            "example_id": str(i),
            "split": "validation",
            "prompt_tokens": 100 + i * 23,
            "tools": [],
            "target": {"calls": [{}] * (1 if i < count // 2 else 2)},
        }
        for i in range(count)
    ]


def test_stratification_and_order():
    rows = references(40)
    chosen = stratified(rows, 12, 42)
    assert chosen == stratified(rows, 12, 42)
    assert chosen != stratified(rows, 12, 43)
    assert sum(len(row["target"]["calls"]) == 1 for row in chosen) == 6
    assert [int(row["example_id"]) for row in chosen] == sorted(
        int(row["example_id"]) for row in chosen
    )
    assert ordered_rows(rows, [r["example_id"] for r in chosen]) == chosen
    with pytest.raises(ValueError, match="incompatible"):
        ordered_rows(rows, ["1", "1"])


def test_checkpoint_ranking_uses_exact_schema_and_step():
    rows = [
        {"step": 100, "exact": 10, "schema": 12},
        {"step": 200, "exact": 11, "schema": 12},
        {"step": 300, "exact": 11, "schema": 13},
        {"step": 400, "exact": 11, "schema": 13},
    ]
    assert [row["step"] for row in rank_candidates(rows)] == [300, 400, 200, 100]


def test_adapter_archive_checks_required_bytes_and_layout(tmp_path):
    root = tmp_path / "nested"
    source = tmp_path / "phase4.zip"
    candidates = {}
    for method in ("lora", "qlora"):
        name = method + "-0100"
        target = root / "adapters" / name
        target.mkdir(parents=True)
        files = {}
        for leaf in ("adapter_config.json", "adapter_model.safetensors"):
            path = target / leaf
            path.write_bytes(b"fixture")
            files[leaf] = checksum(path)
        candidates[name] = {
            "step": 100,
            "method": method,
            "files": files,
            "original_checkpoint_files": files,
        }
    manifest = {
        "protocol": "fixture",
        "training_revision": "commit",
        "revisions": {},
        "candidates": candidates,
    }
    marker = root / "phase4_transfer.json"
    write_json(marker, manifest)
    config = {"protocol": "fixture", "training_revision": "commit", "candidate_steps": [100]}
    with ZipFile(source, "w") as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, f"outer/{path.relative_to(root).as_posix()}")
    with BundleCheck(source, config, {}) as checked:
        path = checked.materialize("qlora-0100", tmp_path / "work")
        assert (path / "adapter_model.safetensors").read_bytes() == b"fixture"
    (root / "adapters/lora-0100/adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        BundleCheck(root, config, {})
    (root / "adapters/lora-0100/adapter_model.safetensors").unlink()
    with pytest.raises(ValueError, match="Missing artifact"):
        BundleCheck(root, config, {})


def test_full_checkpoint_discovery_excludes_preflight_and_hashes(tmp_path):
    summary = {
        "identity": {"execution": "full"},
        "steps": [{"step": 1}],
        "initial_adapter_sha256": "initial",
        "adapter_sha256": "trained",
    }
    expected = {}
    for phase in ("preflight", "full"):
        path = tmp_path / phase / "run/checkpoint-1"
        path.mkdir(parents=True)
        for leaf in CHECKPOINT_FILES:
            (path / leaf).write_bytes(b"not a pickle")
        write_json(
            path / "phase3_state.json",
            {**summary, "identity": {"execution": phase}, "step": 1, "next_position": 16},
        )
        write_json(path / "trainer_state.json", {"global_step": 1})
        hashes = {leaf: checksum(path / leaf) for leaf in CHECKPOINT_FILES}
        write_json(path / "phase3_checksums.json", hashes)
        if phase == "full":
            expected = hashes
    documents = {
        "training_summary": summary,
        "checkpoint_inventory": [{"step": 1, "files": expected}],
    }
    with ExitStack() as stack:
        result = checkpoints(Bundle(tmp_path, stack), documents, [1])
        assert result[1][0].startswith("full/")
    path = tmp_path / "full/run/checkpoint-1/optimizer.pt"
    path.write_bytes(b"tampered")
    with ExitStack() as stack, pytest.raises(ValueError, match="Checksum mismatch"):
        checkpoints(Bundle(tmp_path, stack), documents, [1])


def test_discovery_does_not_take_pytest_fixture(tmp_path):
    fake = tmp_path / "pytest-local"
    fake.mkdir()
    (fake / "phase3_lora_evidence.zip").touch()
    with pytest.raises(ValueError, match="found 0"):
        find_input(tmp_path, "phase3_lora_evidence")


def test_resume_commits_once_and_preserves_failed_attempt(tmp_path):
    rows = [{**r, "target": {"calls": []}} for r in references(5)]
    prompts = [{"prompt_token_ids": [i]} for i in range(5)]
    identity = {"settings": {"batch_size": 2}}
    invoked = []

    def generate(batch):
        invoked.append(batch[0]["prompt_token_ids"][0])
        if invoked == [0, 2]:
            raise RuntimeError("transient")
        return (
            [
                {
                    "raw_text": '{"calls":[]}',
                    "generated_tokens": 4,
                    "finish_reason": "stop",
                    "runtime_failure": None,
                }
                for _ in batch
            ],
            1.0,
            2,
        )

    with pytest.raises(RuntimeError, match="transient"):
        run_batches(tmp_path, identity, rows, prompts, generate)
    assert len(ledger(tmp_path, identity, rows)) == 1
    result = run_batches(tmp_path, identity, rows, prompts, generate)
    assert invoked == [0, 2, 2, 4]
    assert result["overall"]["numerators"]["exact_call_accuracy"] == 5
    assert "generation_failed" in (tmp_path / "metrics.jsonl").read_text()
    path = tmp_path / "batch-000000.json"
    batch = json.loads(path.read_text())
    batch["payload"]["predictions"][0]["raw_text"] = "changed"
    write_json(path, batch)
    with pytest.raises(ValueError, match="checksum"):
        ledger(tmp_path, identity, rows)


def test_validation_only_and_resume_identity(tmp_path):
    archive = tmp_path / "transfer.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("transfer_manifest.json", "{}")
        bundle.writestr("private/test/selected.jsonl", "must not be opened")
    with pytest.raises(ValueError, match="validation-only"):
        validation_rows(archive, {})
    rows = [{**references()[0], "split": "test"}]
    with pytest.raises(ValueError, match="validation inputs"):
        run_batches(tmp_path, {}, rows, [{}], None)


def test_native_switch_removes_previous_adapter(monkeypatch, tmp_path):
    log = []
    model = SimpleNamespace(
        load_adapter=lambda path, adapter_name, **kw: log.append(("load", adapter_name)),
        set_adapter=lambda name: log.append(("set", name)),
        delete_adapter=lambda name: log.append(("delete", name)),
        requires_grad_=lambda value: log.append(("requires_grad", value)),
        eval=lambda: None,
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "peft",
        SimpleNamespace(
            PeftModel=SimpleNamespace(
                from_pretrained=lambda base, path, adapter_name, **kw: (
                    log.append(("first", adapter_name)),
                    model,
                )[1]
            )
        ),
    )
    runtime = import_module("src.export.runtime")
    monkeypatch.setattr(
        runtime, "verify_adapter", lambda model, name, path, torch: log.append(("verify", name))
    )
    manager = AdapterModel.__new__(AdapterModel)
    manager.torch, manager.active, manager.model = None, None, object()
    manager.switch("one", tmp_path)
    manager.switch("two", tmp_path)
    assert manager.active == "two"
    assert ("delete", "one") in log and log[-1] == ("verify", "two")
    assert left_pad([{"prompt_token_ids": [1]}, {"prompt_token_ids": [2, 3]}], 0) == (
        [[0, 1], [2, 3]],
        [[0, 1], [1, 1]],
        2,
    )


def test_export_requires_standalone_files_and_checksums(tmp_path):
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        write_json(tmp_path / name, {})
    write_json(tmp_path / "export_provenance.json", {"revisions": {}, "merge_dtype": "float16"})
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fixture")
    write_json(tmp_path / "export_checksums.json", export_hashes(tmp_path))
    _, sha = standalone_integrity(tmp_path, {})
    assert sha == digest(export_hashes(tmp_path))
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        standalone_integrity(tmp_path, {})


def test_paired_outputs_and_backend_gates():
    key = {
        "runtime_failure": None,
        "generated_tokens": 4,
        "error_flags": [],
        "empty_calls": False,
        "reference_calls": 1,
        "truncated": False,
        "error_category": None,
    }
    left, right = (
        [
            {
                **key,
                "example_id": "id",
                "raw_text": raw,
                "exact_call_correct": valid,
                "json_valid": valid,
                "schema_valid": valid,
                "tool_selection_correct": valid,
                "argument_correct": valid,
                "matched_arguments": int(valid),
            }
        ]
        for raw, valid in [("bad", False), ("good", True)]
    )
    summary = compare_outputs(left, right, 1)
    assert summary["raw_output_agreement"] == 0
    assert summary["corrected_ids"] == ["id"]
    assert summary["difference_pp"]["schema_validity"] == 100
    with pytest.raises(ValueError, match="identical validation ID"):
        compare_outputs(left, [{**right[0], "example_id": "different"}], 1)
    identity = {"mode": "greedy", "backend": "transformers"}
    with pytest.raises(ValueError, match="same decoding mode"):
        assert_comparable(identity, {**identity, "backend": "vllm"})


def test_disclosed_freeze_difference_requires_all_other_identities():
    resources = dict.fromkeys(
        (
            "training_seconds",
            "seconds_per_step",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "peak_device_used_bytes",
            "validation",
        ),
        0,
    )
    reports = []
    for method, version in (("lora", "2026.12.23"), ("qlora", "2026.12.25")):
        reports.append(
            {
                "versions": {"regex": version, "torch": "2.7.1"},
                "training_summary": {
                    **resources,
                    "initial_adapter_sha256": "test",
                    "steps": [],
                    "identity": {
                        "method": method,
                        "runtime": {"freeze_sha256": version},
                        "data": "same",
                    },
                },
            }
        )
    config = {"expected_freeze_difference": {"regex": ["2026.12.23", "2026.12.25"]}}
    result = compare_evidence(*reports, config)
    assert result["strict_environment_match"] is False
    assert result["dependency_differences"] == config["expected_freeze_difference"]
    reports[1]["versions"]["torch"] = "different"
    with pytest.raises(ValueError, match="dependency discrepancies"):
        compare_evidence(*reports, config)


def test_restore_separate_candidate_ranges_and_detect_conflicts(tmp_path):
    root = tmp_path / "output"
    left, right = tmp_path / "left", tmp_path / "right"
    for source, name in ((left, "lora-0100"), (right, "lora-0200")):
        directory = source / "selection" / name
        directory.mkdir(parents=True)
        (directory / "identity.json").write_text(name)
    restore_results(left, root)
    restore_results(right, root)
    restore_results(right, root)
    assert len(list((root / "selection").iterdir())) == 2
    (right / "selection/lora-0200/identity.json").write_text("changed")
    with pytest.raises(ValueError, match="Restore conflict"):
        restore_results(right, root)
