import json
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts.phase3 import compare, export, summarize
from src.data.dedup import digest
from src.prompting.chat import padded, prompt_ids
from src.repro import artifact_checksums, write_json
from src.training.data import epoch_order, prepare, read_prepared, training_config, transfer
from src.training.phase3 import (
    CHECKPOINT_FILES,
    checkpoint,
    expected_lr,
    next_position,
    remaining_training_seconds,
    weighted_loss,
)


class Tokenizer:
    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        prefix = [10, 11, 12]
        if add_generation_prompt:
            return prefix
        return prefix + list(messages[-1]["content"].encode()) + [0, 20]

    def decode(self, ids):
        return bytes(ids).decode()


@pytest.fixture
def frozen(tmp_path):
    config = training_config()
    manifest = {
        "revisions": config["revisions"],
        "prompt_version": "v1",
        "splits": {},
        "checksums": {},
    }
    extracted = tmp_path / "extracted"
    for split in ("train", "validation"):
        row = {
            "query": split,
            "tools": [],
            "target": {"calls": []},
            "split": split,
            "source_revision": config["revisions"]["dataset_revision"],
            "duplicate_group": split,
            "example_id": digest([split, []]),
            "prompt_tokens": 3,
            "target_tokens": len('{"calls":[]}') + 1,
        }
        pin = config["experiment"]["frozen"][split] = {"selected": 1}
        info = manifest["splits"][split] = {"selected": 1}
        for key, name, payload in (
            ("records", "selected.jsonl", row),
            ("ids", "selected_ids.jsonl", {k: row[k] for k in ("example_id", "duplicate_group")}),
        ):
            member = f"private/{split}/{name}"
            content = (json.dumps(payload) + "\n").encode()
            target = extracted / member
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            pin[key] = manifest["checksums"][member] = sha256(content).hexdigest()
            info[f"selected_{key}"] = member
    write_json(extracted / "transfer_manifest.json", manifest)
    archive = tmp_path / "transfer.zip"
    with ZipFile(archive, "w") as bundle:
        for file in extracted.rglob("*"):
            if file.is_file():
                bundle.write(file, file.relative_to(extracted).as_posix())
        bundle.writestr("private/test/selected.jsonl", "deliberately unreadable")
    return config, extracted, archive


def test_zip_and_kaggle_directory_match_without_reading_test(frozen):
    config, extracted, archive = frozen
    assert transfer(archive, config) == transfer(extracted, config)
    assert set(transfer(archive, config)) == {"train", "validation"}
    file = extracted / "private/train/selected_ids.jsonl"
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        transfer(extracted, config)


def test_prepared_arms_share_tokens_labels_and_masks(frozen, tmp_path):
    config, extracted, archive = frozen
    tokenizer = Tokenizer()
    lora, qlora = tmp_path / "lora", tmp_path / "qlora"
    prepare(archive, lora, config, tokenizer)
    prepare(extracted, qlora, config, tokenizer)
    left = read_prepared(lora, config)
    assert left == read_prepared(qlora, config)
    rows, _, order, manifest = left
    row = rows[0]
    assert order == [0, 0]
    assert row["input_ids"][:3] == prompt_ids(tokenizer, {"query": "train", "tools": []})
    batch = padded(rows, manifest["pad_token_id"], len(row["input_ids"]) + 1)
    assert batch["labels"][0][:3] == [-100, -100, -100]
    assert batch["input_ids"][0][-2:] == [0, 0]
    assert batch["labels"][0][-2:] == [0, -100]
    assert batch["attention_mask"][0][-2:] == [1, 0]
    write_json(lora / "order.json", [0, 1])
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_prepared(lora, config)


def test_effective_batches_and_resume_cursor():
    size = 10000
    order = epoch_order(size, 42, 2)
    assert order == epoch_order(size, 42, 2)
    assert order[:size] != order[size:]
    assert sorted(order[:size]) == sorted(order[size:]) == list(range(size))
    batches = [order[i : i + 16] for i in range(0, len(order), 16)]
    restored = 100
    cursor = next_position(restored, {"effective_batch": 16})
    assert batches[restored] == order[cursor : cursor + 16]
    assert next_position(625, {"effective_batch": 16}) == size
    assert len(batches) == 1250


def test_remaining_training_seconds_on_first_step():
    assert remaining_training_seconds(1250, 1, [], 4.0) == 4996.0


def test_remaining_training_seconds_uses_latest_twenty_steps():
    history = [{"seconds": seconds} for seconds in [600.0, 100.0, *([2.0] * 19)]]
    assert remaining_training_seconds(32, 22, history, 22.0) == 30.0


def test_token_weighted_loss_and_learning_rate():
    assert weighted_loss(6 + 2, 3 + 2) == pytest.approx(1.6)
    with pytest.raises(ValueError):
        weighted_loss(float("nan"), 5)
    with pytest.raises(ValueError):
        weighted_loss(0, 0)
    for step, expected in [(0, 0), (37, 37e-4 / 38), (38, 1e-4), (644, 5e-5), (1250, 0)]:
        assert expected_lr(step, 1250, 0.03, 1e-4) == pytest.approx(expected)
    restored = 100
    assert expected_lr(restored, 1250, 0.03, 1e-4) < 1e-4


@pytest.fixture
def saved(tmp_path):
    run = tmp_path / "run"
    path = run / "checkpoints/checkpoint-2"
    path.mkdir(parents=True)
    for name in CHECKPOINT_FILES:
        (path / name).write_text("fixture")
    state = {
        "step": 2,
        "identity": {
            "method": "lora",
            "data": {"effective_batch": 16},
            "experiment": {"optimizer_steps": 1250},
        },
        "next_position": 32,
        "adapter_sha256": "adapter",
        "steps": [
            {
                "step": step,
                "epoch": step / 625,
                "loss": loss,
                "learning_rate": 0.0,
                "clipped_gradient_norm": 0.25,
                "seconds": 1,
                "supervised_tokens": count,
                "peak_allocated_bytes": step,
                "peak_reserved_bytes": step,
                "device_used_bytes": step,
            }
            for step, loss, count in [(1, 2, 10), (2, 1, 30)]
        ],
    }
    write_json(path / "trainer_state.json", {"global_step": 2})
    write_json(path / "phase3_state.json", state)
    write_json(path / "phase3_checksums.json", artifact_checksums(path))
    for name in ("manifest.json", "cuda.json", "result.json"):
        write_json(run / name, {})
    (run / "training.freeze.txt").write_text("test==1")
    return path, state


def test_checkpoint_integrity_and_incompatible_resume(saved):
    path, state = saved
    assert checkpoint(path, state["identity"]) == state
    with pytest.raises(ValueError, match="identity mismatch"):
        checkpoint(path, {**state["identity"], "method": "qlora"})
    write_json(path / "phase3_state.json", {**state, "next_position": 31})
    with pytest.raises(ValueError, match="corrupted"):
        checkpoint(path)
    hashes = artifact_checksums(path)
    hashes.pop("phase3_checksums.json")
    write_json(path / "phase3_checksums.json", hashes)
    with pytest.raises(ValueError, match="cursor"):
        checkpoint(path)


def test_evidence_summarizes_losses_and_excludes_private_weights(saved, tmp_path):
    path, _ = saved
    output = tmp_path / "evidence"
    output.mkdir()
    assert summarize(path, output)["training_token_loss"] == 1.25
    cpu, reload = tmp_path / "cpu.json", tmp_path / "reload.json"
    write_json(
        cpu,
        {
            "checks": {
                key: {"status": "PASS"}
                for key in ("ruff_lint", "ruff_format", "pytest", "pip_check")
            }
        },
    )
    write_json(reload, {"status": "PASS", "method": "lora", "step": 2, "adapter_sha256": "adapter"})
    export(path, output, cpu, reload)
    with ZipFile(output / "phase3_lora_evidence.zip") as bundle:
        ledger = json.loads(bundle.read("evidence_checksums.json"))
        assert "manifest.json" in ledger
        assert "training_curves.csv" in ledger
        assert set(bundle.namelist()) == set(ledger) | {"evidence_checksums.json"}
        assert all(sha256(bundle.read(name)).hexdigest() == value for name, value in ledger.items())
        assert all(
            "/" not in name and not name.endswith((".pt", ".safetensors")) for name in ledger
        )


def test_comparison_rejects_different_observed_token_counts(tmp_path, monkeypatch):
    identity = {"execution": "full", "experiment": {"optimizer_steps": 1250}}
    row = {
        "step": 1,
        "learning_rate": 0.0,
        "examples": 16,
        "input_tokens": 96,
        "supervised_tokens": 32,
    }
    common = {
        "step": 1250,
        "validation": [{"step": 625}, {"step": 1250}],
        "initial_adapter_sha256": "matching",
        "counts": {"trainable": 18_464_768},
        "training_seconds": 100,
        "seconds_per_step": 1,
        "peak_allocated_bytes": 2,
        "peak_reserved_bytes": 3,
        "peak_device_used_bytes": 4,
    }
    runs = {
        method: {**common, "identity": {**identity, "method": method}, "steps": [row.copy()]}
        for method in ("lora", "qlora")
    }
    monkeypatch.setattr("scripts.phase3.summarize", lambda path, output: runs[path])
    compare("lora", "qlora", tmp_path)
    assert set(json.loads((tmp_path / "matched_resources.json").read_text())) == {"lora", "qlora"}
    runs["qlora"]["steps"][0]["supervised_tokens"] -= 1
    with pytest.raises(ValueError, match="token counts differ"):
        compare("lora", "qlora", tmp_path)
