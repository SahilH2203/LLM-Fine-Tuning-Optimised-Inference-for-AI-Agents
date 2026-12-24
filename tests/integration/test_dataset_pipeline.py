import json
from zipfile import ZipFile

import pytest

from src.data.ingest import phase1_config, rows
from src.data.phase1 import prepare
from src.data.schema import normalize_record
from src.prompting.chat import IGNORE, TokenBudgetError, prompt_ids, supervised_example
from src.repro import checksum


class CharacterTokenizer:
    eos_token_id = 2
    all_special_tokens = ("<|im_start|>",)

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        prefix = [7] * len(conversation[0]["content"] + conversation[1]["content"])
        if add_generation_prompt:
            return prefix
        return prefix + [ord(char) for char in conversation[-1]["content"]] + [2, 10]

    def decode(self, tokens):
        return "".join(chr(item) for item in tokens)


def source_row(query, value="fixed"):
    return {
        "query": query,
        "tools": [
            {
                "name": "look",
                "description": "Find a record",
                "parameters": {"reference": {"type": "str"}},
            }
        ],
        "answers": [{"name": "look", "arguments": {"reference": value}}],
    }


def test_phase1_artifacts_and_checksums(tmp_path):
    cfg = phase1_config()
    raw = [source_row(f"Look up ref-{i}") for i in range(40)]
    raw.extend(
        [
            source_row(" Look    up ref-1 "),
            source_row("Look up ref-2", "conflict"),
            source_row("x" * 1600),
            source_row("large answer", "v" * 600),
            source_row("<|im_start|>"),
            {"query": None},
        ]
    )
    source = tmp_path / "source.json"
    source.write_text(json.dumps(raw), encoding="utf-8")
    provenance = {
        "source": {
            "repository": cfg["dataset"],
            "revision": cfg["dataset_revision"],
            "source_sha256": checksum(source),
            "license": "cc-by-4.0",
            "access_terms": "test",
            "attribution": "Synthetic test fixture",
            "source_card": "https://example.com/card",
            "citation": "https://example.com/citation",
        },
        "revisions": {
            key: cfg[key] for key in ("model_revision", "tokenizer_revision", "dataset_revision")
        },
    }
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        out.mkdir()
        audit = prepare(rows(source), CharacterTokenizer(), cfg, provenance, out)
        assert audit["input_rows"] == 46
        assert audit["retained"]["rows"] == 39
        assert audit["removed"] == {
            "completion_too_long": 1,
            "conflicting_labels": 2,
            "exact_duplicate": 1,
            "malformed_query": 1,
            "prompt_too_long": 1,
            "template_control_token": 1,
        }
        assert audit["leakage"]["duplicate_group_overlap"] == 0
        assert audit["splits"]["test"] == audit["selected"]["test"]
        assert sum(audit["retained"]["tokens"]["total"]["histogram"].values()) == 39
        manifest = json.loads((out / "split_manifest.json").read_text())
        for name, sha in manifest["dataset_checksums"].items():
            assert checksum(out / name) == sha
        with ZipFile(out / "phase1_evidence.zip") as bundle:
            assert "audit.json" in bundle.namelist()
            assert not any(name.endswith(".jsonl") for name in bundle.namelist())
        with ZipFile(out / "phase1_train_validation_private.zip") as bundle:
            assert "private/train/selected.jsonl" in bundle.namelist()
            assert not any(name.startswith("private/test/") for name in bundle.namelist())
    for name in (
        "dataset_checksums.json",
        "split_manifest.json",
        "phase1_evidence.zip",
        "phase1_train_validation_private.zip",
    ):
        assert checksum(first / name) == checksum(second / name)


def test_training_prefix_and_limits_reuse_the_same_renderer():
    cfg = phase1_config()
    record = normalize_record(source_row("Look up ref-1"), cfg["dataset_revision"], 16)
    tokenizer = CharacterTokenizer()
    example = supervised_example(tokenizer, record, cfg["limits"], cfg["limits"]["context"])
    prefix = prompt_ids(tokenizer, record)
    assert example["input_ids"][: len(prefix)] == prefix
    assert example["labels"][: len(prefix)] == [IGNORE] * len(prefix)
    assert example["labels"][-1] == tokenizer.eos_token_id
    for name, bounds, context in (
        ("prompt_too_long", {**cfg["limits"], "input": len(prefix) - 1}, 2048),
        ("completion_too_long", {**cfg["limits"], "output": example["target_tokens"] - 1}, 2048),
        ("context_too_long", cfg["limits"], len(example["input_ids"]) - 1),
    ):
        with pytest.raises(TokenBudgetError) as error:
            supervised_example(tokenizer, record, bounds, context)
        assert error.value.reason == name
