import json
import sys
from contextlib import ExitStack
from copy import copy
from importlib import import_module
from struct import pack, unpack
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.phase4 import assert_comparable, preflight_report, restore_results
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
from src.export.runtime import (
    AdapterModel,
    adapter_state,
    export_hashes,
    left_pad,
    standalone_integrity,
    transformers_greedy_options,
    verify_adapter_tensors,
)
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


def test_transformers_greedy_overrides_model_defaults(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )
    tokenizer = SimpleNamespace(pad_token_id=0, bos_token_id=None)
    settings = {"max_tokens": 512, "stop_token_ids": [2, 3], "repetition_penalty": 1.0}

    def prepare(generation_config, *, use_model_defaults=None, **kwargs):
        effective = copy(generation_config)
        effective.bos_token_id = 3
        if use_model_defaults is not False:
            effective.do_sample = True
            effective.repetition_penalty = 1.1
        for key, value in kwargs.items():
            setattr(effective, key, value)
        effective.get_generation_mode = lambda: SimpleNamespace(
            value="sample" if effective.do_sample else "greedy_search"
        )
        return effective, {}

    model = SimpleNamespace(_prepare_generation_config=prepare)
    options = transformers_greedy_options(model, tokenizer, settings)
    assert options["use_model_defaults"] is False
    assert "bos_token_id" in options and options["bos_token_id"] is None
    effective, _ = prepare(**options)
    assert effective.eos_token_id == [2, 3]
    assert effective.pad_token_id == 0
    assert effective.max_new_tokens == 512
    assert effective.num_beams == effective.num_return_sequences == 1
    assert effective.do_sample is False and effective.repetition_penalty == 1.0

    def sampling_model(**kwargs):
        kwargs["use_model_defaults"] = True
        return prepare(**kwargs)

    with pytest.raises(RuntimeError, match="Unexpected Transformers decoding settings: sample"):
        transformers_greedy_options(
            SimpleNamespace(_prepare_generation_config=sampling_model), tokenizer, settings
        )


def test_pinned_transformers_greedy_survives_local_reload(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.55.4":
        pytest.skip("Requires Transformers 4.55.4")
    from transformers import AutoModelForCausalLM, GenerationConfig, GPT2Config, GPT2LMHeadModel

    torch.manual_seed(42)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_positions=16,
            n_embd=8,
            n_head=1,
            n_layer=1,
            bos_token_id=3,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    model.generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        repetition_penalty=1.1,
        bos_token_id=3,
        eos_token_id=2,
        pad_token_id=0,
    )
    model.save_pretrained(tmp_path)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
    tokenizer = SimpleNamespace(pad_token_id=0, bos_token_id=None)
    settings = {"max_tokens": 4, "stop_token_ids": [2, 3], "repetition_penalty": 1.0}
    options = transformers_greedy_options(reloaded, tokenizer, settings)

    legacy, _ = reloaded._prepare_generation_config(options["generation_config"])
    assert legacy.do_sample and legacy.repetition_penalty == 1.1
    batch = {
        "input_ids": torch.tensor([[0, 4, 5], [6, 7, 8]]),
        "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
    }
    actual = reloaded.generate(**batch, **options)
    expected = model.generate(**batch, **transformers_greedy_options(model, tokenizer, settings))
    assert torch.equal(actual, expected)
    assert torch.equal(actual, reloaded.generate(**batch, **options))
    assert (
        reloaded.generation_config.do_sample
        and reloaded.generation_config.repetition_penalty == 1.1
    )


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
    adapters = {}
    original = {"one": 1.0001, "two": 1.0002}

    def add(name, config):
        assert config.inference_mode
        adapters[name] = ["float16", None]

    def upcast(name, *, autocast_adapter_dtype):
        assert autocast_adapter_dtype
        adapters[name][0] = "float32"

    def load(path, adapter_name, **kwargs):
        dtype, _ = adapters[adapter_name]
        value = original[adapter_name]
        adapters[adapter_name][1] = (
            value if dtype == "float32" else unpack("<e", pack("<e", value))[0]
        )

    def first(base, path, adapter_name, *, autocast_adapter_dtype, **kwargs):
        add(adapter_name, SimpleNamespace(inference_mode=True))
        upcast(adapter_name, autocast_adapter_dtype=autocast_adapter_dtype)
        load(path, adapter_name)
        return model

    model = SimpleNamespace(
        add_adapter=add,
        base_model=SimpleNamespace(_cast_adapter_dtype=upcast),
        load_adapter=load,
        set_adapter=lambda name: log.append(("set", name)),
        delete_adapter=adapters.pop,
        requires_grad_=lambda value: log.append(("requires_grad", value)),
        eval=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            PeftModel=SimpleNamespace(from_pretrained=first),
            LoraConfig=SimpleNamespace(from_pretrained=lambda path: SimpleNamespace()),
        ),
    )
    runtime = import_module("src.export.runtime")

    def verify(model, name, path, torch):
        assert adapters == {name: ["float32", original[name]]}
        assert log[-2:] == [("set", name), ("requires_grad", False)]

    monkeypatch.setattr(runtime, "verify_adapter", verify)
    manager = AdapterModel.__new__(AdapterModel)
    manager.torch, manager.active, manager.model = None, None, object()
    manager.switch("one", tmp_path)
    manager.switch("two", tmp_path)
    manager.switch("one", tmp_path)
    assert manager.active == "one"
    assert [name for action, name in log if action == "set"] == ["one", "two", "one"]
    assert left_pad([{"prompt_token_ids": [1]}, {"prompt_token_ids": [2, 3]}], 0) == (
        [[0, 1], [2, 3]],
        [[0, 1], [1, 1]],
        2,
    )


def test_adapter_mismatch_identifies_fp16_round_trip():
    class Tensor:
        shape = (1,)

        def __init__(self, value, dtype="float32"):
            self.value, self.dtype = value, dtype

        def to(self, dtype):
            value = unpack("<e", pack("<e", self.value))[0] if dtype == "float16" else self.value
            return Tensor(value, dtype)

        def __sub__(self, other):
            return Tensor(self.value - other.value)

        def abs(self):
            return Tensor(abs(self.value))

        def max(self):
            return self

        def item(self):
            return self.value

        def numel(self):
            return 1

    torch = SimpleNamespace(
        float16="float16", float64="float64", equal=lambda a, b: a.value == b.value
    )
    expected = {"q_proj.lora_A.weight": Tensor(1.0001)}
    verify_adapter_tensors("lora-0200", expected, expected, torch)
    with pytest.raises(RuntimeError) as failure:
        verify_adapter_tensors("lora-0200", expected, {"q_proj.lora_A.weight": Tensor(1.0)}, torch)
    diagnostic = str(failure.value)
    assert "lora-0200" in diagnostic and "q_proj.lora_A.weight" in diagnostic
    assert "dtype=float32 shape=(1,)" in diagnostic and "max_abs_diff=" in diagnostic
    assert "fp16_round_trip_explains_mismatch=True" in diagnostic
    with pytest.raises(RuntimeError, match="expected dtype=float32.*actual dtype=float64"):
        verify_adapter_tensors(
            "lora-0200", expected, {"q_proj.lora_A.weight": Tensor(1.0001, "float64")}, torch
        )


def test_adapter_state_rejects_stale_layer_even_when_global_identity_matches(monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(get_peft_model_state_dict=None))
    monkeypatch.setitem(
        sys.modules, "peft.tuners.lora.layer", SimpleNamespace(LoraLayer=SimpleNamespace)
    )
    layer = SimpleNamespace(
        lora_A={"old": object(), "new": object()},
        lora_B={"new": object()},
        active_adapters=["new"],
        merged=False,
        disable_adapters=False,
    )
    model = SimpleNamespace(
        active_adapters=["new"],
        peft_config={"new": object()},
        named_modules=lambda: [("q_proj", layer)],
    )
    with pytest.raises(RuntimeError, match="new: unexpected adapter state in LoRA layer q_proj"):
        adapter_state(model, "new")


def test_preflight_rejects_switch_record_from_old_revision(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.phase4.git_state", lambda: {"commit": "fixed"})
    source = tmp_path / "preflight-switching"
    source.mkdir()
    keys = ["lora-0100", "lora-1250", "lora-0100"]
    write_json(
        source / "lora.json",
        {
            "git_commit": "old",
            "transfer_sha256": digest({}),
            "sequence": keys,
        },
    )
    rows = references()
    with pytest.raises(ValueError, match="current sweep revision"):
        preflight_report(
            tmp_path,
            {"preflight_ids": ["1"]},
            {},
            rows,
            {"phase4": {"candidate_steps": [100, 1250]}},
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
