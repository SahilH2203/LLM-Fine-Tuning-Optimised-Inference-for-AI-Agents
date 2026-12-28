import json
import sys
from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import phase4
from src.data.dedup import digest
from src.evaluation.ordering import (
    TRANSFORMERS_RUNS,
    ablation_pairs,
    assert_ordering_pair,
    call_order_diagnostics,
    evaluation_name,
    run_schema,
)
from src.evaluation.scoring import ENVELOPE_SCHEMA, score_prediction
from src.evaluation.selection import phase4_config, run_batches
from src.repro import checksum, write_json
from src.serving.offline import (
    engine_options,
    envelope_schema,
    sampling_params,
    schema_identity,
    schema_serialization,
)


def test_schema_changes_only_property_order():
    original = deepcopy(ENVELOPE_SCHEMA)
    name = envelope_schema()
    arguments = envelope_schema("arguments-first")
    assert name == arguments == original

    def positions(schema):
        return list(schema["properties"]["calls"]["items"]["properties"])

    assert positions(name) == ["name", "arguments"]
    assert positions(arguments) == ["arguments", "name"]
    assert (
        schema_identity()["semantic_sha256"]
        == schema_identity("arguments-first")["semantic_sha256"]
    )
    assert (
        schema_identity()["serialization_sha256"]
        != schema_identity("arguments-first")["serialization_sha256"]
    )
    arguments["properties"]["calls"]["items"]["required"].clear()
    assert ENVELOPE_SCHEMA == original


def test_vllm_gets_exact_serialization_and_fallback_disabled(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", SimpleNamespace(GuidedDecodingParams=SimpleNamespace)
    )
    schema = schema_serialization("arguments-first")
    params = sampling_params({"temperature": 0}, "xgrammar", schema_json=schema)
    assert params.guided_decoding.json == schema
    assert params.guided_decoding.disable_fallback is True


@pytest.mark.parametrize(("backend", "mode"), [("vllm", "greedy"), ("transformers", "constrained")])
def test_cli_rejects_incompatible_explicit_order(monkeypatch, backend, mode):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "phase4",
            "evaluate",
            "--role",
            "control",
            "--validation",
            "x",
            "--backend",
            backend,
            "--mode",
            mode,
            "--schema-order",
            "arguments-first",
        ],
    )
    with pytest.raises(SystemExit) as error:
        phase4.main()
    assert error.value.code == 2


def test_order_specific_outputs_and_cross_order_resume(tmp_path):
    legacy = evaluation_name("control", "vllm", "constrained")
    assert legacy == evaluation_name("control", "vllm", "constrained", "name-first")
    assert (
        evaluation_name("control", "vllm", "constrained", "arguments-first")
        == legacy + "-arguments-first"
    )
    path = tmp_path / legacy
    path.mkdir()
    original = {"environment": {"schema": schema_identity()}}
    write_json(path / "identity.json", original)
    with pytest.raises(ValueError, match="identity mismatch"):
        run_batches(
            path,
            {"environment": {"schema": schema_identity("arguments-first")}},
            [{"example_id": "x", "split": "validation"}],
            [{}],
            None,
        )
    assert json.loads((path / "identity.json").read_text()) == original


def arm(config, order, source="base", *, legacy=False):
    return {
        "protocol": config["phase4"]["protocol"],
        "scope": "full-validation",
        "backend": "vllm",
        "mode": "constrained" if order else "greedy",
        "source": source,
        "representation": source,
        "settings": {"sampling": {"temperature": 0}, "prompts_sha256": "test"},
        "plan_sha256": "plan",
        "git_commit": config["phase4"]["legacy_ordering_revisions"][0] if legacy else "fixed",
        "environment": {
            "options": engine_options(config, backend=config["structured_backend"]),
            "structured_backend": config["structured_backend"] if order else None,
            "xgrammar_version": "pinned",
            "hardware": {"name": "T4"},
            **({"schema": schema_identity(order)} if order and not legacy else {}),
        },
    }


def test_legacy_order_compatibility_is_scoped():
    config = phase4_config()
    legacy = arm(config, "name-first", legacy=True)
    assert run_schema(legacy, config) == schema_identity()
    with pytest.raises(ValueError, match="without a verified name-first"):
        run_schema({**legacy, "git_commit": "unknown"}, config)
    tagged = arm(config, "arguments-first")
    tagged["environment"]["schema"]["serialization_sha256"] = "invalid"
    with pytest.raises(ValueError, match="fingerprint"):
        run_schema(tagged, config)


def test_ablation_gates_require_same_conditions_and_intended_intervention():
    config = phase4_config()
    greedy = arm(config, None)
    name = arm(config, "name-first", legacy=True)
    args = arm(config, "arguments-first")
    other = arm(config, "arguments-first", "lora")
    for a, b in ((greedy, name), (greedy, args), (name, args)):
        assert_ordering_pair(a, b, config, within_model=True)
    assert_ordering_pair(args, other, config, within_model=False)
    with pytest.raises(ValueError, match="same decoding mode and schema"):
        assert_ordering_pair(name, other, config, within_model=False)
    with pytest.raises(ValueError, match="same model"):
        assert_ordering_pair(name, other, config, within_model=True)
    wrong = deepcopy(args)
    wrong["settings"]["prompts_sha256"] = "different"
    with pytest.raises(ValueError, match="frozen prompts"):
        assert_ordering_pair(name, wrong, config, within_model=True)
    wrong = deepcopy(args)
    wrong["environment"]["hardware"]["name"] = "other"
    with pytest.raises(ValueError, match="identical serving"):
        assert_ordering_pair(name, wrong, config, within_model=True)
    pairs = list(ablation_pairs())
    assert (
        len(pairs) == len({pair[0] for pair in pairs}) == len({pair[1:3] for pair in pairs}) == 18
    )


def test_ordering_is_diagnostic_and_nested_keys_do_not_affect_it():
    tools = [
        {
            "name": "tool",
            "parameters": {
                "type": "object",
                "required": [],
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {
                        "type": "object",
                        "required": [],
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": False,
            },
        }
    ]
    a = '{"calls":[{"name":"tool","arguments":{"name":"nested","arguments":{}}}]}'
    b = '{"calls":[{"arguments":{"name":"nested","arguments":{}},"name":"tool"}]}'
    refs = [{"name": "tool", "arguments": {"name": "nested", "arguments": {}}}]

    def pred(text, **extra):
        return {"raw_text": text, **extra}

    assert score_prediction(pred(a), refs, tools) == score_prediction(pred(b), refs, tools)
    counts = call_order_diagnostics(
        [
            pred(a),
            pred(b),
            pred("bad"),
            pred('{"calls":[]}'),
            pred(b, truncated=True),
            pred(None, runtime_failure="x"),
        ]
    )
    assert counts["call_fields"] == {"name-first": 1, "arguments-first": 1}
    assert counts["outputs"] == {
        "name-first": 1,
        "arguments-first": 1,
        "invalid_json": 1,
        "empty_calls": 1,
        "truncated": 1,
        "generation_failure": 1,
    }


def test_external_export_and_completed_evaluation_evidence(tmp_path):
    root = tmp_path / "run"
    exports = {}
    runs = {}
    for method in ("lora", "qlora"):
        model = tmp_path / method
        model.mkdir()
        write_json(model / "export_provenance.json", {"source": {"method": method}})
        ledger = {"export_provenance.json": checksum(model / "export_provenance.json")}
        write_json(model / "export_checksums.json", ledger)
        exports[method] = model
        label = f"{method}-merged-vllm-constrained"
        runs[label] = {"identity": {"source": {"export_sha256": digest(ledger)}}}
        out = root / "evaluation" / label
        out.mkdir(parents=True)
        for name in ("identity.json", "manifest.json", "metrics.json", "predictions.jsonl"):
            write_json(out / name, {})
    write_json(root / "comparison.json", {"runs": runs})
    phase4.write_schema_definitions(root)
    phase4.evidence_export(root, root / "evidence", exports)
    with ZipFile(root / "evidence/exports/phase4_exports_evidence.zip") as z:
        assert "models--qlora--export_provenance.json" in z.namelist()
        assert "models--lora--export_checksums.json" in z.namelist()
    with ZipFile(root / "evidence/comparison/phase4_comparison_evidence.zip") as z:
        assert "schema-orders.json" in z.namelist()
        assert any(name.endswith("--metrics.json") for name in z.namelist())
        assert not any(name.endswith("predictions.jsonl") for name in z.namelist())
    with pytest.raises(FileNotFoundError):
        phase4.evidence_export(root, root / "evidence")


def test_continuation_launches_only_missing_orders_and_preserves_old_ledgers(tmp_path, monkeypatch):
    cfg = phase4_config()
    source, root = tmp_path / "old", tmp_path / "new"
    root.mkdir()
    source.mkdir()
    winners = {"methods": {m: {"winner": f"{m}-0800"} for m in ("lora", "qlora")}}
    write_json(source / "winners.json", winners)
    (source / "evaluation/legacy").mkdir(parents=True)
    preserved = source / "evaluation/legacy/identity.json"
    preserved.write_bytes(b"original identity")
    args = SimpleNamespace(
        source=source,
        baseline_root=tmp_path,
        validation=tmp_path,
        lora_export=tmp_path / "lora",
        qlora_export=tmp_path / "qlora",
    )
    freeze = ["wheel==1"]
    monkeypatch.setattr("scripts.phase2.package_freeze", lambda: ("PASS", freeze))
    monkeypatch.setattr(phase4, "prepare_inputs", lambda *a: ([], {}))
    monkeypatch.setattr(phase4, "resolve_phase2_baseline", lambda *a: tmp_path)
    monkeypatch.setattr(phase4, "git_state", lambda: {"commit": "fixed", "dirty": False})

    def provenance(path, revisions):
        method = path.name
        return (
            {
                "candidate": f"{method}-0800",
                "source": {"method": method, "winner_manifest_sha256": digest(winners)},
            },
            "export",
        )

    monkeypatch.setattr(phase4, "standalone_integrity", provenance)

    def verified(work, name, *opts, expected_order=None):
        if name in TRANSFORMERS_RUNS:
            method = name.split("-")[0]
            return {
                "git_commit": cfg["phase4"]["verified_transformers_merge_revision"],
                "source": {
                    **provenance(tmp_path / method, {})[0]["source"],
                    "export_sha256": "export",
                },
            }, []
        model = name.split("-vllm")[0]
        order = None if name.endswith("-greedy") else expected_order
        result = arm(cfg, order)
        result["environment"]["package_freeze"] = freeze
        result["source"] = (
            {"kind": "unchanged", "model_revision": cfg["revisions"]["model_revision"]}
            if model == "control"
            else {
                **provenance(tmp_path / model.split("-")[0], {})[0]["source"],
                "export_sha256": "export",
            }
        )
        return result, [{"exact_call_correct": True}]

    monkeypatch.setattr(phase4, "checked_ordering_run", verified)
    monkeypatch.setattr(phase4, "comparison", lambda *a: {"pending": {}})
    monkeypatch.setattr(phase4, "evidence_export", lambda *a: None)
    calls = []

    def launch(command, *, check):
        assert command[command.index("--schema-order") + 1] == "arguments-first"
        role = command[command.index("--role") + 1]
        model = command[command.index("--method") + 1] + "-merged" if role == "merged" else role
        folder = root / "evaluation" / f"{model}-vllm-constrained-arguments-first"
        folder.mkdir(parents=True)
        write_json(folder / "manifest.json", {"status": "PASS"})
        calls.append(model)

    monkeypatch.setattr(phase4.subprocess, "run", launch)
    phase4.continue_ordering(args, root, cfg)
    phase4.continue_ordering(args, root, cfg)
    assert calls == ["control", "lora-merged", "qlora-merged"]
    assert preserved.read_bytes() == (root / "evaluation/legacy/identity.json").read_bytes()
