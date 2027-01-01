import csv
import json
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from src.data.dedup import digest
from src.evaluation import quality, quality_challenge, quality_protocol
from src.evaluation.metrics import paired_bootstrap
from src.repro import canonical, write_json

TOOL = {
    "name": "log_value",
    "description": "Record supplied values",
    "parameters": {
        "type": "object",
        "properties": {
            "entry": {
                "type": "object",
                "properties": {
                    "flags": {"type": "array", "items": {"type": "boolean"}},
                    "count": {"type": "integer"},
                },
                "required": ["flags", "count"],
                "additionalProperties": False,
            },
        },
        "required": ["entry"],
        "additionalProperties": False,
    },
}


def call(count=2, flags=(True, False)):
    return {"name": "log_value", "arguments": {"entry": {"flags": list(flags), "count": count}}}


def case(index=1, calls=None, partition="synthetic"):
    query = f"Log entry {index} with the specified count."
    return {
        "case_id": f"challenge-{index}",
        "example_id": digest([query, [TOOL]]),
        "duplicate_group": f"group-{index}",
        "category": "single-call",
        "rationale": "Explicit count",
        "query": query,
        "tools": [TOOL],
        "target": {"calls": [call()] if calls is None else calls},
        "prompt_tokens": 256,
        "target_tokens": 30,
        "split": partition,
        "source_revision": "synthetic",
    }


def prediction(calls, **extra):
    return {
        "raw_text": json.dumps({"calls": calls}),
        "generated_tokens": 2,
        "generated_token_ids": [1, 2],
        "finish_reason": "stop",
        "runtime_failure": None,
        **extra,
    }


def test_exact_multiset_ignores_object_and_call_order():
    target = case(calls=[call(), call(4), call()])
    record = prediction([call(4), call(), call()])
    score = quality.quality_score(record, target)
    assert score["exact_call_correct"] and score["matched_arguments"] == 3
    duplicate_missing = quality.quality_score(prediction([call(), call(4)]), target)
    assert duplicate_missing["matched_arguments"] == 2
    assert {"missing_tool_call", "incorrect_call_multiplicity"} <= set(
        duplicate_missing["error_flags"]
    )


@pytest.mark.parametrize(
    "value, flag",
    [
        (call(True), "incorrect_argument_type"),
        (call(flags=(False, True)), "incorrect_argument_value"),
        ({"name": "invented", "arguments": {}}, "unknown_tool"),
        ({"name": "log_value", "arguments": {}}, "missing_required_argument"),
        (
            {"name": "log_value", "arguments": {"entry": {"flags": [], "count": 2, "other": 1}}},
            "unexpected_argument",
        ),
    ],
)
def test_schema_types_and_value_errors(value, flag):
    record = quality.quality_score(prediction([value]), case())
    assert not record["exact_call_correct"] and flag in record["error_flags"]


@pytest.mark.parametrize(
    "raw, flag",
    [
        ('{"calls":[],"calls":[]}', "invalid_json"),
        ('{"calls":{}}', "invalid_output_structure"),
        ('```json\n{"calls":[]}\n```', "invalid_json"),
    ],
)
def test_unrepaired_outputs(raw, flag):
    score = quality.quality_score({**prediction([]), "raw_text": raw}, case(calls=[]))
    assert score["error_category"] == flag and not score["exact_call_correct"]


def test_abstention_truncation_and_failure_denominators():
    abstain = quality.quality_score(prediction([]), case(calls=[]))
    false_abstain = quality.quality_score(prediction([]), case())
    false_call = quality.quality_score(prediction([call()]), case(calls=[]))
    truncated = quality.quality_score({**prediction([call()]), "finish_reason": "length"}, case())
    timeout = quality.quality_score(prediction([call()], runtime_failure="timeout"), case())
    assert abstain["exact_call_correct"] and not false_abstain["exact_call_correct"]
    assert "false_abstention" in false_abstain["error_flags"]
    assert {"extra_tool_call", "failure_to_abstain"} <= set(false_call["error_flags"])
    assert timeout["error_category"] == "timeout"
    summary = quality.quality_summary([abstain, false_abstain, false_call, truncated, timeout])
    assert summary["numerators"]["exact_call_accuracy"] == 1
    assert summary["numerators"]["timeout_rate"] == summary["numerators"]["truncation_rate"] == 1
    assert summary["denominators"]["exact_call_accuracy"] == 5
    assert summary["denominators"]["argument_exact_accuracy"] == 3
    assert quality.quality_summary([])["rates"]["argument_exact_accuracy"] is None


def test_bootstrap_direction_pairing_and_degenerate_intervals():
    report = paired_bootstrap([False, False, False], [True, True, True])
    assert report == {"seed": 42, "resamples": 2000, "lower_pp": 100, "upper_pp": 100}
    assert paired_bootstrap([True, False], [True, False])["lower_pp"] == 0
    summary = paired_bootstrap([True, False], [False, True])
    assert (summary["lower_pp"], summary["upper_pp"]) == (-100, 100)


def test_draft_edit_invalidates_bound_review(tmp_path):
    original = quality_challenge.content(case())
    fields = [*quality_challenge.MATERIAL, *quality_challenge.REVIEW_FIELDS]
    path = tmp_path / "review.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                **original,
                "query": "A corrected request.",
                "tools": canonical(original["tools"]),
                "target": canonical(original["target"]),
                "decision": "APPROVED",
                "reviewer": "Synthetic reviewer",
                "date": "2026-01-01",
                "notes": "",
                "content_sha256": digest(original),
            }
        )
    edited, review = next(quality_challenge.import_reviews(path))
    assert review["decision"] == "PENDING" and review["reviewer"] == ""
    assert review["content_sha256"] == digest(edited) != digest(original)


def test_schema_validation_declines_missing_required_and_unknown_type():
    quality_challenge.inspect_schema(TOOL["parameters"])
    with pytest.raises(ValueError, match="closed fields"):
        quality_challenge.inspect_schema(
            {"type": "object", "properties": {}, "required": ["x"], "additionalProperties": False}
        )
    with pytest.raises(ValueError, match="scoring vocabulary"):
        quality_challenge.inspect_schema({"type": "null"})


def test_finalize_requires_human_and_current_hashes(monkeypatch, tmp_path):
    monkeypatch.setattr(
        quality_challenge, "settings", lambda: {"challenge_count": 4, "challenge_per_category": 1}
    )
    rows = [
        {**case(i), "category": category} for i, category in enumerate(quality_protocol.CATEGORIES)
    ]
    reviews = [
        {
            "decision": "APPROVED",
            "date": "2026-01-01",
            "reviewer": "",
            "content_sha256": digest(quality_challenge.content(row)),
        }
        for row in rows
    ]
    parsed = {
        "cases": rows,
        "reviews": reviews,
        "accessible_overlap": {"checked": 11000, "conflicting_challenge_ids": []},
    }
    draft, approved = tmp_path / "review.json", tmp_path / "approved.json"
    write_json(draft, quality_protocol.wrapper(parsed))
    with pytest.raises(ValueError, match="Identified human"):
        quality_challenge.finalize(draft, approved)
    for review in reviews:
        review["reviewer"] = "Synthetic fixture"
    write_json(draft, quality_protocol.wrapper(parsed))
    quality_challenge.finalize(draft, approved)
    final = quality_protocol.unwrap(approved)
    assert final["content_sha256"] == digest(rows) and final["review_sha256"] == digest(reviews)
    final["cases"][0]["query"] = "Tampered"
    with pytest.raises(ValueError, match="approval"):
        quality_challenge.verify_finalized(final)


def test_protocol_tampering_rejected_before_test_open(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(quality, "Bundle", lambda *_: called.append("opened"))
    lock = tmp_path / "lock.json"
    payload = {
        "protocol": {},
        "challenge": {},
        "approval": {
            "identity": "Synthetic fixture",
            "date": "2026-01-01",
            "action": "approve-protocol",
            "protocol_sha256": digest({"old": True}),
            "challenge_sha256": digest({}),
        },
    }
    write_json(lock, quality_protocol.wrapper(payload))
    with pytest.raises(ValueError, match="differs from human approval"):
        quality.prepare_test(lock, None, tmp_path / "held-out.zip", tmp_path / "output.zip")
    assert not called
    write_json(lock, {"payload": payload, "sha256": "corrupt"})
    with pytest.raises(ValueError, match="Invalid payload hash"):
        quality.authorized(lock, None, "infer-test")


def test_execution_requires_operation_specific_authorization(monkeypatch, tmp_path):
    monkeypatch.setattr(quality_challenge, "verify_finalized", lambda _: None)
    monkeypatch.setattr(quality_protocol, "check_checkout", lambda _: {})
    lock, approval = tmp_path / "lock.json", tmp_path / "authorization.json"
    frozen = {
        "protocol": {},
        "challenge": {},
        "approval": {
            "identity": "Synthetic fixture",
            "date": "2026-01-01",
            "action": "approve-protocol",
            "revision": "revision",
            "protocol_sha256": digest({}),
            "challenge_sha256": digest({}),
        },
    }
    write_json(lock, quality_protocol.wrapper(frozen))
    write_json(
        approval,
        {
            "action": "authorize-execution",
            "identity": "Synthetic fixture",
            "date": "2026-01-01",
            "freeze_sha256": digest(frozen),
            "operations": ["infer-challenge"],
        },
    )
    with pytest.raises(ValueError, match="infer-test"):
        quality.authorized(lock, approval, "infer-test")
    assert quality.authorized(lock, approval, "infer-challenge")[0] == frozen


def synthetic_protocol(rows):
    data = "".join(canonical(row) + "\n" for row in rows).encode()
    ids = "".join(
        canonical({key: row[key] for key in ("example_id", "duplicate_group")}) + "\n"
        for row in rows
    ).encode()
    payload = {"selected.jsonl": data, "selected_ids.jsonl": ids}
    protocol = {
        "spec": {
            "test_count": len(rows),
            "test_payloads": {
                name: sha256(content).hexdigest() for name, content in payload.items()
            },
        },
        "config": {
            "revisions": {"dataset_revision": "synthetic"},
            "limits": {"tools": 16, "input": 1536, "output": 512},
        },
    }
    return payload, protocol


def test_synthetic_test_transfer_preparation_and_verify(monkeypatch, tmp_path):
    rows = [case(1, partition="test"), case(2, partition="test")]
    payload, protocol = synthetic_protocol(rows)
    frozen = {"protocol": protocol, "challenge": {"cases": []}}
    monkeypatch.setattr(quality, "authorized", lambda *args: (frozen, {}, "synthetic"))
    source, transfer = tmp_path / "source.zip", tmp_path / "transfer.zip"
    quality.package_zip(
        source, {f"fixture/private/test/{name}": value for name, value in payload.items()}
    )
    quality.prepare_test(None, None, source, transfer)
    assert quality.partition(frozen, "test", transfer) == rows
    with pytest.raises(ValueError, match="Preserve existing archive"):
        quality.prepare_test(None, None, source, transfer)
    with pytest.raises(ValueError, match="canonical full"):
        quality.partition_rows({**payload, "selected_ids.jsonl": b""}, protocol)


def test_interrupt_resume_offline_score_and_bundle(monkeypatch, tmp_path):
    from contextlib import nullcontext

    monkeypatch.setattr(quality, "deadline", lambda _: nullcontext())
    rows = [case(1), {**case(2), "prompt_tokens": 257}]
    identity = {
        "settings": {"batch_size": 1, "ids_sha256": digest([row["example_id"] for row in rows])},
        "arm": "SYN",
        "profile": {"mode": "greedy"},
        "categories": ["single-call", "multiple-calls"],
        "prompt_buckets": [256, 512, 1024, 1536],
    }
    prompts = [{"prompt_token_ids": [1]}, {"prompt_token_ids": [2]}]
    called = []

    def infer(requests):
        called.append(requests[0]["prompt_token_ids"][0])
        if called == [1, 2]:
            raise RuntimeError("synthetic infrastructure interruption")
        return [prediction([call()])], 1.0, 1

    directory = tmp_path / "run"
    with pytest.raises(RuntimeError, match="synthetic infrastructure"):
        quality.generate_batches(
            directory, identity, rows, prompts, infer, partition_name="synthetic", timeout=1
        )
    assert not (directory / "batch-000001.json").exists()
    quality.generate_batches(
        directory, identity, rows, prompts, infer, partition_name="synthetic", timeout=1
    )
    assert called == [1, 2, 2]
    result = quality.complete(directory, rows, identity)
    assert result["metrics"]["overall"]["numerators"]["exact_call_accuracy"] == 2
    subgroup = result["metrics"]["subgroups"]
    assert subgroup["prompt_up_to:256"]["n"] == subgroup["prompt_up_to:512"]["n"] == 1
    assert subgroup["challenge:multiple-calls"]["rates"]["exact_call_accuracy"] is None
    pack = tmp_path / "saved.zip"
    quality.package_run(directory, pack, label="SYN")
    before = pack.read_bytes()
    quality.package_run(directory, pack, label="SYN")
    assert before == pack.read_bytes()
    with ZipFile(pack, "a") as archive:
        archive.writestr("../escape", "bad")
    with pytest.raises(ValueError, match="archive differs"):
        quality.package_run(directory, pack, label="SYN")
    batch = directory / "batch-000000.json"
    batch.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        quality.complete(directory, rows, identity)


def test_already_completed_does_not_load_engine(monkeypatch, tmp_path):
    rows = [case()]
    config = {
        "spec": {
            "protocol": "synthetic",
            "arms": {"SYN": {"mode": "greedy"}},
            "prompt_buckets": [256, 512, 1024, 1536],
        },
        "categories": ["single-call"],
    }
    frozen = {"protocol": config, "challenge": {"cases": rows}}
    monkeypatch.setattr(quality, "authorized", lambda *args: (frozen, {}, "allowed"))
    identity = {
        **quality.base_identity(frozen, {}, "challenge", "SYN"),
        "settings": {"batch_size": 1, "ids_sha256": digest([rows[0]["example_id"]])},
    }
    run = quality.run_path(tmp_path, frozen, "challenge", "SYN")
    quality.run_batches(
        run, identity, rows, [{}], lambda _: ([prediction([call()])], 1.0, 1), partition="synthetic"
    )

    def never(*_):
        pytest.fail("Completed prediction unexpectedly loaded a model")

    monkeypatch.setattr(quality, "make_engine", never)
    args = SimpleNamespace(
        freeze=None,
        authorization=None,
        partition="challenge",
        test=None,
        output=tmp_path,
        arm="SYN",
    )
    quality.execute(args)
    quality.execute(args)
    assert (run.parent / "SYN.zip").exists()


def test_pair_order_rejected_before_bootstrap():
    first, second = [
        quality.quality_score(prediction([call()], example_id=str(i), prompt_tokens=256), case(i))
        for i in range(2)
    ]
    identity = {
        "freeze_sha256": "approved",
        "partition": "synthetic",
        "settings": {},
        "git": {},
        "categories": [],
        "prompt_buckets": [256],
    }
    with pytest.raises(ValueError, match="Ordered paired"):
        quality.transition(
            [first, second], [second, first], identity, identity, "cross-backend-descriptive", False
        )


def test_timeout_batch_kept_across_resume(monkeypatch, tmp_path):
    from contextlib import nullcontext

    monkeypatch.setattr(quality, "deadline", lambda _: nullcontext())
    rows = [case(1), case(2)]
    identity = {
        "settings": {"batch_size": 1},
        "arm": "SYN",
        "profile": {"mode": "greedy"},
        "categories": [],
        "prompt_buckets": [256, 512, 1024, 1536],
    }
    rows = [{key: val for key, val in row.items() if key != "category"} for row in rows]
    prompts = [{"prompt_token_ids": [1]}, {"prompt_token_ids": [2]}]

    def interrupted(_):
        raise quality.BatchDeadline("synthetic timeout")

    with pytest.raises(quality.BatchDeadline, match="batch saved"):
        quality.generate_batches(
            tmp_path, identity, rows, prompts, interrupted, partition_name="synthetic", timeout=1
        )

    def resume(requests):
        assert requests == prompts[1:]
        return [prediction([call()])], 1.0, 1

    quality.generate_batches(
        tmp_path, identity, rows, prompts, resume, partition_name="synthetic", timeout=1
    )
    summary = quality.score_ledger(tmp_path, identity, rows)["metrics"]["overall"]
    assert (
        summary["numerators"]["timeout_rate"] == summary["numerators"]["exact_call_accuracy"] == 1
    )
    assert summary["denominators"]["timeout_rate"] == 2
