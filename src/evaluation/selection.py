import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import yaml

from src.config import project_path
from src.data.dedup import digest
from src.evaluation.baseline import assert_identity, read_json
from src.evaluation.metrics import paired_comparison, report
from src.evaluation.scoring import _value_key, score_prediction, strict_json, valid_envelope
from src.evaluation.validation import IDS, RECORDS, TRANSFER, baseline_config, load_validation
from src.export.artifacts import METHODS, Bundle, candidate_id, sibling
from src.repro import checksum, event, git_state, timestamp, write_json
from src.training.data import training_config


def phase4_config():
    config = baseline_config()
    config["training"] = training_config()["training"]
    config["phase4"] = yaml.safe_load(
        project_path("configs/evaluation/phase4.yaml").read_text(encoding="utf-8")
    )
    return config


def validation_rows(path, config):
    with ExitStack() as stack:
        source = Bundle(path, stack)
        marker = source.locate(TRANSFER)
        if source.names != {sibling(marker, name) for name in (TRANSFER, RECORDS, IDS)}:
            raise ValueError("Phase 4 requires the Phase 2 validation-only transfer")
        if set(source.json(marker)["splits"]) != {"validation"}:
            raise ValueError("Phase 4 accepts the validation partition exclusively")
        expected = marker == TRANSFER and path.is_file()
        if expected:
            return load_validation(path, config)
        root = stack.enter_context(TemporaryDirectory())
        bundle_path = Path(root) / "validation.zip"
        with ZipFile(bundle_path, "w") as archive:
            for name in (TRANSFER, RECORDS, IDS):
                with source.open(sibling(marker, name)) as stream:
                    archive.writestr(name, stream.read(16 * 1024 * 1024 + 1))
        return load_validation(bundle_path, config)


def quotas(groups, count):
    total = sum(map(len, groups.values()))
    if not 0 <= count <= total:
        raise ValueError("Invalid stratified sample size")
    allocation = {k: count * len(group) // total for k, group in groups.items()}
    remainder = count - sum(allocation.values())
    priority = sorted(groups, key=lambda k: (-(count * len(groups[k]) % total), k))
    for key in priority[:remainder]:
        allocation[key] += 1
    return allocation


def stratified(rows, count, seed):
    if not rows or len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError("Selection needs nonempty unique examples")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[min(2, len(row["target"]["calls"]))].append(index)
    rng = Random(seed)
    indices = []
    for group, count in sorted(quotas(groups, count).items()):
        buckets = defaultdict(list)
        for index in groups[group]:
            length = rows[index]["prompt_tokens"]
            buckets[next(bound for bound in (256, 512, 1024, 1536) if length <= bound)].append(
                index
            )
        for bucket, size in sorted(quotas(buckets, count).items()):
            indices.extend(rng.sample(buckets[bucket], size))
    return [rows[index] for index in sorted(indices)]


def selection_plan(rows, config):
    phase = config["phase4"]
    selected = stratified(rows, phase["selection_count"], config["seed"])
    preflight = stratified(selected, phase["preflight_count"], config["seed"])
    ids = [row["example_id"] for row in selected]
    return {
        "protocol": phase["protocol"],
        "algorithm": "two-level-largest-remainder-v1",
        "strata": {
            "call_counts": ["zero", "one", "multiple"],
            "prompt_bounds": [256, 512, 1024, 1536],
        },
        "seed": config["seed"],
        "prompt_version": config["prompt_version"],
        "revisions": config["revisions"],
        "validation_sha256": config["validation_sha256"],
        "full_ids_sha256": digest([row["example_id"] for row in rows]),
        "selected_ids": ids,
        "selected_ids_sha256": digest(ids),
        "preflight_ids": [row["example_id"] for row in preflight],
        "candidates": [
            candidate_id(method, step) for method in METHODS for step in phase["candidate_steps"]
        ],
        "decoding": config["generation"],
        "limits": config["limits"],
        "selection_decoding": "greedy",
        "selection_batch_size": phase["batch_size"],
        "ranking": [
            "exact_call_accuracy descending",
            "schema_validity descending",
            "step ascending",
        ],
    }


def ordered_rows(rows, ids):
    index = {row["example_id"]: row for row in rows}
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not set(ids) <= index.keys()
        or len(index) != len(rows)
    ):
        raise ValueError("Prediction and validation IDs are incompatible")
    return [index[key] for key in ids]


def ledger(directory, identity, rows):
    paths = sorted(directory.glob("batch-*.json"))
    batch_size = identity["settings"]["batch_size"]
    identity_hash = digest(identity)
    batches = []
    for index, path in enumerate(paths):
        expected = rows[index * batch_size : (index + 1) * batch_size]
        wrapper = read_json(path)
        batch = wrapper["payload"]
        if (
            path.name != f"batch-{index:06}.json"
            or not expected
            or batch["identity_sha256"] != identity_hash
            or wrapper["sha256"] != digest(batch)
            or [r["example_id"] for r in batch["predictions"]]
            != [r["example_id"] for r in expected]
        ):
            raise ValueError("Saved batch checksum, identity or validation order differs")
        batches.append(batch)
    return batches


def score_run(directory, identity, rows):
    batches = ledger(directory, identity, rows)
    records = [prediction for batch in batches for prediction in batch["predictions"]]
    if len(records) != len(rows):
        raise ValueError("Run does not have a complete validation prediction ledger")
    scored = [
        {**prediction, **score_prediction(prediction, row["target"]["calls"], row["tools"])}
        for prediction, row in zip(records, rows, strict=True)
    ]
    summary = report(scored, rows, batches)
    summary["peak_allocated_bytes"] = max(batch["peak_allocated_bytes"] for batch in batches)
    summary["identity_sha256"] = digest(identity)
    return scored, summary


def run_batches(
    directory,
    identity,
    rows,
    prompts,
    generate,
    *,
    progress_every=None,
    partition="validation",
    after_batch=None,
):
    ids = [row["example_id"] for row in rows]
    if (
        len(set(ids)) != len(ids)
        or len(ids) != len(prompts)
        or any(row["split"] != partition for row in rows)
    ):
        raise ValueError("Generation requires unique, aligned validation inputs")
    directory.mkdir(parents=True, exist_ok=True)
    assert_identity(directory / "identity.json", identity)
    start = perf_counter()
    batches = ledger(directory, identity, rows)
    size = identity["settings"]["batch_size"]
    manifest = {
        "run_id": directory.name,
        "git": git_state(),
        "identity": identity,
        "timestamp": timestamp(),
    }
    try:
        first_batch = len(batches)
        for offset in range(len(batches) * size, len(rows), size):
            index = offset // size
            requests = prompts[offset : offset + size]
            try:
                items, seconds, peak = generate(requests)
                if len(items) != len(requests):
                    raise ValueError("Backend returned an unexpected number of predictions")
                predictions = [
                    {**item, "example_id": row["example_id"], "prompt_tokens": row["prompt_tokens"]}
                    for item, row in zip(items, rows[offset : offset + size], strict=True)
                ]
            except BaseException as error:
                event(directory, "generation_failed", batch=index, error=type(error).__name__)
                raise
            batch = {
                "identity_sha256": digest(identity),
                "batch_seconds": seconds,
                "peak_allocated_bytes": peak,
                "predictions": predictions,
            }
            write_json(
                directory / f"batch-{index:06}.json", {"payload": batch, "sha256": digest(batch)}
            )
            if after_batch is not None:
                after_batch(index, predictions)
            done = min(offset + size, len(rows))
            if progress_every and ((index + 1) % progress_every == 0 or done == len(rows)):
                processed = done - first_batch * size
                eta = (perf_counter() - start) * (len(rows) - done) / processed
                print(f"{directory.name} {done}/{len(rows)}, ETA {eta / 60:.1f} min", flush=True)
        scored, summary = score_run(directory, identity, rows)
        write_json(directory / "metrics.json", summary)
        temporary = directory / ".predictions.tmp"
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in scored:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(directory / "predictions.jsonl")
        manifest["status"] = "PASS"
        files = [
            *directory.glob("batch-*.json"),
            directory / "metrics.json",
            directory / "identity.json",
            directory / "predictions.jsonl",
        ]
        manifest["checksums"] = {path.name: checksum(path) for path in files}
    except BaseException:
        manifest["status"] = "PARTIAL"
        raise
    finally:
        manifest["this_invocation_seconds"] = perf_counter() - start
        write_json(directory / "manifest.json", manifest)
    return summary


def rank_candidates(candidates):
    if not candidates or len({c["step"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate steps must be unique and nonempty")
    return sorted(candidates, key=lambda c: (-c["exact"], -c["schema"], c["step"]))


def finalize_selection(root, rows, plan, transfer, config):
    selected = ordered_rows(rows, plan["selected_ids"])
    methods = defaultdict(list)
    common_settings = None
    for key in plan["candidates"]:
        candidate = transfer["candidates"][key]
        expected_model = {"lora": "fp16-adapter", "qlora": "nf4-adapter"}[candidate["method"]]
        path = root / key
        identity = read_json(path / "identity.json")
        if (
            identity["scope"] != "selection"
            or identity["mode"] != "greedy"
            or identity["backend"] != "transformers"
            or identity["representation"] != expected_model
            or identity["source"] != candidate
            or identity["plan_sha256"] != digest(plan)
            or identity["settings"]["batch_size"] != config["phase4"]["batch_size"]
            or identity["settings"]["generation"] != config["generation"]
        ):
            raise ValueError(f"Candidate identity differs from selection protocol: {key}")
        comparable = {name: identity[name] for name in ("settings", "environment", "git_commit")}
        if common_settings is None:
            common_settings = comparable
        if comparable != common_settings:
            raise ValueError(
                "Checkpoint selection runs use different prompts or inference environments"
            )
        verify_run(path, identity)
        _, metrics = score_run(path, identity, selected)
        overall = metrics["overall"]
        methods[candidate["method"]].append(
            {
                "id": key,
                "method": candidate["method"],
                "step": candidate["step"],
                "exact": overall["numerators"]["exact_call_accuracy"],
                "schema": overall["numerators"]["schema_validity"],
                "metrics": overall,
                "generation_seconds": metrics["timing"]["sum_batch_wall_seconds"],
                "peak_allocated_bytes": metrics["peak_allocated_bytes"],
                "identity_sha256": digest(identity),
            }
        )
    result = {
        "plan_sha256": digest(plan),
        "transfer_sha256": digest(transfer),
        "subset_count": len(selected),
        "methods": {},
        "interpretation": "Single-seed validation selection. Small leaderboard gaps are descriptive.",
    }
    for method in METHODS:
        ranking = rank_candidates(methods[method])
        winner, runner_up = ranking[:2]
        deciding = next(key for key in ("exact", "schema", "step") if winner[key] != runner_up[key])
        result["methods"][method] = {
            "winner": winner["id"],
            "ranking": ranking,
            "runner_up": runner_up["id"],
            "deciding_field": deciding,
            "exact_gap_examples": winner["exact"] - runner_up["exact"],
            "exact_gap_pp": 100 * (winner["exact"] - runner_up["exact"]) / len(selected),
        }
    return result


def verify_run(directory, identity):
    manifest = read_json(directory / "manifest.json")
    hashes = manifest.get("checksums", {})
    required = {"metrics.json", "identity.json", "predictions.jsonl"} | {
        path.name for path in directory.glob("batch-*.json")
    }
    if manifest["status"] != "PASS" or manifest["identity"] != identity or set(hashes) != required:
        raise ValueError("Incomplete or incompatible prediction evidence")
    if any(checksum(directory / name) != sha for name, sha in hashes.items()):
        raise ValueError("Prediction evidence checksum mismatch")
    return manifest


def call_multiset(row):
    if row["runtime_failure"] or row["truncated"]:
        return None
    try:
        parsed = strict_json(row["raw_text"])
    except (TypeError, ValueError, RecursionError, OverflowError):
        return None
    if not valid_envelope(parsed):
        return None
    return Counter((call["name"], _value_key(call["arguments"])) for call in parsed["calls"])


def compare_outputs(left, right, expected_count):
    result = paired_comparison(left, right, expected_count=expected_count)
    aligned = sorted(
        zip(
            sorted(left, key=lambda row: row["example_id"]),
            sorted(right, key=lambda row: row["example_id"]),
            strict=True,
        ),
        key=lambda pair: pair[0]["example_id"],
    )
    changed = [a["example_id"] for a, b in aligned if a["raw_text"] != b["raw_text"]]
    result["raw_output_agreement"] = 1 - len(changed) / expected_count
    calls = [(call_multiset(a), call_multiset(b)) for a, b in aligned]
    result["exact_call_agreement"] = (
        sum(actual is not None and actual == expected for actual, expected in calls)
        / expected_count
    )
    result["both_parseable_call_envelopes"] = sum(a is not None and b is not None for a, b in calls)
    result["exact_call_correctness_agreement"] = (
        sum(a["exact_call_correct"] == b["exact_call_correct"] for a, b in aligned) / expected_count
    )
    result["changed_predictions"] = changed
    result["corrected_ids"] = [
        a["example_id"]
        for a, b in aligned
        if not a["exact_call_correct"] and b["exact_call_correct"]
    ]
    result["newly_incorrect_ids"] = [
        a["example_id"]
        for a, b in aligned
        if a["exact_call_correct"] and not b["exact_call_correct"]
    ]
    return result
