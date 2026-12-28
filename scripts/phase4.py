import argparse
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from src.config import project_path
from src.data.audit import archive
from src.data.dedup import digest
from src.evaluation.baseline import assert_identity, read_json
from src.evaluation.ordering import (
    MODELS,
    TRANSFORMERS_RUNS,
    ablation_pairs,
    assert_ordering_pair,
    call_order_diagnostics,
    call_subgroups,
    evaluation_name,
    verify_evaluation_identity,
    vllm_run,
)
from src.evaluation.scoring import score_prediction
from src.evaluation.selection import (
    compare_outputs,
    finalize_selection,
    ordered_rows,
    phase4_config,
    run_batches,
    score_run,
    selection_plan,
    validation_rows,
    verify_run,
)
from src.evaluation.validation import prepare_prompts
from src.export.artifacts import (
    METHODS,
    BundleCheck,
    candidate_id,
    package_versions,
    verify_and_transfer,
)
from src.export.runtime import (
    AdapterModel,
    generation_settings,
    local_tokenizer,
    make_transformers_generator,
    make_vllm_generator,
    merge_export,
    release,
    reload_model,
    setup_gpu,
    standalone_integrity,
    verify_adapter_switching,
    verify_batch,
)
from src.repro import Pending, checksum, git_state, write_json
from src.serving.offline import SCHEMA_ORDERS, schema_identity, schema_serialization
from src.training.data import training_config
from src.training.model import tokenizer_for


def prepare_inputs(args, config):
    rows = validation_rows(project_path(args.validation), config)
    plan = selection_plan(rows, config)
    plan_file = project_path(args.plan)
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    assert_identity(plan_file, plan)
    return rows, plan


def make_identity(
    config, plan, rows, prompts, context, scope, representation, mode, source, settings
):
    return {
        "protocol": plan["protocol"],
        "scope": scope,
        "representation": representation,
        "mode": mode,
        "source": source,
        "plan_sha256": digest(plan),
        "backend": context["backend"],
        "environment": context,
        "git_commit": git_state()["commit"],
        "settings": {
            "ids_sha256": digest([row["example_id"] for row in rows]),
            "prompts_sha256": digest(prompts),
            "limits": config["limits"],
            "generation": config["generation"],
            "sampling": settings,
            "revisions": config["revisions"],
            "prompt_version": config["prompt_version"],
            "validation_sha256": config["validation_sha256"],
            "batch_size": config["batch_size"]
            if context["backend"] == "vllm"
            else config["phase4"]["batch_size"],
        },
    }


def preflight_candidates(config, method):
    steps = config["phase4"]["candidate_steps"]
    return [candidate_id(method, step) for step in (steps[0], steps[-1])]


def preflight_report(root, plan, transfer, rows, config):
    preflight = ordered_rows(rows, plan["preflight_ids"])
    revision = git_state()["commit"]
    output = {}
    for method in METHODS:
        keys = preflight_candidates(config, method)
        switch_path = root / "preflight-switching" / f"{method}.json"
        switching = read_json(switch_path)
        if (
            switching["git_commit"] != revision
            or switching["transfer_sha256"] != digest(transfer)
            or switching["sequence"] != [*keys, keys[0]]
        ):
            raise ValueError("Adapter switching preflight differs from the current sweep revision")
        duration = tokens = peak = 0
        for key in keys:
            path = root / "preflight" / key
            identity = read_json(path / "identity.json")
            if (
                identity["git_commit"] != revision
                or identity["environment"] != switching["environment"]
                or identity["plan_sha256"] != digest(plan)
                or identity["source"] != transfer["candidates"][key]
                or identity["scope"] != "preflight"
                or identity["backend"] != "transformers"
                or identity["mode"] != "greedy"
                or identity["representation"]
                != ("nf4-adapter" if method == "qlora" else "fp16-adapter")
            ):
                raise ValueError("Preflight evidence does not match the sweep")
            verify_run(path, identity)
            predictions, metrics = score_run(path, identity, preflight)
            if any(row["runtime_failure"] for row in predictions):
                raise ValueError("Preflight contains failed generations")
            duration += metrics["timing"]["sum_batch_wall_seconds"]
            tokens += sum(row["generated_tokens"] for row in predictions)
            peak = max(peak, metrics["peak_allocated_bytes"])
        examples = len(preflight) * len(keys)
        output[method] = {
            "seconds": duration,
            "examples_per_second": examples / duration,
            "tokens_per_second": tokens / duration,
            "peak_allocated_bytes": peak,
            "switching_sha256": checksum(switch_path),
            "estimated_sweep_seconds": duration
            * len(plan["selected_ids"])
            / examples
            * len(config["phase4"]["candidate_steps"]),
        }
    return {
        "plan_sha256": digest(plan),
        "transfer_sha256": digest(transfer),
        "disk_free_bytes": shutil.disk_usage(root).free,
        "methods": output,
    }


def sweep(args, config, root, rows, plan, bundle, stage):
    method = args.method
    possible = config["phase4"]["candidate_steps"]
    if stage == "preflight":
        rows = ordered_rows(rows, plan["preflight_ids"])
        steps = [possible[0], possible[-1]]
    else:
        rows = ordered_rows(rows, plan["selected_ids"])
        if args.steps and (args.start_step is not None or args.end_step is not None):
            raise ValueError("Use either explicit steps or a checkpoint range")
        start = args.start_step if args.start_step is not None else min(possible)
        end = args.end_step if args.end_step is not None else max(possible)
        steps = args.steps or [step for step in possible if start <= step <= end]
        if not steps or len(set(steps)) != len(steps) or not set(steps) <= set(possible):
            raise ValueError("Choose unique scheduled --steps")
        approval = read_json(project_path(args.reviewed_preflight))
        required = preflight_report(root, plan, bundle.manifest, args.all_rows, config)
        required.pop("disk_free_bytes")
        approval.pop("disk_free_bytes")
        if approval != required:
            raise ValueError("Review the checksum-verified preflight report for both methods first")
    torch, context = setup_gpu(config, root / "hardware" / method, "transformers")
    if stage == "selection":
        switching = read_json(root / "preflight-switching" / f"{method}.json")
        if switching["environment"] != context:
            raise ValueError("Sweep environment differs from the adapter switching preflight")
    tokenizer = tokenizer_for(config)
    prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
    representation = "nf4-adapter" if method == "qlora" else "fp16-adapter"
    settings = generation_settings(config, tokenizer)
    adapter = None
    with TemporaryDirectory(dir=root) as temp:
        if stage == "preflight":
            paths = {
                key: bundle.materialize(key, Path(temp))
                for key in preflight_candidates(config, method)
            }
            adapter, sequence = verify_adapter_switching(config, torch, representation, paths)
            record = root / "preflight-switching" / f"{method}.json"
            record.parent.mkdir(parents=True, exist_ok=True)
            assert_identity(
                record,
                {
                    "git_commit": git_state()["commit"],
                    "environment": context,
                    "transfer_sha256": digest(bundle.manifest),
                    "sequence": sequence,
                },
            )
        for step in steps:
            key = candidate_id(method, step)
            candidate = bundle.manifest["candidates"][key]
            directory = root / stage / key
            identity = make_identity(
                config,
                plan,
                rows,
                prompts,
                context,
                stage,
                representation,
                "greedy",
                candidate,
                settings,
            )
            marker = directory / "manifest.json"
            if marker.exists() and read_json(marker)["status"] == "PASS":
                verify_run(directory, identity)
                continue
            if (directory / "identity.json").exists():
                assert_identity(directory / "identity.json", identity)
            if adapter is None:
                adapter = AdapterModel(config, torch, representation)
            torch.cuda.reset_peak_memory_stats()
            path = bundle.materialize(key, Path(temp))
            infer, _ = make_transformers_generator(
                adapter.switch(key, path), tokenizer, config, torch
            )
            if stage == "preflight":
                probe = sorted(prompts, key=lambda p: len(p["prompt_token_ids"]))
                verify_batch(infer, [probe[0], probe[-1]])
            run_batches(directory, identity, rows, prompts, infer)
    del adapter
    release(torch)


def approved_winner(args, root, rows, plan, bundle, config):
    winners = read_json(project_path(args.winners))
    expected = finalize_selection(root / "selection", rows, plan, bundle.manifest, config)
    if winners != expected:
        raise ValueError("Winner manifest differs from the checksum-verified selection results")
    method = args.method
    key = winners["methods"][method]["winner"]
    return key, {**bundle.manifest["candidates"][key], "winner_manifest_sha256": digest(winners)}


def evaluate(args, config, root, rows, plan, bundle):
    role, mode, method = args.role, args.mode, args.method
    if role not in {"control", "control-nf4"} and method not in METHODS:
        raise ValueError("Select a training method")
    backend = args.backend
    label = role if role in {"control", "control-nf4"} else f"{method}-{role}"
    directory = root / "evaluation" / evaluation_name(label, backend, mode, args.schema_order)
    if backend == "vllm" and role not in {"merged", "control"}:
        raise ValueError("Use Transformers for native adapters and the NF4 control")
    if role == "control-nf4" and method is not None:
        raise ValueError("The unchanged NF4 control has no adapter method")
    source = {"kind": "unchanged", "model_revision": config["revisions"]["model_revision"]}
    provenance, key = None, None
    representation = "fp16-base"
    if role in {"native", "fp16-adapter"}:
        key, source = approved_winner(args, root, rows, plan, bundle, config)
        representation = "nf4-adapter" if method == "qlora" and role == "native" else "fp16-adapter"
    if role == "control-nf4":
        representation = "nf4-base"
    if role == "merged":
        model_dir = project_path(args.model)
        provenance, export_sha = standalone_integrity(model_dir, config["revisions"])
        if provenance["source"]["method"] != method:
            raise ValueError("Export belongs to the other method")
        source = {**provenance["source"], "export_sha256": export_sha}
        representation = "standalone-fp16"
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file() and read_json(manifest_path)["status"] == "PASS":
        identity, _, schema = completed_evaluation(directory, rows, plan, config)
        if (
            identity["backend"],
            identity["mode"],
            identity["source"],
            identity["representation"],
        ) != (backend, mode, source, representation) or (
            schema and schema["order"] != (args.schema_order or "name-first")
        ):
            raise ValueError(f"Existing completed evaluation has a different identity: {directory}")
        print(f"Verified existing PASS {directory.name}")
        return
    if backend == "transformers" and mode == "constrained":
        directory.mkdir(parents=True, exist_ok=True)
        write_json(
            directory / "pending.json",
            {
                "status": "PENDING",
                "source": source,
                "representation": representation,
                "plan_sha256": digest(plan),
                "reason": "Equivalent Transformers/PEFT XGrammar enforcement has not been verified.",
            },
        )
        raise Pending(
            "Native constrained compatibility is pending. Greedy results are independent."
        )
    torch, context = setup_gpu(config, root / "hardware" / backend, backend)
    legacy = None
    if args.schema_order == "arguments-first":
        reference = root / "evaluation" / vllm_run(label, "name-first")
        if reference.is_dir():
            legacy, _, _ = completed_evaluation(reference, rows, plan, config)
            if any(legacy["environment"].get(field) != value for field, value in context.items()):
                raise ValueError(f"Current serving environment differs from {reference.name}")
    tokenizer = (
        local_tokenizer(model_dir, config, rows, provenance)
        if provenance
        else tokenizer_for(config)
    )
    prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
    stop_ids = provenance["stop_token_ids"] if provenance else None
    with TemporaryDirectory(dir=root) as temp:
        if backend == "vllm":
            infer, settings, runtime = make_vllm_generator(
                model_dir if provenance else None,
                tokenizer,
                config,
                mode,
                torch,
                stop_ids,
                schema_order=args.schema_order or "name-first",
            )
            context.update(runtime)
        else:
            if provenance:
                model = reload_model(model_dir, torch, provenance)
            elif key:
                model = AdapterModel(config, torch, representation).switch(
                    key, bundle.materialize(key, Path(temp))
                )
            else:
                model = AdapterModel(
                    config, torch, "nf4-adapter" if role == "control-nf4" else "fp16-adapter"
                ).model
            infer, settings = make_transformers_generator(model, tokenizer, config, torch, stop_ids)
        identity = make_identity(
            config,
            plan,
            rows,
            prompts,
            context,
            "full-validation",
            representation,
            mode,
            source,
            settings,
        )
        if legacy:
            assert_ordering_pair(legacy, identity, config, within_model=True)
        run_batches(directory, identity, rows, prompts, infer)


def completed_evaluation(path, rows, plan, config):
    identity = read_json(path / "identity.json")
    schema = verify_evaluation_identity(path.name, identity, rows, plan, config)
    verify_run(path, identity)
    return identity, score_run(path, identity, rows)[0], schema


def phase2_snapshot(directory, rows, config):
    identity = read_json(directory / "identity.json")
    manifest = read_json(directory / "manifest.json")
    if (
        identity["mode"] not in {"B0", "B1"}
        or identity["scope"] != "full"
        or identity["settings"]["validation_sha256"] != config["validation_sha256"]
        or identity["settings"]["revisions"] != config["revisions"]
        or identity["settings"]["git_commit"] != config["phase4"]["baseline_revision"]
        or manifest["status"] != "PASS"
        or manifest["identity"] != identity
        or (
            identity["mode"] == "B1"
            and (
                json.dumps(identity["structured_schema"], sort_keys=False) != schema_serialization()
                or identity["structured_backend"] != config["structured_backend"]
            )
        )
    ):
        raise ValueError("Phase 2 baseline identity differs from the verified protocol")
    path = directory / "predictions.jsonl"
    hashes = manifest["artifact_checksums"]
    if any(checksum(directory / name) != hashes[name] for name in ("identity.json", path.name)):
        raise ValueError("Phase 2 baseline checksum mismatch")
    freeze_path = directory / "serving.freeze.txt"
    freeze = freeze_path.read_text(encoding="utf-8").splitlines()
    if (
        checksum(freeze_path) != hashes[freeze_path.name]
        or digest(freeze) != identity["settings"]["environment_sha256"]
    ):
        raise ValueError("Phase 2 serving freeze checksum mismatch")
    versions = package_versions(freeze)
    predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [r["example_id"] for r in predictions] != [r["example_id"] for r in rows]:
        raise ValueError("Phase 2 baseline IDs differ from frozen validation order")
    scored = [
        {**pred, **score_prediction(pred, row["target"]["calls"], row["tools"])}
        for pred, row in zip(predictions, rows, strict=True)
    ]
    old = identity["settings"]
    return {
        "backend": "vllm",
        "mode": "greedy" if identity["mode"] == "B0" else "constrained",
        "environment": {
            "engine_class": old["engine_class"],
            "options": old["engine_options"],
            "structured_backend": identity["structured_backend"],
            "xgrammar_version": versions["xgrammar"],
            "pins": {k: versions[k] for k in ("torch", "vllm", "transformers")},
            "package_freeze": freeze,
        },
        "settings": {
            "sampling": old["sampling"],
            "batch_size": old["batch_size"],
            "prompts_sha256": old["prompt_ids_sha256"],
            "revisions": old["revisions"],
            "validation_sha256": old["validation_sha256"],
            "limits": old["limits"],
        },
        "original": identity,
    }, scored


def assert_comparable(left, right):
    if (left["mode"], left["backend"]) != (right["mode"], right["backend"]):
        raise ValueError("Comparison pairs require the same decoding mode and inference backend")
    fields = (
        "sampling",
        "batch_size",
        "prompts_sha256",
        "revisions",
        "validation_sha256",
        "limits",
    )
    if any(left["settings"][key] != right["settings"][key] for key in fields):
        raise ValueError("Comparison pairs use different validation prompts or generation settings")
    backend = left["backend"]
    fields = (
        ("engine_class", "options", "structured_backend", "pins", "xgrammar_version")
        if backend == "vllm"
        else ("pins",)
    )
    if any(left["environment"][key] != right["environment"][key] for key in fields):
        raise ValueError("Comparison pairs use different decoding implementations")
    if backend == "transformers" and left["environment"] != right["environment"]:
        raise ValueError("Transformers comparison requires the same environment and GPU profile")


def comparison(args, root, rows, plan, config):
    folders = root / "evaluation"
    available, pending, results, schemas = {}, {}, {}, {}
    for path in sorted(folders.iterdir()) if folders.is_dir() else []:
        if (path / "pending.json").is_file():
            pending[path.name] = read_json(path / "pending.json")["reason"]
        if not (path / "manifest.json").is_file():
            continue
        if read_json(path / "manifest.json")["status"] != "PASS":
            pending[path.name] = "Prediction ledger is incomplete."
            continue
        identity, scored, schema = completed_evaluation(path, rows, plan, config)
        available[path.name] = (identity, scored)
        schemas[path.name] = schema
    if args.baseline:
        for mode, label in (("greedy", "B0"), ("constrained", "B1")):
            available[label] = phase2_snapshot(
                project_path(args.baseline) / f"full-{label}", rows, config
            )
            if available[label][0]["mode"] != mode:
                raise ValueError("Baseline decoding mode differs from its role")
            schemas[label] = schema_identity() if label == "B1" else None
    pairs = {
        "lora_merge": ("lora-native-transformers-greedy", "lora-merged-transformers-greedy"),
        "qlora_quantization": (
            "qlora-native-transformers-greedy",
            "qlora-fp16-adapter-transformers-greedy",
        ),
        "qlora_merge": (
            "qlora-fp16-adapter-transformers-greedy",
            "qlora-merged-transformers-greedy",
        ),
        "qlora_native_to_merged": (
            "qlora-native-transformers-greedy",
            "qlora-merged-transformers-greedy",
        ),
        "lora_native_vs_fp16_control": (
            "control-transformers-greedy",
            "lora-native-transformers-greedy",
        ),
        "qlora_native_vs_nf4_control": (
            "control-nf4-transformers-greedy",
            "qlora-native-transformers-greedy",
        ),
        "qlora_fp16_vs_fp16_control": (
            "control-transformers-greedy",
            "qlora-fp16-adapter-transformers-greedy",
        ),
    }
    for method in METHODS:
        for mode, label in (("greedy", "B0"), ("constrained", "B1")):
            pairs[f"{method}_merged_vs_{label}"] = (label, f"{method}-merged-vllm-{mode}")
        pending.setdefault(
            f"{method}-native-transformers-constrained",
            "Equivalent native constrained decoding is pending compatibility verification.",
        )
    ablations = {name: (a, b, within) for name, a, b, within in ablation_pairs()}
    pairs.update({key: (a, b) for key, (a, b, _) in ablations.items()})
    for label, (a, b) in pairs.items():
        if a not in available or b not in available:
            pending[label] = (
                f"Missing completed runs: {', '.join(key for key in (a, b) if key not in available)}"
            )
            continue
        (left, left_rows), (right, right_rows) = available[a], available[b]
        try:
            if label in ablations:
                assert_ordering_pair(left, right, config, within_model=ablations[label][2])
            else:
                assert_comparable(left, right)
                if schemas[a] != schemas[b]:
                    raise ValueError("Comparison requires identical schema fingerprints")
        except ValueError as error:
            pending[label] = str(error)
            continue
        if label in {
            "lora_merge",
            "qlora_quantization",
            "qlora_merge",
            "qlora_native_to_merged",
        } and any(
            left["source"][key] != right["source"][key] for key in ("method", "step", "files")
        ):
            raise ValueError(
                "Native and merged comparisons must use the same selected source adapter"
            )
        results[label] = {
            "left": a,
            "right": b,
            **compare_outputs(left_rows, right_rows, len(rows)),
        }
    from src.evaluation.metrics import summarize

    return {
        "scope": "frozen selected validation",
        "plan_sha256": digest(plan),
        "runs": {
            key: {
                "identity": identity,
                "metrics": summarize(preds),
                "schema": schemas[key],
                "call_subgroups": call_subgroups(preds),
            }
            for key, (identity, preds) in available.items()
        },
        "ordering_diagnostics": {
            key: call_order_diagnostics(preds)
            for key, (identity, preds) in available.items()
            if identity["backend"] == "vllm"
        },
        "comparisons": results,
        "pending": pending,
        "limitation": "Single training seed. Paired intervals measure variation across these validation examples.",
    }


def evidence_export(root, destination, exports=None):
    destination.mkdir(parents=True, exist_ok=True)
    compared = read_json(root / "comparison.json") if (root / "comparison.json").is_file() else {}
    exports = exports or {}
    export_files = {}
    for method in METHODS:
        model = exports.get(method, root / "models" / method)
        expected = {
            row["identity"]["source"]["export_sha256"]
            for name, row in compared.get("runs", {}).items()
            if name.startswith(f"{method}-merged-")
        }
        if expected or method in exports:
            provenance = read_json(model / "export_provenance.json")
            ledger = read_json(model / "export_checksums.json")
            if (
                expected
                and expected != {digest(ledger)}
                or provenance["source"]["method"] != method
                or ledger.get("export_provenance.json")
                != checksum(model / "export_provenance.json")
            ):
                raise ValueError(
                    f"Export evidence does not match evaluated {method} model: {model}"
                )
        for leaf in ("export_provenance.json", "export_checksums.json"):
            if (model / leaf).is_file():
                export_files[f"models--{method}--{leaf}"] = model / leaf
    evaluations = [
        root / "evaluation" / name / leaf
        for name in compared.get("runs", {})
        if name not in {"B0", "B1"}
        for leaf in ("identity.json", "manifest.json", "metrics.json")
    ]
    for member in evaluations:
        if not member.is_file():
            raise ValueError(f"Missing verified evaluation evidence: {member}")
    groups = {
        "selection": [
            root / "selection-plan.json",
            root / "phase3-verification.json",
            root / "preflight-review.json",
            root / "winners.json",
        ]
        + sorted(root.glob("preflight-switching/*.json"))
        + sorted(
            path
            for path in root.glob("selection/*/*.json")
            if path.name in {"identity.json", "manifest.json", "metrics.json"}
        ),
        "comparison": [root / "comparison.json", root / "schema-orders.json"]
        + sorted(root.glob("evaluation/*/pending.json"))
        + evaluations,
    }
    for label, files in {
        **{
            label: {
                path.relative_to(root).as_posix().replace("/", "--"): path
                for path in group
                if path.is_file()
            }
            for label, group in groups.items()
        },
        "exports": export_files,
    }.items():
        if not files:
            continue
        staged = destination / label
        staged.mkdir(exist_ok=True)
        members = []
        for name, path in files.items():
            shutil.copyfile(path, staged / name)
            members.append(name)
        write_json(
            staged / "evidence_checksums.json", {name: checksum(staged / name) for name in members}
        )
        archive(staged, f"phase4_{label}_evidence.zip", [*members, "evidence_checksums.json"])


def restore_results(source, root):
    if source.resolve() == root.resolve() or root.resolve().is_relative_to(source.resolve()):
        raise ValueError("Restore into a separate writable workspace")
    allowed = {
        "preflight",
        "preflight-switching",
        "selection",
        "evaluation",
        "selection-plan.json",
        "preflight-review.json",
        "winners.json",
        "phase3-verification.json",
    }
    copies = []
    for path in source.iterdir():
        if path.name not in allowed:
            continue
        files = list(path.rglob("*")) if path.is_dir() else [path]
        if path.is_symlink() or any(item.is_symlink() for item in files):
            raise ValueError("Restore requires a regular private result tree")
        for item in files:
            if item.is_file():
                target = root / item.relative_to(source)
                if target.exists() and (not target.is_file() or checksum(item) != checksum(target)):
                    raise ValueError(f"Restore conflict at {item.relative_to(source)}")
                if not target.exists():
                    copies.append((item, target))
    for item, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.restore")
        shutil.copyfile(item, temporary)
        temporary.replace(target)


def resolve_phase2_baseline(root, rows, config):
    locations = []
    for path in sorted(root.rglob("full-B0")):
        parent = path.parent
        if any(
            part.startswith(("export", "compact", "evidence"))
            for part in parent.relative_to(root).parts
        ):
            continue
        if all((parent / f"full-{mode}" / "predictions.jsonl").is_file() for mode in ("B0", "B1")):
            locations.append(parent)
    if not locations:
        raise ValueError(f"No complete Phase 2 B0/B1 baseline directories under {root}")
    signatures = []
    for location in locations:
        signatures.append(
            [
                (
                    phase2_snapshot(location / f"full-{mode}", rows, config)[0],
                    checksum(location / f"full-{mode}" / "predictions.jsonl"),
                )
                for mode in ("B0", "B1")
            ]
        )
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("Discovered conflicting complete Phase 2 baselines")
    return min(locations, key=lambda path: (path.name != "phase2-runs", len(path.parts), path))


def checked_ordering_run(root, name, rows, plan, config, *, expected_order=None):
    identity, predictions, schema = completed_evaluation(
        root / "evaluation" / name, rows, plan, config
    )
    if expected_order:
        counts = call_order_diagnostics(predictions)["call_fields"]
        if schema["order"] != expected_order or not counts or set(counts) != {expected_order}:
            raise ValueError(
                f"Generated property order contradicts {expected_order}: {name}, {counts}"
            )
    return identity, predictions


def continue_ordering(args, root, config):
    from scripts.phase2 import package_freeze

    rows, plan = prepare_inputs(args, config)
    source = project_path(args.source)
    baseline = resolve_phase2_baseline(project_path(args.baseline_root), rows, config)
    freeze = package_freeze()[1]
    revision = git_state()
    if not revision["commit"] or revision["dirty"] is not False:
        raise ValueError("Continuation requires a clean published Git revision")
    winners = read_json(source / "winners.json")
    exports = {method: project_path(getattr(args, f"{method}_export")) for method in METHODS}
    origins = {
        "control": {"kind": "unchanged", "model_revision": config["revisions"]["model_revision"]}
    }
    for method, directory in exports.items():
        provenance, sha = standalone_integrity(directory, config["revisions"])
        expected = winners["methods"][method]["winner"]
        if (
            provenance["candidate"] != expected
            or provenance["source"]["method"] != method
            or provenance["source"]["winner_manifest_sha256"] != digest(winners)
        ):
            raise ValueError(f"Export does not match verified winner {expected}: {directory}")
        origins[f"{method}-merged"] = {**provenance["source"], "export_sha256": sha}
    for name in TRANSFORMERS_RUNS:
        identity, _ = checked_ordering_run(source, name, rows, plan, config)
        if "-merged-" in name:
            label = name.split("-transformers-", 1)[0]
            if (
                identity["git_commit"] != config["phase4"]["verified_transformers_merge_revision"]
                or identity["source"] != origins[label]
            ):
                raise ValueError(f"Expected the corrected Transformers export evaluation: {name}")
    references = {}
    for label in MODELS:
        greedy, _ = checked_ordering_run(source, vllm_run(label, "greedy"), rows, plan, config)
        ref, _ = checked_ordering_run(
            source, vllm_run(label, "name-first"), rows, plan, config, expected_order="name-first"
        )
        if ref["source"] != origins[label] or ref["environment"]["package_freeze"] != freeze:
            raise ValueError(
                f"Archived source or current serving package freeze differs for {label}"
            )
        assert_ordering_pair(greedy, ref, config, within_model=True)
        references[label] = ref
    for label in MODELS[1:]:
        assert_ordering_pair(references["control"], references[label], config, within_model=False)
    restore_results(source, root)

    for label in MODELS:
        name = vllm_run(label, "arguments-first")
        manifest = root / "evaluation" / name / "manifest.json"
        if not manifest.is_file() or read_json(manifest)["status"] != "PASS":
            command = [
                sys.executable,
                "-m",
                "scripts.phase4",
                "--root",
                str(root),
                "evaluate",
                "--validation",
                str(project_path(args.validation)),
                "--backend",
                "vllm",
                "--mode",
                "constrained",
                "--schema-order",
                "arguments-first",
            ]
            if label == "control":
                command += ["--role", "control"]
            else:
                method = label.removesuffix("-merged")
                command += ["--role", "merged", "--method", method, "--model", str(exports[method])]
            print(f"Running or resuming {name}", flush=True)
            subprocess.run(command, check=True)
        identity, predictions = checked_ordering_run(
            root, name, rows, plan, config, expected_order="arguments-first"
        )
        assert_ordering_pair(references[label], identity, config, within_model=True)
        n = len(predictions)
        exact = sum(row["exact_call_correct"] for row in predictions)
        print(f"Verified {name}: {n} predictions, {exact / n:.1%} exact-call", flush=True)
    args.baseline = str(baseline)
    report = comparison(args, root, rows, plan, config)
    ablation_names = {name for name, *_ in ablation_pairs()}
    blocked = {key: report["pending"][key] for key in ablation_names & report["pending"].keys()}
    write_json(root / "comparison.json", report)
    write_schema_definitions(root)
    evidence_export(root, root / "evidence", exports)
    print(root / "comparison.json")
    for path in sorted((root / "evidence").glob("*/*.zip")):
        print(path)
    if blocked:
        raise ValueError(f"Ordering comparisons incomplete: {blocked}")


def write_schema_definitions(root):
    write_json(
        root / "schema-orders.json",
        {
            order: {**schema_identity(order), "serialization": schema_serialization(order)}
            for order in SCHEMA_ORDERS
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Validation-only checkpoint selection and export")
    parser.add_argument("--root", default="artifacts/phase4")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("verify-phase3", "transfer"):
        stages.add_parser(stage).add_argument("--phase3", default="artifacts/phase3")
    for stage in (
        "prepare",
        "preflight",
        "preflight-report",
        "sweep",
        "select",
        "evaluate",
        "merge",
        "compare",
    ):
        command = stages.add_parser(stage)
        command.add_argument("--validation", required=True)
        command.add_argument("--plan")
        if stage in {"preflight", "preflight-report", "sweep", "select", "merge", "evaluate"}:
            command.add_argument("--transfer")
        if stage in {"preflight", "sweep", "merge", "evaluate"}:
            command.add_argument("--method", choices=METHODS, required=stage != "evaluate")
        if stage == "sweep":
            command.add_argument("--reviewed-preflight", required=True)
            command.add_argument("--steps", type=int, nargs="+")
            command.add_argument("--start-step", type=int)
            command.add_argument("--end-step", type=int)
        if stage in {"evaluate", "merge"}:
            command.add_argument("--winners")
            command.add_argument("--model")
        if stage == "evaluate":
            command.add_argument(
                "--role",
                choices=("native", "fp16-adapter", "merged", "control", "control-nf4"),
                required=True,
            )
            command.add_argument("--mode", choices=("greedy", "constrained"), default="greedy")
            command.add_argument("--schema-order", choices=SCHEMA_ORDERS)
            command.add_argument(
                "--backend", choices=("transformers", "vllm"), default="transformers"
            )
        if stage == "compare":
            command.add_argument("--baseline")
    compact = stages.add_parser("evidence")
    compact.add_argument("--output")
    continuation = stages.add_parser("continue-ordering")
    continuation.add_argument("--source", required=True)
    continuation.add_argument("--baseline-root", required=True)
    continuation.add_argument("--validation", required=True)
    for command in (compact, continuation):
        for method in METHODS:
            command.add_argument(f"--{method}-export", required=command is continuation)
    restore = stages.add_parser("restore")
    restore.add_argument("--source", required=True)
    args = parser.parse_args()
    if args.stage == "evaluate":
        try:
            evaluation_name(args.role, args.backend, args.mode, args.schema_order)
        except ValueError as error:
            parser.error(str(error))
    root = project_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    config = phase4_config()
    args.plan = getattr(args, "plan", None) or root / "selection-plan.json"
    args.winners = getattr(args, "winners", None) or root / "winners.json"
    args.model = getattr(args, "model", None) or root / "models" / str(getattr(args, "method", ""))
    try:
        if args.stage in {"verify-phase3", "transfer"}:
            result = verify_and_transfer(
                project_path(args.phase3),
                root,
                config["phase4"],
                training_config(),
                transfer=args.stage == "transfer",
            )
            write_json(root / "phase3-verification.json", result)
        elif args.stage == "restore":
            restore_results(project_path(args.source), root)
        elif args.stage == "evidence":
            write_schema_definitions(root)
            evidence_export(
                root,
                project_path(args.output) if args.output else root / "evidence",
                {
                    method: project_path(path)
                    for method in METHODS
                    if (path := getattr(args, f"{method}_export"))
                },
            )
        elif args.stage == "continue-ordering":
            continue_ordering(args, root, config)
        else:
            rows, plan = prepare_inputs(args, config)
            args.all_rows = rows
            if args.stage == "prepare":
                print(f"Frozen {len(plan['selected_ids'])} validation IDs")
                return 0
            if args.stage == "compare":
                write_json(root / "comparison.json", comparison(args, root, rows, plan, config))
                return 0
            with ExitStack() as stack:
                need_adapter = args.stage != "evaluate" or args.role in {"native", "fp16-adapter"}
                bundle = (
                    stack.enter_context(
                        BundleCheck(
                            project_path(args.transfer or root / "phase4_adapters_private.zip"),
                            config["phase4"],
                            config["revisions"],
                        )
                    )
                    if need_adapter
                    else None
                )
                if args.stage in {"preflight", "sweep"}:
                    stage = "preflight" if args.stage == "preflight" else "selection"
                    sweep(args, config, root, rows, plan, bundle, stage)
                elif args.stage == "preflight-report":
                    output = preflight_report(root, plan, bundle.manifest, rows, config)
                    write_json(root / "preflight-review.json", output)
                    print(json.dumps(output, indent=2))
                elif args.stage == "select":
                    result = finalize_selection(
                        root / "selection", rows, plan, bundle.manifest, config
                    )
                    assert_identity(root / "winners.json", result)
                elif args.stage == "merge":
                    key, source = approved_winner(args, root, rows, plan, bundle, config)
                    torch, context = setup_gpu(config, root / "hardware" / "merge", "transformers")
                    with TemporaryDirectory(dir=root) as temp:
                        merge_export(
                            config,
                            torch,
                            source,
                            key,
                            bundle.materialize(key, Path(temp)),
                            project_path(args.model),
                            rows,
                            context,
                        )
                else:
                    evaluate(args, config, root, rows, plan, bundle)
    except Pending as error:
        print(f"PENDING {error}", file=sys.stderr)
        return 3
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        BadZipFile,
        subprocess.CalledProcessError,
    ) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
