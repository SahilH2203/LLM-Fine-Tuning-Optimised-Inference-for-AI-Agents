"""Continue the verified Phase 4 experiment from its private validation archives."""

import argparse
import platform
import sys
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from scripts.phase4 import completed_evaluation, make_identity
from src.config import project_path
from src.data.dedup import digest
from src.evaluation.baseline import assert_identity, read_json
from src.evaluation.completion import (
    ARMS,
    GRAMMAR_VERSION,
    LEGACY_W4_REFERENCES,
    MATCHED_CONTROLS,
    NATIVE_ARMS,
    NATIVE_CONSTRAINT,
    ORDER,
    PAIR_NAMES,
    SERVING_ARMS,
    W4_ARMS,
    check_serving_reference,
    native_environment,
    native_pair,
    serving_pair,
)
from src.evaluation.ordering import call_order_diagnostics, call_subgroups
from src.evaluation.scoring import score_prediction
from src.evaluation.selection import (
    compare_outputs,
    phase4_config,
    run_batches,
    score_run,
    selection_plan,
    stratified,
    validation_rows,
    verify_run,
)
from src.evaluation.validation import prepare_prompts
from src.export.artifacts import ADAPTER_FILES, TRANSFER, Bundle, sibling
from src.export.completion import (
    RECOVERY,
    REFERENCE,
    SELECTION,
    copy_member,
    recover,
    selected_model,
)
from src.export.runtime import (
    AdapterModel,
    generation_settings,
    local_tokenizer,
    make_transformers_generator,
    make_vllm_generator,
    setup_gpu,
    verify_batch,
)
from src.repro import Pending, checksum, git_state, write_json
from src.serving.offline import check_xgrammar
from src.training.model import tokenizer_for

LABELS = dict(
    zip(
        (
            "native-lora",
            "native-qlora",
            "w4-constrained",
            "w4-greedy",
            "wfp-constrained",
            "wfp-greedy",
        ),
        ARMS,
        strict=True,
    )
)
NATIVE_PREFLIGHT_REVISIONS = {
    "f82bf7185dd56ed1b1ab73764f614400db811b16",
    "9f1c7de00724d6951c9e28f37757b73ed3077973",
}
SERVING_REPLAY_PROTOCOL = "prefix-cache-disabled-ordered-passes-v2"
SERVING_REPLAY_FILES = (
    "scripts/phase4_completion.py",
    "src/evaluation/completion.py",
    "src/export/runtime.py",
    "src/serving/quantized.py",
)


def serving_replay_source_sha256():
    return digest(
        {name: project_path(name).read_text(encoding="utf-8") for name in SERVING_REPLAY_FILES}
    )


def check_checkout(revision):
    if not revision["commit"] or revision["dirty"] is not False or sys.flags.optimize:
        raise Pending("Use a clean published revision and Python assertions enabled")


def preflight_path(root, arm):
    filename = "preflight.json" if arm in NATIVE_ARMS else "preflight-cache-disabled-v2.json"
    return root / "preflight" / arm / filename


def probe_revision_compatible(probe, revision):
    recorded = probe["identity"]["git_commit"]
    return recorded == revision or (
        probe["arm"] in NATIVE_ARMS and recorded in NATIVE_PREFLIGHT_REVISIONS
    )


def probe_matches_identity(probe, identity):
    saved = probe["identity"]
    return probe_revision_compatible(probe, identity["git_commit"]) and (
        {**saved, "git_commit": identity["git_commit"]} == identity
    )


def verified_workspace(root, plan, config):
    receipt = read_json(root / RECOVERY)
    selection = read_json(root / SELECTION)
    expected = config["phase4"]["completion"]["comparison_sha256"]
    if (
        receipt["canonical_comparison_sha256"] != expected
        or checksum(root / REFERENCE / "comparison.json") != expected
        or digest(selection) != receipt["selection_sha256"]
        or digest(plan) != receipt["plan_sha256"]
    ):
        raise ValueError("Recovery inputs differ from the audited completion workspace")
    return receipt, selection


def verified_reference(root, arm, rows, plan, config):
    name = ARMS[arm]
    path = root / REFERENCE / "evaluation" / name
    identity, predictions, _ = completed_evaluation(path, rows, plan, config)
    saved = read_json(root / REFERENCE / "comparison.json")["runs"][name]
    if identity != saved["identity"]:
        raise ValueError(f"Recovered reference identity differs for {name}")
    return identity, predictions


def verify_reference_identity(reference, identity, arm, receipt, config):
    if arm in NATIVE_ARMS:
        native_pair(reference, identity, receipt["native_overlay"])
    else:
        check_serving_reference(reference, identity, config, quantized=arm in W4_ARMS)


def native_generator(args, stack, root, config, rows, reference, torch, context, receipt):
    if not args.adapters:
        raise ValueError("Attach the original adapter transfer with --adapters")
    bundle = Bundle(args.adapters, stack)
    marker = bundle.locate(TRANSFER)
    transfer = bundle.json(marker)
    if digest(transfer) != receipt["transfer_sha256"]:
        raise ValueError("Native adapter transfer differs from the verified input")
    key = f"{reference['source']['method']}-0800"
    candidate = transfer["candidates"][key]
    if any(reference["source"][field] != value for field, value in candidate.items()):
        raise ValueError("Native adapter differs from the audited greedy control")
    path = Path(stack.enter_context(TemporaryDirectory(dir=root)))
    for name in ADAPTER_FILES:
        copy_member(
            bundle, sibling(marker, f"adapters/{key}/{name}"), path / name, candidate["files"][name]
        )
    tokenizer = tokenizer_for(config)
    prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
    if digest(prompts) != reference["settings"]["prompts_sha256"]:
        raise ValueError("Pinned tokenizer changed the native prompt IDs")
    model = AdapterModel(config, torch, reference["representation"]).switch(key, path)
    settings = generation_settings(config, tokenizer)
    grammar = check_xgrammar(
        tokenizer,
        model.config.vocab_size,
        ORDER,
        verify_order=True,
        stop_token_ids=settings["stop_token_ids"],
    )
    infer, settings = make_transformers_generator(model, tokenizer, config, torch, grammar=grammar)
    return infer, prompts, settings, {**context, "native_constraint": NATIVE_CONSTRAINT}


def generator(args, root, rows, plan, config, reference, receipt, selection, stack):
    native = args.arm in NATIVE_ARMS
    backend = "transformers" if native else "vllm"
    revision = git_state()
    check_checkout(revision)
    torch, context = setup_gpu(config, root / "hardware" / args.arm, backend)
    started = perf_counter()
    if native:
        try:
            grammar_version = version("xgrammar")
        except PackageNotFoundError:
            raise Pending("Install the recovered native lock with the XGrammar overlay") from None
        if (
            grammar_version != GRAMMAR_VERSION
            or native_environment(context, receipt["native_overlay"]) != reference["environment"]
        ):
            raise Pending("Native preflight requires the audited greedy runtime plus its overlay")
        mode, representation = "constrained", reference["representation"]
        infer, prompts, settings, context = native_generator(
            args, stack, root, config, rows, reference, torch, context, receipt
        )
    else:
        if not args.models:
            raise ValueError("Attach the original FP16 model exports with --models")
        if any(reference["environment"].get(k) != v for k, v in context.items()):
            raise Pending("Use the audited W-FP serving environment and T4 GPU profile")
        quantized = args.arm in W4_ARMS
        mode = reference["mode"]
        representation = "standalone-bnb-nf4" if quantized else "standalone-fp16"
        directory, provenance = selected_model(args.models, root, config, selection)
        tokenizer = local_tokenizer(directory, config, rows, provenance)
        prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
        infer, settings, runtime = make_vllm_generator(
            directory,
            tokenizer,
            config,
            mode,
            torch,
            provenance["stop_token_ids"],
            schema_order=ORDER,
            quantized=quantized,
            disable_prefix_cache=True,
            stack=stack,
        )
        context.update(runtime)
    identity = make_identity(
        config,
        plan,
        rows,
        prompts,
        context,
        "full-validation",
        representation,
        mode,
        reference["source"],
        settings,
    )
    verify_reference_identity(reference, identity, args.arm, receipt, config)
    return identity, prompts, infer, perf_counter() - started


def validate_outputs(predictions, *, constrained, require_observed_order=False):
    if any(row["runtime_failure"] for row in predictions):
        raise RuntimeError("Completion backend recorded generation failures")
    diagnostics = call_order_diagnostics(predictions)
    if constrained and (
        set(diagnostics["call_fields"]) - {ORDER}
        or (require_observed_order and not diagnostics["call_fields"])
    ):
        raise RuntimeError("Generated call fields do not demonstrate arguments-first enforcement")
    return diagnostics


def replay_probe_batches(batches, infer, *, native, evidence=None):
    if native:
        passes = ((infer(batch), infer(batch)) for batch in batches)
    else:
        first_pass = [infer(batch) for batch in batches]
        second_pass = [infer(batch) for batch in batches]
        if evidence is not None:
            evidence["output_sha256"] = [
                digest([row for outputs, _, _ in probe_pass for row in outputs])
                for probe_pass in (first_pass, second_pass)
            ]
        passes = zip(first_pass, second_pass, strict=True)
    for index, ((predicted, seconds, allocation), (replay, _, replay_peak)) in enumerate(passes):
        if predicted != replay:
            raise RuntimeError(
                f"Deterministic preflight replay changed generated tokens or outputs in batch {index + 1}"
            )
        if not native and any("generated_token_ids" not in row for row in predicted):
            raise RuntimeError("Serving replay requires generated token IDs for every output")
        yield predicted, seconds, max(allocation, replay_peak)


def preflight(
    args, root, rows, config, reference_predictions, identity, prompts, infer, load_seconds
):
    native = args.arm in NATIVE_ARMS
    policy = config["phase4"]["completion"]
    count = policy["native_probe_count" if native else "serving_probe_count"]
    sample = stratified(rows, count, config["seed"])
    ids = [r["example_id"] for r in sample]
    indices = {r["example_id"]: i for i, r in enumerate(rows)}
    tokens = [prompts[indices[key]] for key in ids]
    size = identity["settings"]["batch_size"]
    if len({len(p["prompt_token_ids"]) for p in tokens[:size]}) <= 1:
        raise ValueError("Preflight cannot verify mixed-length batches")
    if native:
        verify_batch(infer, tokens[:size])
    batches = [tokens[offset : offset + size] for offset in range(0, len(sample), size)]
    scored, elapsed, peak = [], 0, 0
    replay_evidence = {}
    for index, (predicted, seconds, allocation) in enumerate(
        replay_probe_batches(batches, infer, native=native, evidence=replay_evidence)
    ):
        offset = index * size
        elapsed += seconds
        peak = max(peak, allocation)
        for pred, row in zip(predicted, sample[offset : offset + size], strict=True):
            scored.append(
                {
                    **pred,
                    "example_id": row["example_id"],
                    **score_prediction(pred, row["target"]["calls"], row["tools"]),
                }
            )
    ordering = validate_outputs(
        scored, constrained=identity["mode"] == "constrained", require_observed_order=True
    )
    paired = compare_outputs([reference_predictions[indices[key]] for key in ids], scored, count)
    rates = paired["difference_pp"]
    needs_review = not native and (
        rates["exact_call_accuracy"] < -100 * policy["serving_probe_exact_drop"]
        or rates["schema_validity"] < -100 * policy["serving_probe_schema_drop"]
    )
    result = {
        "status": "REVIEW_REQUIRED" if needs_review else "PASS",
        "scope": "stratified frozen validation compatibility sample",
        "arm": args.arm,
        "identity": identity,
        "python": platform.python_version(),
        "sample_count": count,
        "ids_sha256": digest(ids),
        "deterministic_replay": True,
        "mixed_length_batch": True,
        "native_batch_matches_singles": True if native else None,
        "order_diagnostics": ordering,
        "paired_quality": paired,
        "load_and_setup_seconds": load_seconds,
        "first_pass_generation_seconds": elapsed,
        "estimated_full_generation_seconds": elapsed * len(rows) / count,
        "peak_allocated_bytes": peak,
        "memory_measurement": identity["environment"].get(
            "memory_measurement", "native process torch.cuda.max_memory_allocated, including model"
        ),
    }
    if not native:
        result["replay"] = {
            "protocol": SERVING_REPLAY_PROTOCOL,
            "resolved_cache": identity["environment"]["resolved_cache"],
            "ordered_batch_count": len(batches),
            "source_sha256": serving_replay_source_sha256(),
            **replay_evidence,
        }
        result["quality_reference"] = {
            "run": ARMS[args.arm],
            "prefix_caching": "archived vLLM V1 default enabled",
            "purpose": "quality screening across different cache settings",
            "matched": False,
        }
    path = preflight_path(root, args.arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    print(
        f"{result['status']} {args.arm}: {paired['b1']['rates']['exact_call_accuracy']:.1%} exact, "
        f"estimated {result['estimated_full_generation_seconds'] / 60:.1f} min, "
        f"peak {peak / 2**30:.2f} GiB. Review SHA-256 {checksum(path)}",
        flush=True,
    )


def reviewed_preflight(root, args, identity=None):
    path = preflight_path(root, args.arm)
    if not path.is_file() or not args.review_sha256 or checksum(path) != args.review_sha256:
        raise Pending(f"Review {path} and supply its SHA-256 before starting the full run")
    probe = read_json(path)
    if probe["arm"] != args.arm or (
        identity is not None and not probe_matches_identity(probe, identity)
    ):
        raise ValueError("Preflight used a different full-run identity")
    if args.arm in SERVING_ARMS:
        check_serving_probe_source(probe)
    if probe["status"] == "REVIEW_REQUIRED" and not args.accept_degradation:
        raise Pending(
            "The serving probe degraded. Inspect its quality screening before accepting it"
        )
    if probe["status"] not in {"PASS", "REVIEW_REQUIRED"}:
        raise Pending("The compatibility probe did not pass")
    return {
        "preflight_sha256": args.review_sha256,
        "preflight_status": probe["status"],
        "accepted_degradation": probe["status"] == "REVIEW_REQUIRED",
    }


def check_serving_probe_source(probe):
    replay = probe.get("replay", {})
    hashes = replay.get("output_sha256", [])
    if (
        probe.get("deterministic_replay") is not True
        or replay.get("protocol") != SERVING_REPLAY_PROTOCOL
        or replay.get("resolved_cache", {}).get("enable_prefix_caching") is not False
        or len(hashes) != 2
        or hashes[0] != hashes[1]
        or replay.get("source_sha256") != serving_replay_source_sha256()
    ):
        raise Pending("Run the current ordered serving probe with prefix caching disabled")


def completed(root, arm, rows, plan, config, receipt, reference):
    directory = root / "evaluation" / arm
    manifest = directory / "manifest.json"
    if not manifest.is_file() or read_json(manifest)["status"] != "PASS":
        return None
    identity = read_json(directory / "identity.json")
    verify_reference_identity(reference, identity, arm, receipt, config)
    manifest_record = verify_run(directory, identity)
    predictions, metrics = score_run(directory, identity, rows)
    review = read_json(directory / "review.json")
    probe = preflight_path(root, arm)
    preflight_record = read_json(probe)
    if (
        digest(plan) != identity["plan_sha256"]
        or manifest_record["git"]["commit"] != identity["git_commit"]
        or manifest_record["git"]["dirty"] is not False
        or checksum(probe) != review["preflight_sha256"]
        or preflight_record["arm"] != arm
        or not probe_matches_identity(preflight_record, identity)
        or preflight_record["status"] != review["preflight_status"]
        or preflight_record["status"] not in {"PASS", "REVIEW_REQUIRED"}
        or review["accepted_degradation"] != (preflight_record["status"] == "REVIEW_REQUIRED")
        or metrics != read_json(directory / "metrics.json")
    ):
        raise ValueError(f"Completed run has mismatched review or prediction evidence: {arm}")
    diagnostics = validate_outputs(
        predictions, constrained=identity["mode"] == "constrained", require_observed_order=True
    )
    return identity, predictions, metrics, diagnostics


def execute(args, root, rows, plan, config, receipt, selection):
    reference, predictions = verified_reference(root, args.arm, rows, plan, config)
    if completed(root, args.arm, rows, plan, config, receipt, reference):
        print(f"Verified existing PASS {args.arm}", flush=True)
        return
    probe = preflight_path(root, args.arm)
    if args.stage == "preflight" and probe.is_file():
        saved = read_json(probe)
        if saved["arm"] != args.arm:
            raise ValueError("Saved preflight belongs to a different evaluation arm")
        verify_reference_identity(reference, saved["identity"], args.arm, receipt, config)
        if args.arm in SERVING_ARMS:
            check_serving_probe_source(saved)
        if not probe_revision_compatible(saved, git_state()["commit"]):
            raise Pending("Use the original completion revision to resume this preflight")
        print(f"{saved['status']} {args.arm}. Review SHA-256 {checksum(probe)}")
        return
    if args.stage == "run":
        reviewed_preflight(root, args)
    with ExitStack() as stack:
        identity, prompts, infer, elapsed = generator(
            args, root, rows, plan, config, reference, receipt, selection, stack
        )
        if args.stage == "preflight":
            preflight(args, root, rows, config, predictions, identity, prompts, infer, elapsed)
            return
        directory = root / "evaluation" / args.arm
        review = reviewed_preflight(root, args, identity)
        directory.mkdir(parents=True, exist_ok=True)
        assert_identity(directory / "identity.json", identity)
        assert_identity(directory / "review.json", review)

        def generate(batch):
            outputs, seconds, peak = infer(batch)
            validate_outputs(outputs, constrained=identity["mode"] == "constrained")
            return outputs, seconds, peak

        metrics = run_batches(directory, identity, rows, prompts, generate, progress_every=10)
        completed(root, args.arm, rows, plan, config, receipt, reference)
        print(
            f"Verified {args.arm}: {metrics['overall']['rates']['exact_call_accuracy']:.1%} exact"
        )


def packaging(root, *, full):
    label = "results" if full else "evidence"
    target = root / f"phase4-completion-{label}.zip"
    files = [
        root / name
        for name in (
            RECOVERY,
            SELECTION,
            "comparison.json",
            "native.freeze.txt",
            "serving.freeze.txt",
        )
    ]
    files += sorted((root / "preflight").glob("*/preflight*.json"))
    for path in sorted((root / "evaluation").glob("*/*")):
        if path.is_file() and (
            full or path.name in {"identity.json", "manifest.json", "metrics.json", "review.json"}
        ):
            files.append(path)
    entries = {
        path.relative_to(root).as_posix(): checksum(path) for path in files if path.is_file()
    }
    write_json(root / f"{label}-checksums.json", entries)
    with TemporaryDirectory(dir=root) as tmp:
        with ZipFile(Path(tmp) / target.name, "w", ZIP_DEFLATED) as archive:
            for name in (*entries, f"{label}-checksums.json"):
                archive.write(root / name, name)
        (Path(tmp) / target.name).replace(target)
    print(target)


def report(root, rows, plan, config, receipt):
    result = read_json(root / REFERENCE / "comparison.json")
    original = len(result["comparisons"])
    probes, runs, pending = {}, {}, {}
    for arm in ARMS:
        ref, predictions = verified_reference(root, arm, rows, plan, config)
        probe = preflight_path(root, arm)
        if probe.is_file():
            probes[arm] = {"sha256": checksum(probe), "status": read_json(probe)["status"]}
        record = completed(root, arm, rows, plan, config, receipt, ref)
        if not record:
            if arm in NATIVE_ARMS:
                pending[PAIR_NAMES[arm]] = "Requires a verified full validation run"
            continue
        identity, outputs, metrics, diagnostics = runs[arm] = record
        result["runs"][arm] = {
            "identity": identity,
            "metrics": metrics["overall"],
            "call_subgroups": call_subgroups(outputs),
            "timing": metrics["timing"],
            "peak_allocated_bytes": metrics["peak_allocated_bytes"],
            "schema": NATIVE_CONSTRAINT["schema"]
            if arm in NATIVE_ARMS
            else identity["environment"].get("schema"),
        }
        result["ordering_diagnostics"][arm] = diagnostics
        if arm in NATIVE_ARMS:
            result["comparisons"][PAIR_NAMES[arm]] = {
                "left": ARMS[arm],
                "right": arm,
                **compare_outputs(predictions, outputs, len(rows)),
                "interpretation": "Effect of adding arguments-first grammar to the same native adapter.",
            }
            result["pending"].pop(arm.removesuffix(f"-{ORDER}"), None)
    for arm, control in MATCHED_CONTROLS.items():
        missing = [name for name in (control, arm) if name not in runs]
        if missing:
            pending[PAIR_NAMES[arm]] = (
                "Requires full validation with prefix caching disabled: " + ", ".join(missing)
            )
            continue
        left, right = runs[control], runs[arm]
        serving_pair(left[0], right[0], config)
        result["comparisons"][PAIR_NAMES[arm]] = {
            "left": control,
            "right": arm,
            **compare_outputs(left[1], right[1], len(rows)),
            "interpretation": (
                "Change in the in-flight bitsandbytes serving path with prefix caching disabled "
                "on both arms, including its internal dtype."
            ),
        }
    pair_name = "qlora_native_vs_lora_native_arguments_first"
    if all(arm in runs for arm in NATIVE_ARMS):
        left, right = (runs[arm] for arm in NATIVE_ARMS)
        native_pair(left[0], right[0], receipt["native_overlay"], between_adapters=True)
        result["comparisons"][pair_name] = {
            "left": NATIVE_ARMS[0],
            "right": NATIVE_ARMS[1],
            **compare_outputs(left[1], right[1], len(rows)),
            "interpretation": "Native methods differ in adapter training and base representation.",
        }
    else:
        pending[pair_name] = "Requires both native constrained evaluations"
    result["pending"].update(pending)
    required = [*NATIVE_ARMS, W4_ARMS[0], MATCHED_CONTROLS[W4_ARMS[0]]]
    result["completion"] = {
        "preserved_comparisons": original,
        "archived_comparison_sha256": receipt["canonical_comparison_sha256"],
        "serving_selection_sha256": receipt["selection_sha256"],
        "preflights": probes,
        "required_arms": required,
        "verified_required_gpu_runs": all(arm in runs for arm in required),
        "optional_w4_greedy": W4_ARMS[1] in runs,
        "matched_serving_controls": MATCHED_CONTROLS,
        "archived_serving_quality_references": {arm: ARMS[arm] for arm in W4_ARMS},
        "historical_w4_artifacts": [
            arm
            for arm in LEGACY_W4_REFERENCES
            if (root / "evaluation" / arm).is_dir() or (root / "preflight" / arm).is_dir()
        ],
        "container": {"status": "PENDING", "image_digest": None},
        "formal_phase4_closure": "PENDING",
    }
    write_json(root / "comparison.json", result)
    packaging(root, full=False)
    packaging(root, full=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=project_path, default=project_path("artifacts/phase4/completion")
    )
    stages = parser.add_subparsers(dest="stage", required=True)
    recovery = stages.add_parser("recover")
    for field in ("results", "adapters", "models", "baselines"):
        recovery.add_argument(f"--{field}", type=project_path, required=True)
    recovery.add_argument("--resume", type=project_path)
    for stage in ("preflight", "run"):
        cmd = stages.add_parser(stage)
        cmd.add_argument("--models", type=project_path)
        cmd.add_argument("--adapters", type=project_path)
        cmd.add_argument("--arm", choices=LABELS, required=True)
        if stage == "run":
            cmd.add_argument("--review-sha256")
            cmd.add_argument("--accept-degradation", action="store_true")
    for cmd in (
        recovery,
        stages.choices["preflight"],
        stages.choices["run"],
        stages.add_parser("report"),
    ):
        cmd.add_argument("--validation", type=project_path, required=True)
    stages.add_parser("backup")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    try:
        if args.stage == "backup":
            packaging(root, full=True)
            return 0
        config = phase4_config()
        rows = validation_rows(args.validation, config)
        plan = selection_plan(rows, config)
        if args.stage == "recover":
            recover(args, root, config, rows, plan)
            return 0
        receipt, selection = verified_workspace(root, plan, config)
        if args.stage == "report":
            report(root, rows, plan, config, receipt)
        else:
            args.arm = LABELS[args.arm]
            execute(args, root, rows, plan, config, receipt, selection)
    except Pending as error:
        print(f"PENDING {error}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, BadZipFile) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
