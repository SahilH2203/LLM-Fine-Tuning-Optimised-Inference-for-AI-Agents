import shutil
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from src.data.dedup import digest
from src.evaluation.baseline import read_json
from src.evaluation.completion import (
    ARMS,
    LEGACY_W4_REFERENCES,
    NATIVE_ARMS,
    ORDER,
    W4_ARMS,
    overlay_lines,
)
from src.export.artifacts import METHODS, Bundle, BundleCheck, safe_name, sibling
from src.export.runtime import EXPORT_LEDGER, standalone_integrity
from src.repro import checksum
from src.serving.quantized import BNB_FORMAT, BNB_OPTIONS

SELECTION = "serving-selection.json"
RECOVERY = "recovery.json"
REFERENCE = "reference"


def copy_member(bundle, name, target, expected=None):
    if target.exists():
        if checksum(target) != (expected or bundle.hash(name)):
            raise ValueError(f"Conflicting evidence at {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        temporary = Path(tmp) / target.name
        with bundle.open(name) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        if expected and checksum(temporary) != expected:
            raise ValueError(f"Checksum mismatch restoring {target.name}")
        temporary.replace(target)


def archive_reference(source, target, config):
    with ExitStack() as stack:
        bundle = Bundle(source, stack)
        expected = config["phase4"]["completion"]["comparison_sha256"]
        matches = [
            name
            for name in bundle.names
            if PurePosixPath(name).name == "comparison.json"
            and sibling(name, "winners.json") in bundle.names
            and bundle.hash(name) == expected
        ]
        if len(matches) != 1:
            raise ValueError("Attach the original audited phase4-schema-order-v1 results")
        anchor = matches[0]
        parent = PurePosixPath(anchor).parent
        for name in sorted(bundle.names):
            path = PurePosixPath(name)
            if not path.is_relative_to(parent):
                continue
            relative = path.relative_to(parent)
            if relative.parts[0] in ("selection", "evaluation", "evidence") or relative.name in {
                "comparison.json",
                "selection-plan.json",
                "winners.json",
                "schema-orders.json",
            }:
                copy_member(bundle, name, target / relative.as_posix())
        # Some Kaggle archives include the original preflight alongside the results root.
        for name in sorted(bundle.names):
            parent_name = PurePosixPath(name).parent.name
            if parent_name == "preflight-switching" or name.endswith("/preflight-review.json"):
                relative = (
                    f"preflight-switching/{PurePosixPath(name).name}"
                    if (parent_name == "preflight-switching")
                    else "preflight-review.json"
                )
                copy_member(bundle, name, target / relative)
    return expected


def restore_baselines(source, target, rows, config):
    from scripts.phase4 import phase2_snapshot

    with ExitStack() as stack:
        bundle = Bundle(source, stack)
        for mode in ("B0", "B1"):
            folder = f"full-{mode}"
            suffix = f"{folder}/manifest.json"
            anchors = sorted(n for n in bundle.names if n == suffix or n.endswith(f"/{suffix}"))
            if not anchors:
                raise ValueError(f"Missing Phase 2 baseline {folder}")
            anchor = min(anchors, key=lambda n: (f"phase2-runs/{folder}" not in n, len(n), n))
            manifest = bundle.json(anchor)
            hashes = manifest["artifact_checksums"]
            for name in sorted(hashes):
                source_name = sibling(anchor, safe_name(name))
                copy_member(bundle, source_name, target / folder / name, hashes[name])
            copy_member(bundle, anchor, target / folder / "manifest.json")
            phase2_snapshot(target / folder, rows, config)


def model_members(bundle, method):
    suffix = f"{method}/{EXPORT_LEDGER}"
    matches = sorted(n for n in bundle.names if n == suffix or n.endswith(f"/{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"Expected a single standalone {method} export directory")
    anchor = matches[0]
    hashes = bundle.json(anchor)
    members = {sibling(anchor, k) for k in hashes} | {anchor}
    if {
        n for n in bundle.names if n.startswith(str(PurePosixPath(anchor).parent) + "/")
    } != members:
        raise ValueError(f"Unexpected files in the {method} export")
    return anchor, hashes


def export_lineage(bundle, method, candidate, winners, transfer, reference, config):
    anchor, hashes = model_members(bundle, method)
    bundle.verify(anchor, hashes)
    provenance = bundle.json(sibling(anchor, "export_provenance.json"))
    model = bundle.json(sibling(anchor, "config.json"))
    expected = {**transfer["candidates"][candidate], "winner_manifest_sha256": digest(winners)}
    source = {**expected, "export_sha256": digest(hashes)}
    if (
        provenance["candidate"] != candidate
        or provenance["source"] != expected
        or provenance["revisions"] != config["revisions"]
        or provenance["model"] != config["data"]["model"]
        or provenance["base_representation"] != "original-unquantized-fp16"
        or provenance["merge_dtype"] != "float16"
        or provenance["stop_token_ids"] != [151643, 151645]
        or model.get("quantization_config")
        or model.get("peft_type")
        or provenance["prompt_ids_sha256"] != reference["settings"]["prompts_sha256"]
        or source != reference["source"]
    ):
        raise ValueError(f"Export does not match the audited {method} winner lineage")
    return {"source": source, "provenance": provenance, "files": hashes}


def selection_manifest(root, models, transfer, rows, plan, config, archived):
    from src.evaluation.selection import finalize_selection

    reference = root / REFERENCE
    winners = finalize_selection(reference / "selection", rows, plan, transfer, config)
    if winners != read_json(reference / "winners.json"):
        raise ValueError("Restored winners differ from the verified checkpoint rankings")
    with ExitStack() as stack:
        bundle = Bundle(models, stack)
        verified = {
            method: export_lineage(
                bundle,
                method,
                winners["methods"][method]["winner"],
                winners,
                transfer,
                archived["runs"][f"{method}-merged-vllm-greedy"]["identity"],
                config,
            )
            for method in METHODS
        }
    selected = verified["qlora"]
    if selected["provenance"]["candidate"] != "qlora-0800":
        raise ValueError("The requested engineering selection is QLoRA checkpoint 800")
    counts = {}
    for method in METHODS:
        greedy, structured = (
            archived["runs"][f"{method}-merged-vllm-{suffix}"]["metrics"]["numerators"]
            for suffix in ("greedy", "constrained-arguments-first")
        )
        counts[method] = {
            "greedy_exact": greedy["exact_call_accuracy"],
            "arguments_first_exact": structured["exact_call_accuracy"],
            "arguments_first_schema_valid": structured["schema_validity"],
        }
    return {
        "protocol": "phase4-completion-v1",
        "selection_type": "post-validation engineering selection",
        "quality_superiority_established": False,
        "rationale": [
            "Both FP16 exports tied in greedy validation.",
            "The selected export had slightly higher structured schema validity on validation.",
            "The selected adapter required less peak VRAM during matched training.",
        ],
        "validation_count": len(rows),
        "validation_counts": counts,
        "training_peak_allocated_bytes": {
            method: transfer["comparison"]["resources"][method]["peak_allocated_bytes"]
            for method in METHODS
        },
        "archived_comparison_sha256": config["phase4"]["completion"]["comparison_sha256"],
        "native_default_schema_order": ORDER,
        "w_fp": {
            "candidate": selected["provenance"]["candidate"],
            "export_sha256": selected["source"]["export_sha256"],
            "default_structured_schema_order": ORDER,
            "structured_reference": ARMS[W4_ARMS[0]],
            "greedy_reference": ARMS[W4_ARMS[1]],
            "generation": archived["runs"][ARMS[W4_ARMS[0]]]["identity"]["settings"],
        },
        "w_4": {
            **BNB_FORMAT,
            "options": BNB_OPTIONS,
            "source_export_sha256": selected["source"]["export_sha256"],
            "serialized_quantized_artifact": False,
            "container": {"status": "PENDING", "image_digest": None},
        },
        "retained_exports": verified,
    }


def selected_model(models, root, config, selection):
    selected = selection["retained_exports"]["qlora"]
    with ExitStack() as stack:
        bundle = Bundle(models, stack)
        anchor, hashes = model_members(bundle, "qlora")
        if hashes != selected["files"]:
            raise ValueError("Supplied W-FP export differs from the recovered selection")
        if models.is_dir():
            directory = (models / anchor).parent
        else:
            directory = root / "input-cache" / selected["source"]["export_sha256"] / "qlora"
            for name, expected in sorted(hashes.items()):
                copy_member(bundle, sibling(anchor, name), directory / name, expected)
            copy_member(bundle, anchor, directory / EXPORT_LEDGER)
    provenance, fingerprint = standalone_integrity(directory, config["revisions"])
    if fingerprint != selected["source"]["export_sha256"] or provenance != selected["provenance"]:
        raise ValueError("W-4 source export provenance differs")
    return directory, provenance


def recover(args, root, config, rows, plan):
    from types import SimpleNamespace

    from scripts.phase4 import comparison
    from src.evaluation.baseline import assert_identity

    reference = root / REFERENCE
    baseline = root / "phase2"
    comparison_sha = archive_reference(args.results, reference, config)
    restore_baselines(args.baselines, baseline, rows, config)
    archived = read_json(reference / "comparison.json")
    if (
        len(archived["runs"]) != 18
        or len(archived["comparisons"]) != 29
        or comparison(SimpleNamespace(baseline=str(baseline)), reference, rows, plan, config)
        != archived
    ):
        raise ValueError("Recovered Phase 4 comparison differs from the 29 audited comparisons")
    with BundleCheck(args.adapters, config["phase4"], config["revisions"]) as adapters:
        selected = selection_manifest(
            root, args.models, adapters.manifest, rows, plan, config, archived
        )
        transfer_sha = digest(adapters.manifest)
    if (
        len(
            {
                archived["runs"][ARMS[name]]["identity"]["environment"]["environment_sha256"]
                for name in NATIVE_ARMS
            }
        )
        != 1
    ):
        raise ValueError("The native greedy controls have different dependency locks")
    serving = archived["runs"][ARMS[W4_ARMS[0]]]["identity"]["environment"]["package_freeze"]
    training = archived["runs"][ARMS[NATIVE_ARMS[0]]]["identity"]["environment"]["package_freeze"]
    overlay = overlay_lines(serving)
    if {x.split("==")[0] for x in training} & {x.split("==")[0] for x in overlay}:
        raise ValueError("Native overlay would replace an audited dependency")
    locks = {
        "native": sorted([*training, *overlay], key=str.casefold),
        "serving": serving,
    }
    for profile, freeze in locks.items():
        (root / f"{profile}.freeze.txt").write_text("\n".join(freeze) + "\n", encoding="utf-8")
    assert_identity(root / SELECTION, selected)
    assert_identity(
        root / RECOVERY,
        {
            "canonical_comparison_sha256": comparison_sha,
            "selection_sha256": digest(selected),
            "plan_sha256": digest(plan),
            "transfer_sha256": transfer_sha,
            "native_overlay": overlay,
            "locks_sha256": {k: digest(v) for k, v in locks.items()},
        },
    )
    if args.resume:
        restore_completion(args.resume, root)
    print(
        "Verified 26 checkpoints, 16 Phase 4 runs, two Phase 2 baselines and 29 paired comparisons."
    )


def restore_completion(source, root):
    with ExitStack() as stack:
        bundle = Bundle(source, stack)
        marker = bundle.locate(RECOVERY)
        if bundle.json(marker) != read_json(root / RECOVERY):
            raise ValueError("Resume source uses different frozen completion inputs")
        anchor = PurePosixPath(marker).parent
        hash_member = sibling(marker, "results-checksums.json")
        hashes = bundle.json(hash_member) if hash_member in bundle.names else None
        for name in sorted(bundle.names):
            path = PurePosixPath(name)
            if not path.is_relative_to(anchor):
                continue
            relative = path.relative_to(anchor)
            if len(relative.parts) >= 3 and relative.parts[0] in {"preflight", "evaluation"}:
                if relative.parts[1] not in ARMS.keys() | LEGACY_W4_REFERENCES.keys():
                    raise ValueError(f"Unexpected completion arm {relative.parts[1]}")
                local = relative.as_posix()
                copy_member(
                    bundle, name, root / local, hashes[local] if hashes is not None else None
                )
