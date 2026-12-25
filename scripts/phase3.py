import argparse
import csv
import os
import shutil
import subprocess
import sys
from zipfile import BadZipFile

from src.config import ROOT, project_path
from src.data.audit import archive
from src.data.dedup import digest
from src.repro import Pending, checksum, event, git_state, inventory, timestamp, write_json
from src.training.data import prepare, training_config, transfer
from src.training.model import load_model, single_gpu, tokenizer_for
from src.training.phase3 import adapter_digest, checkpoint, read, train

PINNED = {
    "torch": "2.7.1+cu126",
    "transformers": "4.55.4",
    "peft": "0.17.1",
    "trl": "0.22.2",
    "bitsandbytes": "0.47.0",
    "accelerate": "1.10.1",
    "datasets": "4.0.0",
    "huggingface-hub": "0.34.4",
    "PyYAML": "6.0.2",
}


def environment(config, run):
    packages = inventory(run)
    if sys.version_info[:2] != (3, 11) or any(
        packages["packages"][key] != value for key, value in PINNED.items()
    ):
        raise Pending("Use Python 3.11 and the verified requirements/training.txt environment")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    freeze = sorted(
        subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze", "--all"],
            text=True,
        ).splitlines(),
        key=str.casefold,
    )
    if any("==" not in line or "://" in line for line in freeze):
        raise ValueError("Training environment must use versioned dependencies for a safe freeze")
    (run / "training.freeze.txt").write_text("\n".join(freeze) + "\n", encoding="utf-8")
    git = git_state()
    files = [*ROOT.glob("src/**/*.py"), ROOT / "scripts/phase3.py"]
    identity = {
        "git_commit": git["commit"],
        "python": packages["python"],
        "freeze_sha256": digest(freeze),
        "gpu": packages["gpus"][:1],
        "code_sha256": digest(
            {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in files}
        ),
    }
    write_json(
        run / "manifest.json",
        {
            "timestamp": timestamp(),
            "git": git,
            "inventory": packages,
            "runtime": identity,
            "config": config,
            "directory": run.name,
        },
    )
    return identity


def verify(config, path, output):
    from peft import PeftModel

    state = checkpoint(path)
    saved = state["identity"]
    if saved["data"]["revisions"] != config["revisions"] or saved["training"] != config["training"]:
        raise ValueError("Checkpoint revision or configuration differs")
    output.mkdir(parents=True, exist_ok=False)
    torch = single_gpu(config, output)
    model = PeftModel.from_pretrained(load_model(config, torch, saved["method"]), path)
    actual = adapter_digest(model)
    if actual != state["adapter_sha256"]:
        raise RuntimeError("Independent adapter reload differs from trainer weights")
    write_json(
        output / "adapter_reload.json",
        {
            "status": "PASS",
            "method": saved["method"],
            "step": state["step"],
            "adapter_sha256": actual,
            "checkpoint_integrity": "PASS",
        },
    )


def summarize(path, output):
    state = checkpoint(path)
    steps = state["steps"]
    seconds = sum(row["seconds"] for row in steps)
    result = {
        **state,
        "training_seconds": seconds,
        "training_token_loss": sum(row["loss"] * row["supervised_tokens"] for row in steps)
        / sum(row["supervised_tokens"] for row in steps),
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in steps),
        "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in steps),
        "peak_device_used_bytes": max(row["device_used_bytes"] for row in steps),
        "seconds_per_step": seconds / len(steps),
    }
    write_json(output / "training_summary.json", result)
    columns = ("step", "epoch", "loss", "learning_rate", "clipped_gradient_norm", "seconds")
    with (output / "training_curves.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(steps)
    return result


def export(path, output, cpu, reload_evidence):
    state = summarize(path, output)
    method = state["identity"]["method"]
    checks = read(cpu).get("checks", {})
    if any(
        checks.get(key, {}).get("status") != "PASS"
        for key in ("pytest", "ruff_lint", "ruff_format", "pip_check")
    ):
        raise ValueError("Export requires a passing CPU verification summary")
    reload = read(reload_evidence)
    if (reload["status"], reload["adapter_sha256"], reload["method"], reload["step"]) != (
        "PASS",
        state["adapter_sha256"],
        method,
        state["step"],
    ):
        raise ValueError("Adapter reload evidence does not match this checkpoint")
    run = path.parent.parent
    files = ["training_summary.json", "training_curves.csv"]
    for name in ("manifest.json", "cuda.json", "training.freeze.txt", "result.json"):
        shutil.copyfile(run / name, output / name)
        files.append(name)
    for name, source in (("cpu_checks.json", cpu), ("adapter_reload.json", reload_evidence)):
        shutil.copyfile(source, output / name)
        files.append(name)
    inventory_rows = {save["step"]: save["components_sha256"] for save in state.get("saves", [])}
    for entry in sorted(path.parent.glob("checkpoint-*")):
        if (entry / "phase3_checksums.json").is_file():
            state = checkpoint(entry)
            inventory_rows[state["step"]] = read(entry / "phase3_checksums.json")
    write_json(
        output / "checkpoint_inventory.json",
        [{"step": step, "files": files} for step, files in sorted(inventory_rows.items())],
    )
    files.append("checkpoint_inventory.json")
    write_json(
        output / "evidence_checksums.json", {name: checksum(output / name) for name in files}
    )
    archive(output, f"phase3_{method}_evidence.zip", [*files, "evidence_checksums.json"])


def compare(lora, qlora, output):
    summaries = [
        summarize(path, output / method) for path, method in ((lora, "lora"), (qlora, "qlora"))
    ]
    left, right = summaries
    for row, method in zip(summaries, ("lora", "qlora"), strict=True):
        identity = row["identity"]
        if (
            identity["method"] != method
            or identity["execution"] != "full"
            or row["step"] != identity["experiment"]["optimizer_steps"]
            or [item["step"] for item in row["validation"]] != [625, 1250]
        ):
            raise ValueError("Compare requires completed full runs and both epoch validations")
    if (
        {k: v for k, v in left["identity"].items() if k != "method"}
        != {k: v for k, v in right["identity"].items() if k != "method"}
        or left["initial_adapter_sha256"] != right["initial_adapter_sha256"]
        or left["counts"]["trainable"] != right["counts"]["trainable"]
    ):
        raise ValueError("Experiment identities differ beyond adapter method")
    fields = ("step", "learning_rate", "examples", "input_tokens", "supervised_tokens")
    if [[row[key] for key in fields] for row in left["steps"]] != [
        [row[key] for key in fields] for row in right["steps"]
    ]:
        raise ValueError("Observed schedules or token counts differ")
    write_json(
        output / "matched_resources.json",
        {
            row["identity"]["method"]: {
                key: row[key]
                for key in (
                    "training_seconds",
                    "seconds_per_step",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                    "peak_device_used_bytes",
                )
            }
            for row in summaries
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Matched Phase 3 supervised fine-tuning")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("verify-data", "prepare"):
        command = stages.add_parser(stage)
        command.add_argument("--input", required=True)
        if stage == "prepare":
            command.add_argument("--output", required=True)
            command.add_argument("--offline", action="store_true")
    for stage in ("preflight", "train", "resume"):
        command = stages.add_parser(stage)
        command.add_argument("--method", required=True, choices=("lora", "qlora"))
        command.add_argument("--prepared", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--stop-after", type=int)
        if stage == "resume":
            command.add_argument("--checkpoint", required=True)
            command.add_argument("--preflight", action="store_true")
    for stage in ("verify-adapter", "summarize", "export"):
        command = stages.add_parser(stage)
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--output", required=True)
        if stage == "export":
            command.add_argument("--cpu-checks", required=True)
            command.add_argument("--reload-evidence", required=True)
    command = stages.add_parser("compare")
    command.add_argument("--lora", required=True)
    command.add_argument("--qlora", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args()
    config = training_config()
    if hasattr(args, "output"):
        output = project_path(args.output)
    if hasattr(args, "checkpoint"):
        path = project_path(args.checkpoint)
    try:
        if args.stage == "verify-data":
            print(
                {
                    name: len(rows)
                    for name, rows in transfer(project_path(args.input), config).items()
                }
            )
        elif args.stage == "prepare":
            prepare(
                project_path(args.input),
                output,
                config,
                tokenizer_for(
                    config,
                    local_files_only=args.offline,
                ),
            )
        elif args.stage in ("train", "resume", "preflight"):
            # Set device visibility before any CUDA library is imported.
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            output.mkdir(parents=True, exist_ok=False)
            runtime = environment(config, output)
            try:
                train(
                    config,
                    output,
                    project_path(args.prepared),
                    args.method,
                    "preflight"
                    if args.stage == "preflight" or getattr(args, "preflight", False)
                    else "full",
                    runtime,
                    getattr(args, "stop_after", None),
                    path if args.stage == "resume" else None,
                )
            except Exception as error:
                oom = (
                    type(error).__name__ == "OutOfMemoryError"
                    or "cuda out of memory" in str(error).lower()
                )
                event(output, "training_failed", error=type(error).__name__, cuda_oom=oom)
                raise
        elif args.stage == "verify-adapter":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            verify(config, path, output)
        elif args.stage == "compare":
            for name in ("lora", "qlora"):
                (output / name).mkdir(parents=True, exist_ok=True)
            compare(project_path(args.lora), project_path(args.qlora), output)
        else:
            output.mkdir(parents=True, exist_ok=True)
            if args.stage == "summarize":
                summarize(path, output)
            else:
                export(
                    path, output, project_path(args.cpu_checks), project_path(args.reload_evidence)
                )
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
