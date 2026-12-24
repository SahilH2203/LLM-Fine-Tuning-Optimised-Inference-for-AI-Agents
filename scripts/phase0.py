import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Thread

from src.config import REVISION, ROOT, load_config, project_path
from src.repro import (
    Pending,
    artifact_checksums,
    event,
    git_state,
    inventory,
    run_id,
    timestamp,
    write_json,
)

TRAINING = ("smoke-lora", "smoke-qlora", "pilot-lora", "pilot-qlora")
SERVING = ("vllm-load", "vllm-generate", "vllm-json", "vllm-bnb")
STAGES = ("inventory", "access", "fixtures", "model-smoke", *TRAINING, *SERVING, "report")
REVISION_KEYS = ("model_revision", "tokenizer_revision", "dataset_revision")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_revisions(path, config):
    record = read(path)
    if record["repositories"] != {key: config["data"][key] for key in ("model", "dataset")}:
        raise ValueError("Revision record points to a different source repository")
    revisions = record["revisions"]
    for key in REVISION_KEYS:
        if not REVISION.fullmatch(revisions[key]) or config["data"][key] not in (
            None,
            revisions[key],
        ):
            raise ValueError(f"Missing or conflicting immutable {key}")
    return {key: revisions[key] for key in REVISION_KEYS}


def execute(spec, directory):
    stage = spec["stage"]
    config = spec["resolved_config"]
    args = spec["inputs"]
    if stage == "inventory":
        return spec["inventory"]
    if stage == "access":
        from src.data.access import resolve_revisions

        revisions = resolve_revisions(config["data"])
        record = {
            "repositories": {key: config["data"][key] for key in ("model", "dataset")},
            "revisions": revisions,
        }
        write_json(directory / "revisions.json", record)
        return record
    if stage == "report":
        from src.evaluation.report import collect_report

        return collect_report([Path(path) for path in args["evidence_runs"]])
    if stage == "fixtures":
        from src.data.fixtures import build_fixtures, fixture_digest
        from src.training.model import tokenizer_for

        tokenizer = tokenizer_for(config)
        payload = build_fixtures(tokenizer, config)
        digest = fixture_digest(payload)
        write_json(directory / "fixtures.json", {"fixtures": payload, "sha256": digest})
        return {
            "fixture_sha256": digest,
            "sequence_length": payload["sequence_length"],
            "mask_check": True,
            "lengths": [
                {key: row[key] for key in ("id", "prompt_tokens", "target_tokens")}
                for row in payload["rows"]
            ],
        }
    if stage == "model-smoke":
        from src.data.fixtures import evaluation_cases
        from src.evaluation.phase0 import generate
        from src.training.model import load_model, single_gpu, tokenizer_for

        torch = single_gpu(config, directory)
        return generate(
            load_model(config, torch), tokenizer_for(config), evaluation_cases()[:1], config, torch
        )
    if stage in TRAINING:
        from src.training.phase0 import train_phase0

        completed = train_phase0(
            config,
            directory,
            stage,
            Path(args["fixtures"]),
            Path(args["resume"]) if args["resume"] else None,
            args["stop_after"],
        )
        return 0 if completed else 4
    from src.serving.phase0 import check_serving

    return check_serving(config, directory, stage)


def worker(directory):
    spec = read(directory / "manifest.json")
    try:
        result = execute(spec, directory)
        if isinstance(result, int):
            return result
        write_json(directory / "result.json", result)
        return 0
    except Pending as error:
        event(directory, "pending", reason=str(error))
        print(error, file=sys.stderr)
        return 3
    except Exception as error:
        if type(error).__name__ == "OutOfMemoryError":
            event(
                directory,
                "oom",
                sequence_length=spec["resolved_config"]["training"]["sequence_length"],
            )
            if spec["stage"] in TRAINING:
                print(
                    "CUDA OOM. For training at 2048, generate shared 1024 fixtures and rerun both "
                    "methods. If LoRA still OOMs, use a larger institute GPU.",
                    file=sys.stderr,
                )
        else:
            event(directory, "error", error_type=type(error).__name__)
        raise


def capture(stream, file, console):
    secret = os.getenv("HF_TOKEN")
    with file.open("w", encoding="utf-8", newline="\n") as output:
        for line in stream:
            if secret:
                line = line.replace(secret, "[redacted]")
            line = re.sub(r"hf_[A-Za-z0-9]{20,}", "[redacted]", line)
            line = re.sub(r"(?i)(bearer\s+)\S+", r"\1[redacted]", line)
            output.write(line)
            output.flush()
            print(line, end="", file=console, flush=True)


def run(args):
    config = load_config(args.config, args.sequence_length)
    paths = {
        key: str(project_path(getattr(args, key))) if getattr(args, key) else None
        for key in ("revisions", "fixtures", "resume")
    }
    stage = args.stage
    if stage in TRAINING and not args.fixtures:
        raise ValueError("--fixtures is required for training stages")
    if stage not in TRAINING and (args.fixtures or args.resume or args.stop_after is not None):
        raise ValueError("Fixture and checkpoint arguments apply to training stages")
    if bool(args.evidence_run) != (stage == "report"):
        raise ValueError("The report stage requires one or more --evidence-run paths")
    if args.image_id and (
        stage not in SERVING or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id)
    ):
        raise ValueError("--image-id requires a serving stage and an inspected Docker image ID")
    revisions = {key: config["data"][key] for key in REVISION_KEYS}
    if paths["revisions"]:
        revisions = pinned_revisions(Path(paths["revisions"]), config)
    output = project_path(args.output or config["paths"]["artifacts"])
    env = os.environ.copy()
    env.update(
        PYTHONHASHSEED=str(config["seed"]), PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false"
    )
    if stage in (*TRAINING, *SERVING, "model-smoke"):
        visible = args.gpu if args.gpu is not None else env.get("CUDA_VISIBLE_DEVICES", "0")
        if not re.fullmatch(r"\d+|GPU-[0-9a-fA-F-]+", visible):
            raise ValueError("Select exactly one GPU using --gpu INDEX or a GPU UUID")
        env["CUDA_VISIBLE_DEVICES"] = visible
    git = git_state()
    directory = output / run_id(stage)
    directory.mkdir(parents=True)
    hardware = inventory(directory)
    hardware["cuda_visible_devices"] = env.get("CUDA_VISIBLE_DEVICES")
    config.update(
        revisions=revisions, runtime_packages=hardware["packages"], git_commit=git["commit"]
    )
    config["data"].update(revisions)
    config["paths"]["artifacts"] = str(output)
    if args.resume:
        parent = Path(paths["resume"]).parent.parent.name
    else:
        parent = args.parent_run_id
        source = paths["fixtures"] or paths["revisions"]
        if not parent and source:
            source_manifest = Path(source).parent / "manifest.json"
            if source_manifest.is_file():
                parent = read(source_manifest)["run_id"]
    manifest = {
        "run_id": directory.name,
        "timestamp": timestamp(),
        "git": git,
        "stage": stage,
        "parent_run_id": parent,
        "resolved_config": config,
        "seed": config["seed"],
        "revisions": revisions.copy(),
        "inventory": hardware,
        "cuda": None,
        "container_image_id": args.image_id,
        "inputs": {
            **paths,
            "stop_after": args.stop_after,
            "evidence_runs": [str(project_path(path)) for path in args.evidence_run],
        },
        "status": "RUNNING",
        "artifact_checksums": {},
    }
    write_json(directory / "manifest.json", manifest)
    print(f"Run directory {directory}", flush=True)
    event(directory, "started", stage=stage)
    code = 1
    try:
        if stage not in ("inventory", "access", "report") and not all(revisions.values()):
            event(
                directory, "pending", reason="Run access and supply its immutable revisions.json."
            )
            (directory / "stdout.log").touch()
            message = "Run access and supply its immutable revisions.json.\n"
            (directory / "stderr.log").write_text(message, encoding="utf-8")
            print(message, end="", file=sys.stderr)
            code = 3
        else:
            with subprocess.Popen(
                [sys.executable, "-m", "scripts.phase0", "--worker", str(directory)],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            ) as process:
                threads = [
                    Thread(target=capture, args=(stream, directory / name, console), daemon=True)
                    for stream, name, console in (
                        (process.stdout, "stdout.log", sys.stdout),
                        (process.stderr, "stderr.log", sys.stderr),
                    )
                ]
                for thread in threads:
                    thread.start()
                try:
                    code = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait(timeout=30)
                    code = 130
                finally:
                    for thread in threads:
                        thread.join()
    finally:
        status = {0: "PASS", 3: "PENDING", 4: "PARTIAL", 130: "INTERRUPTED"}.get(code, "FAIL")
        if stage == "access" and code == 0:
            manifest["revisions"] = read(directory / "revisions.json")["revisions"]
            config["revisions"] = manifest["revisions"]
            config["data"].update(manifest["revisions"])
        if (directory / "cuda.json").exists():
            manifest["cuda"] = read(directory / "cuda.json")
        event(directory, "finished", status=status)
        manifest.update(
            status=status,
            exit_code=code,
            finished_at=timestamp(),
            artifact_checksums=artifact_checksums(directory),
        )
        write_json(directory / "manifest.json", manifest)
        print(f"{status} {directory}")
    return code


def main():
    if sys.version_info[:2] != (3, 11):
        sys.exit("Phase 0 requires Python 3.11.")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return worker(Path(sys.argv[2]))
    parser = argparse.ArgumentParser(description="Run an independently selectable Phase 0 stage.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", default="configs/phase0.yaml")
    parser.add_argument("--output", help="Run output root")
    parser.add_argument("--gpu", help="Physical GPU index or UUID to expose")
    parser.add_argument("--revisions", help="Immutable revisions.json from the access stage")
    parser.add_argument("--fixtures", help="fixtures.json from the fixtures stage")
    parser.add_argument("--sequence-length", type=int, choices=(1024, 2048))
    parser.add_argument("--resume", help="Trusted previous run's checkpoint directory")
    parser.add_argument("--stop-after", type=int, help="Save and exit at this optimizer step")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--image-id", help="Inspected local Docker image ID for serving evidence")
    parser.add_argument(
        "--evidence-run", action="append", default=[], help="Run directory to report"
    )
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
