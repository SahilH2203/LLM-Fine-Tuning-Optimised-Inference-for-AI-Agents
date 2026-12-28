import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Thread
from xml.etree import ElementTree

from scripts.phase0 import SERVING, capture
from src.config import ROOT, project_path
from src.data.audit import archive
from src.data.dedup import digest
from src.evaluation.baseline import generation_run, read_json, summarize_predictions
from src.evaluation.metrics import paired_comparison, report
from src.evaluation.scoring import ENVELOPE_SCHEMA
from src.evaluation.validation import (
    baseline_config,
    load_validation,
    prepare_prompts,
    select_rows,
    validation_archive,
)
from src.repro import (
    Pending,
    artifact_checksums,
    checksum,
    git_state,
    inventory,
    run_id,
    timestamp,
    write_json,
)
from src.serving.offline import (
    engine_options,
    generate_batch,
    load_engine,
    sampling_options,
    sampling_params,
)

PINNED = {
    "torch": "2.8.0+cu128",
    "vllm": "0.10.2",
    "transformers": "4.55.4",
    "bitsandbytes": "0.47.0",
}
PHASE1_COMMIT = "2c80fe078048a18b78e2aa26c5c2cf4fd0db794d"


def package_freeze():
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if result.returncode:
        raise Pending(
            "pip check failed in this interpreter. Rebuild the isolated serving environment."
        )
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    if any("==" not in line for line in freeze.splitlines()):
        raise Pending(
            "Use a wheel-only environment so the package freeze contains portable version pins."
        )
    return result.stdout, sorted(freeze.splitlines(), key=str.casefold)


def process_environment(directory, *, gpu=False):
    if gpu:
        from src.training.model import single_gpu

        if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
            raise Pending("Start with only physical GPU 0 exposed before importing CUDA libraries.")
        single_gpu({"seed": 42}, directory)
    hardware = inventory(directory)
    write_json(directory / "inventory.json", hardware)
    if gpu:
        mismatches = [
            name for name, expected in PINNED.items() if hardware["packages"][name] != expected
        ]
        if mismatches:
            raise Pending(
                f"Serving pins differ for {', '.join(mismatches)}. Rebuild from requirements/serving.txt."
            )
    verification, freeze = package_freeze()
    (directory / "pip-check.txt").write_text(verification, encoding="utf-8")
    recorded = directory / ("serving.freeze.txt" if gpu else "cpu.freeze.txt")
    freeze_text = "\n".join(freeze) + "\n"
    if recorded.exists() and recorded.read_text(encoding="utf-8") != freeze_text:
        raise Pending("Serving environment changed. Restore the recorded freeze or use a new run.")
    recorded.write_text(freeze_text, encoding="utf-8")
    return hardware, freeze


def validate(args, config):
    from src.training.model import tokenizer_for

    directory = project_path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    rows = load_validation(args.archive, config)
    tokenizer = tokenizer_for(config, local_files_only=args.offline)
    prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
    if args.validation_zip:
        validation_archive(args.archive, args.validation_zip, config)
    write_json(
        directory / "revisions.json",
        {
            "repositories": {key: config["data"][key] for key in ("dataset", "model")},
            "revisions": config["revisions"],
        },
    )
    write_json(
        directory / "validation.json",
        {
            "status": "PASS",
            "selection_count": len(rows),
            "validation_sha256": config["validation_sha256"],
            "revisions": config["revisions"],
            "prompt_version": config["prompt_version"],
            "prompt_ids_sha256": digest(prompts),
            "phase1_verified_commit": PHASE1_COMMIT,
        },
    )
    print(f"Verified {len(rows)} frozen native validation prompts")


def gpu_identity(directory, hardware):
    cuda = read_json(directory / "cuda.json")
    drivers = sorted({gpu["driver"] for gpu in hardware["gpus"]})
    return {
        "cuda": cuda,
        "drivers": drivers,
        "python": hardware["python"],
        "engine_env": {
            key: os.getenv(key)
            for key in ("VLLM_USE_V1", "VLLM_ATTENTION_BACKEND", "VLLM_WORKER_MULTIPROC_METHOD")
        },
    }


def check_compatibility(directory, mode, config, hardware, identity):
    stage = "vllm-generate" if mode == "B0" else "vllm-json"
    manifest = read_json(directory / "manifest.json")
    result = read_json(directory / "result.json")
    gpu = gpu_identity(directory, manifest["inventory"])
    if (
        manifest["stage"] != stage
        or manifest["status"] != "PASS"
        or manifest["revisions"] != config["revisions"]
        or not result["engine_loaded"]
        or result.get("completion_tokens", 0) <= 0
        or result["options"] != engine_options(config, backend=config["structured_backend"])
        or manifest["artifact_checksums"]["result.json"] != checksum(directory / "result.json")
        or manifest["artifact_checksums"]["cuda.json"] != checksum(directory / "cuda.json")
        or gpu["cuda"] != identity["cuda"]
        or gpu["drivers"] != identity["drivers"]
        or manifest["inventory"]["python"] != hardware["python"]
        or any(
            manifest["inventory"]["packages"][key] != hardware["packages"][key] for key in PINNED
        )
        or (
            mode == "B1"
            and (
                not result.get("json_schema_valid")
                or not result.get("nested_grammar_check")
                or result.get("schema") != ENVELOPE_SCHEMA
                or result.get("structured_backend") != config["structured_backend"]
            )
        )
    ):
        raise Pending(
            f"Run the matching {stage} compatibility stage in this serving environment first."
        )
    return manifest["run_id"], result["engine_class"]


def code_fingerprint():
    files = [*ROOT.glob("src/**/*.py"), ROOT / "scripts/phase2.py"]
    # Text mode normalizes checkout line endings for CPU scoring on Windows.
    return digest(
        {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in files}
    )


def generation_worker(args, config):
    from src.training.model import tokenizer_for

    directory = project_path(args.run)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    environment = directory / run_id("environment")
    environment.mkdir()
    hardware, freeze = process_environment(environment, gpu=True)
    gpu = gpu_identity(environment, hardware)
    compat_run, engine_class = check_compatibility(
        project_path(args.compat), args.mode, config, hardware, gpu
    )
    rows = select_rows(load_validation(args.archive, config), args.scope, config)
    tokenizer = tokenizer_for(config)
    prompts = prepare_prompts(rows, tokenizer, config, verify_training_prefix=True)
    settings = {
        "protocol": config["protocol"],
        "phase1_verified_commit": PHASE1_COMMIT,
        "model": config["data"]["model"],
        "revisions": config["revisions"],
        "prompt_version": config["prompt_version"],
        "validation_sha256": config["validation_sha256"],
        "prompt_ids_sha256": digest(prompts),
        "ordered_ids_sha256": digest([row["example_id"] for row in rows]),
        "limits": config["limits"],
        "batch_size": config["batch_size"],
        "engine_class": engine_class,
        "engine_options": engine_options(config, backend=config["structured_backend"]),
        "sampling": sampling_options(config, tokenizer),
        "hardware": gpu,
        "environment_sha256": digest(freeze),
        "code_sha256": code_fingerprint(),
        "git_commit": git_state()["commit"],
    }
    backend = config["structured_backend"] if args.mode == "B1" else None
    identity = {
        "run_id": directory.name,
        "mode": args.mode,
        "scope": args.scope,
        "settings": settings,
        "structured_backend": backend,
        "structured_schema": ENVELOPE_SCHEMA if backend else None,
    }
    from src.evaluation.baseline import assert_identity

    assert_identity(directory / "identity.json", identity)
    for name in ("inventory.json", "cuda.json", "pip-check.txt", "serving.freeze.txt"):
        shutil.copyfile(environment / name, directory / name)
    engine = None

    def infer(batch):
        nonlocal engine
        params = sampling_params(settings["sampling"], backend)
        return generate_batch(engine, batch, params)

    from src.evaluation.baseline import existing_batches

    ids = [row["example_id"] for row in rows]
    done = sum(
        len(batch["predictions"])
        for batch in existing_batches(
            directory,
            ids,
            settings["batch_size"],
            digest(identity),
        )
    )
    manifest = {
        "run_id": directory.name,
        "identity": identity,
        "parent_run_id": compat_run,
        "timestamp": timestamp(),
        "git": git_state(),
        "status": "RUNNING",
        "inventory": hardware,
    }
    write_json(directory / "manifest.json", manifest)
    try:
        if done < len(rows):
            engine = load_engine(config, settings["engine_options"])
            if type(engine.llm_engine).__module__ != engine_class:
                raise RuntimeError("Effective vLLM engine differs from the compatibility check")
            engine_config = engine.llm_engine.vllm_config
            if engine_config.decoding_config.backend != config["structured_backend"]:
                raise RuntimeError("vLLM resolved an unexpected structured decoding backend")
            if engine_config.model_config.quantization is not None:
                raise RuntimeError("Baseline unexpectedly activated quantization")
        generation_run(directory, identity, rows, prompts, infer)
        score_run(directory, args.archive, config)
    except BaseException:
        manifest["status"] = "PARTIAL"
        write_json(directory / "manifest.json", manifest)
        raise


def launch(args):
    directory = project_path(
        args.run or (Path("artifacts/phase2") / run_id(f"{args.scope}-{args.mode}"))
    )
    directory.mkdir(parents=True, exist_ok=True)
    attempt = run_id("attempt")
    attempt_record = directory / f"{attempt}.json"
    write_json(
        attempt_record,
        {"timestamp": timestamp(), "mode": args.mode, "scope": args.scope, "status": "RUNNING"},
    )
    print(f"Run directory {directory}", flush=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        PYTHONIOENCODING="utf-8",
        PYTHONHASHSEED="42",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    command = [
        sys.executable,
        "-m",
        "scripts.phase2",
        "generate",
        "--worker",
        "--run",
        str(directory),
        "--mode",
        args.mode,
        "--scope",
        args.scope,
        "--archive",
        str(Path(args.archive).resolve()),
        "--compat",
        str(Path(args.compat).resolve()),
    ]
    with subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        threads = [
            Thread(target=capture, args=(stream, directory / f"{attempt}-{suffix}.log", console))
            for stream, suffix, console in (
                (child.stdout, "stdout", sys.stdout),
                (child.stderr, "stderr", sys.stderr),
            )
        ]
        for thread in threads:
            thread.start()
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            child.wait()
            code = 130
        finally:
            for thread in threads:
                thread.join()
    manifest_path = directory / "manifest.json"
    write_json(
        attempt_record,
        {
            "timestamp": timestamp(),
            "mode": args.mode,
            "scope": args.scope,
            "status": {0: "PASS", 3: "PENDING"}.get(code, "FAIL"),
            "exit_code": code,
        },
    )
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        manifest["artifact_checksums"] = artifact_checksums(directory)
        write_json(manifest_path, manifest)
    return code


def score_run(directory, archive_path, config):
    identity = read_json(directory / "identity.json")
    if (
        identity["settings"]["validation_sha256"] != config["validation_sha256"]
        or identity["settings"]["revisions"] != config["revisions"]
        or identity["settings"]["prompt_version"] != config["prompt_version"]
        or identity["settings"]["code_sha256"] != code_fingerprint()
    ):
        raise ValueError("Scoring data or code differs from the run identity")
    rows = select_rows(load_validation(archive_path, config), identity["scope"], config)
    predictions, batches, completion = summarize_predictions(directory, identity, rows)
    aggregate = report(predictions, rows, batches)
    write_json(directory / "metrics.json", {"completion": completion, **aggregate})
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path)
    manifest.update(completion)
    manifest["artifact_checksums"] = artifact_checksums(directory)
    write_json(manifest_path, manifest)
    print(f"{identity['mode']} {identity['scope']} scored {len(predictions)}/{len(rows)}")
    return 0 if completion["status"] == "PASS" else 3


def compare(args, config):
    arms, settings = [], []
    for path, mode in ((args.b0, "B0"), (args.b1, "B1")):
        directory = project_path(path)
        manifest = read_json(directory / "manifest.json")
        identity = manifest["identity"]
        file = directory / "predictions.jsonl"
        if (
            manifest["status"] != "PASS"
            or identity["scope"] != "full"
            or identity["mode"] != mode
            or checksum(file) != manifest["artifact_checksums"]["predictions.jsonl"]
            or identity["settings"]["validation_sha256"] != config["validation_sha256"]
        ):
            raise ValueError("Comparison requires completed, verified full validation runs")
        arm = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if digest([row["example_id"] for row in arm]) != identity["settings"]["ordered_ids_sha256"]:
            raise ValueError("Scored prediction IDs differ from the ordered run identity")
        arms.append(arm)
        settings.append(identity["settings"])
    if settings[0] != settings[1]:
        raise ValueError("Baseline run identities differ beyond the decoding mode")
    summary = paired_comparison(*arms, expected_count=config["full_count"])
    summary["runs"] = [str(project_path(path).name) for path in (args.b0, args.b1)]
    summary["settings"] = settings[0]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.output) / "comparison.json", summary)


def cpu_checks(output):
    directory = project_path(output)
    directory.mkdir(parents=True, exist_ok=True)
    scratch = directory / run_id("pytest")
    scratch.mkdir()
    junit = scratch / "results.xml"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for name in (
        "PHASE0_GPU_PROFILE",
        "PHASE2_GPU_ARCHIVE",
        "PHASE3_GPU_PREPARED",
        "PHASE4_GPU_TRANSFER",
        "PHASE4_GPU_VALIDATION",
        "PHASE4_ORDERING_GPU_VALIDATION",
        "PYTEST_ADDOPTS",
    ):
        env.pop(name, None)
    commands = {
        "pytest": ["pytest", "-q", "--junitxml", str(junit), "--basetemp", str(scratch / "tmp")],
        "ruff_lint": ["ruff", "check", "."],
        "ruff_format": ["ruff", "format", "--check", "."],
        "pip_check": ["pip", "check"],
    }
    results = {}
    for name, command in commands.items():
        # The tokenizer overlay is used by pytest. Check the base interpreter's
        # installed dependencies independently of that separate import path.
        command_env = (
            {key: value for key, value in env.items() if key != "PYTHONPATH"}
            if name == "pip_check"
            else env
        )
        code = subprocess.run(
            [sys.executable, "-m", *command], cwd=ROOT, env=command_env
        ).returncode
        results[name] = {"status": "PASS" if code == 0 else "FAIL", "exit_code": code}
    results["pip_check"]["environment"] = "base_interpreter"
    if junit.is_file():
        root = ElementTree.parse(junit).getroot()
        suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
        counts = {
            key: sum(int(suite.get(key, 0)) for suite in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
        results["pytest"].update(
            passed=counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
            failed=counts["failures"],
            errors=counts["errors"],
            skipped=counts["skipped"],
        )
    write_json(
        directory / "cpu_checks.json",
        {
            "timestamp": timestamp(),
            "git": git_state(),
            "code_sha256": code_fingerprint(),
            "checks": results,
        },
    )
    return int(any(check["exit_code"] for check in results.values()))


def export(args):
    checks = read_json(project_path(args.cpu_checks))
    if not {"pytest", "ruff_lint", "ruff_format", "pip_check"} <= checks.get("checks", {}).keys():
        raise ValueError("Use cpu_checks.json generated by scripts.phase2 cpu-checks")
    out = project_path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    staged = out / run_id("compact")
    staged.mkdir()
    write_json(staged / "cpu_checks.json", checks)
    files = ["cpu_checks.json"]
    names = (
        "manifest.json",
        "metrics.json",
        "inventory.json",
        "cuda.json",
        "serving.freeze.txt",
        "cpu.freeze.txt",
        "pip-check.txt",
        "comparison.json",
        "validation.json",
        "phase1_verification.json",
        "result.json",
    )
    for folder in args.evidence:
        source = project_path(folder)
        target = staged / source.name
        target.mkdir()
        for name in names:
            file = source / name
            if not file.is_file():
                continue
            # Phase 0 smoke responses are private. Keep compatibility facts and timing.
            if name == "result.json":
                compact = read_json(file)
                for key in ("response", "cases"):
                    compact.pop(key, None)
                write_json(target / name, compact)
            else:
                shutil.copyfile(file, target / name)
            files.append(f"{source.name}/{name}")
    write_json(
        staged / "evidence_checksums.json", {name: checksum(staged / name) for name in files}
    )
    files.append("evidence_checksums.json")
    archive(staged, "phase2_evidence.zip", files)
    (staged / "phase2_evidence.zip").replace(out / "phase2_evidence.zip")
    print(out / "phase2_evidence.zip")


def parser():
    command = argparse.ArgumentParser(
        description="Matched baseline evaluation on frozen validation"
    )
    stages = command.add_subparsers(dest="stage", required=True)
    check = stages.add_parser("validate")
    check.add_argument("--archive", required=True)
    check.add_argument("--output", required=True)
    check.add_argument("--validation-zip")
    check.add_argument("--offline", action="store_true")
    environment = stages.add_parser("environment")
    environment.add_argument("--output", required=True)
    environment.add_argument("--gpu", action="store_true")
    cpu = stages.add_parser("cpu-checks")
    cpu.add_argument("--output", required=True)
    for stage in SERVING:
        compat = stages.add_parser(stage)
        compat.add_argument("--output", required=True)
        compat.add_argument("--revisions", required=True)
    for name in ("smoke", "generate"):
        task = stages.add_parser(name)
        task.add_argument("--archive", required=True)
        task.add_argument("--mode", choices=("B0", "B1"), required=True)
        task.add_argument(
            "--scope", choices=("smoke", "full"), default="smoke" if name == "smoke" else "full"
        )
        task.add_argument("--compat", required=True)
        task.add_argument("--run")
        task.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    score = stages.add_parser("score")
    score.add_argument("--run", required=True)
    score.add_argument("--archive", required=True)
    pair = stages.add_parser("compare")
    pair.add_argument("--b0", required=True)
    pair.add_argument("--b1", required=True)
    pair.add_argument("--output", required=True)
    compact = stages.add_parser("export")
    compact.add_argument("--evidence", nargs="+", required=True)
    compact.add_argument("--cpu-checks", required=True)
    compact.add_argument("--output", required=True)
    return command


def main():
    args = parser().parse_args()
    config = baseline_config()
    try:
        if args.stage == "validate":
            validate(args, config)
        elif args.stage == "environment":
            directory = project_path(args.output)
            directory.mkdir(parents=True, exist_ok=True)
            process_environment(directory, gpu=args.gpu)
        elif args.stage == "cpu-checks":
            return cpu_checks(args.output)
        elif args.stage in SERVING:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.phase0",
                    args.stage,
                    "--gpu",
                    "0",
                    "--revisions",
                    args.revisions,
                    "--output",
                    args.output,
                ],
                env=env,
            ).returncode
        elif args.stage in ("smoke", "generate"):
            if not args.worker:
                return launch(args)
            generation_worker(args, config)
        elif args.stage == "score":
            return score_run(project_path(args.run), args.archive, config)
        elif args.stage == "compare":
            compare(args, config)
        else:
            export(args)
    except Pending as error:
        print(f"PENDING {error}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
