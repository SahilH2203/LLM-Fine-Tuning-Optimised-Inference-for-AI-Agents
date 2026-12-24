import argparse
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256

from src.config import project_path
from src.data.ingest import REVISION_KEYS, acquire, phase1_config, rows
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


def run(config, output, offline):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    directory = project_path(output or config["paths"]["artifacts"]) / run_id("dataset")
    directory.mkdir(parents=True)
    hardware = inventory(directory)
    git = git_state()
    manifest = {
        "run_id": directory.name,
        "timestamp": timestamp(),
        "stage": "phase1",
        "status": "RUNNING",
        "parent_run_id": None,
        "git": git,
        "inventory": hardware,
        "resolved_config": config,
        "seed": config["seed"],
        "revisions": {key: config[key] for key in REVISION_KEYS},
        "artifact_checksums": {},
    }
    write_json(directory / "manifest.json", manifest)
    print(f"Run directory {directory}", flush=True)
    status, exit_code = "FAIL", 1
    summary = "Phase 1 did not finish"
    try:
        with (
            (directory / "stdout.log").open("w", encoding="utf-8") as stdout,
            (directory / "stderr.log").open("w", encoding="utf-8") as stderr,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                from src.data.phase1 import prepare
                from src.training.model import tokenizer_for

                raw, source, revisions = acquire(config, offline)
                event(directory, "source_verified", **source)
                tokenizer = tokenizer_for(
                    {"data": config, "revisions": revisions},
                    cache_dir=project_path(config["paths"]["hub_cache"]),
                    local_files_only=offline,
                )
                provenance = {
                    "source": source,
                    "revisions": revisions,
                    "git_commit": git["commit"],
                    "git_dirty": git["dirty"],
                    "prompt_version": config["prompt_version"],
                    "python": hardware["python"],
                    "packages": hardware["packages"],
                    "chat_template_sha256": sha256(
                        tokenizer.chat_template.encode("utf-8")
                    ).hexdigest(),
                    "eos_token_id": tokenizer.eos_token_id,
                }
                audit = prepare(rows(raw), tokenizer, config, provenance, directory)
                summary = (
                    f"Read {audit['input_rows']:,} records; retained {audit['retained']['rows']:,}"
                )
                status, exit_code = "PASS", 0
                print(summary)
            except Pending as error:
                summary = str(error)
                print(summary, file=sys.stderr)
                status, exit_code = "PENDING", 3
            except ImportError:
                summary = "Install the CPU tokenizer environment in the dataset runbook."
                print(summary, file=sys.stderr)
                status, exit_code = "PENDING", 3
            except Exception as error:
                # Avoid emitting source text, signed URLs, or authentication data on failure.
                summary = f"Phase 1 failed ({type(error).__name__})"
                print(summary, file=sys.stderr)
                event(directory, "error", error_type=type(error).__name__)
    finally:
        event(directory, "finished", status=status)
        manifest.update(
            status=status,
            exit_code=exit_code,
            finished_at=timestamp(),
            artifact_checksums=artifact_checksums(directory),
        )
        write_json(directory / "manifest.json", manifest)
    print(f"{status} {summary}")
    return exit_code


def main():
    parser = argparse.ArgumentParser(description="Prepare pinned Salesforce xLAM records on CPU.")
    parser.add_argument("--config", default="configs/data/phase1.yaml")
    parser.add_argument("--output", help="Output root for a new immutable run")
    parser.add_argument(
        "--offline", action="store_true", help="Reuse the complete pinned Hub cache"
    )
    args = parser.parse_args()
    try:
        config = phase1_config(args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return run(config, args.output, args.offline)


if __name__ == "__main__":
    sys.exit(main())
