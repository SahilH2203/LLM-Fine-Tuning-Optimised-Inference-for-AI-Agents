"""Phase 5 preparation, sealed evaluation and offline evidence commands."""

import argparse
import json
from pathlib import Path

from src.evaluation.quality import comparisons, execute, prepare_test, rescore
from src.evaluation.quality_challenge import (
    finalize,
    load_local_tokenizer,
    review_table,
    reviewed,
    validate_cases,
    write_draft,
)
from src.evaluation.quality_diagnostics import check_corrected, diagnostics
from src.evaluation.quality_protocol import (
    freeze,
    immutable,
    protocol,
    require,
    settings,
    wrapper,
)
from src.evaluation.quality_review import review_page
from src.evaluation.scoring import strict_json
from src.evaluation.selection import phase4_config


def prepared(args):
    immutable(args.output, wrapper(protocol(args.completion)))
    print(f"Prepared protocol {args.output}. Human approval and challenge freeze remain pending.")


def json_lines(path):
    return [strict_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def challenge_diagnostics(args):
    before, after = (diagnostics(json_lines(path)) for path in (args.before, args.after))
    check_corrected(before, after)
    immutable(args.output, {"before": before, "after": after})


def challenge(args):
    config = phase4_config()
    tokenizer = load_local_tokenizer(args.tokenizer, settings())
    if args.command == "challenge-draft":
        cases = json_lines(args.authoring)
        rows, overlap = validate_cases(cases, tokenizer, config, args.accessible)
        write_draft(rows, overlap, args.output)
        review_page(
            json_lines(args.output / "challenge-draft.jsonl"), args.output / "challenge-review.html"
        )
    else:
        reviewed(args.review, tokenizer, config, args.accessible, args.output)


def loss_audit(args):
    from src.repro import checksum

    document = json.loads(args.source.read_bytes())
    data = next(
        (
            value
            for value in document.values()
            if isinstance(value, dict)
            and all(key in value and "validation" in value[key] for key in ("lora", "qlora"))
        ),
        None,
    )
    if data is None:
        for section in document.values():
            if isinstance(section, dict):
                data = next(
                    (
                        value
                        for value in section.values()
                        if isinstance(value, dict)
                        and all(
                            key in value and "validation" in value[key] for key in ("lora", "qlora")
                        )
                    ),
                    None,
                )
                if data is not None:
                    break
    require(data is not None, "No audited matched-schedule validation evidence found")
    evidence = {key: data[key]["validation"] for key in ("lora", "qlora")}
    for values in zip(*evidence.values(), strict=True):
        require(
            all(
                values[0][key] == row[key]
                for row in values[1:]
                for key in ("step", "examples", "supervised_tokens")
            ),
            "Loss records differ in coverage",
        )
    immutable(
        args.output,
        {
            "source_sha256": checksum(args.source),
            "phase3_teacher_forced": evidence,
            "comparability": "Same frozen 1000 examples, token-normalized completion loss, same schedule; native QLoRA uses NF4 and the archival training environments differ in regex.",
            "selected_step_800": {
                "status": "not measured at this step in the supplied audit",
                "minimal_gpu_path": "validation-loss command, one measurement per native adapter",
                "estimated_gpu_seconds": {
                    key: max(x["seconds"] for x in result) for key, result in evidence.items()
                },
            },
            "serving_precision_loss": "Unmeasured. The generation-only vLLM score is not teacher-forced loss.",
        },
    )


def validation_loss(args):
    """Run only on the frozen Phase 2 validation transfer, with explicit later approval."""
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory

    from filelock import FileLock

    from src.data.dedup import digest
    from src.evaluation.quality_protocol import authorized
    from src.evaluation.selection import validation_rows
    from src.export.artifacts import ADAPTER_FILES, TRANSFER, Bundle, sibling
    from src.export.completion import copy_member
    from src.export.runtime import AdapterModel, setup_gpu
    from src.prompting.chat import supervised_example
    from src.training.model import tokenizer_for
    from src.training.phase3 import validate_loss

    frozen, git, permission = authorized(args.freeze, args.authorization, "measure-validation-loss")
    protocol = frozen["protocol"]
    config = protocol["config"]
    rows = validation_rows(args.validation, config)
    arm = args.arm
    candidate = f"{arm}-0800"
    source = protocol["sources"][arm]
    args.scratch.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(args.scratch / ".phase5-engine.lock"), timeout=0))
        work = Path(stack.enter_context(TemporaryDirectory(dir=args.scratch)))
        torch, environment = setup_gpu(config, work, "transformers")
        require(
            environment["environment_sha256"] == protocol["environment_sha256"]["native"],
            "Use the frozen native evaluation environment",
        )
        bundle = Bundle(args.adapters, stack)
        marker = bundle.locate(TRANSFER)
        transfer = bundle.json(marker)
        require(
            digest(transfer) == protocol["source_receipt"]
            and all(source[k] == v for k, v in transfer["candidates"][candidate].items()),
            "Unverified selected adapter",
        )
        for name in ADAPTER_FILES:
            copy_member(
                bundle,
                sibling(marker, f"adapters/{candidate}/{name}"),
                work / "adapter" / name,
                source["files"][name],
            )
        tokenizer = tokenizer_for(config)
        require(
            digest(tokenizer.chat_template) == protocol["spec"]["chat_template_sha256"],
            "Native template changed",
        )
        features = [
            supervised_example(tokenizer, row, config["limits"], config["limits"]["context"])
            for row in rows
        ]
        require(
            all(
                (feature["prompt_tokens"], feature["target_tokens"])
                == (row["prompt_tokens"], row["target_tokens"])
                for feature, row in zip(features, rows, strict=True)
            ),
            "Frozen token counts changed",
        )
        representation = "fp16-adapter" if arm == "lora" else "nf4-adapter"
        model = AdapterModel(config, torch, representation).switch(candidate, work / "adapter")
        result = validate_loss(model, features, tokenizer, 800, torch)
        immutable(
            args.output,
            wrapper(
                {
                    "scope": "selected-validation",
                    "representation": representation,
                    "candidate": source,
                    "environment": environment,
                    "metrics": result,
                    "validation_ids_sha256": digest([row["example_id"] for row in rows]),
                    "freeze_sha256": digest(frozen),
                    "authorization_sha256": permission,
                    "git": git,
                }
            ),
        )


def restore(args):
    import os
    import re
    import tempfile
    from zipfile import ZipFile

    from filelock import FileLock

    from src.evaluation.quality import base_identity, run_path
    from src.evaluation.quality_protocol import authorized
    from src.repro import checksum

    frozen, git, _ = authorized(args.freeze, args.authorization, f"infer-{args.partition}")
    target = run_path(args.output, frozen, args.partition, args.arm)
    target.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target / ".arm.lock"), timeout=0), ZipFile(args.archive) as archive:
        ledger = strict_json(archive.read("checksums.json"))
        require(
            sorted(archive.namelist()) == sorted([*ledger, "checksums.json"])
            and all(
                re.fullmatch(
                    r"(?:attempt-(?:start-)?\d{4}|batch-\d{6}|identity|manifest|metrics|quality)\.json|(?:predictions|metrics)\.jsonl",
                    n,
                )
                for n in ledger
            ),
            "Unexpected restored archive layout",
        )
        base = base_identity(frozen, git, args.partition, args.arm)
        if "identity.json" in ledger:
            identity = strict_json(archive.read("identity.json"))
            require(all(identity[k] == v for k, v in base.items()), "Archived arm identity differs")
        else:
            require(
                not any(name.startswith("batch-") for name in ledger),
                "Batches have no run identity",
            )
        with tempfile.TemporaryDirectory(dir=target) as temp:
            for name, expected in ledger.items():
                staged = Path(temp) / name
                with staged.open("xb") as stream:
                    stream.write(archive.read(name))
                require(checksum(staged) == expected, f"Restore checksum mismatch: {name}")
                require(
                    not (target / name).exists() or checksum(target / name) == expected,
                    f"Conflicting restored payload: {name}",
                )
            for name in ledger:
                if not (target / name).exists():
                    os.link(Path(temp) / name, target / name)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, paths=()):
        child = sub.add_parser(name)
        for path in paths:
            child.add_argument("--" + path, type=Path, required=True)
        return child

    command("protocol", ("completion", "output"))
    for name, source in (("challenge-draft", "authoring"), ("review-import", "review")):
        command(name, (source, "tokenizer", "accessible", "output"))
    command("review-export", ("review", "output"))
    command("review-html", ("draft", "output"))
    command("challenge-diagnostics", ("before", "after", "output"))
    command("challenge-finalize", ("review", "output"))
    command("freeze", ("protocol", "challenge", "approval", "completion", "output"))
    command("prepare-test", ("freeze", "authorization", "source", "output"))
    command("loss-audit", ("source", "output"))
    loss = command(
        "validation-loss",
        ("freeze", "authorization", "validation", "adapters", "scratch", "output"),
    )
    loss.add_argument("--arm", required=True, choices=("lora", "qlora"))
    for name in ("run", "rescore", "compare", "restore"):
        child = command(name, ("freeze", "authorization", "output"))
        child.add_argument("--partition", required=True, choices=("test", "challenge"))
        if name in ("run", "rescore", "restore"):
            child.add_argument("--arm", required=True, choices=tuple(settings()["arms"]))
        if name != "restore":
            child.add_argument("--test", type=Path)
        if name == "run":
            child.add_argument("--scratch", type=Path, required=True)
            child.add_argument("--models", type=Path)
            child.add_argument("--adapters", type=Path)
        if name == "restore":
            child.add_argument("--archive", type=Path, required=True)
    return parser


def main():
    args = cli().parse_args()
    actions = {
        "protocol": prepared,
        "challenge-draft": challenge,
        "review-import": challenge,
        "review-export": lambda a: review_table(a.review, a.output),
        "review-html": lambda a: review_page(json_lines(a.draft), a.output),
        "challenge-diagnostics": challenge_diagnostics,
        "challenge-finalize": lambda a: finalize(a.review, a.output),
        "freeze": lambda a: freeze(a.protocol, a.challenge, a.approval, a.completion, a.output),
        "prepare-test": lambda a: prepare_test(a.freeze, a.authorization, a.source, a.output),
        "loss-audit": loss_audit,
        "validation-loss": validation_loss,
        "run": execute,
        "rescore": rescore,
        "compare": comparisons,
        "restore": restore,
    }
    actions[args.command](args)


if __name__ == "__main__":
    main()
