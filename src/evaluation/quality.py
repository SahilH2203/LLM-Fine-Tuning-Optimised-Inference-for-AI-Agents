import json
import os
import signal
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock

from src.data.dedup import digest
from src.evaluation.baseline import read_json
from src.evaluation.metrics import report, summarize
from src.evaluation.quality_challenge import overlap
from src.evaluation.quality_protocol import (
    ORDER,
    QUALITY_ERRORS,
    authorized,
    immutable,
    require,
    wrapper,
)
from src.evaluation.scoring import score_prediction, strict_json, valid_envelope
from src.evaluation.selection import call_multiset, compare_outputs, ledger, run_batches, verify_run
from src.evaluation.validation import prepare_prompts
from src.export.artifacts import ADAPTER_FILES, Bundle, sibling
from src.repro import canonical, checksum, timestamp
from src.serving.offline import schema_identity

TEST_PREFIX = "private/test/"
TEST_RECEIPT = "phase5-test.json"
MAX_PARTITION_MEMBER = 64 * 1024**2


def member(bundle, path, maximum=MAX_PARTITION_MEMBER):
    with bundle.open(path) as stream:
        data = stream.read(maximum + 1)
    require(len(data) <= maximum, f"Oversized member: {path}")
    return data


def partition_rows(payloads, protocol):
    expected = protocol["spec"]["test_payloads"]
    require(
        set(payloads) == set(expected)
        and all(sha256(data).hexdigest() == expected[name] for name, data in payloads.items()),
        "Test payloads differ from the canonical full Phase 1 partition",
    )
    rows = [strict_json(line) for line in payloads["selected.jsonl"].splitlines()]
    ids = [strict_json(line) for line in payloads["selected_ids.jsonl"].splitlines()]
    require(
        len(rows) == protocol["spec"]["test_count"] == len({row["example_id"] for row in rows})
        and ids
        == [
            {"example_id": row["example_id"], "duplicate_group": row["duplicate_group"]}
            for row in rows
        ],
        "Test subset size, ID order or duplicate groups changed",
    )
    config = protocol["config"]
    for row in rows:
        require(
            row["split"] == "test"
            and row["source_revision"] == config["revisions"]["dataset_revision"]
            and digest([row["query"], row["tools"]]) == row["example_id"]
            and 0 < row["prompt_tokens"] <= config["limits"]["input"]
            and 0 < row["target_tokens"] <= config["limits"]["output"]
            and len(row["tools"]) <= config["limits"]["tools"]
            and valid_envelope(row["target"]),
            "Invalid frozen test row",
        )
    return rows


def package_zip(path, entries):
    """Create an immutable ZIP after validating the exact expected payloads."""
    import uuid

    require(not path.exists(), f"Preserve existing archive: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
            for name, data in sorted(entries.items()):
                if isinstance(data, Path):
                    archive.write(data, name)
                else:
                    archive.writestr(name, data)
        with ZipFile(temporary) as archive:
            require(
                archive.testzip() is None and sorted(archive.namelist()) == sorted(entries),
                "Written ZIP integrity check failed",
            )
        # Exclusive publication also prevents two launchers overwriting the same evidence.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_test(lock, authorization, source, output):
    frozen, git, permission = authorized(lock, authorization, "prepare-test")
    protocol = frozen["protocol"]
    with ExitStack() as stack:
        bundle = Bundle(source, stack)
        matches = [
            name for name in bundle.names if name.endswith(TEST_PREFIX + "selected_ids.jsonl")
        ]
        require(len(matches) == 1, "Expected one canonical test partition layout")
        anchor = matches[0]
        prefix = anchor.removesuffix("selected_ids.jsonl")
        payloads = {
            name: member(bundle, prefix + name) for name in protocol["spec"]["test_payloads"]
        }
    rows = partition_rows(payloads, protocol)
    collisions = overlap(frozen["challenge"]["cases"], rows)
    require(
        not collisions["conflicting_challenge_ids"],
        "Sealed challenge/test overlap detected. Stop and preserve the approved freeze.",
    )
    receipt = wrapper(
        {
            "freeze_sha256": digest(frozen),
            "authorization_sha256": permission,
            "dataset_payloads": protocol["spec"]["test_payloads"],
            "ids_sha256": digest([row["example_id"] for row in rows]),
            "sealed_overlap": {"checked": len(rows), "conflicts": 0},
            "git": git,
        }
    )
    package_zip(
        output,
        {
            TEST_RECEIPT: canonical(receipt),
            **{TEST_PREFIX + key: data for key, data in payloads.items()},
        },
    )


def partition(frozen, name, test):
    if name == "challenge":
        require(test is None, "A challenge run must not receive a held-out dataset path")
        return frozen["challenge"]["cases"]
    require(name == "test" and test is not None, "Attach the approved sealed test-only transfer")
    with ExitStack() as stack:
        bundle = Bundle(test, stack)
        anchor = bundle.locate(TEST_RECEIPT)
        prefix = anchor.removesuffix(TEST_RECEIPT)
        payload_names = frozen["protocol"]["spec"]["test_payloads"]
        require(
            bundle.names == {anchor, *(prefix + TEST_PREFIX + n for n in payload_names)},
            "Expected only the sealed test transfer members",
        )
        receipt = bundle.json(anchor)
        payloads = {name: member(bundle, prefix + TEST_PREFIX + name) for name in payload_names}
    rows = partition_rows(payloads, frozen["protocol"])
    require(
        receipt == wrapper(receipt["payload"])
        and receipt["payload"]["freeze_sha256"] == digest(frozen)
        and receipt["payload"]["ids_sha256"] == digest([row["example_id"] for row in rows])
        and receipt["payload"]["sealed_overlap"] == {"checked": len(rows), "conflicts": 0}
        and not overlap(frozen["challenge"]["cases"], rows)["conflicting_challenge_ids"],
        "Test receipt, scoped release or overlap verification failed",
    )
    return rows


def quality_score(prediction, reference):
    timeout = prediction.get("runtime_failure") == "timeout"
    score = score_prediction(prediction, reference["target"]["calls"], reference["tools"])
    flags = set(score["error_flags"])
    if timeout:
        flags.add("timeout")
    if valid_envelope(score["parsed_output"]):
        expected = Counter(row["name"] for row in reference["target"]["calls"])
        actual = Counter(row["name"] for row in score["parsed_output"]["calls"])
        if expected - actual:
            flags.add("missing_tool_call")
        if actual - expected:
            flags.add("extra_tool_call")
        if expected and not actual:
            flags.add("false_abstention")
        if actual and not expected:
            flags.add("failure_to_abstain")
    ordered = [flag for flag in QUALITY_ERRORS if flag in flags]
    return {
        **prediction,
        **score,
        "timeout": timeout,
        "error_flags": ordered,
        "error_category": ordered[0] if ordered else None,
    }


def quality_summary(rows):
    summary = summarize(rows)
    for name, count in (
        ("timeout_rate", sum(row["timeout"] for row in rows)),
        ("runtime_failure_rate", sum(bool(row["runtime_failure"]) for row in rows)),
    ):
        summary["numerators"][name] = count
        summary["denominators"][name] = len(rows)
        summary["rates"][name] = count / len(rows) if rows else None
    return summary


def score_ledger(directory, identity, rows):
    batches = ledger(directory, identity, rows)
    raw = [prediction for batch in batches for prediction in batch["predictions"]]
    require(len(raw) == len(rows), "Offline rescoring requires a complete prediction ledger")
    scored = [quality_score(pred, row) for pred, row in zip(raw, rows, strict=True)]
    subgroup_keys = {key: [] for key in report([], [], [])["subgroups"]}
    mode = identity["profile"]["mode"]
    arm = identity["arm"]
    for name in identity["categories"]:
        subgroup_keys[f"challenge:{name}"] = []
    subgroup_keys[f"decoding:{mode}"] = []
    subgroup_keys[f"configuration:{arm}"] = []
    for pred, row in zip(scored, rows, strict=True):
        count = pred["reference_calls"]
        group = "abstention" if count == 0 else "single" if count == 1 else "multiple"
        bound = next(
            limit for limit in identity["prompt_buckets"] if pred["prompt_tokens"] <= limit
        )
        keys = [
            f"calls:{group}",
            f"prompt_up_to:{bound}",
            f"tool_count:{len(row['tools'])}",
            f"decoding:{mode}",
            f"configuration:{arm}",
        ]
        if "category" in row:
            keys.append(f"challenge:{row['category']}")
        for key in keys:
            subgroup_keys[key].append(pred)
    summary = {
        "overall": quality_summary(scored),
        "subgroups": {name: quality_summary(group) for name, group in subgroup_keys.items()},
        "timing": report([], [], batches)["timing"],
        "peak_allocated_bytes": max(batch["peak_allocated_bytes"] for batch in batches),
    }
    return {"identity_sha256": digest(identity), "scores": scored, "metrics": summary}


def transition(left, right, left_identity, right_identity, label, primary):
    for key in ("freeze_sha256", "partition", "settings", "git", "categories", "prompt_buckets"):
        require(left_identity[key] == right_identity[key], f"Pair differs in {key}")
    ids = [row["example_id"] for row in left]
    require(
        ids == [row["example_id"] for row in right]
        and [row["prompt_tokens"] for row in left] == [row["prompt_tokens"] for row in right]
        and digest(ids) == left_identity["settings"]["ids_sha256"],
        "Ordered paired predictions differ",
    )
    if label != "cross-backend-descriptive":
        a, b = (identity["environment"] for identity in (left_identity, right_identity))
        require(
            all(a[key] == b[key] for key in ("backend", "pins", "environment_sha256", "hardware")),
            "Controlled pair requires matched backend, hardware and dependency freeze",
        )
        if a["backend"] == "vllm":
            require(
                all(
                    env.get("resolved_cache") == {"enable_prefix_caching": False}
                    and env["options"].get("enable_prefix_caching") is False
                    for env in (a, b)
                ),
                "Controlled serving pair requires explicitly disabled prefix caching",
            )
            differences = (
                {"quantization", "load_format"}
                if label == "in-flight-quantized-serving-path"
                else set()
            )
            require(
                {k: v for k, v in a["options"].items() if k not in differences}
                == {k: v for k, v in b["options"].items() if k not in differences},
                "Serving engine options differ beyond the authorized factor",
            )
        if label == "matched-serving-base-to-selected-export":
            profiles = (left_identity["profile"], right_identity["profile"])
            require(
                (left_identity["arm"], right_identity["arm"]) == ("B1-AF", "W-FP-C")
                and tuple(profile["representation"] for profile in profiles)
                == ("fp16-base", "standalone-fp16")
                and all(
                    profile["backend"] == "vllm"
                    and profile["mode"] == "constrained"
                    and profile["enable_prefix_caching"] is False
                    for profile in profiles
                )
                and a.get("engine_class")
                and a["engine_class"] == b.get("engine_class")
                and a.get("package_freeze")
                and a["package_freeze"] == b.get("package_freeze")
                and all(
                    env.get("schema") == schema_identity(ORDER)
                    and env.get("structured_backend") == "xgrammar"
                    and env.get("resolved_fallback_disabled") is True
                    and env["options"].get("dtype") == "float16"
                    and not env.get("quantization")
                    and not env["options"].get("quantization")
                    for env in (a, b)
                ),
                "Serving uplift requires matched FP16 vLLM and arguments-first XGrammar",
            )
        if label == "in-flight-quantized-serving-path" or label.endswith("constrained-decoding"):
            require(
                left_identity["source"] == right_identity["source"],
                "Decoding or quantization control must use the same underlying source",
            )
    result = compare_outputs(left, right, len(ids))
    for metric in ("runtime_failure_rate", "timeout_rate"):
        a, b = (quality_summary(rows)["rates"][metric] for rows in (left, right))
        result["difference_pp"][metric] = (b - a) * 100
    return {
        **result,
        "scope": left_identity["partition"],
        "contrast": label,
        "primary": primary,
        "direction": f"{right_identity['arm']} minus {left_identity['arm']}",
        "changed_semantic_predictions": [
            a["example_id"]
            for a, b in zip(left, right, strict=True)
            if call_multiset(a) != call_multiset(b)
        ],
    }


class BatchDeadline(TimeoutError):
    pass


@contextmanager
def deadline(seconds):
    def expired(*_):
        raise BatchDeadline("Batch exceeded the frozen deadline")

    earlier = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, earlier)


def generate_batches(directory, identity, rows, prompts, infer, *, partition_name, timeout):
    def generate(requests):
        started = perf_counter()
        try:
            with deadline(timeout):
                generated = infer(requests)
        except BatchDeadline:
            return (
                [
                    {
                        "raw_text": "",
                        "generated_tokens": 0,
                        "generated_token_ids": [],
                        "finish_reason": "timeout",
                        "stop_reason": None,
                        "runtime_failure": "timeout",
                    }
                    for _ in requests
                ],
                perf_counter() - started,
                0,
            )
        for pred in generated[0]:
            require(
                len(pred["generated_token_ids"]) == pred["generated_tokens"],
                "Backend must retain all output token IDs",
            )
        return generated

    def after_batch(_, predictions):
        if any(row["runtime_failure"] == "timeout" for row in predictions):
            raise BatchDeadline("Timeout batch saved. Resume in a fresh process/engine.")

    return run_batches(
        directory,
        identity,
        rows,
        prompts,
        generate,
        progress_every=25,
        partition=partition_name,
        after_batch=after_batch,
    )


def complete(directory, rows, expected):
    path = directory / "manifest.json"
    if not path.is_file() or read_json(path)["status"] != "PASS":
        return None
    identity = read_json(directory / "identity.json")
    require(all(identity[k] == v for k, v in expected.items()), "Completed run identity differs")
    verify_run(directory, identity)
    return score_ledger(directory, identity, rows)


def package_run(directory, output, *, label):
    event_files = {
        path.name: path
        for path in directory.iterdir()
        if path.is_file() and (path.suffix in {".json", ".jsonl"} and not path.name.startswith("."))
    }
    expected = {name: checksum(path) for name, path in event_files.items()}
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists():
            with ZipFile(output) as archive:
                require(
                    sorted(archive.namelist()) == sorted([*expected, "checksums.json"])
                    and archive.testzip() is None
                    and json.loads(archive.read("checksums.json")) == expected,
                    "Existing run archive differs",
                )
        else:
            package_zip(output, {**event_files, "checksums.json": canonical(expected)})
        with ZipFile(output) as archive:
            for name, value in expected.items():
                with archive.open(name) as stream:
                    import hashlib

                    require(
                        hashlib.file_digest(stream, "sha256").hexdigest() == value,
                        f"Run archive checksum differs: {label}/{name}",
                    )


def run_path(root, frozen, partition_name, arm):
    return root / digest(frozen) / partition_name / arm


def base_identity(frozen, git, name, arm):
    proto = frozen["protocol"]
    require(arm in proto["spec"]["arms"], "Unknown arm")
    return {
        "protocol": proto["spec"]["protocol"],
        "freeze_sha256": digest(frozen),
        "git": {key: git[key] for key in ("commit", "dirty", "status") if key in git},
        "arm": arm,
        "partition": name,
        "profile": proto["spec"]["arms"][arm],
        "categories": proto["categories"],
        "prompt_buckets": proto["spec"]["prompt_buckets"],
    }


def reference_hashes(rows, prompts, protocol):
    config = protocol["config"]
    return {
        "ids_sha256": digest([row["example_id"] for row in rows]),
        "prompts_sha256": digest(prompts),
        "revisions": config["revisions"],
        "limits": config["limits"],
        "prompt_version": config["prompt_version"],
        "generation": protocol["generation"],
        "seed": config["seed"],
        "batch_size": protocol["spec"]["batch_size"],
    }


def make_engine(args, frozen, base, rows, stack, scratch):
    from importlib.metadata import version

    from src.evaluation.completion import GRAMMAR_VERSION, NATIVE_CONSTRAINT, serving_environment
    from src.export.completion import copy_member, selected_model
    from src.export.runtime import (
        AdapterModel,
        make_transformers_generator,
        make_vllm_generator,
        setup_gpu,
    )
    from src.serving.offline import check_xgrammar
    from src.training.model import load_model, tokenizer_for

    protocol = frozen["protocol"]
    config = protocol["config"]
    arm = base["profile"]
    native = arm["backend"] == "transformers"
    torch, environment = setup_gpu(config, scratch, arm["backend"])
    key = "native" if native else "serving"
    require(
        environment["environment_sha256"] == protocol["environment_sha256"][key]
        and version("xgrammar") == GRAMMAR_VERSION,
        "Install the audited Phase 4 dependency lock",
    )
    candidate = arm.get("candidate")
    source = {"model": config["data"]["model"], "revisions": config["revisions"]}
    model_dir = None
    if arm["representation"].startswith("standalone"):
        require(args.models is not None, "Attach the verified selected export")
        model_dir, provenance = selected_model(
            args.models, args.scratch, config, {"retained_exports": protocol["retained_exports"]}
        )
        require(
            provenance["stop_token_ids"] == protocol["spec"]["stop_token_ids"],
            "Verified export stop tokens changed",
        )
        from src.evaluation.quality_challenge import load_local_tokenizer

        tokenizer = load_local_tokenizer(model_dir, protocol["spec"])
        source = protocol["sources"]["qlora"]
    else:
        tokenizer = tokenizer_for(config)
    require(
        digest(tokenizer.chat_template) == protocol["spec"]["chat_template_sha256"]
        and tokenizer.eos_token_id in protocol["spec"]["stop_token_ids"],
        "Native prompt identity changed",
    )
    prompts = prepare_prompts(rows, tokenizer, config)
    mode = arm["mode"]
    stops = protocol["spec"]["stop_token_ids"]
    if native:
        if candidate:
            from src.export.artifacts import TRANSFER

            require(args.adapters is not None, "Attach the selected adapter transfer")
            bundle = Bundle(args.adapters, stack)
            marker = bundle.locate(TRANSFER)
            transfer = bundle.json(marker)
            require(
                digest(transfer) == protocol["source_receipt"],
                "Adapter transfer differs from selection",
            )
            source = protocol["sources"][candidate.split("-")[0]]
            record = transfer["candidates"][candidate]
            require(all(source[k] == v for k, v in record.items()), "Wrong selected adapter")
            directory = scratch / "adapter"
            for name in ADAPTER_FILES:
                copy_member(
                    bundle,
                    sibling(marker, f"adapters/{candidate}/{name}"),
                    directory / name,
                    source["files"][name],
                )
            model = AdapterModel(config, torch, arm["representation"]).switch(candidate, directory)
        else:
            model = load_model(config, torch, "lora")
        grammar = None
        if mode == "constrained":
            grammar = check_xgrammar(
                tokenizer, model.config.vocab_size, ORDER, verify_order=True, stop_token_ids=stops
            )
            environment["native_constraint"] = NATIVE_CONSTRAINT
        infer, sampling = make_transformers_generator(
            model, tokenizer, config, torch, stops, grammar=grammar, record_tokens=True
        )
    else:
        require(
            arm.get("enable_prefix_caching") is False,
            "Phase 5 vLLM arms require explicit prefix caching off",
        )
        quantized = arm["representation"] == "standalone-bnb-nf4"
        infer, sampling, runtime = make_vllm_generator(
            model_dir,
            tokenizer,
            config,
            mode,
            torch,
            stops,
            schema_order=ORDER,
            quantized=quantized,
            disable_prefix_cache=True,
            verify_fallback=True,
            stack=stack,
        )
        environment.update(runtime)
        require(
            environment["engine_class"] == protocol["serving_engine"],
            "Observed vLLM engine family differs from the verified Phase 4 runtime",
        )
        environment["resolved_fallback_disabled"] = True
        if model_dir is not None:
            serving_environment(
                {"representation": arm["representation"], "environment": environment}, config
            )
    require(sampling == protocol["generation"], "Resolved generation settings changed")
    return (
        {
            **base,
            "environment": environment,
            "source": source,
            "settings": reference_hashes(rows, prompts, protocol),
        },
        prompts,
        infer,
    )


def execute(args):
    from tempfile import TemporaryDirectory

    operation = f"infer-{args.partition}"
    frozen, git, permission = authorized(args.freeze, args.authorization, operation)
    rows = partition(frozen, args.partition, args.test)
    base = base_identity(frozen, git, args.partition, args.arm)
    directory = run_path(args.output, frozen, args.partition, args.arm)
    directory.mkdir(exist_ok=True, parents=True)
    with FileLock(str(directory / ".arm.lock"), timeout=0):
        snapshot = complete(directory, rows, base)
        if snapshot is not None:
            base_identity_saved = read_json(directory / "identity.json")
            require(
                base_identity_saved["settings"]["ids_sha256"]
                == digest([row["example_id"] for row in rows]),
                "Completed run inputs changed",
            )
            immutable(directory / "quality.json", snapshot)
            package_run(directory, directory.parent / f"{args.arm}.zip", label=args.arm)
            print(f"{args.arm}: verified completed run; model was not loaded")
            return
        starts = sorted(directory.glob("attempt-start-*.json"))
        attempts = len(starts)
        require(
            [path.name for path in starts]
            == [f"attempt-start-{i:04}.json" for i in range(attempts)],
            "Attempt history is incomplete",
        )
        attempt = directory / f"attempt-{attempts:04}.json"
        require(not attempt.exists(), "Attempt ID already exists")
        started = timestamp()
        identity_file = directory / "identity.json"
        parent = digest(read_json(identity_file)) if identity_file.is_file() else None
        immutable(
            directory / f"attempt-start-{attempts:04}.json",
            {
                "run": base,
                "started": started,
                "parent": parent,
                "authorization": permission,
            },
        )
        load_seconds = None
        try:
            args.scratch.mkdir(parents=True, exist_ok=True)
            with ExitStack() as engine_scope:
                engine_scope.enter_context(
                    FileLock(str(args.scratch / ".phase5-engine.lock"), timeout=0)
                )
                scratch = Path(engine_scope.enter_context(TemporaryDirectory(dir=args.scratch)))
                load_started = perf_counter()
                identity, prompts, infer = make_engine(
                    args, frozen, base, rows, engine_scope, scratch
                )
                load_seconds = perf_counter() - load_started
                generate_batches(
                    directory,
                    identity,
                    rows,
                    prompts,
                    infer,
                    partition_name=args.partition,
                    timeout=frozen["protocol"]["spec"]["batch_timeout_seconds"],
                )
                del infer
            immutable(directory / "quality.json", score_ledger(directory, identity, rows))
        except BaseException as error:
            immutable(
                attempt,
                {
                    "started": started,
                    "ended": timestamp(),
                    "status": "PARTIAL",
                    "error": type(error).__name__,
                    "parent": parent,
                    "model_and_prompt_setup_seconds": load_seconds,
                    "authorization": permission,
                },
            )
            package_run(
                directory,
                directory.parent / f"{args.arm}-partial-{attempts:04}.zip",
                label=args.arm,
            )
            raise
        else:
            immutable(
                attempt,
                {
                    "started": started,
                    "ended": timestamp(),
                    "status": "PASS",
                    "parent": parent,
                    "model_and_prompt_setup_seconds": load_seconds,
                    "authorization": permission,
                },
            )
            package_run(directory, directory.parent / f"{args.arm}.zip", label=args.arm)


def rescore(args):
    frozen, git, _ = authorized(args.freeze, args.authorization, f"rescore-{args.partition}")
    rows = partition(frozen, args.partition, args.test)
    root = args.output
    run = run_path(root, frozen, args.partition, args.arm)
    base = base_identity(frozen, git, args.partition, args.arm)
    result = complete(run, rows, base)
    require(result is not None, "No complete arm to rescore")
    immutable(run / "quality.json", result)


def comparisons(args):
    frozen, git, _ = authorized(args.freeze, args.authorization, f"rescore-{args.partition}")
    rows = partition(frozen, args.partition, args.test)
    protocol = frozen["protocol"]
    arms = {}
    receipts = {}
    for arm in protocol["spec"]["arms"]:
        run = run_path(args.output, frozen, args.partition, arm)
        result = complete(run, rows, base_identity(frozen, git, args.partition, arm))
        require(result is not None, f"Missing complete run for {arm}")
        arms[arm] = (result, read_json(run / "identity.json"))
        bundle = run.parent / f"{arm}.zip"
        receipts[arm] = {
            "identity_sha256": result["identity_sha256"],
            "run_manifest_sha256": checksum(run / "manifest.json"),
            "rescored_sha256": digest(result),
            "archive_sha256": checksum(bundle) if bundle.is_file() else None,
        }
    pairs = {}
    for group in ("primary_pairs", "exploratory_pairs"):
        for left, right, label in protocol["spec"][group]:
            (a, ai), (b, bi) = arms[left], arms[right]
            pairs[f"{right}_vs_{left}"] = transition(
                a["scores"], b["scores"], ai, bi, label, group == "primary_pairs"
            )
    output = args.output / digest(frozen) / args.partition
    immutable(
        output / "comparison.json",
        wrapper(
            {
                "scope": args.partition,
                "analysis": protocol["analysis"],
                "pairs": pairs,
                "run_receipts": receipts,
                "arms": {arm: result["metrics"] for arm, (result, _) in arms.items()},
            }
        ),
    )
    package_run(output, output / "comparison.zip", label=args.partition)
