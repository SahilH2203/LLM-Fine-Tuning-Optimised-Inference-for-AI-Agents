import json
from datetime import date
from hashlib import sha256

import yaml

from src.config import project_path
from src.data.dedup import digest
from src.evaluation.baseline import read_json
from src.evaluation.scoring import ERROR_PRECEDENCE
from src.evaluation.selection import phase4_config
from src.export.artifacts import Bundle
from src.prompting.chat import SYSTEM_V1
from src.repro import git_state, write_json
from src.serving.offline import engine_options, schema_identity, schema_serialization
from src.serving.quantized import BNB_FORMAT, NO_PREFIX_CACHE

ORDER = "arguments-first"
CATEGORIES = ("single-call", "multiple-calls", "no-applicable-tool", "missing-required-argument")
CONFIG = "configs/evaluation/phase5.yaml"
QUALITY_ERRORS = (
    "timeout",
    *ERROR_PRECEDENCE[:8],
    "false_abstention",
    "failure_to_abstain",
    "incorrect_abstention",
    "incorrect_tool_selection",
    "missing_tool_call",
    "extra_tool_call",
    "incorrect_call_multiplicity",
    "incorrect_argument_value",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def immutable(path, payload):
    if path.exists():
        require(read_json(path) == payload, f"Existing artifact differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, payload)


def wrapper(payload):
    return {"payload": payload, "sha256": digest(payload)}


def unwrap(path):
    value = read_json(path)
    require(value == wrapper(value["payload"]), f"Invalid payload hash: {path}")
    return value["payload"]


def settings():
    return yaml.safe_load(project_path(CONFIG).read_text(encoding="utf-8"))


def protocol(completion):
    from contextlib import ExitStack

    from src.repro import checksum

    spec = settings()
    config = phase4_config()
    with ExitStack() as stack:
        bundle = Bundle(completion, stack)
        anchor = bundle.locate("evidence-checksums.json")
        prefix = anchor.removesuffix("evidence-checksums.json")
        with bundle.open(anchor) as stream:
            ledger_bytes = stream.read()
        require(
            sha256(ledger_bytes).hexdigest() == spec["completion_ledger_sha256"],
            "Phase 4 evidence ledger differs from the audited archive",
        )
        ledger = json.loads(ledger_bytes)

        def evidence(name):
            with bundle.open(prefix + name) as stream:
                content = stream.read()
            require(sha256(content).hexdigest() == ledger[name], f"Phase 4 checksum failed: {name}")
            return content

        recovery = json.loads(evidence("recovery.json"))
        selection = json.loads(evidence("serving-selection.json"))
        comparison = json.loads(evidence("comparison.json"))
        require(digest(selection) == recovery["selection_sha256"], "Selection receipt mismatch")
        # Both immutable upload forms are accepted. An extracted tree must reproduce the
        # reviewed anchors below, including the exact runtime freezes and sources.
        if completion.is_file():
            require(
                checksum(completion) == spec["completion_archive_sha256"],
                "Use the audited compact Phase 4 evidence archive",
            )
        locks = {
            key: evidence(f"{key}.freeze.txt").decode().splitlines()
            for key in ("native", "serving")
        }
        for key, lines in locks.items():
            require(
                digest(lines) == recovery["locks_sha256"][key],
                "Environment lock does not match the recovery receipt",
            )
        sources = selection["retained_exports"]
        wfp, w4 = selection["w_fp"], selection["w_4"]
        require(
            wfp["candidate"] == "qlora-0800"
            and wfp["export_sha256"] == w4["source_export_sha256"] == spec["export_sha256"],
            "Wrong W-FP/W-4 export",
        )
        native_runs = [
            comparison["runs"][f"{method}-native-transformers-constrained-arguments-first"]
            for method in ("lora", "qlora")
        ]
        serving_runs = [
            comparison["runs"][f"{arm}-vllm-constrained-arguments-first-no-prefix-cache"]
            for arm in ("wfp", "w4")
        ]
        require(
            {row["identity"]["git_commit"] for row in native_runs + serving_runs}
            == {spec["phase4_revision"]},
            "Unexpected audited run revisions",
        )
        for method, item in sources.items():
            require(
                item["provenance"]["candidate"] == f"{method}-0800"
                and item["source"]["step"] == 800
                and item["provenance"]["revisions"] == config["revisions"]
                and item["provenance"]["chat_template_sha256"] == spec["chat_template_sha256"],
                "Unexpected selected export provenance",
            )
    config["generation"] = {**config["generation"]}
    return {
        "spec": spec,
        "config": config,
        "system_prompt": SYSTEM_V1,
        "schema": {**schema_identity(ORDER), "serialization": schema_serialization(ORDER)},
        "generation": {
            **config["generation"],
            "stop_token_ids": spec["stop_token_ids"],
            "truncate_prompt_tokens": None,
            "include_stop_str_in_output": False,
        },
        "sources": {key: item["source"] for key, item in sources.items()},
        "retained_exports": sources,
        "source_receipt": recovery["transfer_sha256"],
        "selection_sha256": digest(selection),
        "dependency_locks": locks,
        "environment_sha256": {
            key: values[0]["identity"]["environment"]["environment_sha256"]
            for key, values in (("native", native_runs), ("serving", serving_runs))
        },
        "native_overlay": recovery["native_overlay"],
        "serving_engine": serving_runs[0]["identity"]["environment"]["engine_class"],
        "serving_options": {**engine_options(config, backend="xgrammar"), **NO_PREFIX_CACHE},
        "quantization": {"native": config["training"]["quantization"], "serving": BNB_FORMAT},
        "categories": list(CATEGORIES),
        "analysis": {
            "primary": "exact-call accuracy",
            "error_precedence": list(QUALITY_ERRORS),
            "call_count_groups": {"abstention": 0, "single": 1, "multiple_minimum": 2},
            "output_semantics": "Strict JSON and tool schemas. Typed unordered call multiset, duplicate occurrences preserved. Object keys unordered, arrays and string case preserved. No repair.",
            "contrast": "right minus left, percentage points",
            "ties": "Report zero point effect as observed equality. Intervals spanning zero do not establish equivalence.",
            "uncertainty": "Single training seed. Pointwise, unadjusted paired bootstrap intervals.",
            "failure": "Every frozen example stays in the denominator. Truncated, timed out, invalid or failed predictions receive no exact credit. Unfinished infrastructure attempts retain their partial ledger.",
            "argument_exact_denominator": "All reference calls, with exact-first typed same-name matching.",
            "loss": "Audit archived validation loss by checkpoint and conditions. Compare only matched teacher-forced measurements and never pool by decoding mode.",
            "test": "Full retained xLAM test partition. Challenge reported separately.",
        },
    }


def human(record, action):
    require(
        record.get("action") == action
        and isinstance(record.get("identity"), str)
        and bool(record["identity"].strip()),
        f"Identified human {action} required",
    )
    try:
        date.fromisoformat(record["date"])
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"Human {action} requires a valid ISO review date") from None


def check_checkout(revision):
    git = git_state()
    require(
        git["commit"] == revision and not git["dirty"], "Use the approved clean full Git revision"
    )
    return git


def freeze(prepared, suite, approval, completion, output):
    proposed = unwrap(prepared)
    require(
        proposed == protocol(completion), "Prepared protocol differs from current pinned inputs"
    )
    challenge = unwrap(suite)
    from src.evaluation.quality_challenge import verify_finalized

    verify_finalized(challenge)
    receipt = read_json(approval)
    human(receipt, "approve-protocol")
    require(
        receipt.get("protocol_sha256") == digest(proposed)
        and receipt.get("challenge_sha256") == digest(challenge)
        and len(receipt.get("revision", "")) == 40,
        "Approval does not bind the protocol and suite",
    )
    check_checkout(receipt["revision"])
    immutable(output, wrapper({"protocol": proposed, "challenge": challenge, "approval": receipt}))


def authorized(lock, authorization, operation):
    frozen = unwrap(lock)
    signed = frozen["approval"]
    human(signed, "approve-protocol")
    require(
        signed.get("protocol_sha256") == digest(frozen["protocol"])
        and signed.get("challenge_sha256") == digest(frozen["challenge"]),
        "Frozen protocol or suite differs from human approval",
    )
    from src.evaluation.quality_challenge import verify_finalized

    verify_finalized(frozen["challenge"])
    state = check_checkout(signed["revision"])
    request = read_json(authorization)
    human(request, "authorize-execution")
    require(
        request.get("freeze_sha256") == digest(frozen)
        and operation in request.get("operations", []),
        f"Explicit execution authorization required for {operation}",
    )
    return frozen, state, digest(request)
