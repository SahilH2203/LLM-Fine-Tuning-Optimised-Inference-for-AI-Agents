import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.data.dedup import JACCARD_DENOMINATOR, JACCARD_NUMERATOR, digest, word_shingles
from src.data.schema import _valid_value
from src.evaluation.quality_protocol import CATEGORIES, human, immutable, require, settings, wrapper
from src.evaluation.scoring import score_prediction, strict_json, valid_envelope
from src.prompting.chat import supervised_example
from src.repro import canonical, checksum

REVIEW_FIELDS = ("decision", "reviewer", "date", "notes", "content_sha256")
MATERIAL = ("case_id", "category", "query", "tools", "target", "rationale")
ACCESSIBLE = {
    "train": "5c8471294ef408bc1ea7115537e86851aae7706bdc2570cb3b758b16541f5ed1",
    "validation": "59fd84a0efc82d3cc0422e3726a888de3474395f1038a35946a4223cc8882d82",
}
SCHEMA_KEYS = {
    "type",
    "description",
    "enum",
    "properties",
    "required",
    "additionalProperties",
    "items",
}


def content(case):
    return {key: case[key] for key in MATERIAL}


def inspect_schema(schema):
    require(
        isinstance(schema, dict)
        and not set(schema) - SCHEMA_KEYS
        and schema.get("type") in ("object", "array", "string", "boolean", "integer", "number"),
        "Tool schema exceeds the project's scoring vocabulary",
    )
    if schema["type"] == "object":
        require(
            {"properties", "required", "additionalProperties"} <= schema.keys()
            and isinstance(schema["properties"], dict)
            and isinstance(schema["required"], list)
            and all(isinstance(key, str) for key in schema["required"])
            and len(set(schema["required"])) == len(schema["required"])
            and set(schema["required"]) <= schema["properties"].keys()
            and schema["additionalProperties"] is False,
            "Object schema must declare its closed fields",
        )
        for field in schema["properties"].values():
            inspect_schema(field)
    if schema["type"] == "array":
        inspect_schema(schema["items"])
    if "enum" in schema:
        bare = {key: val for key, val in schema.items() if key != "enum"}
        values = schema["enum"]
        require(
            isinstance(values, list)
            and values
            and len({canonical(value) for value in values}) == len(values)
            and all(_valid_value(bare, value) for value in values),
            "Invalid schema enum",
        )


def validate_case(case, tokenizer, config):
    category, tools, target = (case[key] for key in ("category", "tools", "target"))
    require(
        category in CATEGORIES
        and case["case_id"].startswith("challenge-")
        and all(isinstance(case[k], str) and bool(case[k].strip()) for k in ("query", "rationale"))
        and case["query"] == " ".join(case["query"].split()),
        "Invalid challenge identity or text",
    )
    require(
        isinstance(tools, list)
        and 1 <= len(tools) <= config["limits"]["tools"]
        and len({tool["name"] for tool in tools}) == len(tools)
        and tools == sorted(tools, key=lambda tool: tool["name"]),
        "Tool catalogue differs from canonical form",
    )
    for tool in tools:
        require(
            set(tool) == {"name", "description", "parameters"}
            and tool["name"].isidentifier()
            and isinstance(tool["description"], str)
            and bool(tool["description"].strip())
            and tool["parameters"]["type"] == "object",
            "Invalid tool definition",
        )
        inspect_schema(tool["parameters"])
    require(valid_envelope(target), "Invalid gold envelope")
    count = len(target["calls"])
    require(
        (
            count == 1
            if category == CATEGORIES[0]
            else count >= 2
            if category == CATEGORIES[1]
            else count == 0
        ),
        "Gold call count disagrees with category",
    )
    require(
        score_prediction({"raw_text": canonical(target)}, target["calls"], tools)[
            "exact_call_correct"
        ],
        "Gold calls do not satisfy the declared schemas",
    )
    limits = config["limits"]
    feature = supervised_example(tokenizer, case, limits, limits["context"])
    arguments_first = {
        "calls": [
            {"arguments": call["arguments"], "name": call["name"]} for call in target["calls"]
        ]
    }
    af = json.dumps(arguments_first, ensure_ascii=False, separators=(",", ":"))
    require(
        len(tokenizer.encode(af, add_special_tokens=False)) + 1 <= limits["output"],
        "Arguments-first gold exceeds output budget",
    )
    return {
        **content(case),
        "example_id": digest([case["query"], tools]),
        "split": "challenge",
        "source_revision": config["revisions"]["dataset_revision"],
        "prompt_tokens": feature["prompt_tokens"],
        "target_tokens": feature["target_tokens"],
    }


def overlap(cases, records):
    by_schema = defaultdict(list)
    for row in cases:
        by_schema[digest(row["tools"])].append(
            (row["example_id"], row["query"], word_shingles(row["query"]))
        )
    checked, conflicts = 0, set()
    for row in records:
        checked += 1
        bucket = by_schema.get(digest(row["tools"]), ())
        if bucket:
            query = " ".join(row["query"].split())
            shingles = word_shingles(query)
            for example_id, other, other_shingles in bucket:
                if query == other or (
                    shingles
                    and other_shingles
                    and JACCARD_DENOMINATOR * len(shingles & other_shingles)
                    >= JACCARD_NUMERATOR * len(shingles | other_shingles)
                ):
                    conflicts.add(example_id)
    return {"checked": checked, "conflicting_challenge_ids": sorted(conflicts)}


def accessible_rows(root):
    for partition, expected in ACCESSIBLE.items():
        path = root / "private" / partition / "selected.jsonl"
        require(
            path.resolve().is_relative_to((root.resolve() / "private" / partition))
            and checksum(path) == expected,
            f"Expected frozen accessible {partition} records",
        )
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = strict_json(line)
                require(row["split"] == partition, "Accessible dataset partition mismatch")
                yield row


def validate_cases(cases, tokenizer, config, accessible):
    spec = settings()
    rows = [validate_case(case, tokenizer, config) for case in cases]
    require(
        len(rows)
        == spec["challenge_count"]
        == len({r["case_id"] for r in rows})
        == len({r["example_id"] for r in rows})
        and Counter(r["category"] for r in rows)
        == dict.fromkeys(CATEGORIES, spec["challenge_per_category"]),
        "Invalid challenge count or balance",
    )
    require(
        not any(
            overlap([row], rows[:i])["conflicting_challenge_ids"] for i, row in enumerate(rows)
        ),
        "Challenge contains exact or near duplicates",
    )
    result = overlap(rows, accessible_rows(accessible))
    require(
        not result["conflicting_challenge_ids"], "Challenge overlaps accessible train/validation"
    )
    return rows, result


def write_draft(rows, overlap_report, output, *, reviews=None):
    output.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            **row,
            "review": {
                "decision": "PENDING",
                "reviewer": "",
                "date": "",
                "notes": "",
                "content_sha256": digest(content(row)),
            },
        }
        for row in rows
    ]
    if reviews is not None:
        require(set(reviews) == {case["case_id"] for case in cases}, "Review IDs differ from draft")
        for case in cases:
            review = reviews[case["case_id"]]
            require(
                set(review) == set(REVIEW_FIELDS)
                and review["content_sha256"] == case["review"]["content_sha256"],
                f"Review hash differs for {case['case_id']}",
            )
            case["review"] = review
    jsonl = "".join(canonical(row) + "\n" for row in cases)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=[*MATERIAL, *REVIEW_FIELDS])
    writer.writeheader()
    for case in cases:
        writer.writerow(
            {
                **content(case),
                "tools": canonical(case["tools"]),
                "target": canonical(case["target"]),
                **case["review"],
            }
        )
    for path, value in (
        (output / "challenge-draft.jsonl", jsonl),
        (output / "challenge-review.csv", table.getvalue()),
    ):
        if path.exists():
            require(
                path.read_bytes() == value.encode("utf-8"), f"Preserve edited review file: {path}"
            )
        else:
            with path.open("x", encoding="utf-8", newline="") as stream:
                stream.write(value)
    immutable(output / "accessible-overlap.json", overlap_report)


def import_reviews(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == [*MATERIAL, *REVIEW_FIELDS], "Unexpected review CSV columns")
        for line in reader:
            case = {key: line[key] for key in MATERIAL}
            for key in ("tools", "target"):
                case[key] = strict_json(case[key])
            metadata = {key: line[key].strip() for key in REVIEW_FIELDS}
            metadata["notes"] = line["notes"]
            require(
                metadata["decision"] in ("PENDING", "APPROVED", "REJECTED", "CORRECTED", "FLAGGED"),
                "Invalid reviewer decision",
            )
            current = digest(content(case))
            if current != metadata["content_sha256"] or metadata["decision"] == "CORRECTED":
                metadata.update(decision="PENDING", reviewer="", date="", content_sha256=current)
            yield case, metadata


def reviewed(path, tokenizer, config, accessible, output):
    pairs = list(import_reviews(path))
    cases, decisions = zip(*pairs, strict=True)
    rows, overlaps = validate_cases(cases, tokenizer, config, accessible)
    payload = {"cases": rows, "reviews": list(decisions), "accessible_overlap": overlaps}
    immutable(output, wrapper(payload))


def review_table(review_document, output):
    from src.evaluation.quality_protocol import unwrap

    payload = unwrap(review_document)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*MATERIAL, *REVIEW_FIELDS])
        writer.writeheader()
        for case, review in zip(payload["cases"], payload["reviews"], strict=True):
            writer.writerow(
                {
                    **content(case),
                    "tools": canonical(case["tools"]),
                    "target": canonical(case["target"]),
                    **review,
                }
            )


def verify_finalized(payload):
    spec = settings()
    rows = payload["cases"]
    require(
        len(rows)
        == spec["challenge_count"]
        == len({r["case_id"] for r in rows})
        == len({r["example_id"] for r in rows})
        and Counter(r["category"] for r in rows)
        == dict.fromkeys(CATEGORIES, spec["challenge_per_category"]),
        "Invalid finalized suite",
    )
    require(
        payload["accessible_overlap"]["checked"] == 11000
        and not payload["accessible_overlap"]["conflicting_challenge_ids"],
        "Overlap check incomplete",
    )
    for row, decision in zip(rows, payload["reviews"], strict=True):
        require(
            decision["decision"] == "APPROVED"
            and decision["content_sha256"] == digest(content(row)),
            f"Current case content lacks approval: {row['case_id']}",
        )
        human(
            {"action": "approve-case", "identity": decision["reviewer"], "date": decision["date"]},
            "approve-case",
        )
    require(
        payload.get("content_sha256") == digest(rows)
        and payload.get("review_sha256") == digest(payload["reviews"]),
        "Final challenge hashes differ",
    )


def finalize(review_receipt, output):
    from src.evaluation.quality_protocol import unwrap

    payload = unwrap(review_receipt)
    final = {
        **payload,
        "content_sha256": digest(payload["cases"]),
        "review_sha256": digest(payload["reviews"]),
    }
    verify_finalized(final)
    immutable(output, wrapper(final))


def load_local_tokenizer(directory, expected):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    require(
        digest(tokenizer.chat_template) == expected["chat_template_sha256"],
        "Local tokenizer does not use the reviewed native template",
    )
    # Local tokenizer bytes must come from the selected export ledger.
    ledger = strict_json((Path(directory) / "export_checksums.json").read_text(encoding="utf-8"))
    require(digest(ledger) == expected["export_sha256"], "Tokenizer export fingerprint mismatch")
    for name, sha in ledger.items():
        if name.endswith((".json", ".txt", ".jinja")):
            require(checksum(Path(directory) / name) == sha, f"Tokenizer metadata differs: {name}")
    return tokenizer
