from hashlib import sha256

from src.prompting.chat import prompt_ids, supervised_example, verify_masks
from src.repro import canonical

DOMAINS = (
    "parcel",
    "invoice",
    "visitor",
    "room",
    "shipment",
    "repair",
    "ticket",
    "reservation",
    "catalogue",
    "delivery",
    "deposit",
    "subscription",
    "permit",
    "appointment",
    "order",
    "badge",
)
FIELDS = (
    ("record", "Record metadata, including creation date and last update."),
    ("status", "Current state, pending actions and next review date."),
    ("history", "Recent events in chronological order, including recorded changes."),
    ("contact", "Assigned contact team and published service hours."),
    ("location", "Registered location, local timezone and upcoming changes."),
    ("notes", "Operator notes and timestamps associated with this entry."),
    ("billing", "Outstanding balance, currency and latest billing notice."),
    ("policy", "Applicable service rules and the current policy revision."),
    ("availability", "Upcoming service windows and expected response time."),
    ("documents", "Indexed document titles, categories and publication dates."),
    ("review", "Review outcome, reviewer role and follow-up requirements."),
    ("schedule", "Scheduled milestones, handling cutoff and holiday exceptions."),
    ("ownership", "Assigned department, regional office and escalation contact."),
    ("audit", "Audit history, outcome and the reason recorded for each change."),
    ("capacity", "Current capacity, reserved slots and allocation rules."),
)


def tool(name, description, argument="record_id", array=False):
    item = {"type": "string"}
    schema = {"type": "array", "items": item} if array else item
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {argument: schema},
            "required": [argument],
            "additionalProperties": False,
        },
    }


def case_for(domain, index, count=0):
    record = f"{domain[:3].upper()}-{1400 + index}"
    lookup = tool(f"get_{domain}", f"Look up a single {domain} by its required record ID.")
    if count:
        lookup = tool(
            f"get_{domain}_batch", f"Read a batch of {domain} records.", "record_ids", array=True
        )
        records = [f"{record}-{100 + i}" for i in range(count)]
        query = f"Look up these {domain} records in this order: " + ", ".join(records) + "."
        calls = [{"name": lookup["name"], "arguments": {"record_ids": records}}]
    elif index % 4 == 1:
        query = f"Find my {domain} record. I do not have its ID."
        calls = []
    else:
        query = f"Please look up {domain} record {record}."
        calls = [{"name": lookup["name"], "arguments": {"record_id": record}}]
        if index % 4 == 2:
            query += f" Also look up {record}-B as a separate lookup."
            calls.append({"name": lookup["name"], "arguments": {"record_id": f"{record}-B"}})
    return {
        "id": f"synthetic-{domain}-{index}",
        "query": query,
        "tools": [lookup],
        "target": {"calls": calls},
    }


def evaluation_cases():
    cases = [case_for("equipment", 20), case_for("membership", 21), case_for("storage", 22)]
    unrelated = case_for("workshop", 23)
    unrelated.update(query="What is the capital of Portugal?", target={"calls": []})
    return [*cases, unrelated]


def build_fixtures(tokenizer, config):
    length = config["training"]["sequence_length"]
    limits = config["limits"]
    rows = []
    for index, domain in enumerate(DOMAINS):
        bucket = index // 4
        record_count = {2048: 42, 1024: 24}[length] if bucket == 3 else 0
        case = case_for(domain, index, count=record_count)
        initial = supervised_example(tokenizer, case, limits, length)
        budget = min(limits["input"], length - initial["target_tokens"])
        target_budget = int(budget * (0.25, 0.44, 0.68, 1.0)[bucket])
        for name, description in FIELDS:
            case["tools"].append(
                tool(
                    f"get_{domain}_{name}",
                    f"For a single {domain} identified by an exact ID, retrieve {description} "
                    "Use this endpoint for that specific category. The caller supplies the record "
                    "identifier as issued, with case and any hyphens preserved. Results represent "
                    "the latest published information for the designated category. Archived entries "
                    "can still be looked up using a previously issued identifier. If the caller "
                    "requests more than one record, submit independent calls in the same response. "
                    "A partially supplied identifier must be treated as missing.",
                )
            )
            if len(prompt_ids(tokenizer, case)) > target_budget:
                case["tools"].pop()
                break
        row = supervised_example(tokenizer, case, limits, length)
        rows.append({"id": case["id"], **row})
    verify_masks(rows, tokenizer)
    if max(len(row["input_ids"]) for row in rows) < length * 0.8:
        raise ValueError("Synthetic fixtures did not exercise the upper sequence-length bucket")
    return {
        "rows": rows,
        "order": [row["id"] for row in rows],
        "sequence_length": length,
        "prompt_version": config["prompt_version"],
        "seed": config["seed"],
        "revisions": config["revisions"],
    }


def fixture_digest(payload):
    return sha256(canonical(payload).encode()).hexdigest()
