from collections import Counter

from src.data.audit import distribution, write_artifacts
from src.data.dedup import exact_deduplicate, group_near_duplicates
from src.data.schema import InvalidRecord, normalize_record
from src.data.splits import split_records, stratified_subset, verify_splits
from src.prompting.chat import TokenBudgetError, supervised_example
from src.repro import canonical, event


def prepare(source_rows, tokenizer, config, provenance, directory):
    normalized, rejected = [], []
    input_rows = 0
    limits = config["limits"]
    special_tokens = getattr(tokenizer, "all_special_tokens", ())
    for index, raw in source_rows:
        input_rows += 1
        try:
            row = normalize_record(raw, config["dataset_revision"], limits["tools"])
            if special_tokens:
                rendered = (row["query"], canonical(row["tools"]), canonical(row["target"]))
                if any(token and token in field for field in rendered for token in special_tokens):
                    raise InvalidRecord("template_control_token")
            normalized.append({"source_row": index, **row})
        except InvalidRecord as error:
            rejected.append((index, error.reason))
    event(directory, "normalization", input_rows=input_rows, valid=len(normalized))

    unique, duplicates, exact_stats = exact_deduplicate(normalized)
    rejected.extend(duplicates)
    del normalized
    groups = group_near_duplicates(unique)
    event(directory, "deduplication", retained_before_token_limits=len(unique))

    retained = []
    for row in unique:
        index = row.pop("source_row")
        try:
            example = supervised_example(tokenizer, row, limits, limits["context"])
        except TokenBudgetError as error:
            rejected.append((index, error.reason))
            continue
        row["prompt_tokens"] = example["prompt_tokens"]
        row["target_tokens"] = example["target_tokens"]
        retained.append(row)
    event(directory, "tokenization", retained=len(retained))

    partitions = split_records(retained, config["split_weights"], config["seed"])
    selected = {
        split: stratified_subset(
            rows, config["selection_caps"].get(split, len(rows)), config["seed"]
        )
        for split, rows in partitions.items()
    }
    leakage = verify_splits(partitions, selected)
    if len(retained) + len(rejected) != input_rows:
        raise ValueError("Source row accounting does not balance")
    counts = Counter(reason for _, reason in rejected)
    audit = {
        "input_rows": input_rows,
        "removed_rows": len(rejected),
        "removed": dict(sorted(counts.items())),
        "quarantine": {
            key: value
            for key, value in sorted(counts.items())
            if key != "exact_duplicate" and not key.endswith("_too_long")
        },
        "deduplication": {
            "exact_duplicate_rows": counts["exact_duplicate"],
            "exact_duplicate_groups": exact_stats["exact_duplicate_groups"],
            "conflicting_input_groups": exact_stats["conflicting_input_groups"],
            "conflicting_label_rows": counts["conflicting_labels"],
            **{
                key: groups[key]
                for key in (
                    "tool_schema_buckets",
                    "duplicate_groups",
                    "near_duplicate_pairs",
                    "near_duplicate_groups",
                    "rows_in_near_duplicate_groups",
                    "largest_duplicate_group",
                )
            },
            "scope": "validated unambiguous records before token-budget filtering",
        },
        "retained": distribution(retained),
        "splits": {name: distribution(rows) for name, rows in partitions.items()},
        "selected": {name: distribution(rows) for name, rows in selected.items()},
        "leakage": leakage,
    }
    write_artifacts(directory, partitions, selected, audit, provenance, config, rejected)
    return audit
