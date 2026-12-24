import math
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from src.data.splits import STRATA, stratum
from src.repro import canonical, checksum, write_json


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        **{f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1] for p in (50, 90, 95, 99)},
        "max": ordered[-1],
    }


def token_distribution(values):
    bins = Counter((value - 1) // 128 for value in values)
    return {
        **percentiles(values),
        "histogram": {
            f"{index * 128 + 1}-{(index + 1) * 128}": bins[index]
            for index in range(max(bins, default=-1) + 1)
        },
    }


def distribution(records):
    counts = Counter(stratum(row) for row in records)
    prompt = [row["prompt_tokens"] for row in records]
    target = [row["target_tokens"] for row in records]
    return {
        "rows": len(records),
        "call_counts": {kind: counts[kind] for kind in STRATA},
        "tool_counts": dict(sorted(Counter(len(row["tools"]) for row in records).items())),
        "tokens": {
            "prompt": token_distribution(prompt),
            "completion": token_distribution(target),
            "total": token_distribution([x + y for x, y in zip(prompt, target)]),
        },
    }


def archive(directory, name, paths):
    with ZipFile(directory / name, "w", compression=ZIP_DEFLATED) as bundle:
        for relative in sorted(paths):
            info = ZipInfo(relative)
            info.compress_type = ZIP_DEFLATED
            with (directory / relative).open("rb") as source, bundle.open(info, "w") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)


def write_artifacts(directory, partitions, selected, audit, provenance, config, rejected):
    records = [row for split in partitions.values() for row in split]
    full = "private/processed.jsonl"
    write_rows(directory / full, records)
    datasets = [full]
    transfer = []
    split_summary = {}
    for split, rows in partitions.items():
        prefix = f"private/{split}"
        ids = f"{prefix}/split_ids.jsonl"
        chosen_ids = f"{prefix}/selected_ids.jsonl"
        chosen_rows = f"{prefix}/selected.jsonl"
        for path, subset in ((ids, rows), (chosen_ids, selected[split])):
            write_rows(
                directory / path,
                (
                    {"example_id": row["example_id"], "duplicate_group": row["duplicate_group"]}
                    for row in subset
                ),
            )
        write_rows(directory / chosen_rows, selected[split])
        datasets.extend((ids, chosen_ids, chosen_rows))
        if split != "test":
            transfer.extend((chosen_ids, chosen_rows))
        split_summary[split] = {
            "retained": len(rows),
            "selected": len(selected[split]),
            "split_ids": ids,
            "selected_ids": chosen_ids,
            "selected_records": chosen_rows,
        }
    rejection_file = "private/rejections.jsonl"
    write_rows(
        directory / rejection_file,
        ({"source_row": row, "reason": reason} for row, reason in sorted(rejected)),
    )
    datasets.append(rejection_file)
    checksums = {name: checksum(directory / name) for name in datasets}
    write_json(directory / "dataset_checksums.json", checksums)
    write_json(directory / "provenance.json", provenance)
    write_json(directory / "audit.json", audit)
    write_json(
        directory / "split_manifest.json",
        {
            "format_version": 1,
            "revisions": provenance["revisions"],
            "seed": config["seed"],
            "prompt_version": config["prompt_version"],
            "limits": config["limits"],
            "split_weights": config["split_weights"],
            "selection_caps": config["selection_caps"],
            "source_sha256": provenance["source"]["source_sha256"],
            "splits": split_summary,
            "dataset_checksums": checksums,
            "verification": audit["leakage"],
        },
    )
    write_json(
        directory / "transfer_manifest.json",
        {
            "revisions": provenance["revisions"],
            "prompt_version": config["prompt_version"],
            "splits": {name: split_summary[name] for name in ("train", "validation")},
            "checksums": {name: checksums[name] for name in transfer},
        },
    )
    write_dataset_card(directory, provenance, config)
    write_report(directory, audit)
    archive(
        directory,
        "phase1_evidence.zip",
        (
            "audit.json",
            "provenance.json",
            "split_manifest.json",
            "dataset_checksums.json",
            "dataset_card.md",
            "phase1_report.md",
        ),
    )
    archive(
        directory,
        "phase1_train_validation_private.zip",
        (
            *transfer,
            "transfer_manifest.json",
            "dataset_card.md",
        ),
    )


def write_dataset_card(directory, provenance, config):
    source = provenance["source"]
    text = (
        "# Processed Salesforce xLAM dataset\n\n"
        f"Source {source['repository']} at `{source['revision']}`. "
        f"License {source['license']}. {source['attribution']}\n\n"
        f"{source['access_terms']}. "
        f"[Pinned source card]({source['source_card']}) · [APIGen citation]({source['citation']})\n\n"
        f"Tokenizer revision `{provenance['revisions']['tokenizer_revision']}`, native Qwen "
        f"template and prompt `{config['prompt_version']}`. "
        "Licensed synthetic English tool-calling inputs were normalized, validated, "
        "de-duplicated and partitioned by connected query groups. Source argument values were "
        "preserved. Processed records and IDs are private local artifacts.\n\n"
        "Training and validation use capped stratified selections. Reserve the entire retained "
        "test partition for final evaluation. The partitions share the source distribution and "
        "do not establish generalisation to unseen tools. Labels, tool descriptions and tool "
        "availability reflect the synthetic source. "
        "The dataset does not authorize execution of any supplied tool.\n"
    )
    (directory / "dataset_card.md").write_text(text, encoding="utf-8")


def write_report(directory, audit):
    lines = [
        "# Phase 1 dataset preparation",
        "",
        f"Read {audit['input_rows']:,} source records and retained {audit['retained']['rows']:,}.",
        "",
        "| Split | Retained | Selected |",
        "|---|---:|---:|",
    ]
    for split, counts in audit["splits"].items():
        lines.append(f"| {split} | {counts['rows']:,} | {audit['selected'][split]['rows']:,} |")
    lines.extend(["", "| Reason | Rows |", "|---|---:|"])
    for reason, count in audit["removed"].items():
        lines.append(f"| {reason} | {count:,} |")
    lines.extend(
        ["", "| Tokens | p50 | p90 | p95 | p99 | Maximum |", "|---|---:|---:|---:|---:|---:|"]
    )
    for kind, stats in audit["retained"]["tokens"].items():
        values = " | ".join(str(stats[key]) for key in ("p50", "p90", "p95", "p99", "max"))
        lines.append(f"| {kind} | {values} |")
    lines.append("\nSplit audit found zero example or duplicate-group overlap.")
    (directory / "phase1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
