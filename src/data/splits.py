import random
from collections import Counter, defaultdict

STRATA = ("abstention", "single", "multiple")


def stratum(row):
    return STRATA[min(len(row["target"]["calls"]), 2)]


def split_records(records, weights, seed):
    groups = defaultdict(list)
    for row in records:
        groups[row["duplicate_group"]].append(row)
    if len(groups) < len(weights):
        raise ValueError("Dataset has too few groups for independent splits")

    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda group: -len(groups[group]))
    totals = Counter(stratum(row) for row in records)
    fraction = {name: weight / sum(weights.values()) for name, weight in weights.items()}
    counts = {name: Counter() for name in weights}
    partitions = {name: [] for name in weights}
    for index, group in enumerate(order):
        members = groups[group]
        addition = Counter(stratum(row) for row in members)

        def cost(name):
            # Change in squared error relative to split size and per-stratum targets.
            def change(current, increment, target):
                return increment * (2 * (current - target) + increment) / max(1, target)

            overall = change(len(partitions[name]), len(members), len(records) * fraction[name])
            return overall + sum(
                change(counts[name][kind], n, totals[kind] * fraction[name])
                for kind, n in addition.items()
            )

        empty = [name for name in weights if not partitions[name]]
        available = empty if len(empty) == len(order) - index else weights
        name = min(available, key=cost)
        counts[name].update(addition)
        for row in members:
            partitions[name].append({**row, "split": name})
    return {
        name: sorted(rows, key=lambda row: row["example_id"]) for name, rows in partitions.items()
    }


def stratified_subset(rows, cap, seed):
    if len(rows) <= cap:
        return list(rows)
    buckets = {kind: [] for kind in STRATA}
    for row in sorted(rows, key=lambda row: row["example_id"]):
        buckets[stratum(row)].append(row)
    quotas = {kind: divmod(len(bucket) * cap, len(rows)) for kind, bucket in buckets.items()}
    counts = {kind: quotient for kind, (quotient, _) in quotas.items()}
    order = sorted(buckets, key=lambda kind: -quotas[kind][1])
    for kind in order[: cap - sum(counts.values())]:
        counts[kind] += 1
    rng = random.Random(seed)
    selected = [row for kind in buckets for row in rng.sample(buckets[kind], counts[kind])]
    return sorted(selected, key=lambda row: row["example_id"])


def verify_splits(partitions, selected):
    owners, ids = {}, set()
    for split, rows in partitions.items():
        for row in rows:
            group, example = row["duplicate_group"], row["example_id"]
            if owners.setdefault(group, split) != split:
                raise ValueError("Duplicate group crosses split boundaries")
            if row["split"] != split or example in ids:
                raise ValueError("Split assignment contains an inconsistent or duplicate example")
            ids.add(example)
    for split, rows in selected.items():
        expected = {row["example_id"] for row in partitions[split]}
        actual = {row["example_id"] for row in rows}
        if not actual <= expected or len(actual) != len(rows):
            raise ValueError("Selection must be a unique subset of its own partition")
    if selected["test"] != partitions["test"]:
        raise ValueError("Test selection must retain the complete partition")
    return {
        "duplicate_group_overlap": 0,
        "example_id_overlap": 0,
        "unique_groups": len(owners),
        "unique_examples": len(ids),
    }
