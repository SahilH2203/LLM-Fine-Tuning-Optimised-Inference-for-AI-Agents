import random
from collections import Counter
from itertools import combinations

import pytest

from src.data.dedup import (
    _similar_pairs,
    digest,
    exact_deduplicate,
    group_near_duplicates,
    word_shingles,
)
from src.data.splits import split_records, stratified_subset, stratum, verify_splits


def row(index, query, value=1, tools=()):
    return {
        "source_row": index,
        "query": query,
        "tools": list(tools),
        "target": {"calls": [{"name": "get", "arguments": {"value": value}}]},
    }


def test_exact_copies_and_conflicting_labels():
    retained, rejected, stats = exact_deduplicate(
        [
            row(0, "same input", 1),
            row(1, "same input", True),
            row(2, "another input"),
            row(3, "another input"),
            row(4, "same input", 1),
        ]
    )
    assert [item["source_row"] for item in retained] == [2]
    assert set(rejected) == {
        (0, "conflicting_labels"),
        (1, "conflicting_labels"),
        (3, "exact_duplicate"),
        (4, "conflicting_labels"),
    }
    assert stats["conflicting_input_groups"] == stats["exact_duplicate_groups"] == 1


def test_transitive_groups_short_queries_and_schema_boundary():
    words = [f"w{i}" for i in range(80)]
    middle = words.copy()
    middle[20] = "changed"
    final = middle.copy()
    final[60] = "another"
    source = [
        row(0, " ".join(words)),
        row(1, " ".join(middle)),
        row(2, " ".join(final)),
        row(3, " ".join(words), tools=[{"name": "another"}]),
        row(4, "very short query"),
        row(5, "very short queries"),
    ]
    retained, _, _ = exact_deduplicate(source)
    stats = group_near_duplicates(retained)
    ids = [item["duplicate_group"] for item in retained]
    assert ids[0] == ids[1] == ids[2]
    assert len(set(ids)) == 4
    assert stats["near_duplicate_pairs"] == 2
    assert not word_shingles("very short query")


def test_prefix_candidates_match_exhaustive_search_including_cutoff():
    rng = random.Random(42)
    universe = [(str(i),) for i in range(40)]
    shared = set(universe[:17])
    samples = [shared | {universe[17]}, shared | {universe[18], universe[19]}, set()]
    samples.extend(set(rng.sample(universe, rng.randint(14, 40))) for _ in range(100))
    expected = {
        (left, right)
        for left, right in combinations(range(len(samples)), 2)
        if samples[left] | samples[right]
        and 20 * len(samples[left] & samples[right]) >= 17 * len(samples[left] | samples[right])
    }
    actual = {tuple(sorted(pair)) for pair in _similar_pairs(samples)}
    assert (0, 1) in expected
    assert actual == expected


def test_seeded_splits_and_selections_preserve_groups_and_proportions():
    records = []
    for index in range(100):
        item = row(index, f"query {index}")
        item.update(example_id=digest(index), duplicate_group=digest(index // 2))
        if index % 4 >= 2:
            item["target"]["calls"] *= 2
        records.append(item)
    args = ({"train": 8, "validation": 1, "test": 1}, 42)
    partitions = split_records(records, *args)
    assert partitions == split_records(records[::-1], *args)
    assert [len(rows) for rows in partitions.values()] == [80, 10, 10]
    assert Counter(map(stratum, partitions["validation"])) == {"single": 4, "multiple": 6} or (
        Counter(map(stratum, partitions["validation"])) == {"single": 6, "multiple": 4}
    )
    selected = {
        name: stratified_subset(rows, 20 if name == "train" else len(rows), 42)
        for name, rows in partitions.items()
    }
    assert Counter(map(stratum, selected["train"])) == {"single": 10, "multiple": 10}
    assert verify_splits(partitions, selected)["duplicate_group_overlap"] == 0
    assert selected["train"] == stratified_subset(partitions["train"][::-1], 20, 42)
    partitions["validation"][0]["duplicate_group"] = partitions["train"][0]["duplicate_group"]
    with pytest.raises(ValueError, match="crosses"):
        verify_splits(partitions, selected)
