from collections import Counter, defaultdict
from hashlib import sha256

from src.repro import canonical

JACCARD_NUMERATOR = 17
JACCARD_DENOMINATOR = 20


def digest(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def word_shingles(query):
    words = query.split()
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def exact_deduplicate(records):
    inputs = defaultdict(list)
    for record in records:
        inputs[digest([record["query"], record["tools"]])].append(record)

    retained, rejected = [], []
    stats = Counter()
    for key, copies in inputs.items():
        labels = {canonical(row["target"]) for row in copies}
        if len(labels) > 1:
            stats["conflicting_input_groups"] += 1
            rejected.extend((row["source_row"], "conflicting_labels") for row in copies)
            continue
        # Source order is fixed by the pinned input file.
        primary, *duplicates = copies
        primary["example_id"] = key
        retained.append(primary)
        rejected.extend((row["source_row"], "exact_duplicate") for row in duplicates)
        stats["exact_duplicate_groups"] += bool(duplicates)
    return retained, rejected, stats


def _similar_pairs(shingles):
    """Lossless prefix candidates ordered by a shared, bucket-wide token order."""
    frequency = Counter(shingle for values in shingles for shingle in values)
    postings = defaultdict(list)
    for index in sorted(range(len(shingles)), key=lambda i: (len(shingles[i]), i)):
        current = shingles[index]
        size = len(current)
        if not size:
            continue
        # Any qualifying pair must share a token in both of these prefixes.
        min_overlap = (JACCARD_NUMERATOR * size + JACCARD_DENOMINATOR - 1) // JACCARD_DENOMINATOR
        prefix = sorted(current, key=lambda shingle: (frequency[shingle], shingle))[
            : size - min_overlap + 1
        ]
        candidates = {
            prior
            for shingle in prefix
            for prior in postings[shingle]
            if len(shingles[prior]) >= min_overlap
        }
        for prior in sorted(candidates):
            other = shingles[prior]
            common = len(current & other)
            if JACCARD_DENOMINATOR * common >= JACCARD_NUMERATOR * (size + len(other) - common):
                yield prior, index
        for shingle in prefix:
            postings[shingle].append(index)


def group_near_duplicates(records):
    buckets = defaultdict(list)
    for record in records:
        buckets[digest(record["tools"])].append(record)

    stats = Counter(tool_schema_buckets=len(buckets))
    for bucket in buckets.values():
        parents = list(range(len(bucket)))
        sizes = [1] * len(bucket)

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        if len(bucket) > 1:
            for left, right in _similar_pairs([word_shingles(row["query"]) for row in bucket]):
                stats["near_duplicate_pairs"] += 1
                left, right = root(left), root(right)
                if left != right:
                    if sizes[left] < sizes[right]:
                        left, right = right, left
                    parents[right] = left
                    sizes[left] += sizes[right]
        groups = defaultdict(list)
        for index, record in enumerate(bucket):
            groups[root(index)].append(record)
        for members in groups.values():
            group = min(row["example_id"] for row in members)
            for row in members:
                row["duplicate_group"] = group
            stats["duplicate_groups"] += 1
            if len(members) > 1:
                stats["near_duplicate_groups"] += 1
                stats["rows_in_near_duplicate_groups"] += len(members)
        stats["largest_duplicate_group"] = max(
            stats["largest_duplicate_group"],
            max(map(len, groups.values())),
        )
    return stats
