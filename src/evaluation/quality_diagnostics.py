"""Deterministic, descriptive checks for shortcuts in a private challenge draft."""

import re
from collections import Counter
from itertools import product
from statistics import median

from src.evaluation.quality_protocol import CATEGORIES, require
from src.repro import canonical

DIGIT = re.compile(r"[0-9]")
FORMATTED = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
AUDITED_IDENTIFIER = re.compile(r"[0-9]|[A-Z]{2,}-[A-Z]")


def lexical_features(text):
    return bool(DIGIT.search(text)), bool(FORMATTED.search(text))


def distribution(values):
    return {str(value): count for value, count in sorted(Counter(values).items())}


def accuracy(flags, gold):
    count = sum(guess == truth for guess, truth in zip(flags, gold, strict=True))
    return {"correct": count, "total": len(gold), "accuracy": count / len(gold)}


def best_stump(features, truth):
    # Measure simple shortcuts on the draft itself. This is a diagnostic, not a
    # trained classifier or an estimate of held-out generalization.
    candidates = [
        (accuracy([flag == predicts_positive for flag in flags], truth), name, predicts_positive)
        for name, flags in features.items()
        for predicts_positive in (True, False)
    ]
    score, name, polarity = max(candidates, key=lambda item: item[0]["correct"])
    return {**score, "feature": name, "positive_if_present": polarity}


def required_id(case):
    return any(
        name.endswith("_id") for tool in case["tools"] for name in tool["parameters"]["required"]
    )


def contingency(query_flags, schema_flags, gold):
    counts = Counter(zip(query_flags, schema_flags, gold, strict=True))
    return [
        {"A": a, "B": b, "positive": counts[a, b, True], "negative": counts[a, b, False]}
        for a, b in product((False, True), repeat=2)
    ]


def best_mixed_rule(query_features, schema_features, gold):
    best = None
    for query_name, query_flags in query_features.items():
        for schema_name, schema_flags in schema_features.items():
            cells = contingency(query_flags, schema_flags, gold)
            # The per-cell majority gives an upper bound for every Boolean
            # rule over these two bits, including AND, OR, equality and XOR.
            correct = sum(max(cell["positive"], cell["negative"]) for cell in cells)
            if best is None or correct > best["correct"]:
                best = {
                    "correct": correct,
                    "total": len(gold),
                    "accuracy": correct / len(gold),
                    "query_feature": query_name,
                    "schema_feature": schema_name,
                    "cells": cells,
                }
    return best


def diagnostics(cases):
    require(bool(cases), "Challenge diagnostics require cases")
    gold = [bool(case["target"]["calls"]) for case in cases]
    lexical = [lexical_features(c["query"]) for c in cases]
    digit, formatted = map(list, zip(*lexical, strict=True))
    identifiers = [a or b for a, b in lexical]
    words = [WORD.findall(c["query"].lower()) for c in cases]
    vocab = sorted(set().union(*(set(row) for row in words)))
    word_sets = [set(row) for row in words]
    selections = Counter(call["name"] for c in cases for call in c["target"]["calls"])
    offered = Counter(tool["name"] for c in cases for tool in c["tools"])

    def lookups(name):
        return name.startswith("lookup_")

    def summarize(group):
        lengths = [len(c["query"].split()) for c in group]
        return {
            "n": len(group),
            "digit_cases": sum(lexical_features(c["query"])[0] for c in group),
            "formatted_id_cases": sum(lexical_features(c["query"])[1] for c in group),
            "digit_or_formatted_id_cases": sum(any(lexical_features(c["query"])) for c in group),
            "query_words": {"min": min(lengths), "median": median(lengths), "max": max(lengths)}
            if lengths
            else None,
            "tool_counts": distribution(len(c["tools"]) for c in group),
            "required_counts_offered": distribution(
                len(tool["parameters"]["required"]) for c in group for tool in c["tools"]
            ),
            "required_counts_selected": distribution(
                len(
                    next(
                        tool["parameters"]["required"]
                        for tool in c["tools"]
                        if tool["name"] == call["name"]
                    )
                )
                for c in group
                for call in c["target"]["calls"]
            ),
            "call_counts": distribution(len(c["target"]["calls"]) for c in group),
            "lookup_offered_cases": sum(any(lookups(t["name"]) for t in c["tools"]) for c in group),
            "lookup_selected_cases": sum(
                any(lookups(t["name"]) for t in c["target"]["calls"]) for c in group
            ),
        }

    lengths = [len(c["query"].split()) for c in cases]
    tool_counts = [len(c["tools"]) for c in cases]
    required = [max(len(t["parameters"]["required"]) for t in c["tools"]) for c in cases]
    structural = {
        f"{label}>{threshold}": [value > threshold for value in values]
        for label, values in (
            ("query_words", lengths),
            ("tools", tool_counts),
            ("most_required_fields", required),
        )
        for threshold in sorted(set(values))
    }
    audited_a = [bool(AUDITED_IDENTIFIER.search(c["query"])) for c in cases]
    audited_b = [required_id(c) for c in cases]
    equality = [a == b for a, b in zip(audited_a, audited_b, strict=True)]
    query_features = {
        "audited_identifier": audited_a,
        "digit": digit,
        "formatted_id": formatted,
        "digit_or_formatted_id": identifiers,
        **{f"word:{word}": [word in terms for terms in word_sets] for word in vocab},
        **{name: flags for name, flags in structural.items() if name.startswith("query_words")},
    }
    schema_features = {
        "required_suffix_id": audited_b,
        "lookup_offered": [any(lookups(t["name"]) for t in c["tools"]) for c in cases],
        "numeric_parameter_offered": [
            any(
                field["type"] in ("integer", "number")
                for tool in c["tools"]
                for field in tool["parameters"]["properties"].values()
            )
            for c in cases
        ],
        "nested_parameter_offered": [
            any(
                field["type"] in ("array", "object")
                for tool in c["tools"]
                for field in tool["parameters"]["properties"].values()
            )
            for c in cases
        ],
        **{name: flags for name, flags in structural.items() if not name.startswith("query_words")},
    }
    return {
        "overall": summarize(cases),
        "categories": {
            cat: summarize([c for c in cases if c["category"] == cat]) for cat in CATEGORIES
        },
        "tool_selection_frequency": {
            name: {"offered": count, "selected_calls": selections[name]}
            for name, count in sorted(offered.items())
        },
        "lookup_selected_calls": sum(n for name, n in selections.items() if lookups(name)),
        "repeated_name_cases": sum(
            len(c["target"]["calls"]) > len({call["name"] for call in c["target"]["calls"]})
            for c in cases
        ),
        "identical_duplicate_call_cases": sum(
            len(c["target"]["calls"]) > len({canonical(call) for call in c["target"]["calls"]})
            for c in cases
        ),
        "heuristic_abstention": {
            "identifier_positive": accuracy(identifiers, gold),
            "digit_positive": accuracy(digit, gold),
            "formatted_id_positive": accuracy(formatted, gold),
            "best_one_feature_lexical": best_stump(
                {
                    key: value
                    for key, value in query_features.items()
                    if not key.startswith("query_words")
                },
                gold,
            ),
            "best_one_feature_shape": best_stump(structural, gold),
            "audited_identifier_and_required_id": {
                "query_regex": AUDITED_IDENTIFIER.pattern,
                "schema_feature": "Any offered tool has a top-level required parameter ending in _id",
                "cells": contingency(audited_a, audited_b, gold),
                "equal_predicts_positive": accuracy(equality, gold),
                "unequal_predicts_positive": accuracy([not flag for flag in equality], gold),
            },
            "best_query_schema_pair": best_mixed_rule(query_features, schema_features, gold),
            "interpretation": "In-draft binary accuracy for empty vs nonempty targets. Both polarities are checked for each stump.",
        },
    }


def check_corrected(before, after):
    require(
        before["overall"]["n"] == after["overall"]["n"] == 100
        and all(group["n"] == 25 for group in after["categories"].values()),
        "Correction must preserve all category counts",
    )
    for key in ("best_one_feature_lexical", "best_one_feature_shape"):
        require(
            after["heuristic_abstention"][key]["accuracy"] <= 0.80,
            f"Shortcut still separates abstention too strongly: {key}",
        )
    audit = after["heuristic_abstention"]["audited_identifier_and_required_id"]
    require(
        all(cell["positive"] and cell["negative"] for cell in audit["cells"])
        and max(
            audit[key]["accuracy"]
            for key in ("equal_predicts_positive", "unequal_predicts_positive")
        )
        <= 0.70,
        "The audited identifier and required-ID shortcut still separates abstention",
    )
    require(
        after["heuristic_abstention"]["best_query_schema_pair"]["accuracy"] <= 0.85,
        "A simple query/schema feature combination still separates abstention too strongly",
    )
    require(
        after["lookup_selected_calls"] > 0
        and {"2", "3", "4"} <= after["categories"]["multiple-calls"]["call_counts"].keys()
        and after["identical_duplicate_call_cases"] > 0
        and any(int(count) > 1 for count in after["overall"]["required_counts_selected"]),
        "Corrected draft lacks required tool and call diversity",
    )
