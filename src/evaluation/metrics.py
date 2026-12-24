import math
import random
from collections import Counter, defaultdict
from statistics import mean


def _rates(counts, denominator):
    return {name: count / denominator if denominator else None for name, count in counts.items()}


def percentile(ordered, q):
    if not ordered:
        return None
    index = q * (len(ordered) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def summarize(rows):
    n = len(rows)
    counts = {
        "exact_call_accuracy": sum(row["exact_call_correct"] for row in rows),
        "json_validity": sum(row["json_valid"] for row in rows),
        "schema_validity": sum(row["schema_valid"] for row in rows),
        "tool_selection_accuracy": sum(row["tool_selection_correct"] for row in rows),
        "argument_example_accuracy": sum(row["argument_correct"] for row in rows),
        "unsupported_tool_rate": sum("unknown_tool" in row["error_flags"] for row in rows),
        "empty_call_rate": sum(row["empty_calls"] for row in rows),
        "truncation_rate": sum(row["truncated"] for row in rows),
        "generation_failure_rate": sum(bool(row["runtime_failure"]) for row in rows),
    }
    denominators = dict.fromkeys(counts, n)
    counts["argument_exact_accuracy"] = sum(row["matched_arguments"] for row in rows)
    denominators["argument_exact_accuracy"] = sum(row["reference_calls"] for row in rows)
    rates = {
        name: _rates({name: count}, denominators[name])[name] for name, count in counts.items()
    }
    tokens = sorted(row["generated_tokens"] for row in rows if not row["runtime_failure"])
    return {
        "n": n,
        "rates": rates,
        "numerators": counts,
        "denominators": denominators,
        "generated_tokens": {
            "n": len(tokens),
            "mean": mean(tokens) if tokens else None,
            **{f"p{q}": percentile(tokens, q / 100) for q in (50, 90, 95, 99)},
        },
        "primary_errors": dict(Counter(row["error_category"] or "none" for row in rows)),
        "diagnostic_flags": dict(Counter(flag for row in rows for flag in row["error_flags"])),
    }


def report(predictions, references, batches):
    groups = defaultdict(list)
    for key in (
        *(f"calls:{kind}" for kind in ("abstention", "single", "multiple")),
        *(f"prompt_up_to:{bound}" for bound in (256, 512, 1024, 1536)),
        *(f"tool_count:{count}" for count in range(17)),
    ):
        groups[key] = []
    for prediction, reference in zip(predictions, references):
        count = prediction["reference_calls"]
        call_group = "abstention" if count == 0 else "single" if count == 1 else "multiple"
        length = prediction["prompt_tokens"]
        bucket = next(bound for bound in (256, 512, 1024, 1536) if length <= bound)
        for key in (
            f"calls:{call_group}",
            f"prompt_up_to:{bucket}",
            f"tool_count:{len(reference['tools'])}",
        ):
            groups[key].append(prediction)
    seconds = [batch["batch_seconds"] for batch in batches if batch["batch_seconds"] is not None]
    return {
        "overall": summarize(predictions),
        "subgroups": {key: summarize(group) for key, group in sorted(groups.items())},
        "timing": {
            "timed_batches": len(seconds),
            "sum_batch_wall_seconds": sum(seconds),
            "median_batch_wall_seconds": percentile(sorted(seconds), 0.5),
        },
    }


def paired_bootstrap(baseline, constrained, *, seed=42, resamples=2000):
    if len(baseline) != len(constrained) or not baseline:
        raise ValueError("Paired bootstrap requires aligned nonempty observations")
    differences = [
        int(right) - int(left) for left, right in zip(baseline, constrained, strict=True)
    ]
    rng = random.Random(seed)
    n = len(differences)
    estimates = sorted(100 * mean(rng.choices(differences, k=n)) for _ in range(resamples))
    return {
        "seed": seed,
        "resamples": resamples,
        "lower_pp": percentile(estimates, 0.025),
        "upper_pp": percentile(estimates, 0.975),
    }


def paired_comparison(left, right, *, expected_count=1000):
    by_id = [{row["example_id"]: row for row in arm} for arm in (left, right)]
    if (
        len(left) != expected_count
        or len(right) != expected_count
        or any(len(arm) != expected_count for arm in by_id)
        or by_id[0].keys() != by_id[1].keys()
    ):
        raise ValueError("Complete, unique, identical validation ID sets are required")
    baseline, constrained = ([arm[id]["exact_call_correct"] for id in sorted(arm)] for arm in by_id)
    transitions = Counter(zip(baseline, constrained, strict=True))
    b0, b1 = summarize(left), summarize(right)
    return {
        "scope": "selected validation",
        "n": expected_count,
        "b0": b0,
        "b1": b1,
        "difference_pp": {
            metric: (b1["rates"][metric] - value) * 100
            if value is not None and b1["rates"][metric] is not None
            else None
            for metric, value in b0["rates"].items()
        },
        "both_correct": transitions[True, True],
        "both_incorrect": transitions[False, False],
        "corrected": transitions[False, True],
        "made_incorrect": transitions[True, False],
        "exact_call_ci": paired_bootstrap(baseline, constrained),
    }
