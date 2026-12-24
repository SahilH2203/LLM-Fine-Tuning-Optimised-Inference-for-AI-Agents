import json

import pytest

from src.evaluation.metrics import paired_bootstrap, paired_comparison, report, summarize
from src.evaluation.scoring import score_prediction, strict_json

TOOLS = [
    {
        "name": name,
        "parameters": {
            "type": "object",
            "required": ["id"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "integer"},
                "details": {
                    "type": "object",
                    "required": ["order"],
                    "additionalProperties": False,
                    "properties": {"order": {"type": "array", "items": {"type": "boolean"}}},
                },
            },
        },
    }
    for name in ("get", "other")
]


def call(value=1, *, name="get", **kwargs):
    return {"name": name, "arguments": {"id": value, **kwargs}}


def scored(value, reference=(), **outcome):
    return score_prediction(
        {
            "raw_text": value if isinstance(value, str) else json.dumps({"calls": value}),
            **outcome,
        },
        list(reference),
        TOOLS,
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"calls":[],"calls":[]}',
        '{"calls":[{"name":"get","arguments":{"id":1,"id":2}}]}',
        "NaN",
        "Infinity",
        "-Infinity",
        '{"a":1e999}',
        ' ```json\n{"calls":[]}\n```',
        '{"calls":[]} trailing',
        "",
        '{"calls":[],}',
    ],
)
def test_strict_json_rejects_invalid_text(text):
    with pytest.raises((ValueError, TypeError)):
        strict_json(text)
    assert scored(text)["error_category"] == "invalid_json"


@pytest.mark.parametrize(
    ("output", "category"),
    [
        ('{"calls":[],"extra":0}', "invalid_output_structure"),
        ('{"calls":[{"name":"get","arguments":{"id":1},"extra":0}]}', "invalid_output_structure"),
        ([call(name="unknown")], "unknown_tool"),
        ([{"name": "get", "arguments": {}}], "missing_required_argument"),
        ([call(extra=1)], "unexpected_argument"),
        ([call(True)], "incorrect_argument_type"),
        ([call(details={"order": [True], "extra": 0})], "unexpected_argument"),
        ([call(details={})], "missing_required_argument"),
        ([call(details={"order": [1]})], "incorrect_argument_type"),
        ([call(1, name="other")], "incorrect_tool_selection"),
        ([call(2)], "incorrect_argument_value"),
        ([call(), call()], "incorrect_call_multiplicity"),
        ([], "incorrect_abstention"),
    ],
)
def test_taxonomy(output, category):
    result = scored(output, [call()])
    assert result["error_category"] == category
    assert not result["exact_call_correct"]


def test_order_multiplicity_and_deterministic_matching():
    a, b, c = call(1), call(2), call(3, name="other")
    assert scored([b, a, c, a], [c, a, a, b])["exact_call_correct"]
    result = scored([call(2), call(1), call(3)], [call(2), call(2), call(1)])
    assert result["tool_selection_correct"]
    assert result["matched_arguments"] == 2 and not result["exact_call_correct"]
    assert scored([call(1.0)], [call(1)])["exact_call_correct"]
    assert not scored(
        [call(details={"order": [True, False]})], [call(details={"order": [False, True]})]
    )["exact_call_correct"]


def test_abstention_runtime_and_truncation_denominators():
    def row(id, result, generated=3, failure=None):
        return {
            "example_id": id,
            "generated_tokens": generated,
            "runtime_failure": failure,
            "prompt_tokens": 200,
            **result,
        }

    rows = [
        row("1", scored([])),
        row("2", scored([call()], [call()], finish_reason="length")),
        row("3", scored("", [call()], runtime_failure="RuntimeError"), 0, "RuntimeError"),
    ]
    assert rows[0]["exact_call_correct"]
    assert rows[1]["schema_valid"] and not rows[1]["exact_call_correct"]
    summary = summarize(rows)
    assert summary["rates"]["exact_call_accuracy"] == 1 / 3
    assert summary["rates"]["generation_failure_rate"] == 1 / 3
    assert summary["rates"]["schema_validity"] == 2 / 3
    assert summary["denominators"]["argument_exact_accuracy"] == 2
    assert summary["generated_tokens"]["n"] == 2
    strata = report(rows, [{"tools": TOOLS}] * 3, [{"batch_seconds": 1.5}])
    assert strata["subgroups"]["prompt_up_to:256"]["n"] == 3
    assert strata["subgroups"]["calls:single"]["n"] == 2


def test_paired_alignment_and_reproducible_confidence_interval():
    def prediction(id, correct):
        result = scored([call(1 if correct else 2)], [call()])
        return {"example_id": id, "generated_tokens": 2, "runtime_failure": None, **result}

    left = [prediction("a", True), prediction("b", False), prediction("c", False)]
    right = [prediction("c", False), prediction("b", True), prediction("a", True)]
    result = paired_comparison(left, right, expected_count=3)
    assert result["corrected"] == result["both_correct"] == result["both_incorrect"] == 1
    assert result["made_incorrect"] == 0
    assert result["difference_pp"]["exact_call_accuracy"] == pytest.approx(100 / 3)
    assert result["exact_call_ci"] == paired_bootstrap([True, False, False], [True, True, False])
    with pytest.raises(ValueError, match="identical"):
        paired_comparison(left, [*right[:2], right[1]], expected_count=3)
