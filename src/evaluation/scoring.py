import json
from collections import Counter

from src.data.schema import _invalid_constant, _unique_object, _valid_value
from src.repro import canonical

ENVELOPE_SCHEMA = {
    "type": "object",
    "required": ["calls"],
    "additionalProperties": False,
    "properties": {
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "arguments"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object", "additionalProperties": True},
                },
            },
        }
    },
}
ERROR_PRECEDENCE = (
    "runtime_failure",
    "truncated_generation",
    "invalid_json",
    "invalid_output_structure",
    "unknown_tool",
    "missing_required_argument",
    "unexpected_argument",
    "incorrect_argument_type",
    "incorrect_abstention",
    "incorrect_tool_selection",
    "incorrect_call_multiplicity",
    "incorrect_argument_value",
)


def strict_json(text):
    parsed = json.loads(text, parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
    # Also reject finite JSON syntax that overflowed the decoder's numeric representation.
    canonical(parsed).encode("utf-8")
    return parsed


def valid_envelope(value):
    return (
        isinstance(value, dict)
        and value.keys() == {"calls"}
        and isinstance(value["calls"], list)
        and all(
            isinstance(call, dict)
            and call.keys() == {"name", "arguments"}
            and isinstance(call["name"], str)
            and isinstance(call["arguments"], dict)
            for call in value["calls"]
        )
    )


def argument_errors(schema, value):
    if _valid_value(schema, value):
        return set()
    # An enum mismatch is a value error only when the underlying type is valid.
    if "enum" in schema:
        underlying = {key: val for key, val in schema.items() if key != "enum"}
        if _valid_value(underlying, value):
            return {"incorrect_argument_value"}
    kind = schema["type"]
    if kind == "object" and isinstance(value, dict):
        errors = set()
        if set(schema["required"]) - value.keys():
            errors.add("missing_required_argument")
        for name, argument in value.items():
            field = schema["properties"].get(name, schema["additionalProperties"])
            if field is False:
                errors.add("unexpected_argument")
            else:
                errors.update(argument_errors(field, argument))
        return errors
    if kind == "array" and isinstance(value, list):
        return set().union(*(argument_errors(schema["items"], item) for item in value))
    return {"incorrect_argument_type"}


def _value_key(value):
    if isinstance(value, dict):
        return ("object", tuple((k, _value_key(v)) for k, v in sorted(value.items())))
    if isinstance(value, list):
        return ("array", tuple(map(_value_key, value)))
    if type(value) in (int, float):
        return ("number", value)
    return (type(value).__name__, value)


def _argument_matches(predictions, references):
    # Exact-first matching within each name. Each Counter intersection consumes
    # a matching occurrence once and gives an order-independent maximum.
    actual = Counter((row["name"], _value_key(row["arguments"])) for row in predictions)
    expected = Counter((row["name"], _value_key(row["arguments"])) for row in references)
    return sum((actual & expected).values())


def score_prediction(record, reference, tools):
    flags = set()
    runtime = bool(record.get("runtime_failure"))
    truncated = bool(record.get("truncated")) or record.get("finish_reason") == "length"
    if runtime:
        flags.add("runtime_failure")
    if truncated:
        flags.add("truncated_generation")
    parsed = None
    json_valid = False
    if not runtime:
        try:
            parsed = strict_json(record["raw_text"])
            json_valid = True
        except (ValueError, TypeError, RecursionError, OverflowError):
            flags.add("invalid_json")
    schema_valid = tool_correct = argument_correct = empty = False
    matched = 0
    if json_valid and not valid_envelope(parsed):
        flags.add("invalid_output_structure")
    elif json_valid:
        calls = parsed["calls"]
        empty = not calls
        specifications = {tool["name"]: tool["parameters"] for tool in tools}
        schema_errors = set()
        valid_calls = []
        for call in calls:
            schema = specifications.get(call["name"])
            issues = (
                {"unknown_tool"} if schema is None else argument_errors(schema, call["arguments"])
            )
            if not issues:
                valid_calls.append(call)
            schema_errors.update(issues)
        flags.update(schema_errors)
        schema_valid = not schema_errors
        expected_names = Counter(call["name"] for call in reference)
        actual_names = Counter(call["name"] for call in calls)
        if bool(reference) != bool(calls):
            flags.add("incorrect_abstention")
        if set(expected_names) != set(actual_names):
            flags.add("incorrect_tool_selection")
        if len(reference) != len(calls) or any(
            expected_names[name] != actual_names[name]
            for name in expected_names.keys() & actual_names
        ):
            flags.add("incorrect_call_multiplicity")
        if _argument_matches(valid_calls, reference) < sum(
            (expected_names & actual_names).values()
        ):
            flags.add("incorrect_argument_value")
        if not truncated:
            matched = _argument_matches(valid_calls, reference)
            tool_correct = expected_names == actual_names
            argument_correct = schema_valid and tool_correct and matched == len(reference)
    ordered = [flag for flag in ERROR_PRECEDENCE if flag in flags]
    return {
        "parsed_output": parsed,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "tool_selection_correct": tool_correct,
        "argument_correct": argument_correct,
        "exact_call_correct": argument_correct,
        "matched_arguments": matched,
        "reference_calls": len(reference),
        "empty_calls": empty,
        "truncated": truncated,
        "error_category": ordered[0] if ordered else None,
        "error_flags": ordered,
    }
