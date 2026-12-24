import json

import pytest

from src.data.schema import InvalidRecord, normalize_record

REVISION = "a" * 40


def record(parameters, arguments, query="  Look   it up  "):
    return {
        "query": query,
        "tools": json.dumps(
            [{"name": "lookup.record", "description": "Find it", "parameters": parameters}]
        ),
        "answers": json.dumps([{"name": "lookup.record", "arguments": arguments}]),
    }


def test_source_aliases_nested_fields_and_original_arguments():
    params = {
        "matrix": {"type": "List[List[int]]", "required": True},
        "flags": {"type": "Dict[str, bool]"},
        "metadata": {
            "type": "object",
            "properties": {
                "label": {"type": "str"},
                "count": {"type": "int", "required": True},
            },
        },
        "route": {"type": "str, optional", "default": ""},
    }
    arguments = {
        "matrix": [[2, 0], [-1]],
        "flags": {"on": False},
        "metadata": {"count": 0, "label": "Ä  BC"},
    }
    normalized = normalize_record(record(params, arguments), REVISION, 16)
    assert normalized["query"] == "Look it up"
    assert normalized["target"]["calls"][0]["arguments"] == arguments
    assert normalized["source_revision"] == REVISION
    schema = normalized["tools"][0]["parameters"]
    assert schema["required"] == ["flags", "matrix", "metadata"]
    assert schema["properties"]["metadata"]["required"] == ["count"]
    assert schema["properties"]["flags"]["additionalProperties"] == {"type": "boolean"}
    assert schema["properties"]["matrix"]["items"]["items"] == {"type": "integer"}


@pytest.mark.parametrize(
    ("parameter", "args", "reason"),
    [
        ({"type": "int"}, {}, "missing_required_arguments"),
        ({"type": "int"}, {"value": True}, "invalid_arguments"),
        ({"type": "number"}, {"value": False}, "invalid_arguments"),
        ({"type": "bool"}, {"value": 1}, "invalid_arguments"),
        ({"type": "int"}, {"value": 0, "other": True}, "invalid_arguments"),
        ({"type": "list"}, {"value": []}, "incomplete_schema"),
        ({"type": "dict"}, {"value": {}}, "incomplete_schema"),
        ({"type": "List[int]"}, {"value": [1, True]}, "invalid_arguments"),
        ({"type": "str, optional", "required": True}, {}, "unsupported_schema"),
        ({"type": "int", "minimum": 0}, {"value": 1}, "unsupported_schema"),
        ({"type": "List[Tuple[int, int]]"}, {"value": [[1, 2]]}, "unsupported_schema"),
    ],
)
def test_quarantine_without_type_coercion(parameter, args, reason):
    with pytest.raises(InvalidRecord, match=f"^{reason}$"):
        normalize_record(record({"value": parameter}, args), REVISION, 16)


def test_optional_fields_and_supported_explicit_schema():
    params = {
        "type": "object",
        "required": ["value"],
        "properties": {
            "value": {"type": "number"},
            "flag": {"type": "boolean"},
        },
        "additionalProperties": False,
    }
    result = normalize_record(record(params, {"value": 1.25}), REVISION, 16)
    assert result["target"]["calls"][0]["arguments"] == {"value": 1.25}
    result = normalize_record(
        record({"value": {"type": "int", "required": False}}, {}), REVISION, 16
    )
    assert result["target"]["calls"][0]["arguments"] == {}


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("query", None, "malformed_query"),
        ("tools", "not valid JSON", "malformed_tools"),
        ("tools", [{"name": "one"}] * 17, "too_many_tools"),
        (
            "answers",
            '[{"name":"lookup.record","name":"other","arguments":{}}]',
            "malformed_answers",
        ),
        ("answers", [{"name": "other", "arguments": {}}], "unknown_tool"),
        ("answers", [{"name": "lookup.record", "arguments": "[]"}], "malformed_arguments"),
        ("answers", [{"name": "lookup.record", "arguments": {"value": None}}], "invalid_arguments"),
    ],
)
def test_malformed_records(key, value, reason):
    raw = record({"value": {"type": "int"}}, {"value": 1})
    raw[key] = value
    with pytest.raises(InvalidRecord, match=f"^{reason}$"):
        normalize_record(raw, REVISION, 16)


def test_preserve_repeated_calls_and_list_order():
    raw = record({"value": {"type": "List[str]"}}, {"value": ["two", "one"]})
    call = json.loads(raw["answers"])[0]
    raw["answers"] = [call, call]
    calls = normalize_record(raw, REVISION, 16)["target"]["calls"]
    assert calls == [call, call]


@pytest.mark.parametrize(
    "declaration", ["str, optional, default='20'", "str, optional, default 'London'"]
)
def test_inline_default_keeps_explicit_optional_qualifier(declaration):
    result = normalize_record(record({"value": {"type": declaration}}, {}), REVISION, 16)
    assert result["tools"][0]["parameters"]["required"] == []
    assert result["target"]["calls"][0]["arguments"] == {}


def test_inline_default_alone_does_not_remove_required_presence():
    with pytest.raises(InvalidRecord, match="missing_required_arguments"):
        normalize_record(record({"value": {"type": "int, default=42"}}, {}), REVISION, 16)


def test_integral_json_number_keeps_its_original_representation():
    parameters = {"value": {"type": "int"}}
    row = normalize_record(record(parameters, {"value": 4.0}), REVISION, 16)
    assert type(row["target"]["calls"][0]["arguments"]["value"]) is float
    with pytest.raises(InvalidRecord, match="invalid_arguments"):
        normalize_record(record(parameters, {"value": 4.1}), REVISION, 16)
