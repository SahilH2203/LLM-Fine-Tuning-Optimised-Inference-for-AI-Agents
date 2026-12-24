import json
import math
import re

from src.repro import canonical

ALIASES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}
OPTIONAL = re.compile(r",\s*optional\s*$", re.IGNORECASE)
INLINE_DEFAULT = re.compile(
    r""",\s*default\s*(?:=\s*|\s+)(?:'[^'\r\n]*'|"[^"\r\n]*"|[-+]?\d+(?:\.\d+)?)\s*$""",
    re.IGNORECASE,
)
ANNOTATIONS = {"description", "default", "title", "examples"}


class InvalidRecord(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return result


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON constant")


def _read_json(value, reason):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        raise InvalidRecord(reason) from None


def _identifier(value):
    return isinstance(value, str) and bool(value) and not any(char.isspace() for char in value)


def _type_schema(text):
    text = text.strip().lower()
    if text in ALIASES:
        return {"type": ALIASES[text]}
    array = re.fullmatch(r"(?:list|array)\[(.+)\]", text)
    if array:
        return {"type": "array", "items": _parameter({"type": array[1]})[0]}
    mapping = re.fullmatch(r"(?:dict|object)\[\s*(?:str|string)\s*,\s*(.+)\]", text)
    if mapping:
        return {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": _parameter({"type": mapping[1]})[0],
        }
    if re.fullmatch(r"union\[\s*(?:int\s*,\s*float|float\s*,\s*int)\s*\]", text):
        return {"type": "number"}
    raise InvalidRecord("unsupported_schema")


def _object(properties, required=None, additional=False, *, flat=False):
    if not isinstance(properties, dict):
        raise InvalidRecord("unsupported_schema")
    if required is not None and (
        not isinstance(required, list)
        or any(not isinstance(name, str) or name not in properties for name in required)
        or len(required) != len(set(required))
    ):
        raise InvalidRecord("unsupported_schema")
    schemas, required_names = {}, []
    for name, field in properties.items():
        if not isinstance(name, str) or not name.strip():
            raise InvalidRecord("unsupported_schema")
        schemas[name], flag = _parameter(field)
        if required is not None:
            in_list = name in required
            if flag is not None and flag != in_list:
                raise InvalidRecord("unsupported_schema")
            flag = in_list
        elif flag is None:
            flag = flat
        if flag:
            required_names.append(name)
    return {
        "type": "object",
        "properties": schemas,
        "required": sorted(required_names),
        "additionalProperties": additional,
    }


def _parameter(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("type"), str):
        raise InvalidRecord("unsupported_schema")
    # Some APIGen declarations put the default annotation after the type.
    # Optionality still comes only from an explicit flag or qualifier.
    declared = INLINE_DEFAULT.sub("", raw["type"])
    optional = OPTIONAL.search(declared)
    schema = _type_schema(declared[: optional.start()] if optional else declared)
    required = raw.get("required")
    kind = schema["type"]
    nested_required = kind == "object" and isinstance(required, list)
    if (
        "required" in raw
        and type(required) is not bool
        and not nested_required
        or optional
        and required is True
    ):
        raise InvalidRecord("unsupported_schema")
    flag = False if optional else (None if nested_required else required)
    allowed = {"type", "required", "enum"} | ANNOTATIONS

    if kind == "array":
        allowed.add("items")
        if "items" in raw:
            items, item_flag = _parameter(raw["items"])
            if item_flag is not None or ("items" in schema and schema["items"] != items):
                raise InvalidRecord("unsupported_schema")
            schema["items"] = items
        if "items" not in schema:
            raise InvalidRecord("incomplete_schema")
    if kind == "object":
        allowed.update(("properties", "additionalProperties"))
        if any(key in raw for key in ("properties", "additionalProperties")) or nested_required:
            if "properties" in schema:
                raise InvalidRecord("unsupported_schema")
            additional = raw.get("additionalProperties", False)
            if additional is not False:
                additional, additional_flag = _parameter(additional)
                if additional_flag is not None:
                    raise InvalidRecord("unsupported_schema")
            schema = _object(
                raw.get("properties", {}),
                required if nested_required else None,
                additional,
            )
        if "properties" not in schema:
            raise InvalidRecord("incomplete_schema")
    if raw.keys() - allowed:
        raise InvalidRecord("unsupported_schema")
    if "description" in raw:
        if not isinstance(raw["description"], str):
            raise InvalidRecord("unsupported_schema")
        schema["description"] = raw["description"]
    if "enum" in raw:
        values = raw["enum"]
        if (
            not isinstance(values, list)
            or not values
            or not all(_valid_value(schema, value) for value in values)
        ):
            raise InvalidRecord("unsupported_schema")
        schema["enum"] = sorted(values, key=canonical)
    return schema, flag


def _valid_value(schema, value):
    if "enum" in schema and not any(
        canonical(option) == canonical(value) for option in schema["enum"]
    ):
        return False
    kind = schema["type"]
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return type(value) is int or (type(value) is float and value.is_integer())
    if kind == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if kind == "boolean":
        return type(value) is bool
    if kind == "array":
        return isinstance(value, list) and all(
            _valid_value(schema["items"], item) for item in value
        )
    if not isinstance(value, dict) or not set(schema["required"]) <= value.keys():
        return False
    properties = schema["properties"]
    for name, item in value.items():
        field = properties.get(name, schema["additionalProperties"])
        if field is False or not _valid_value(field, item):
            return False
    return True


def _tool(raw):
    if not isinstance(raw, dict) or not _identifier(raw.get("name")):
        raise InvalidRecord("malformed_tools")
    description = raw.get("description")
    params = raw.get("parameters")
    if not isinstance(description, str) or not isinstance(params, dict):
        raise InvalidRecord("malformed_tools")
    if isinstance(params.get("type"), str):
        schema, flag = _parameter(params)
        if (
            flag is not None
            or schema["type"] != "object"
            or schema["additionalProperties"] is not False
        ):
            raise InvalidRecord("unsupported_schema")
    else:
        schema = _object(params, flat=True)
    return {"name": raw["name"], "description": description, "parameters": schema}


def normalize_record(raw, revision, max_tools):
    if not isinstance(raw, dict) or not isinstance(raw.get("query"), str):
        raise InvalidRecord("malformed_query")
    query = " ".join(raw["query"].split())
    if not query:
        raise InvalidRecord("malformed_query")
    source_tools = _read_json(raw.get("tools"), "malformed_tools")
    if not isinstance(source_tools, list):
        raise InvalidRecord("malformed_tools")
    if len(source_tools) > max_tools:
        raise InvalidRecord("too_many_tools")
    answers = _read_json(raw.get("answers"), "malformed_answers")
    if not isinstance(answers, list):
        raise InvalidRecord("malformed_answers")

    try:
        tools = sorted((_tool(tool) for tool in source_tools), key=lambda tool: tool["name"])
        catalogue = {tool["name"]: tool["parameters"] for tool in tools}
        if len(catalogue) != len(tools):
            raise InvalidRecord("duplicate_tool_names")
        calls = []
        for answer in answers:
            if not isinstance(answer, dict) or not _identifier(answer.get("name")):
                raise InvalidRecord("malformed_answers")
            name = answer["name"]
            if name not in catalogue:
                raise InvalidRecord("unknown_tool")
            arguments = _read_json(answer.get("arguments"), "malformed_arguments")
            if not isinstance(arguments, dict):
                raise InvalidRecord("malformed_arguments")
            if not set(catalogue[name]["required"]) <= arguments.keys():
                raise InvalidRecord("missing_required_arguments")
            if not _valid_value(catalogue[name], arguments):
                raise InvalidRecord("invalid_arguments")
            calls.append({"name": name, "arguments": arguments})
        record = {
            "query": query,
            "tools": tools,
            "target": {"calls": sorted(calls, key=canonical)},
            "source_revision": revision,
        }
        canonical(record).encode("utf-8")
        return record
    except InvalidRecord:
        raise
    except (ValueError, RecursionError):
        raise InvalidRecord("malformed_record") from None
