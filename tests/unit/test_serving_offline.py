import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.serving.offline import check_xgrammar, schema_serialization


@pytest.fixture
def fake_xgrammar(monkeypatch):
    matcher = Mock()
    matcher.is_terminated.return_value = True
    module = SimpleNamespace(
        TokenizerInfo=Mock(),
        GrammarCompiler=Mock(),
        GrammarMatcher=Mock(return_value=matcher),
    )
    monkeypatch.setitem(sys.modules, "xgrammar", module)
    return module, matcher


def test_xgrammar_schema_preserves_call_property_order(fake_xgrammar):
    module, matcher = fake_xgrammar
    matcher.accept_string.side_effect = [True, True, True, True, False, False, False, False]

    check_xgrammar(object(), 128)

    compile_schema = module.GrammarCompiler.return_value.compile_json_schema
    compile_schema.assert_called_once()
    (serialized,), _ = compile_schema.call_args
    call_schema = json.loads(serialized)["properties"]["calls"]["items"]
    assert list(call_schema["properties"]) == ["name", "arguments"]


def test_xgrammar_checks_arguments_first_and_rejects_reverse(fake_xgrammar):
    module, matcher = fake_xgrammar
    matcher.accept_string.side_effect = [True, True, True, True, False, False, False, False, False]
    check_xgrammar(object(), 128, "arguments-first", verify_order=True)
    module.GrammarCompiler.return_value.compile_json_schema.assert_called_once_with(
        schema_serialization("arguments-first"), strict_mode=True
    )
    for index, order in ((1, ["arguments", "name"]), (-1, ["name", "arguments"])):
        text = matcher.accept_string.call_args_list[index].args[0]
        assert list(json.loads(text)["calls"][0]) == order


@pytest.mark.parametrize(
    ("outcomes", "case", "expected", "actual"),
    [
        ([True, True, True, False], "nested arguments", True, False),
        ([True, True, True, True, True], "extra envelope field", False, True),
    ],
)
def test_xgrammar_reports_failing_case(fake_xgrammar, outcomes, case, expected, actual):
    _, matcher = fake_xgrammar
    matcher.accept_string.side_effect = outcomes

    with pytest.raises(RuntimeError) as error:
        check_xgrammar(object(), 128)

    assert str(error.value) == (
        f"XGrammar compatibility case '{case}' failed "
        f"(expected accepted={expected}, actual accepted={actual})"
    )
