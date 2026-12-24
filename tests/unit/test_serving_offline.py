import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.serving.offline import check_xgrammar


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
    matcher.accept_string.side_effect = [True, True, False, False]

    check_xgrammar(object(), 128)

    compile_schema = module.GrammarCompiler.return_value.compile_json_schema
    compile_schema.assert_called_once()
    (serialized,), _ = compile_schema.call_args
    call_schema = json.loads(serialized)["properties"]["calls"]["items"]
    assert list(call_schema["properties"]) == ["name", "arguments"]


@pytest.mark.parametrize(
    ("outcomes", "case", "expected", "actual"),
    [
        ([True, False], "nested arguments", True, False),
        ([True, True, True], "extra envelope field", False, True),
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
