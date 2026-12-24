import pytest

from src.data.fixtures import case_for, fixture_digest
from src.prompting.chat import IGNORE, padded, supervised_example, verify_masks


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        prefix = [1, 8, 7]
        if kwargs["add_generation_prompt"]:
            return prefix
        return prefix + [ord(char) for char in messages[-1]["content"]] + [2, 10]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


def test_mask_checks_with_explicit_padding():
    tokenizer = FakeTokenizer()
    case = case_for("parcel", 0)
    row = supervised_example(tokenizer, case, {"input": 1536, "output": 512}, 2048)
    assert row["labels"][:3] == [IGNORE] * 3
    assert row["labels"][-1] == tokenizer.eos_token_id
    batch = padded([row], tokenizer.pad_token_id, len(row["input_ids"]) + 1)
    assert batch["labels"][0][-1] == IGNORE
    assert batch["attention_mask"][0][-1] == 0
    verify_masks([row], tokenizer)
    row["labels"][0] = row["input_ids"][0]
    with pytest.raises(ValueError, match="masking"):
        verify_masks([row], tokenizer)


def test_context_budget_never_truncates():
    with pytest.raises(ValueError, match="context"):
        supervised_example(
            FakeTokenizer(), case_for("invoice", 0), {"input": 1536, "output": 512}, 6
        )


def test_fixture_digest_tracks_order():
    assert fixture_digest({"order": ["1", "2"]}) != fixture_digest({"order": ["2", "1"]})
