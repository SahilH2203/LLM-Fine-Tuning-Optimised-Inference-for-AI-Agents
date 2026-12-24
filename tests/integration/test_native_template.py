import json
import os
from pathlib import Path

import pytest

from src.config import load_config
from src.data.fixtures import build_fixtures
from src.training.model import tokenizer_for


@pytest.mark.parametrize("length", [2048, 1024])
def test_pinned_qwen_template(length):
    revision_record = os.getenv("PHASE0_REVISIONS")
    if not revision_record:
        pytest.skip("Set PHASE0_REVISIONS to the pinned Hub access record for the tokenizer test")
    config = load_config(sequence_length=length)
    config["revisions"] = json.loads(Path(revision_record).read_text())["revisions"]
    fixtures = build_fixtures(tokenizer_for(config), config)
    assert len(fixtures["rows"]) == 16
    assert max(len(row["input_ids"]) for row in fixtures["rows"]) <= length
    assert max(len(row["input_ids"]) for row in fixtures["rows"]) >= length * 0.8
