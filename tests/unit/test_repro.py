import json
import random
import shutil
import subprocess

import pytest

from src.config import load_config
from src.data.access import resolve_revisions
from src.evaluation.report import collect_report
from src.repro import (
    Pending,
    artifact_checksums,
    checksum,
    event,
    git_state,
    run_id,
    seed_everything,
    write_json,
)


def test_seed_and_run_ids():
    seed_everything(42)
    first = [random.random() for _ in range(4)]
    seed_everything(42)
    assert first == [random.random() for _ in range(4)]
    assert run_id("inventory") != run_id("inventory")


def test_artifact_checksums_and_events(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"a": 1})
    write_json(tmp_path / "manifest.json", {"status": "PASS"})
    event(tmp_path, "success", sample=42)
    files = artifact_checksums(tmp_path)
    assert set(files) == {"result.json", "metrics.jsonl"}
    assert files["result.json"] == checksum(path)
    assert json.loads((tmp_path / "metrics.jsonl").read_text())["sample"] == 42
    write_json(path, {"a": 2})
    assert files["result.json"] != checksum(path)


@pytest.mark.skipif(not shutil.which("git"), reason="Git unavailable")
def test_unborn_and_dirty_git(tmp_path):
    subprocess.run(["git", "init", "-b", "main", str(tmp_path)], check=True, capture_output=True)
    assert git_state(tmp_path) == {"commit": None, "branch": "main", "dirty": False, "status": []}
    (tmp_path / "file.txt").touch()
    assert git_state(tmp_path)["dirty"] is True
    assert git_state(tmp_path)["commit"] is None


def test_missing_hub_credentials(monkeypatch):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    with pytest.raises(Pending, match="authentication unavailable"):
        resolve_revisions(load_config()["data"])


def test_access_error_does_not_surface_credentials(monkeypatch):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "private-test-string")

    def denied(*args, **kwargs):
        raise RuntimeError("private-test-string")

    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", denied)
    with pytest.raises(Pending) as error:
        resolve_revisions(load_config()["data"])
    assert "private-test-string" not in str(error.value)


def test_report_rejects_tampered_result(tmp_path):
    result = tmp_path / "result.json"
    write_json(result, {"evidence": 1})
    write_json(
        tmp_path / "manifest.json",
        {
            "run_id": "trial",
            "artifact_checksums": {"result.json": checksum(result)},
        },
    )
    write_json(result, {"evidence": 2})
    with pytest.raises(ValueError, match="checksum mismatch"):
        collect_report([tmp_path])
