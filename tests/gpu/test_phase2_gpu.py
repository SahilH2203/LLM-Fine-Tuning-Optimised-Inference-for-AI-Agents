import json
import os
import subprocess
import sys

import pytest

from src.config import ROOT

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not os.getenv("PHASE2_GPU_ARCHIVE"), reason="Requires Phase 2 Kaggle GPU evidence"
    ),
]


@pytest.mark.parametrize("mode", ["B0", "B1"])
def test_real_baseline_smoke(mode, tmp_path):
    directory = tmp_path / mode
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.phase2",
            "smoke",
            "--mode",
            mode,
            "--archive",
            os.environ["PHASE2_GPU_ARCHIVE"],
            "--compat",
            os.environ[f"PHASE2_GPU_{mode}_CHECK"],
            "--run",
            str(directory),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    scores = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    assert scores["overall"]["n"] == 20
    assert scores["overall"]["rates"]["generation_failure_rate"] == 0
    if mode == "B1":
        predictions = [
            json.loads(line)
            for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert all(row["json_valid"] for row in predictions if not row["truncated"])
        assert any(row["json_valid"] and not row["truncated"] for row in predictions)
