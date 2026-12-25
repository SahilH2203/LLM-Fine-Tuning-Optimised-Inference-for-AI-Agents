import os
import subprocess
import sys

import pytest

from src.config import ROOT
from src.training.phase3 import checkpoint, expected_lr, read

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not os.getenv("PHASE3_GPU_PREPARED"),
        reason="Requires prepared Phase 3 data and a Kaggle T4",
    ),
]


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_phase3_gpu_resume_and_reload(method, tmp_path):
    def phase(*args):
        process = subprocess.run(
            [sys.executable, "-m", "scripts.phase3", *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert process.returncode == 0, process.stdout + process.stderr

    prepared = os.environ["PHASE3_GPU_PREPARED"]
    interrupted, resumed, fresh, reload = (
        tmp_path / name for name in ("interrupted", "resumed", "fresh", "reload")
    )
    common = ["--method", method, "--prepared", prepared]
    phase("preflight", *common, "--output", interrupted, "--stop-after", 2)
    previous = interrupted / "checkpoints/checkpoint-2"
    phase("resume", *common, "--preflight", "--checkpoint", previous, "--output", resumed)
    final = resumed / "checkpoints/checkpoint-4"
    initial, restored = checkpoint(previous), checkpoint(final)
    assert restored["restores"][-1]["step"] == 2
    assert restored["steps"][:2] == initial["steps"]
    assert restored["steps"][2]["learning_rate"] == pytest.approx(expected_lr(2, 1250, 0.03, 1e-4))
    assert restored["counts"]["trainable"] == 18_464_768
    assert restored["adapter_sha256"] != initial["adapter_sha256"]
    phase("verify-adapter", "--checkpoint", final, "--output", reload)
    assert read(reload / "adapter_reload.json")["status"] == "PASS"
    phase("preflight", *common, "--output", fresh)
    continuous = checkpoint(fresh / "checkpoints/checkpoint-4")
    assert restored["initial_adapter_sha256"] == continuous["initial_adapter_sha256"]
    assert [row["loss"] for row in restored["steps"]] == pytest.approx(
        [row["loss"] for row in continuous["steps"]], rel=1e-4
    )
