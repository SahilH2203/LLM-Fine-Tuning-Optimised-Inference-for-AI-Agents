import json
import math
import os
import subprocess
import sys

import pytest

from src.config import ROOT

pytestmark = pytest.mark.gpu
PROFILE = os.environ.get("PHASE0_GPU_PROFILE")


@pytest.fixture(scope="module")
def execute(tmp_path_factory):
    directory = tmp_path_factory.mktemp("phase0 gpu")
    revision_record = os.environ.get("PHASE0_REVISIONS")
    if not revision_record:
        pytest.fail("Set PHASE0_REVISIONS before running GPU tests")

    def run(stage, *options):
        invocation = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.phase0",
                stage,
                "--output",
                str(directory),
                "--revisions",
                revision_record,
                *options,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert invocation.returncode == 0, invocation.stdout + invocation.stderr
        run_dir = sorted(directory.glob(f"*-{stage}-*"))[-1]
        return run_dir, json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    return run


@pytest.fixture(scope="module")
def fixture_file(execute):
    run_dir, result = execute("fixtures")
    assert result["mask_check"]
    return str(run_dir / "fixtures.json")


@pytest.mark.skipif(PROFILE != "training", reason="Requires PHASE0_GPU_PROFILE=training")
def test_unchanged_model(execute):
    _, result = execute("model-smoke")
    assert result["cases"][0]["completion_tokens"] > 0


@pytest.mark.skipif(PROFILE != "training", reason="Requires PHASE0_GPU_PROFILE=training")
@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_adapter_smoke(execute, fixture_file, method):
    run_dir, result = execute(f"smoke-{method}", "--fixtures", fixture_file)
    assert result["verified_global_step"] == len(result["losses"]) == 2
    assert result["resumed"]
    events = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert any(row["event"] == "rng_restored" for row in events)
    parameters = [row for row in events if row["event"] == "parameters"]
    assert len(parameters) == 2 and all(row["trainable"] > 0 for row in parameters)
    if method == "qlora":
        assert all(row["quantized_linear_modules"] > 0 for row in parameters)
    steps = [row for row in events if row["event"] == "optimizer_step"]
    assert [row["step"] for row in steps] == [1, 2]
    assert all(
        row["base_frozen"]
        and math.isfinite(row["adapter_grad_norm"])
        and row["adapter_grad_norm"] > 0
        for row in steps
    )
    assert all(math.isfinite(loss) for loss in result["losses"])
    assert any(row["event"] == "resume_state_verified" and row["step"] == 1 for row in events)
    assert [row["step"] for row in events if row["event"] == "checkpoint_saved"] == [1, 2]
    assert any(
        row["event"] == "adapter_update_verified"
        and row["step"] == 2
        and row["positive_learning_rate_step"]
        and row["weights_changed"]
        for row in events
    )


@pytest.mark.skipif(PROFILE != "serving", reason="Requires PHASE0_GPU_PROFILE=serving")
@pytest.mark.parametrize("stage", ["vllm-load", "vllm-generate", "vllm-json", "vllm-bnb"])
def test_serving(execute, stage):
    _, result = execute(stage)
    assert result["engine_loaded"]
    if stage == "vllm-json":
        assert result["json_schema_valid"]
    if stage == "vllm-bnb":
        assert result["engine_quantization"] == "bitsandbytes"
    if stage != "vllm-load":
        assert result["completion_tokens"] > 0
