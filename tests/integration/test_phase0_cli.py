import json
import subprocess
import sys

from src.config import ROOT
from src.repro import checksum


def test_inventory_and_missing_revisions_cli(tmp_path):
    for stage, code, status in [("inventory", 0, "PASS"), ("model-smoke", 3, "PENDING")]:
        invocation = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.phase0",
                stage,
                "--gpu",
                "0",
                "--output",
                str(tmp_path),
            ],
            cwd=ROOT,
            capture_output=True,
            timeout=90,
        )
        assert invocation.returncode == code, invocation.stderr
        (directory,) = tmp_path.glob(f"*-{stage}-*")
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["status"] == status
        assert manifest["artifact_checksums"]["stderr.log"] == checksum(directory / "stderr.log")
        assert manifest["artifact_checksums"]["stdout.log"] == checksum(directory / "stdout.log")
        assert manifest["revisions"]["model_revision"] is None
