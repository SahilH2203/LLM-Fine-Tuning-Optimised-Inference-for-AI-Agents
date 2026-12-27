import os
import subprocess
import sys

import pytest

from src.config import ROOT

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (os.getenv("PHASE4_GPU_TRANSFER") and os.getenv("PHASE4_GPU_VALIDATION")),
        reason="Requires a Kaggle T4 and the verified private Phase 4 adapters and Phase 2 validation",
    ),
]

WORKER = """
import sys
from pathlib import Path
from src.evaluation.selection import phase4_config, validation_rows
from src.evaluation.validation import prepare_prompts
from src.export.artifacts import BundleCheck, candidate_id
from src.export.runtime import (AdapterModel, local_tokenizer, make_transformers_generator,
                                merge_export, reload_model, setup_gpu, standalone_integrity,
                                verify_adapter_switching, verify_batch)
from src.training.model import tokenizer_for

stage, method, transfer, validation, directory = sys.argv[1:]
root = Path(directory)
cfg = phase4_config()
rows = validation_rows(Path(validation), cfg)[:4]
torch, env = setup_gpu(cfg, root, "transformers")
export = root / "merged"
if stage == "reload":
    provenance, _ = standalone_integrity(export, cfg["revisions"])
    tokenizer = local_tokenizer(export, cfg, rows, provenance)
    model = reload_model(export, torch, provenance)
    prompts = prepare_prompts(rows, tokenizer, cfg)
    infer, _ = make_transformers_generator(model, tokenizer, cfg, torch, provenance["stop_token_ids"])
    verify_batch(infer, prompts[:2])
else:
    with BundleCheck(Path(transfer), cfg["phase4"], cfg["revisions"]) as bundle:
        if stage == "merge":
            key = candidate_id(method, 1250)
            merge_export(cfg, torch, bundle.manifest["candidates"][key], key,
                         bundle.materialize(key, root / "merge-adapters"), export, rows, env)
        else:
            tokenizer = tokenizer_for(cfg)
            prompts = prepare_prompts(rows, tokenizer, cfg)
            paths = {candidate_id(method, step): bundle.materialize(candidate_id(method, step), root / "adapters")
                     for step in (100, 1250)}
            adapter, sequence = verify_adapter_switching(
                cfg, torch, "nf4-adapter" if method == "qlora" else "fp16-adapter", paths
            )
            assert sequence == [*paths, next(iter(paths))]
            for key, path in paths.items():
                model = adapter.switch(key, path)
                infer, _ = make_transformers_generator(model, tokenizer, cfg, torch)
                verify_batch(infer, prompts[:2])
"""


def gpu_worker(stage, method, root, *, offline=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER,
            stage,
            method,
            os.environ["PHASE4_GPU_TRANSFER"],
            os.environ["PHASE4_GPU_VALIDATION"],
            str(root),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_adapter_switch_and_generation(method, tmp_path):
    gpu_worker("switch", method, tmp_path)


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_merge_and_offline_fresh_reload(method, tmp_path):
    gpu_worker("merge", method, tmp_path)
    gpu_worker("reload", method, tmp_path, offline=True)
