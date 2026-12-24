# Training and serving experiment runbook

Run from the repository root. The phase entry point is `python -m scripts.phase0`. Each stage
prints its run directory and writes a manifest, stdout/stderr, checksums and structured events
there. Exit codes are 0 PASS, 2 invalid invocation, 3 PENDING prerequisite, 4 deliberate
checkpoint pause, and other nonzero values for failures or interruption. Keep the printed paths.
Every stage takes `--output` to set the run root. Keep this root outside Git.

## Windows CPU development

```powershell
# From the repository root
& .\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest -q --basetemp "artifacts/pytest-$([guid]::NewGuid())"
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m scripts.phase0 inventory
& .\.venv\Scripts\python.exe -m scripts.phase0 access
```

Access uses an existing Hub login or securely injected `HF_TOKEN`. It checks authenticated
access and writes `revisions.json`. Save this record with the experiment. Local GPU stages are
gated on Linux. To verify the native template without the model weights, install the tokenizer
stack into a separate directory inside the existing virtual environment. Run in a fresh shell.

```powershell
& .\.venv\Scripts\python.exe -m pip install --target .venv/phase0-tokenizer -r requirements/tokenizer.txt
$env:PYTHONPATH = (Resolve-Path .venv/phase0-tokenizer).Path
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:HF_HUB_CACHE = Join-Path (Get-Location) 'artifacts/huggingface-cache'
$env:PHASE0_REVISIONS = (Resolve-Path 'artifacts/phase0/<access-run>/revisions.json').Path
& .\.venv\Scripts\python.exe -m pytest -q --basetemp "artifacts/pytest-$([guid]::NewGuid())"
& .\.venv\Scripts\python.exe -m scripts.phase0 fixtures --revisions $env:PHASE0_REVISIONS
& .\.venv\Scripts\python.exe -m scripts.phase0 fixtures --sequence-length 1024 --revisions $env:PHASE0_REVISIONS
```

## Kaggle training

1. Manually publish the desired Git commit to a repository URL Kaggle can fetch. Open
   `notebooks/phase0_kaggle.ipynb`, enable Internet and a T4 GPU, and share the `HF_TOKEN`
   Kaggle Secret with the notebook. Set `REPO_URL` and the full `GIT_REVISION`. Keep
   `GPU = "0"` and `SEQUENCE_LENGTH = 2048` initially.
2. Run the setup, checkout, environment, authentication and fixtures cells. Read the inventory.
   The launcher installs into a separate Python 3.11 environment and captures the package freeze.
   The kernel process stays free of CUDA imports. Only GPU 0 is visible to each training stage.
3. Run `model-smoke`, `smoke-lora` and `smoke-qlora`. Run `pilot-lora` and `pilot-qlora`
   individually after the smokes pass. The same fixture path and revision record feed both.
4. Run the compact report cell. Save or download Kaggle outputs before the session ends.
   Retain `phase0-runs` for adapter and optimizer checkpoints and `phase0-compact.zip`
   for compact evidence. The compact export excludes checkpoint tensors.
5. On restart, recheck the same commit, use the captured freeze as `RESTORE_LOCK`, and set
   `REV` and `FIX` to the restored output paths. Restore the full parent run directory before
   resuming a trusted checkpoint. Run only the stages that still need evidence.

Equivalent commands on a compatible Linux NVIDIA training host with Python 3.11 follow.
Export the Hub token securely before access, or authenticate through your configured Hub login.

```bash
python3.11 -m venv .venv-training
T=.venv-training/bin/python
mkdir -p artifacts/locks
"$T" -m pip install -r requirements/training.txt
"$T" -m pip check
"$T" -m pip freeze --all > artifacts/locks/training.freeze.txt
"$T" -m scripts.phase0 inventory
"$T" -m scripts.phase0 access
REV='artifacts/phase0/<access-run>/revisions.json'
"$T" -m scripts.phase0 fixtures --revisions "$REV"
FIX='artifacts/phase0/<fixtures-run>/fixtures.json'
"$T" -m scripts.phase0 model-smoke --gpu 0 --revisions "$REV"
"$T" -m scripts.phase0 smoke-lora --gpu 0 --revisions "$REV" --fixtures "$FIX"
"$T" -m scripts.phase0 smoke-qlora --gpu 0 --revisions "$REV" --fixtures "$FIX"
"$T" -m scripts.phase0 pilot-lora --gpu 0 --revisions "$REV" --fixtures "$FIX"
"$T" -m scripts.phase0 pilot-qlora --gpu 0 --revisions "$REV" --fixtures "$FIX"
```

Install a frozen training environment into a fresh Python 3.11 venv using
`python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r training.freeze.txt`.
Use the captured serving freeze with `cu128` instead. Capture `python -V`, `pip check` and the
stage reports alongside the freeze. A freeze is evidence of package resolution. Record the
corresponding successful GPU manifests before promoting it to a verified environment. Keep
training and serving freezes distinct.

### Checkpoint and OOM

By default a two-step smoke saves at step 1, reloads the checkpoint into a fresh trainer and
runs step 2. A pilot does the same at step 25 and finishes at step 50. For a session likely to
end near midpoint, use a deliberate exit and preserve the whole run directory.

```bash
"$T" -m scripts.phase0 pilot-lora --gpu 0 --revisions "$REV" --fixtures "$FIX" --stop-after 25
"$T" -m scripts.phase0 pilot-lora --gpu 0 --revisions "$REV" --fixtures "$FIX" \
  --resume 'artifacts/phase0/<partial-run>/checkpoints/checkpoint-25'
```

A deliberate stop returns code 4. Store the checkpoint together with its parent's
`training_identity.json`, `checkpoint-25.checksums.json`, manifest and metrics. Restore the same
code revision and freeze. Resume only local checkpoints from an origin you trust.

If a training arm OOMs at 2048, preserve the failed run and generate a new shared fixture
manifest using `fixtures --sequence-length 1024 --revisions "$REV"`. Rerun **both** training arms
with the new `--fixtures` path and `--sequence-length 1024`. Do not compare or resume a 2048
arm against the 1024 run. If unquantised LoRA still fails, move both arms to a larger compatible
institute GPU to obtain comparable measurements.

## Linux serving

Run on a Linux NVIDIA host with compute capability at least 7.5 and a driver compatible with
the CUDA 12.8 serving build. Kaggle is optional for serving. Start a separate environment,
retain its freeze, and run four independent vLLM checks. They load the same pinned original
model; the bitsandbytes case enables in-flight quantisation. The test uses the configured
2048-token context, tensor parallelism 1, 0.80 memory utilisation, four sequences and 2048 batched
tokens.

```bash
python3.11 -m venv .venv-serving
S=.venv-serving/bin/python
mkdir -p artifacts/locks
"$S" -m pip install -r requirements/serving.txt
"$S" -m pip check
"$S" -m pip freeze --all > artifacts/locks/serving.freeze.txt
REV='artifacts/phase0/<access-run>/revisions.json'
for stage in vllm-load vllm-generate vllm-json vllm-bnb; do
  "$S" -m scripts.phase0 "$stage" --gpu 0 --revisions "$REV"
done
```

The optional GPU pytest suite runs the same real stage entry points. To avoid rerunning the
smokes, use the CLI manifests for the main execution and pytest when retesting a changed
environment. Install pytest separately into the corresponding test environment. Keep test
dependencies out of the captured runtime freeze.

```bash
"$T" -m pip install pytest==9.2.0
CUDA_VISIBLE_DEVICES=0 PHASE0_GPU_PROFILE=training PHASE0_REVISIONS="$REV" \
  "$T" -m pytest -q tests/gpu
"$S" -m pip install pytest==9.2.0
CUDA_VISIBLE_DEVICES=0 PHASE0_GPU_PROFILE=serving PHASE0_REVISIONS="$REV" \
  "$S" -m pytest -q tests/gpu
```

### Container feasibility

On a Docker-capable Linux NVIDIA host with NVIDIA Container Toolkit and an available GPU,
build the feasibility image and record its content-addressed image ID. When a registry manifest
digest is available from an authorised registry, record that separately as
`backend_image_digest`. The local image ID is an image configuration digest. Docker testing
is pending until the commands run successfully.

```bash
mkdir -p artifacts/container-cache artifacts/locks
docker build -f docker/phase0.Dockerfile -t phase0-vllm:0.10.2-py311 .
IMAGE=$(docker image inspect --format '{{.Id}}' phase0-vllm:0.10.2-py311)
printf '%s\n' "$IMAGE" > artifacts/locks/serving-image-id.txt
docker run --rm --entrypoint python "$IMAGE" -m pip freeze --all \
  > artifacts/locks/serving-container.freeze.txt
for stage in vllm-load vllm-generate vllm-json vllm-bnb; do
  docker run --rm --gpus device=0 --ipc=host -e HF_TOKEN \
    --mount "type=bind,src=$PWD,dst=/workspace,readonly" \
    --mount "type=bind,src=$PWD/artifacts,dst=/output" \
    -e HF_HOME=/output/container-cache \
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
    "$IMAGE" "$stage" --output /output/container-runs --gpu 0 --image-id "$IMAGE" \
    --revisions "/workspace/$REV"
done
```

## Report

Provide explicit run paths to preserve which trials are compared. Include any resumed
parents if you want their checkpoint metrics and logs included as evidence. Each source run
keeps its own metrics and artifact checksums. Review the report's `matched_pilots` result in
addition to the command exit status.

```bash
"$T" -m scripts.phase0 report \
  --evidence-run 'artifacts/phase0/<pilot-lora-run>' \
  --evidence-run 'artifacts/phase0/<pilot-qlora-run>' \
  --evidence-run 'artifacts/phase0/<vllm-bnb-run>'
```

Retain the generated report and its referenced manifests together. Any unavailable GPU,
quantisation or Docker checks stay pending.
