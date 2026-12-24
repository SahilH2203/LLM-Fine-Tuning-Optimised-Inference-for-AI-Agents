# Validation baseline evaluation

The baseline compares the same unchanged Qwen model and frozen 1,000-example validation
selection under greedy B0 and JSON-constrained greedy B1. Input order, prompt token IDs,
FP16 profile, batch size, EOS policy and generation settings are shared. The fixed grammar
restricts the envelope and allows arbitrary nested arguments. Tool membership and argument
validity are scored after generation.

## CPU verification

Use the existing tokenizer-only environment and pinned Hub cache. The helper verifies both
frozen validation file hashes, validates example and group IDs, and independently renders the
native training prefix for each example. The input ZIP can be the Phase 1 train/validation
transfer or a validation-only derivative. Only the validation members are opened.

```powershell
$env:PYTHONPATH = (Resolve-Path .venv/phase0-tokenizer).Path
$env:HF_HUB_CACHE = (Resolve-Path artifacts/huggingface-cache).Path
$out = 'artifacts/phase2/local-validation'
New-Item -ItemType Directory -Path $out -Force | Out-Null
& .\.venv\Scripts\python.exe -m scripts.phase2 validate --offline `
  --archive 'artifacts/phase1/<validated-run>/phase1_train_validation_private.zip' `
  --output $out --validation-zip "$out/phase2_validation_private.zip"
```

The validation-only ZIP is private. Upload that ZIP to a private Kaggle dataset. The command
writes a new ZIP and refuses to overwrite an existing one. For local CPU tests use
`python -m scripts.phase2 cpu-checks --output artifacts/phase2/cpu-verification`.
It records pytest counts, Ruff lint and format results, and pip check in `cpu_checks.json`.
Place that summary alongside the private input ZIP, or set `CPU_CHECKS` to its separate path
in the notebook. The export stage requires the summary.

## Kaggle serving workflow

1. Manually publish a full Git commit. In the [Kaggle notebook](../notebooks/phase2_kaggle.ipynb),
   set the HTTPS checkout URL, the full commit and the private input ZIP path. Enable Internet
   and select a T4 accelerator. Authorize `HF_TOKEN` through Kaggle Secrets.
2. Run the checkout, environment, authentication and validation cells. The serving interpreter
   is an isolated Python 3.11 environment, and the notebook exposes only GPU 0. The environment
   stage records CUDA capability, inventory, pip check and the resolved freeze.
3. Run the reused vLLM load, ordinary and JSON compatibility checks. The JSON check also
   compiles the XGrammar schema and probes nested arguments, empty calls and forbidden fields.
   Run the independent bitsandbytes check when convenient. Its failure is a pending feasibility
   gate and leaves FP16 baseline execution available.
4. Run both smoke modes, then both full modes. For independent execution use the corresponding
   compatibility run of the same environment. Each invocation owns its vLLM process. Run the
   scoring, paired comparison and export cells after both full runs complete.
5. Preserve the private output trees before the session ends. The compact ZIP can be shared
   separately from raw predictions and the private input.

Equivalent commands below assume a compatible Linux GPU host, Python 3.11, the private
validation ZIP, and a secure Hub login or injected token.

```bash
python3.11 -m venv .venv-serving
S=.venv-serving/bin/python
"$S" -m pip install -r requirements/serving.txt
export CUDA_VISIBLE_DEVICES=0
A=/path/to/private/phase2_validation_private.zip
O=artifacts/phase2
"$S" -m scripts.phase2 environment --gpu --output "$O/environment"
"$S" -m scripts.phase2 validate --archive "$A" --output "$O/validation"
for stage in vllm-load vllm-generate vllm-json vllm-bnb; do
  "$S" -m scripts.phase2 "$stage" --revisions "$O/validation/revisions.json" --output "$O"
done
G="$O/<vllm-generate-run>"
J="$O/<vllm-json-run>"
"$S" -m scripts.phase2 smoke --mode B0 --archive "$A" --compat "$G" --run "$O/smoke-B0"
"$S" -m scripts.phase2 smoke --mode B1 --archive "$A" --compat "$J" --run "$O/smoke-B1"
"$S" -m scripts.phase2 generate --mode B0 --archive "$A" --compat "$G" --run "$O/full-B0"
"$S" -m scripts.phase2 generate --mode B1 --archive "$A" --compat "$J" --run "$O/full-B1"
"$S" -m scripts.phase2 score --archive "$A" --run "$O/full-B0"
"$S" -m scripts.phase2 score --archive "$A" --run "$O/full-B1"
"$S" -m scripts.phase2 compare --b0 "$O/full-B0" --b1 "$O/full-B1" --output "$O/comparison"
"$S" -m scripts.phase2 export --output "$O/export" --cpu-checks /path/to/cpu_checks.json \
  --evidence "$O/environment" "$O/validation" \
  "$G" "$J" "$O/full-B0" "$O/full-B1" "$O/comparison"
```

## Resume and troubleshoot

Restore the same private ZIP, code revision, package freeze, GPU profile and complete run
directory in a writable location. Reuse the same run folder name and `--run` argument.
Completed batch files are atomic, checked against ordered IDs and the run identity, and reused.
An interrupted batch without a committed record is still pending. A reported runtime failure
is stored and scored as a failure, including when the run later resumes. Preserve the run and
per-attempt logs for diagnosis. `score` can summarize observed predictions in a partial run.
`compare` requires both completed 1,000-example runs, matching identities and matching ID sets.

For CUDA and wheel errors, check the recorded driver, CUDA capability and exact freeze against
`requirements/serving.txt`. Recreate the Python 3.11 environment rather than updating serving
packages in place. For OOM, close other processes using the GPU and rerun the matching stage.
The comparison does not fall back to another engine, device, grammar, or model. Keep Docker
verification pending until a compatible NVIDIA Docker host is available.

## Metrics

All rates below use the number of observed examples, except the call-level argument metric.
A complete run uses the same denominator of 1,000 examples across both modes.

| Metric | Numerator |
|---|---|
| Exact-call accuracy | Complete, schema-valid output that matches the reference call multiset |
| JSON validity | Strictly parseable JSON |
| Schema validity | Valid envelope, supplied tools and conforming arguments |
| Tool-selection accuracy | Completed, envelope-valid outputs with the same tool-name multiset |
| Argument example accuracy | Completed outputs with every reference call matched and no extra calls |
| Unsupported-tool, empty-call, truncation, runtime failure rates | Examples exhibiting the corresponding event |
| Argument exact accuracy | Exact argument matches per reference call, after same-name matching |

The last metric uses the total number of reference calls as its denominator, including those
from failed outputs. Matching consumes identical argument objects first within each tool name,
preserving multiplicities. Array order, string case and booleans remain distinct. Parseable
truncations can count toward JSON and schema validity, while truncation and runtime failure
prevent exact-call, tool-selection and argument credit. Token length statistics use outputs
returned by the runtime, including truncated outputs. Reported seconds are synchronized with
batch completion and represent batch wall time, including wait and scheduling.

Primary errors use this order: runtime failure, truncation, invalid JSON, invalid envelope,
unknown tool, missing argument, unexpected argument, type mismatch, wrong abstention, wrong
tool selection, wrong multiplicity, wrong argument value. Diagnostic flags can overlap.
Reports group results by call count, shared prompt upper bounds of 256/512/1024/1536, and tool
count. Paired comparison uses 2,000 example-level bootstrap resamples, seed 42, and a
percentile interval on the exact-call percentage-point difference. These are validation-set
results from the source distribution.

Raw outputs and batch ledgers stay in private run directories. The compact ZIP includes
CPU and run summaries, GPU/software inventory and freezes. Its checksum index covers every
payload, including the run manifests. Use output directories under
`artifacts/` locally to keep generated evidence outside Git.

The GPU pytest smoke tests use the same real generation entry point. If using them, install
pytest before recording the serving freeze and running the compatibility checks. Set
`PHASE2_GPU_ARCHIVE`, `PHASE2_GPU_B0_CHECK` and `PHASE2_GPU_B1_CHECK` to the private validation
archive and the matching ordinary and JSON compatibility run directories, then invoke
`python -m pytest -q tests/gpu/test_phase2_gpu.py` with the serving interpreter.
