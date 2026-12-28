# Checkpoint selection and standalone exports

Phase 4 uses the frozen validation partition. The same 200 examples rank all 26 candidates. The full 1,000-example partition is used after selection to evaluate each winner, each standalone export and the unchanged model controls. The selection and final validation sets overlap by design. Treat all results as single-seed validation measurements.

## Verify and package the candidates

Supply these Phase 3 artifacts under `artifacts/phase3/`, or pass a different directory with `--phase3`:

- `phase3_lora_full.zip` and `phase3_qlora_full.zip`
- `phase3_lora_evidence.zip` and `phase3_qlora_evidence.zip`

The CLI also accepts extracted directories named after those archives, with optional nested run directories. Keep all originals private. The audit checks every scheduled candidate and streams original checksum-listed files without loading optimiser or RNG state. It reports the dependency difference separately and leaves the original strict comparison in place.

```sh
python -m scripts.phase4 verify-phase3
python -m scripts.phase4 transfer
python -m scripts.phase4 prepare --validation "$VALIDATION"
```

Transfer `artifacts/phase4/phase4_adapters_private.zip` and `artifacts/phase2/local-validation/phase2_validation_private.zip` privately to Kaggle. Both ZIP and extracted upload layouts are accepted. For the B0 and B1 comparison, privately attach `artifacts/phase2/phase2-full-results.zip` and use the extracted `phase2-runs/` directory as `--baseline` or notebook `BASELINES`. It must directly contain `full-B0/` and `full-B1/`, with their prediction snapshots, identities, manifests and serving freezes. If Kaggle leaves the file zipped, extract it before setting that path.

The 26 adapter weights total approximately **1.79 GiB before ZIP compression**, assuming FP32 adapter tensors at 18,464,768 elements each. A merged FP16 model is roughly **3 GiB**. Allow at least 4 GiB of free output space before each merge and approximately 12 GiB for two exports plus the original base cache, temporary copies and evaluation outputs. Provision the Python environments separately.

## Preflight, sweep and select

Use [the Kaggle notebook](../notebooks/phase4_kaggle.ipynb) with one T4, Python 3.11 and the `HF_TOKEN` secret. Supply the published full Git revision and select one stage per invocation. Use the isolated training profile for Transformers and PEFT. Use the serving profile for vLLM.

Run the preflight for both methods. Each loads steps 100 and 1250 independently, then checks an exact 100 → 1250 → 100 switch on a shared base against those references. It generates eight representative examples per checkpoint and checks left-padded batches against single-prompt output. Review the generated `preflight-review.json` for duration, peak memory, throughput, estimated sweep time and free storage. The CLI expects the reviewed report for a sweep. Full sweeps can be split by method, explicit steps or an inclusive checkpoint range.

```sh
python -m scripts.phase4 preflight --validation "$VALIDATION" --transfer "$ADAPTERS" --method lora
python -m scripts.phase4 preflight --validation "$VALIDATION" --transfer "$ADAPTERS" --method qlora
python -m scripts.phase4 preflight-report --validation "$VALIDATION" --transfer "$ADAPTERS"
python -m scripts.phase4 sweep --validation "$VALIDATION" --transfer "$ADAPTERS" \
  --method lora --start-step 100 --end-step 500 --reviewed-preflight "$REVIEWED"
python -m scripts.phase4 select --validation "$VALIDATION" --transfer "$ADAPTERS"
```

Complete all candidates for both methods before invoking `select`. Quotas are proportional to call count first and prompt-length band second, with seed 42 and original validation ordering. The frozen plan records the source hashes, IDs, protocol and candidates. Greedy predictions use the common native template and 1,536/512/2,048 limits. Rank independently by exact-call count, then schema-valid count, then earliest step. The leaderboard reports the runner-up gap.

Predictions are written as atomic, checksum-checked batches with unique IDs. A failed batch leaves a failure event and the prior committed batches. To resume, persist the private output tree before Kaggle ends, attach it read-only in the next session, and run `python -m scripts.phase4 restore --source "$PREVIOUS_OUTPUT"`. Restore each disjoint range as needed. The command accepts identical files and rejects conflicting copies. Use the same revision, inputs and inference environment. Preserve the selection ledgers alongside `winners.json` because evaluation and merge revalidate the rankings.

After the adapter precision fix or any other Git revision change, preserve the prior output tree as private evidence. In the notebook configuration, set the new `GIT_REVISION`, choose a new `ROOT`, and leave `RESTORE = None`. Rerun the setup cells, then use the existing execution cell for `preflight` with each method, `preflight-report`, and both full `sweep` runs using `REVIEWED = True`, `START_STEP = 100` and `END_STEP = 1250`. The earlier candidate results remain tied to their original revision. Resume partial results only within the new revision and matching environment.

## Evaluate and merge

Use `evaluate` with the rows below. Unless specified, `--backend transformers --mode greedy` is the default. Pass `--validation` for every run. Native adapters also need `--transfer`, the winner manifest and the restored selection ledgers.

| Result | Arguments |
|---|---|
| LoRA native and QLoRA native | `--role native --method lora` or `--method qlora` |
| QLoRA adapter on the original FP16 base | `--role fp16-adapter --method qlora` |
| Unchanged controls on the corresponding bases | `--role control` and `--role control-nf4` |
| Independently reloaded standalone models | `--role merged --method lora` or `--method qlora` |
| Standalone vLLM comparisons | `--role merged --backend vllm --method METHOD --mode MODE` |
| Matching unchanged vLLM controls | `--role control --backend vllm --mode MODE` |

Run both vLLM modes, `greedy` and `constrained`, for both merged exports. Native QLoRA uses its NF4 double-quantised base with training-time casting. Equivalent structured decoding on native Transformers and PEFT is pending. Invoking native constrained evaluation writes a pending record. The vLLM path uses the same ordered XGrammar envelope and disables fallback under the pinned serving profile. [vLLM 0.10.2 structured outputs](https://docs.vllm.ai/en/v0.10.2/features/structured_outputs.html#offline-inference)

To merge each winner, invoke a separate process and repeat with the other method:

```sh
python -m scripts.phase4 merge --validation "$VALIDATION" --transfer "$ADAPTERS" --method qlora
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m scripts.phase4 evaluate \
  --validation "$VALIDATION" --role merged --method qlora
```

Merge loads the original FP16 base, checks the selected adapter tensors, performs a safe PEFT merge and verifies finite weights. The output under `models/METHOD` contains the standalone model, tokenizer, native template, generation settings and checksummed provenance. The separate Transformers evaluation loads locally from that export and checks the prompt tokens and stop IDs. Set `--model` to a privately restored export directory if it lives outside the current run root. [PEFT 0.17.1 LoRA merge implementation](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/model.py)

## Compare and export evidence

```sh
python -m scripts.phase4 compare --validation "$VALIDATION" --baseline "$PHASE2_FULL_RUNS"
python -m scripts.phase4 evidence
```

The comparison records separate backends and modes, paired percentage-point differences, 2,000-resample intervals and changed, corrected and newly incorrect IDs. It separates QLoRA's NF4-to-FP16 change from the FP16 adapter-to-merge change. Compatible pairs must use the same backend, prompt IDs and decoding settings. Keep full predictions and model weights separately from the compact evidence. Retain both FP16 exports for future evaluation.

CPU verification uses `python -m scripts.phase2 cpu-checks --output artifacts/phase4/cpu-verification`. The opt-in T4 tests use `PHASE4_GPU_TRANSFER` and `PHASE4_GPU_VALIDATION` in the isolated training environment with pytest.

## Controlled schema ordering

The default constrained vLLM condition keeps `name` before `arguments`. The additional `arguments-first` condition changes only the order of those two call properties. It keeps the same envelope, stop tokens, scoring, checkpoints and validation IDs. Run all three arms with both orders before interpreting the validation ablation. The 64-example diagnostic is exploratory.

In the serving environment, use a fresh results root and point the continuation at the private workspace with the 13 complete evaluations and the original separate model directories.

```sh
python -m scripts.phase4 --root "$NEW_ROOT" continue-ordering \
  --source "$PREVIOUS_ROOT" --validation "$VALIDATION" --baseline-root "$PHASE2_INPUTS" \
  --lora-export "$ORIGINAL_MODELS/lora" --qlora-export "$ORIGINAL_MODELS/qlora"
```

On Kaggle this is also available as `STAGE = "continue-ordering"` in the serving profile. Set `ORDERING_SOURCE` to the original results root, `EXTERNAL_MODELS` to the original model parent, and `BASELINES` to the extracted Phase 2 input tree. Leave `RESTORE = None` for this stage. The continuation verifies and restores the old ledgers under their original identities, resolves the complete baseline snapshots, and checks the existing serving environment before resuming or running only the three new arms. Rerun the same command in the same root to resume. A single arm can be launched using `evaluate --backend vllm --mode constrained --schema-order arguments-first`.

For a fresh Kaggle session, mount the private complete results backup, original standalone exports and extracted Phase 2 inputs. Keep the original exports mounted read-only and set their paths in the command. If the ablation was interrupted, run `python -m scripts.phase4 --root "$NEW_ROOT" restore --source "$PARTIAL_ORDERING_BACKUP"`, then run the continuation with the same published revision and serving freeze. Keep the original 13-run backup separate and available. A new GPU profile or a different environment fails the matched comparison. Archive the full results separately from the compact selection, exports and comparison ZIPs. The opt-in serving test uses `PHASE4_ORDERING_GPU_VALIDATION`.
