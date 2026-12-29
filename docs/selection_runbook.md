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

Run both vLLM modes, `greedy` and `constrained`, for both merged exports. Native QLoRA uses its NF4 double-quantised base with training-time casting. The original evaluator retains its pending behavior for native constrained runs. Use the Phase 4 completion workflow below to run them with a verified dependency overlay and arguments-first grammar. The vLLM path uses the same ordered XGrammar envelope and disables fallback under the pinned serving profile. [vLLM 0.10.2 structured outputs](https://docs.vllm.ai/en/v0.10.2/features/structured_outputs.html#offline-inference)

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

## Complete the Phase 4 candidate matrix

Use [the completion notebook](../notebooks/phase4_completion_kaggle.ipynb) with one Tesla T4, Python 3.11 and Internet enabled. Set the published Git revision and repository URL in cell 1 and mount these five existing private inputs. Reuse the prior Kaggle datasets if they carry the exact files.

| Input | Upload or reuse | Extracted layout accepted |
|---|---|---|
| Final Phase 4 results | `artifacts/phase4/phase4-schema-order-v1.zip` | Directory containing the audited `comparison.json`, `winners.json`, `selection/` and `evaluation/` |
| Standalone exports | `artifacts/phase4/phase4-models.zip` or the identical `models.zip` | Parent of `lora/` and `qlora/` with each export ledger and original shards |
| Native adapters | `artifacts/phase4/phase4_adapters_private.zip` | `phase4_transfer.json` alongside `adapters/` |
| Frozen references | `artifacts/phase2/local-validation/phase2_validation_private.zip` | Validation-only `transfer_manifest.json` and its selected records and IDs |
| Original baselines | `artifacts/phase2/phase2-full-results.zip` | `phase2-runs/` with `full-B0/` and `full-B1/` |

The earlier greedy-fix and diagnostics ZIPs remain private supporting records. Recovery uses the final archived comparison and the Phase 3 provenance in the adapter transfer. If autodiscovery finds more than one matching input, select it explicitly in `OVERRIDES`. Enable the notebook's `HF_TOKEN` secret for downloading the pinned base in native runs. If a Kaggle dataset has auto-extracted the models, the notebook reads the original paths directly. With ZIP-only input, recovery streams the model checksums and creates no copies. Only the selected QLoRA export is staged for the W-4 loader when needed.

Run cell 2 for CPU recovery. It checks every checkpoint ledger and reproduces the 18 original run entries and 29 pairs against the archived report. It writes `native.freeze.txt`, `serving.freeze.txt`, `recovery.json` and `serving-selection.json` under the private writable root. QLoRA checkpoint 800 merged FP16 is W-FP. This is a post-validation engineering selection based on lower observed training peak allocation and 992 vs 987 schema-valid results under arguments-first. Greedy exact-call counts tied at 810/1,000 and structured exact-call counts were 811 and 810. Quality superiority was not established. Keep both FP16 exports.

The native environment preserves the exact greedy training freeze and adds XGrammar 0.1.23 plus its five wheel dependencies from the audited serving freeze. Existing Torch, Triton, Transformers, PEFT, tokenizer and other pins remain exact. The supported XGrammar Transformers processor creates one matcher per left-padded row and is instantiated anew for every generation. Both stop tokens are included in the grammar. The wrapper verifies the generated token sequence including EOS, while Transformers pads finished rows and the ledger records truncation at 512. The arguments-first condition was chosen on validation. Compatibility gates compare the pinned freeze minus the explicit overlay, the archived hardware profile, prompt IDs, settings and adapter provenance. GPU compatibility requires the probe. [XGrammar 0.1.23 integration](https://github.com/mlc-ai/xgrammar/blob/v0.1.23/python/xgrammar/contrib/hf.py), [Transformers 4.55.4 generation](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/generation/utils.py), [PEFT 0.17.1 generation forwarding](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/peft_model.py)

W-4 uses vLLM 0.10.2 and bitsandbytes 0.47.0 to load the exact local W-FP shards with `quantization=bitsandbytes` and `load_format=bitsandbytes`. The loader quantizes to NF4 with compressed statistics and packed uint8 weights, then decompresses the statistics into FP32 at load time. A read-only worker extension checks that runtime representation and reports worker allocation through named RPCs. The FP16 engine keeps the archived attention and decoding settings. The pinned 4-bit linear implementation casts into BF16 internally and returns the original FP16 dtype. The T4 probe must demonstrate successful execution. The paired result describes the serving quantization path including this internal dtype difference. A serialized 4-bit export is not created. [vLLM 0.10.2 bitsandbytes documentation](https://docs.vllm.ai/en/v0.10.2/features/quantization/bnb.html), [pinned loader](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/model_loader/bitsandbytes_loader.html), [pinned linear implementation](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/layers/quantization/bitsandbytes.html), [worker extension interface](https://docs.vllm.ai/en/v0.10.2/api/vllm/worker/worker_base.html), [bitsandbytes 0.47.0](https://huggingface.co/docs/bitsandbytes/v0.47.0/en/reference/nn/linear4bit)

Run cell 3, inspect the reports and put their printed SHA-256 values in the `REVIEWS` mapping in cell 4. The native probes use eight stratified validation examples per adapter. They check mixed lengths, replay and single-versus-batch consistency. W-4 and the new matched W-FP control each use two complete ordered passes of eight batches on 32 examples. Both the probe and full run explicitly set `enable_prefix_caching=False`, verify the resolved value and record it in the run identity. Every generated token and output field must match across probe passes. The new reports are `preflight-cache-disabled-v2.json` and include both ordered output hashes. Earlier serving artifacts stay in their original directories. The completion process shuts down the vLLM engine on exit, including after a failed probe.

The probes use the identical slice of the original FP16 arm for quality screening and record the cache setting difference. A drop exceeding 15 points exact-call or 10 points schema validity gates the full run until reviewed and accepted explicitly. These are operational thresholds for a small probe. Runtime or ordering failures stop the arm. Run every arm sequentially in a separate process.

Successful native probes from `9f1c7de00724d6951c9e28f37757b73ed3077973` and `f82bf7185dd56ed1b1ab73764f614400db811b16` remain valid with identical adapter, environment, prompt and generation identities. Keep their original review hashes. In the active Kaggle session, the one-time continuation cell checks out the full published fix SHA in a separate worktree and runs only `w4-constrained` using the existing serving interpreter and recovered workspace.

| Cell 4 arm | Full validation | Reused matched reference |
|---|---:|---|
| `native-lora` | 1,000 | LoRA FP16 adapter greedy |
| `native-qlora` | 1,000 | QLoRA NF4 adapter greedy |
| `w4-constrained` | 1,000 | `wfp-constrained` with prefix caching disabled |
| `wfp-constrained` (new matched control) | 1,000 | QLoRA merged FP16 arguments-first with prefix caching disabled |
| `w4-greedy` and `wfp-greedy` (optional pair) | 1,000 each | QLoRA merged FP16 greedy with prefix caching disabled |

Cell 5 retains the original 29 comparisons and gates each new W-4/W-FP pair on two completed runs with prefix caching disabled. The archived FP16 settings used the vLLM V1 default with prefix caching enabled. Use those results for historical context and screening. The minimum additional matched control is the full arguments-first W-FP run. Only add the W-FP greedy control if running the optional W-4 greedy contrast. The report writes `phase4-completion-evidence.zip` with compact metadata and `phase4-completion-results.zip` with the atomic ledgers and predictions. Download the results ZIP privately after each session. For an interrupted run, use `python -m scripts.phase4_completion --root "$ROOT" backup` to capture committed batches. Attach that ZIP in the next session, set `RESUME`, rerun recovery and use the same original reviews, Git revision and locks. A checksum-verified complete arm skips model loading. A partial arm verifies identity and batch order before appending. Unmatched GPU, driver, locks or engine cause the same-profile comparison to stop.

The original native greedy generation took about 21 minutes for LoRA and 39 for QLoRA. The cached FP16 serving reference took about 10 minutes. Use the current probes' measured ETAs to schedule the four full runs and model startup. Allow about **20–25 GiB free writable space** for two CUDA environments, wheel installation, a ~3 GiB native base cache, up to ~3 GiB for staging the selected export from ZIP, and ledgers. Mounted input archives total about 7.5 GiB. Reuse the extracted model inputs or split the native and serving stages across sessions if writable storage is tight.

The opt-in tests in `tests/gpu/test_phase4_completion_gpu.py` use a CPU pytest runner to launch the exact GPU interpreters in `PHASE4_COMPLETION_NATIVE_PYTHON` and `PHASE4_COMPLETION_SERVING_PYTHON`. Point `PHASE4_COMPLETION_GPU_ROOT` at a fresh recovered workspace. Set `PHASE4_COMPLETION_GPU_VALIDATION`, `PHASE4_COMPLETION_GPU_ADAPTERS` and `PHASE4_COMPLETION_GPU_MODELS` to the private inputs. These tests exercise the probes and the pinned processor's mixed-length EOS handling without scheduling full evaluations.

### Container provenance

Kaggle records the serving runtime lock and GPU profile. The container image digest remains pending there. On a suitable Docker GPU host, use `recover` to prepare a separate workspace without restored completion preflights. Build the dedicated image from its recovered serving freeze and pin the base image by digest. Mount the published checkout read-only, the private inputs read-only and the completion workspace writable. Track the reference image digests and the actual container image ID alongside the new GPU probe.

```sh
docker build --secret id=serving_freeze,src="$ROOT/serving.freeze.txt" \
  --build-arg PYTHON_IMAGE="$PINNED_PYTHON_IMAGE" \
  -f docker/phase4-completion.Dockerfile -t local/phase4-completion .
docker image inspect local/phase4-completion --format '{{json .RepoDigests}} {{.Id}}'
IMAGE_ID=$(docker image inspect local/phase4-completion --format '{{.Id}}')
docker run --name phase4-w4-probe --gpus '"device=0"' --ipc=host \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace \
  -v "$PWD:/workspace:ro" -v "$ROOT:/phase4:rw" -v "$PRIVATE_INPUTS:/input:ro" \
  "$IMAGE_ID" --root /phase4 preflight --arm w4-constrained \
  --models /input/phase4-models.zip --validation /input/phase2_validation_private.zip
docker inspect phase4-w4-probe --format '{{.Image}}'
```

Retain the image inspection, actual probe and GPU evidence together. A published registry image can provide its immutable repository digest. An image ID identifies a local build and the Python freeze hash identifies the package list.
