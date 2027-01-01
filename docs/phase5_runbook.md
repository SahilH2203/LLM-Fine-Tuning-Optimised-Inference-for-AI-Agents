# Phase 5 quality evaluation

The protocol draft uses the pinned Qwen2.5 and xLAM revisions, v1 native prompt,
2,048/1,536/512 token budgets, at most 16 tools and seed 42. The full retained
test partition has 5,141 records according to the Phase 1 split manifest. The
100-case challenge is a separate scope. The local Docker profile has a different
budget and serves as deployment smoke evidence.

## Proposed matrix

| Arm | Backend | Model and decoding |
|---|---|---|
| B0 | vLLM | Unchanged FP16, greedy |
| B1-AF | vLLM | Unchanged FP16, arguments-first XGrammar |
| L1-G / L1-C | Transformers | Native LoRA step 800, greedy / arguments-first XGrammar |
| Q1-G / Q1-C | Transformers | Native NF4 QLoRA step 800, greedy / arguments-first XGrammar |
| W-FP-C | vLLM | Selected QLoRA merged FP16, arguments-first XGrammar |
| W-4-C | vLLM | Same export, in-flight NF4, arguments-first XGrammar |
| B0-NATIVE | Transformers | Unchanged FP16, greedy |

B1-AF is the new matched baseline. Historical B1's name-first configuration stays
in Phase 2 provenance. The extra native control isolates the LoRA adapter effect
on the same FP16 base and backend. Native QLoRA vs LoRA compares native
configurations, including the base precision. The primary W-FP-C minus B1-AF
contrast measures the selected merged FP16 model against the unchanged
constrained FP16 model. Both use matched vLLM settings, ordered prompt tokens,
arguments-first schema serialization, and disabled prefix caching. W-4-C minus
W-FP-C measures the complete in-flight quantized serving path. Cross-backend
comparisons are descriptive. All constrained arms disallow grammar fallback.

| Primary contrast, right minus left | Effect estimated |
|---|---|
| B1-AF minus B0 | Constrained decoding on base FP16 |
| L1-G minus B0-NATIVE | LoRA on the unchanged native FP16 base |
| L1-C minus L1-G | Native LoRA constrained decoding |
| Q1-C minus Q1-G | Native QLoRA constrained decoding |
| Q1-C minus L1-C | Native adapter configuration |
| W-FP-C minus B1-AF | Selected FP16 standalone serving uplift |
| W-4-C minus W-FP-C | In-flight NF4 serving path |

The report uses exact-call accuracy and paired 2,000-resample bootstrap intervals
with seed 42. Argument exact accuracy is matched argument objects per reference
call. Argument example accuracy requires the full set of valid names and
arguments. Reports show each denominator and keep empty subgroups. An interval
containing zero supports no equivalence claim. Intervals are pointwise and
unadjusted. Effects represent one training seed. Review error flags alongside
the deterministic primary category.

## Human review

1. Open the private `artifacts/phase5/challenge/challenge-review.html` in a
   browser. Enter your name and date once. Inspect the request and schemas
   before revealing the expected output. Use Approve, Reject, or Flag for
   correction on individual cases. The Pending and Flagged filters scope navigation.
2. Save a progress JSON before closing. Use Resume to load it on the same
   draft, and use Export review CSV to produce the existing importer format.
   The JSON retains partial decisions and notes across browsers or machines.
   Keep both exports private.
3. Correct flagged material in a copy of the CSV or review directly in the CSV if
   preferred. Keep stable case IDs and leave `content_sha256` intact. Import with
   the pinned local tokenizer and
   Phase 1 accessible train/validation root. An edit to query, tools, expected
   output, category or rationale invalidates the prior case approval.
4. Export the imported review to obtain updated content hashes for corrections.
   Review the corrected cases and import a new receipt after approving them.
   Finalization requires all 100 cases to be approved, with 25 per category.

```powershell
$env:PYTHONPATH = (Resolve-Path '.venv/phase0-tokenizer').Path
$env:HF_HUB_OFFLINE = '1'
python -m scripts.phase5 review-import --review <edited-csv> --tokenizer <verified-export-folder> --accessible <phase1-root> --output <review-v1.json>
python -m scripts.phase5 review-export --review <review-v1.json> --output <revised-csv>
python -m scripts.phase5 challenge-finalize --review <approved-review.json> --output <challenge-final.json>
python -m scripts.phase5 protocol --completion <phase4-completion-evidence.zip> --output <protocol-draft.json>
```

The accessible overlap check reads only checksum-pinned selected train and
validation records, 11,000 in total. Remaining exact and near-duplicate checking
against the sealed test set runs inside the authorized test preparation step.
The check emits a count or stops on overlap without exposing test examples.
The Phase 1 processed file mixes splits and is outside the draft workflow.

## Approval, authorized transfer, and execution

Use a clean published full revision of this implementation. The protocol approval
JSON is an operator-authored receipt with `action` set to `approve-protocol`,
`identity`, ISO `date`, `revision`, `protocol_sha256`, and
`challenge_sha256`. Copy the SHA-256 values from the top-level `sha256` fields
in the draft protocol and finalized challenge documents.

```bash
python -m scripts.phase5 freeze --protocol <protocol-draft.json> --challenge <challenge-final.json> --approval <approval.json> --completion <completion-evidence.zip> --output <freeze.json>
```

Create a separate authorization with `action` set to `authorize-execution`,
`identity`, ISO `date`, `freeze_sha256` from `freeze.json`, and explicit
`operations`. Available operations are `prepare-test`, `infer-test`,
`infer-challenge`, `rescore-test`, `rescore-challenge`, and
`measure-validation-loss`. Authorization and the clean checkout are checked
before test access.

```bash
python -m scripts.phase5 prepare-test --freeze <freeze.json> --authorization <authorization.json> --source <canonical-phase1-root-or-zip> --output <phase5-test.zip>
```

Preparation reads the canonical Phase 1 test records and ID ledger by exact
member names after authorization. It requires the original ordered checksums and
all 5,141 retained test rows. Transfer and prediction artifacts contain private
data. Keep them private on Kaggle.

**Private Kaggle inputs.** Supply the freeze and authorization, the sealed
test-only ZIP for test jobs, the verified Phase 4 model ZIP or extracted export,
and the selected Phase 4 adapter transfer. Supply the pinned base model/tokenizer
cache or authorized Hugging Face access for unchanged and native arms. Use the
exact native and serving lock files embedded in the freeze. Reuse the existing
isolated Python 3.11 interpreters and their offline caches where available.
The approved challenge is embedded in the freeze. Challenge-only notebook runs
never receive the test path.

The notebook is a thin launcher. Select a few arms and one partition at a
time, provide the reviewed paths, and enable the explicit execution switch.
It prints available disk and GPU memory and invokes one model process per arm.
ZIP and auto-extracted inputs are supported through explicit paths. Run archives
appear after each arm under `/kaggle/working`. The optional validation-loss
command takes the 1,000-example validation-only transfer and a selected native
adapter. It reports teacher-forced completion-token loss once per distribution.
Phase 3 measured losses at steps 625 and 1,250, not selected step 800. Use
approximately 2.3 minutes for native LoRA and 3.1 minutes for native QLoRA per
measurement, plus loading. Serving-path validation loss remains unmeasured.

## Timing and recovery

The following estimates scale measured Phase 4 batch wall times to
5,141 test plus 100 challenge records per arm. For arms without suitable
archived batch timings, use the same-backend same-representation Phase 4
constrained proxy. Add startup and persistence overhead. Report actual times
separately.

| Suggested session | Arms | Estimated GPU hours |
|---|---|---:|
| Serving FP16 | B0, B1-AF, W-FP-C | 3.08 |
| Serving NF4 | W-4-C | 4.02 |
| Native FP16 | B0-NATIVE, L1-G, L1-C | 5.74 |
| Native NF4 | Q1-G, Q1-C | 6.96 |
| Total generation | Nine arms on both scopes | 19.80 |

At interruption, preserve the arm directory or the latest partial archive.
If Kaggle kills the whole process, save the durable workspace's checksum-checked
batch directory. A handled timeout records that batch as failed, then exits.
A process-level infrastructure interruption preserves completed batches and
leaves an unfinished batch for a compatible fresh engine. The Linux deadline
depends on Python regaining control. Use the Kaggle session limit as an external
stop. A crashed or interrupted in-flight batch with no committed output can be
recomputed. Reports retain the partial attempt receipts.

Restore a package with `python -m scripts.phase5 restore --help`. Restores validate
the file ledger and refuse conflicts. Run the same arm again with the exact
identity to resume from the next batch. Completed runs are verified before
model loading. Retain the same code, freeze, input partition, environment
and measured hardware profile. Make validation-only infrastructure checks before
any approved final launch. Do not tune the protocol based on test outputs.

Use `rescore` and `compare` once saved arms are complete. These commands consume
the prediction ledgers without generating again. Preserve the test and challenge
reports separately. Phase 5 result readiness follows successful human review,
authorized final runs and the CPU audit of their evidence. The locked Phase 4
experiments, clean-image build and Compose deployment are separate.
