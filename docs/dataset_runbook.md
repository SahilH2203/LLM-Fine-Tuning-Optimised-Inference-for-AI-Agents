# Dataset preparation

Run from the repository root with Python 3.11. This pipeline processes the exact Salesforce
xLAM revision and Qwen tokenizer pinned in `configs/data/phase1.yaml`. It downloads only the
official dataset, source card and tokenizer files. The dataset is gated. Sign in at the
[pinned dataset repository](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k/tree/26d14ebfe18b1f7b524bd39b404b50af5dc97866),
accept its terms, and make an authorized Hugging Face read token available through the local
Hub login or secure `HF_TOKEN` injection. Do not paste credentials into code or logs.

## Windows PowerShell

Use the isolated CPU tokenizer dependencies inside the existing virtual environment. Reuse the
existing `.venv/phase0-tokenizer` directory when it was already installed using this file.

```powershell
& .\.venv\Scripts\python.exe -m pip install --target .venv/phase0-tokenizer -r requirements/tokenizer.txt
$env:PYTHONPATH = (Resolve-Path .venv/phase0-tokenizer).Path
& .\.venv\Scripts\python.exe -m huggingface_hub.commands.huggingface_cli login
& .\.venv\Scripts\python.exe -m scripts.phase1
```

The installed Hub CLI can also be invoked with `hf auth login` when available. Skip the login
command when a valid token is already available. Re-run with `--offline` to reuse the complete
pinned files and tokenizer in `artifacts/huggingface-cache`. The source file checksum is
verified on every run, including offline runs. Each execution writes a new run directory under
`artifacts/phase1` and leaves prior runs intact.

## Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements/tokenizer.txt
.venv/bin/huggingface-cli login
.venv/bin/python -m scripts.phase1
```

## Processing policy

APIGen encodes the tool catalogue and answers as JSON strings. The source adapter accepts
primitive aliases, typed nested lists and typed string-keyed dictionaries, together with
explicit object schemas. Source `required` flags and explicit optional markers control presence.
For flat APIGen fields with neither marker, the declaration is treated as required. The
`default` annotation does not supply an argument or waive required presence, including
when it follows the type in an inline declaration. This is
conservative because the source uses defaults inconsistently. Bare list and dictionary types
without structural definitions, unsupported constraints and ambiguous type expressions are
quarantined. Integral JSON numbers such as `4.0` validate against integer fields and
retain their original representation. Argument values are never coerced. Independent calls are canonicalized as an
unordered multiset, preserving duplicates and list-valued argument order.

Exact input duplicates are identified by normalized query whitespace and the canonical
tool catalogue. Identical inputs with distinct valid targets are quarantined. For near-duplicate
grouping, the pipeline uses word 5-shingles within identical tool catalogues, with a lossless
prefix candidate index and exact Jaccard verification at 0.85. Short queries use exact matching.
The graph is closed transitively before applying token limits so overlength records can still
link eligible records. Tokenization reuses the native inference prefix and completion-only
training renderer. The recorded target count includes the Qwen assistant termination token.

Groups are allocated deterministically with seed 42 to the 80/10/10 targets while balancing
abstentions, single calls and multiple calls. The train and validation subsets are capped at
10,000 and 1,000. All retained test records remain in the test partition. Counts may differ from
the targets because duplicate groups are indivisible.

## Artifacts and transfer

- `audit.json` and `phase1_report.md` summarize rejection reasons, duplicates, split counts,
  and nearest-rank p50, p90, p95, p99 and maximum token lengths. The JSON includes
  128-token histogram bins for prompt, completion and total sequence lengths.
- `provenance.json`, `dataset_card.md`, `split_manifest.json` and `dataset_checksums.json`
  establish the pinned source, template, split assignments and SHA-256 checksums.
- `private/processed.jsonl`, `private/{train,validation,test}/` and `private/rejections.jsonl`
  contain the processed data, selection and split IDs, and source row indices for exclusions.
  Keep these private. The test partition is reserved for final evaluation.
- `phase1_evidence.zip` contains aggregate results and integrity metadata for review.
- `phase1_train_validation_private.zip` contains only the selected training and validation
  records, their IDs, checksums and attribution. Transfer it privately to Kaggle and verify
  its contained files against `transfer_manifest.json`. Keep the test partition local.
