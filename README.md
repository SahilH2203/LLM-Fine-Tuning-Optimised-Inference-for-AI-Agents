# LLM tool-call fine-tuning and inference

This repository provides reproducible experiments for predicting single-turn tool calls as JSON with Qwen2.5-1.5B-Instruct. It includes single-GPU LoRA and QLoRA pilots, checkpoint resume checks, and vLLM checks for ordinary generation, JSON-constrained generation, and 4-bit serving.

The training pilots use synthetic fixtures with identical inputs across both adapter methods. Salesforce xLAM is the dataset source, and the access check records its revision alongside the model and tokenizer revisions. Local tests cover configuration, run manifests, and completion-only masking with the native Qwen chat template.

Use Python 3.11 and follow the [experiment runbook](docs/experiment_runbook.md) for local checks, Kaggle training, and Linux serving.

Use the [dataset runbook](docs/dataset_runbook.md) to prepare, validate and split the pinned Salesforce xLAM dataset on CPU.

Use the [baseline runbook](docs/baseline_runbook.md) to compare greedy and JSON-constrained decoding on the frozen validation split. The CPU verifier checks the native prompt for every selected validation example.

Use the [training runbook](docs/training_runbook.md) to prepare the frozen training inputs, run matched LoRA and QLoRA experiments on Kaggle, and recover training from checkpoints.

Use the [checkpoint selection runbook](docs/selection_runbook.md) to rank adapters on validation data, verify standalone exports, and compare native and merged models.
