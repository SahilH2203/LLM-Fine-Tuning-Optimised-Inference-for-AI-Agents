import gc
import json
import math
import re
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.data.fixtures import evaluation_cases, fixture_digest
from src.evaluation.phase0 import generate
from src.prompting.chat import padded, verify_masks
from src.repro import Pending, artifact_checksums, event, seed_everything, write_json
from src.training.model import load_training_model, single_gpu, tokenizer_for

CHECKPOINT = re.compile(r"checkpoint-(\d+)")
REQUIRED_CHECKPOINT_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "scaler.pt",
    "phase0_measurements.json",
}


def checkpoint_step(path):
    match = CHECKPOINT.fullmatch(path.name)
    if not match or not REQUIRED_CHECKPOINT_FILES <= {item.name for item in path.iterdir()}:
        raise ValueError(f"Incomplete trainer checkpoint: {path}")
    step = int(match[1])
    if json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))["global_step"] != step:
        raise ValueError("Checkpoint directory step disagrees with trainer state")
    return step


def collate(rows, pad_id, torch):
    return {name: torch.tensor(values) for name, values in padded(rows, pad_id).items()}


def load_fixtures(path, config, tokenizer):
    content = json.loads(path.read_text(encoding="utf-8"))
    payload, digest = content["fixtures"], content["sha256"]
    if fixture_digest(payload) != digest:
        raise ValueError("Fixture checksum mismatch")
    for key in ("seed", "prompt_version", "revisions"):
        if payload[key] != config[key]:
            raise ValueError(f"Fixtures have a different {key}")
    if payload["sequence_length"] != config["training"]["sequence_length"]:
        raise ValueError("Fixture sequence length must match both training arms")
    if len(payload["rows"]) != 16 or [row["id"] for row in payload["rows"]] != payload["order"]:
        raise ValueError("Unexpected shared fixture schedule")
    verify_masks(payload["rows"], tokenizer)
    return payload, digest


def train_phase0(config, directory, stage, fixture_path, resume_path=None, stop_after=None):
    torch = single_gpu(config, directory)
    try:
        from datasets import Dataset
        from transformers import Trainer, TrainerCallback
        from trl import SFTConfig, SFTTrainer
    except ImportError:
        raise Pending("Install the pinned GPU training environment.") from None
    settings = config["training"]
    method = stage.rsplit("-", 1)[-1]
    pilot = stage.startswith("pilot")
    total_steps = settings["pilot_steps" if pilot else "smoke_steps"]
    tokenizer = tokenizer_for(config)
    payload, digest = load_fixtures(fixture_path, config, tokenizer)
    write_json(directory / "fixtures.json", {"fixtures": payload, "sha256": digest})
    batch_dataset = Dataset.from_list(payload["rows"]).select_columns(["input_ids", "labels"])
    identity = {
        "stage": stage,
        "training": settings,
        "fixture_sha256": digest,
        "revisions": config["revisions"],
        "seed": config["seed"],
        "total_steps": total_steps,
        "packages": config["runtime_packages"],
        "commit": config["git_commit"],
    }
    write_json(directory / "training_identity.json", identity)
    resume_step = 0
    prior_times, prior_losses, prior_memory = [], [], []
    if resume_path:
        parent = resume_path.parent.parent
        if json.loads((parent / "training_identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume requires the same stage, revisions, fixtures and environment")
        resume_step = checkpoint_step(resume_path)
        if resume_step >= total_steps:
            raise ValueError("Resume requires a checkpoint before the final optimizer step")
        checksum_path = parent / (resume_path.name + ".checksums.json")
        recorded = json.loads(checksum_path.read_text(encoding="utf-8"))
        if artifact_checksums(resume_path) != recorded:
            raise ValueError("Checkpoint checksum mismatch")
        prior = json.loads((resume_path / "phase0_measurements.json").read_text(encoding="utf-8"))
        prior_times, prior_losses, prior_memory = prior["times"], prior["losses"], prior["memory"]
        if len(prior_times) != resume_step or len(prior_losses) != resume_step:
            raise ValueError("Checkpoint is missing cumulative measurements")
    if stop_after is not None and not resume_step < stop_after < total_steps:
        raise ValueError(
            "The interruption checkpoint must be after the resume step and before final"
        )

    class SequentialSFT(SFTTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # Pre-rendered labels go directly into the standard causal LM loss.
            inputs["use_cache"] = settings["use_cache"]
            result = Trainer.compute_loss(
                self,
                model,
                inputs,
                return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            loss = result[0] if return_outputs else result
            if model.training and (not loss.requires_grad or loss.grad_fn is None):
                raise RuntimeError("Training loss is disconnected from the adapter graph")
            if not torch.isfinite(loss.detach()).item():
                raise RuntimeError("A training microbatch produced nonfinite loss")
            return result

        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(
                self.train_dataset if train_dataset is None else train_dataset,
            )

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if checkpoint:
                event(directory, "rng_restored", checkpoint=Path(checkpoint).name)

    def segment(checkpoint, boundary):
        seed_everything(config["seed"], torch)
        torch.cuda.reset_peak_memory_stats()
        timings, losses, learning_rates = [], [], []

        class Evidence(TrainerCallback):
            def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
                before.extend(parameter.detach().clone() for parameter in adapter)
                if checkpoint:
                    step = checkpoint_step(checkpoint)
                    updates = [int(value["step"]) for value in optimizer.state.values()]
                    if (
                        state.global_step != step
                        or lr_scheduler.last_epoch != step
                        or not updates
                        or any(update != step for update in updates)
                    ):
                        raise RuntimeError(
                            "Trainer, optimizer or scheduler state failed to restore"
                        )
                    expected_scaler = torch.load(checkpoint / "scaler.pt", weights_only=True)
                    if scaler.state_dict() != expected_scaler:
                        raise RuntimeError("FP16 scaler state failed to restore")
                    event(
                        directory,
                        "resume_state_verified",
                        step=step,
                        optimizer_states=len(updates),
                        scheduler_step=lr_scheduler.last_epoch,
                    )

            def on_step_begin(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                self.started = perf_counter()

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                if any(p.grad is not None or p.requires_grad for p in base):
                    raise RuntimeError("Frozen base received gradients or became trainable")
                grads = [p.grad for p in adapter if p.grad is not None]
                self.grad_norm = (
                    torch.linalg.vector_norm(
                        torch.stack(
                            [torch.linalg.vector_norm(grad.detach().float()) for grad in grads]
                        )
                    ).item()
                    if grads
                    else 0.0
                )
                if not math.isfinite(self.grad_norm) or self.grad_norm <= 0:
                    raise RuntimeError("Adapter gradient is zero or nonfinite")

            def on_step_end(self, args, state, control, **kwargs):
                if trainer.accelerator.optimizer_step_was_skipped:
                    raise RuntimeError("FP16 scaler skipped an optimizer update")
                torch.cuda.synchronize()
                timings.append(perf_counter() - self.started)
                event(
                    directory,
                    "optimizer_step",
                    step=state.global_step,
                    duration_seconds=timings[-1],
                    adapter_grad_norm=self.grad_norm,
                    base_frozen=True,
                )
                if state.global_step in (boundary, total_steps):
                    self.save_started = perf_counter()
                    control.should_save = True
                    control.should_training_stop = True

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    loss = float(logs["loss"])
                    if not math.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    losses.append(loss)
                    learning_rates.append(logs["learning_rate"])
                    event(
                        directory,
                        "loss",
                        step=state.global_step,
                        loss=loss,
                        learning_rate=logs["learning_rate"],
                    )

            def on_save(self, args, state, control, **kwargs):
                path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                seconds = perf_counter() - self.save_started
                write_json(
                    path / "phase0_measurements.json",
                    {
                        "times": prior_times + timings,
                        "losses": prior_losses + losses,
                        "memory": prior_memory
                        + [
                            {
                                "allocated_bytes": torch.cuda.max_memory_allocated(),
                                "reserved_bytes": torch.cuda.max_memory_reserved(),
                            }
                        ],
                    },
                )
                checkpoint_step(path)
                write_json(directory / (path.name + ".checksums.json"), artifact_checksums(path))
                event(
                    directory,
                    "checkpoint_saved",
                    step=state.global_step,
                    seconds=seconds,
                    path=path.relative_to(directory).as_posix(),
                )

        args = SFTConfig(
            output_dir=str(directory / "checkpoints"),
            max_steps=total_steps,
            num_train_epochs=settings["epochs"],
            per_device_train_batch_size=settings["microbatch"],
            gradient_accumulation_steps=settings["accumulation"],
            learning_rate=settings["learning_rate"],
            lr_scheduler_type=settings["scheduler"],
            warmup_ratio=settings["warmup_ratio"],
            optim=settings["optimizer"],
            weight_decay=settings["weight_decay"],
            max_grad_norm=settings["max_grad_norm"],
            gradient_checkpointing=settings["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
            packing=settings["packing"],
            fp16=True,
            bf16=False,
            tf32=False,
            max_length=settings["sequence_length"],
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            seed=config["seed"],
            data_seed=config["seed"],
            save_strategy="steps",
            save_steps=settings["save_steps"],
            save_safetensors=True,
            logging_steps=1,
            logging_nan_inf_filter=False,
            report_to="none",
            disable_tqdm=True,
            dataloader_num_workers=0,
        )
        model, peft_config = load_training_model(config, torch, method)
        trainer = SequentialSFT(
            model=model,
            args=args,
            train_dataset=batch_dataset,
            processing_class=tokenizer,
            data_collator=partial(collate, pad_id=tokenizer.pad_token_id, torch=torch),
            peft_config=peft_config,
        )
        model = trainer.model
        adapter, base = [], []
        for name, parameter in model.named_parameters():
            (adapter if "lora_" in name else base).append(parameter)
        if not adapter or any(not p.requires_grad for p in adapter):
            raise RuntimeError("Expected trainable LoRA parameters after SFTTrainer preparation")
        if any(p.requires_grad for p in base):
            raise RuntimeError("Base parameters are not frozen after SFTTrainer preparation")
        counts = {
            "trainable": sum(p.numel() for p in adapter),
            "total_reported_by_peft": model.get_nb_trainable_parameters()[1],
            "stored_parameter_elements": sum(p.numel() for p in model.parameters()),
        }
        if method == "qlora":
            import bitsandbytes as bnb

            quantized = [
                module for module in model.modules() if isinstance(module, bnb.nn.Linear4bit)
            ]
            if not quantized or any(module.weight.quant_state is None for module in quantized):
                raise RuntimeError("QLoRA weight quantization did not initialize")
            if any(
                module.weight.quant_state.quant_type != "nf4"
                or not module.weight.quant_state.nested
                or module.compute_dtype != torch.float16
                for module in quantized
            ):
                raise RuntimeError(
                    "QLoRA quantization differs from NF4 double quantization in FP16"
                )
            counts["quantized_linear_modules"] = len(quantized)
        elif any(p.is_floating_point() and p.dtype != torch.float16 for p in base):
            raise RuntimeError("LoRA base floating-point weights must remain FP16")
        event(directory, "parameters", **counts)
        before = []
        trainer.add_callback(Evidence())
        # Start with a modest scale for the two-step FP16 smoke test.
        scaler = trainer.accelerator.scaler
        if scaler is None:
            raise RuntimeError("Expected an active FP16 gradient scaler")
        scaler.load_state_dict({**scaler.state_dict(), "scale": 1024.0})
        if checkpoint:
            # Standard Trainer loads local optimizer/RNG state via torch.load.
            # Use only checksummed checkpoints from a trusted run.
            event(directory, "resume_started", checkpoint=checkpoint.name)
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        end = trainer.state.global_step
        start = checkpoint_step(checkpoint) if checkpoint else 0
        if len(timings) != end - start or len(losses) != end - start:
            raise RuntimeError("Training step or loss evidence is incomplete")
        changed = any(
            not torch.equal(initial, current) for initial, current in zip(before, adapter)
        )
        if any(rate > 0 for rate in learning_rates) and not changed:
            raise RuntimeError("Adapter weights did not change")
        event(
            directory,
            "adapter_update_verified",
            step=end,
            weights_changed=changed,
            positive_learning_rate_step=any(rate > 0 for rate in learning_rates),
        )
        memory = {
            "allocated_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        evaluation = None
        if end == total_steps and pilot:
            evaluation = generate(
                model, tokenizer, evaluation_cases(), config, torch, evaluation=True
            )
        return end, timings, losses, memory, evaluation

    current = resume_path
    boundary = stop_after or (total_steps // 2 if current is None else total_steps)
    steps_in_run = 0
    while True:
        end, duration, segment_losses, peak, evaluation = segment(current, boundary)
        steps_in_run += len(duration)
        prior_times = prior_times + duration
        prior_losses = prior_losses + segment_losses
        prior_memory = prior_memory + [peak]
        gc.collect()
        torch.cuda.empty_cache()
        if end == total_steps or stop_after is not None:
            break
        current = directory / "checkpoints" / f"checkpoint-{end}"
        boundary = total_steps

    result = {
        "stage": stage,
        "fixture_sha256": digest,
        "sequence_length": payload["sequence_length"],
        "steps_in_run": steps_in_run,
        "verified_global_step": end,
        "losses": prior_losses,
        "mean_step_seconds": mean(prior_times),
        "step_seconds": prior_times,
        "resumed": current is not None,
        "peak_allocated_bytes": max(item["allocated_bytes"] for item in prior_memory),
        "peak_reserved_bytes": max(item["reserved_bytes"] for item in prior_memory),
        "evaluation": evaluation,
    }
    if evaluation:
        projected_steps = math.ceil(settings["projection_examples"] / settings["accumulation"])
        projected_steps *= settings["epochs"]
        result["projection"] = {
            "optimizer_steps": projected_steps,
            "training_seconds": projected_steps * mean(prior_times),
            "generation_seconds_per_validation_pass": evaluation["generation_seconds"]
            / len(evaluation["cases"])
            * settings["projection_validation_examples"],
        }
    write_json(directory / "result.json", result)
    return end == total_steps
