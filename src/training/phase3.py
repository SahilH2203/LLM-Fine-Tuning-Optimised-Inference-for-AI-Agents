import json
import math
import shutil
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.data.dedup import digest
from src.repro import artifact_checksums, checksum, event, seed_everything, write_json
from src.training.data import read_prepared
from src.training.model import load_training_model, single_gpu, tokenizer_for
from src.training.phase0 import CHECKPOINT, REQUIRED_CHECKPOINT_FILES, collate
from src.training.shared import inspect_adapters, training_arguments

CHECKPOINT_FILES = (REQUIRED_CHECKPOINT_FILES - {"phase0_measurements.json"}) | {
    "phase3_state.json"
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(path, identity=None):
    match = CHECKPOINT.fullmatch(path.name)
    ledger = read(path / "phase3_checksums.json")
    actual = artifact_checksums(path)
    actual.pop("phase3_checksums.json", None)
    if not match or actual != ledger or not CHECKPOINT_FILES <= actual.keys():
        raise ValueError("Incomplete or corrupted Phase 3 checkpoint")
    state = read(path / "phase3_state.json")
    step = int(match[1])
    if (
        state["step"] != step
        or read(path / "trainer_state.json")["global_step"] != step
        or [row["step"] for row in state["steps"]] != list(range(1, step + 1))
        or state["next_position"] != next_position(step, state["identity"]["data"])
        or not 0 < step <= state["identity"]["experiment"]["optimizer_steps"]
    ):
        raise ValueError("Checkpoint step, history or data cursor mismatch")
    if identity is not None and state["identity"] != identity:
        raise ValueError("Checkpoint method, data, code or runtime identity mismatch")
    return state


def next_position(step, data):
    return step * data["effective_batch"]


def weighted_loss(loss_sum, tokens):
    if tokens <= 0 or not math.isfinite(loss_sum):
        raise ValueError("Expected finite loss and a positive supervised token count")
    return loss_sum / tokens


def remaining_training_seconds(total, step, steps, seconds):
    return (total - step) * mean([r["seconds"] for r in steps[-19:]] + [seconds])


def expected_lr(completed, total, ratio, initial):
    warmup = math.ceil(total * ratio)
    if completed < warmup:
        return initial * completed / max(1, warmup)
    progress = (completed - warmup) / max(1, total - warmup)
    return initial * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def adapter_digest(model):
    from peft import get_peft_model_state_dict

    hashed = sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        hashed.update(name.encode())
        hashed.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hashed.hexdigest()


def initial_adapters(model, seed, torch):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, weight in sorted(model.named_parameters()):
            if ".lora_A." in name:
                bound = 1 / math.sqrt(weight.shape[1])
                weight.copy_(
                    torch.empty(weight.shape, dtype=torch.float32).uniform_(
                        -bound,
                        bound,
                        generator=generator,
                    )
                )
            elif ".lora_B." in name:
                weight.zero_()
    return adapter_digest(model)


def loss_sum(model, inputs, torch):
    labels = inputs["labels"][0, 1:]
    positions = labels.ne(-100).nonzero().flatten()
    output = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        use_cache=False,
        logits_to_keep=positions,
    )
    return torch.nn.functional.cross_entropy(
        output.logits[0].float(),
        labels[positions],
        reduction="sum",
    )


def check_space(directory, config):
    required = config["experiment"]["checkpoint_budget_mib"] * 1024**2
    free = shutil.disk_usage(directory).free
    if free < required:
        raise RuntimeError(f"Checkpoint requires {required} free bytes. Available {free}.")
    return free


def train(config, directory, prepared, method, execution, runtime, stop_after=None, resume=None):
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTTrainer

    rows, validation, order, data = read_prepared(prepared, config)
    if execution == "preflight":
        # Exercise the longest real example in the isolated preflight.
        index = order.index(max(range(len(rows)), key=lambda i: len(rows[i]["input_ids"])))
        order[0], order[index] = order[index], order[0]
    settings = config["training"]
    experiment = config["experiment"]
    total = experiment["optimizer_steps"]
    batch_size = settings["accumulation"]
    per_epoch = len(rows) // batch_size
    identity = {
        "method": method,
        "execution": execution,
        "training": settings,
        "experiment": experiment,
        "data": data,
        "runtime": runtime,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "executed_order_sha256": digest(order),
    }
    state = checkpoint(resume, identity) if resume else None
    start_step = state["step"] if state else 0
    maximum = experiment["preflight_steps"] if execution == "preflight" else total
    boundary = maximum if stop_after is None else stop_after
    if not start_step < boundary <= maximum:
        raise ValueError("Stop boundary must be after the restored checkpoint and within this run")
    free = check_space(directory, config)
    planned = sum(
        step % settings["save_steps"] == 0 or step == boundary
        for step in range(start_step + 1, boundary + 1)
    )
    required = planned * experiment["checkpoint_budget_mib"] * 1024**2
    event(
        directory, "storage", planned_checkpoints=planned, required_bytes=required, free_bytes=free
    )
    if free < required:
        raise RuntimeError("Insufficient disk space for all checkpoints up to the stop boundary")
    torch = single_gpu(config, directory)
    if "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The matched Phase 3 protocol requires Tesla T4")
    tokenizer = tokenizer_for(config)
    if (tokenizer.pad_token_id, tokenizer.eos_token_id) != (
        data["pad_token_id"],
        data["eos_token_id"],
    ):
        raise ValueError("Tokenizer padding or EOS differs from the cache")
    steps = list(state["steps"]) if state else []
    evaluations = list(state["validation"]) if state else []
    saves = list(state["saves"]) if state else []
    restore_events = list(state["restores"]) if state else []
    args = training_arguments(config, directory, total)
    args.completion_only_loss = True
    dataset = Dataset.from_list(rows).select(order).add_column("position", list(range(len(order))))
    torch.cuda.reset_peak_memory_stats()
    model, peft_config = load_training_model(config, torch, method)
    write_json(directory / "training_identity.json", identity)

    def make_batch(items):
        result = collate(items, tokenizer.pad_token_id, torch)
        result["position"] = torch.tensor(items[0]["position"])
        return result

    class OrderedTrainer(SFTTrainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(
                self.train_dataset if train_dataset is None else train_dataset
            )

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            position = int(inputs.pop("position").item())
            if position != next_position(self.state.global_step, data) + monitor.examples:
                raise RuntimeError("Unexpected microbatch position, including after resume")
            if num_items_in_batch is None or int(num_items_in_batch) != monitor.denominator:
                raise RuntimeError(
                    "Trainer accumulation denominator differs from supervised token count"
                )
            raw = loss_sum(model, inputs, torch)
            value = raw.detach().item()
            if not raw.requires_grad or not math.isfinite(value):
                event(
                    directory,
                    "invalid_loss",
                    step=self.state.global_step + 1,
                    requires_grad=raw.requires_grad,
                    finite=math.isfinite(value),
                )
                raise RuntimeError("Disconnected or nonfinite completion loss")
            monitor.raw_loss += value
            monitor.examples += 1
            return raw / num_items_in_batch

        def _load_rng_state(self, checkpoint_path):
            super()._load_rng_state(checkpoint_path)
            if checkpoint_path:
                restore_events.append(
                    {"step": start_step, "duration_seconds": perf_counter() - restoring}
                )
                event(directory, "rng_restored", step=start_step)

    trainer = OrderedTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=make_batch,
    )
    # Transformers counts supervised tokens over the effective batch and skips its
    # fallback accumulation scaling when compute_loss consumes that denominator.
    trainer.model_accepts_loss_kwargs = True
    if trainer.accelerator.gradient_accumulation_steps != 1:
        raise RuntimeError("Accelerate would scale a loss already normalized over the update")
    model = trainer.model
    adapter, base, counts = inspect_adapters(model, method, torch)
    targets = settings["adapter"]["target_modules"]
    named = [
        name.split(".lora_")[0].rsplit(".", 1)[-1]
        for name, p in model.named_parameters()
        if p.requires_grad
    ]
    if (
        counts["trainable"] != experiment["expected_trainable"]
        or any(named.count(target) != 2 * model.config.num_hidden_layers for target in targets)
        or set(named) != set(targets)
    ):
        raise RuntimeError("Unexpected adapter topology or trainable parameter count")
    initial = initial_adapters(model, config["seed"], torch)
    if state and state["initial_adapter_sha256"] != initial:
        raise RuntimeError("Restored run differs from matched adapter initialization")
    scaler = trainer.accelerator.scaler
    if scaler is None:
        raise RuntimeError("Expected FP16 GradScaler")
    scaler.load_state_dict({**scaler.state_dict(), "scale": 1024.0})
    seed_everything(config["seed"], torch)
    before = None

    class Monitor(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
            nonlocal before
            before = adapter_digest(model)
            if not model.is_gradient_checkpointing:
                raise RuntimeError("Expected active gradient checkpointing")
            if resume:
                if (
                    state.global_step != start_step
                    or lr_scheduler.last_epoch != start_step
                    or not optimizer.state
                    or any(int(v["step"]) != start_step for v in optimizer.state.values())
                    or scaler.state_dict() != torch.load(resume / "scaler.pt", weights_only=True)
                    or before != read(resume / "phase3_state.json")["adapter_sha256"]
                ):
                    raise RuntimeError(
                        "Checkpoint optimizer, scheduler, scaler or adapter failed to restore"
                    )

        def on_step_begin(self, args, state, control, optimizer, **kwargs):
            if state.global_step % settings["save_steps"] == 0:
                check_space(directory, config)
            start = next_position(state.global_step, data)
            batch = [rows[i] for i in order[start : start + batch_size]]
            self.denominator = sum(item["target_tokens"] for item in batch)
            self.input_tokens = sum(len(item["input_ids"]) for item in batch)
            self.examples = 0
            self.raw_loss = 0.0
            self.lr = optimizer.param_groups[0]["lr"]
            if not math.isclose(
                self.lr,
                expected_lr(
                    state.global_step,
                    total,
                    settings["warmup_ratio"],
                    settings["learning_rate"],
                ),
                rel_tol=1e-9,
                abs_tol=1e-15,
            ):
                raise RuntimeError(
                    "Optimizer LR differs from the original full-run cosine schedule"
                )
            torch.cuda.synchronize()
            self.started = perf_counter()

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if any(p.requires_grad or p.grad is not None for p in base):
                raise RuntimeError("Frozen base received a gradient")
            norms = [p.grad.detach().float().norm() for p in adapter if p.grad is not None]
            self.grad_norm = torch.stack(norms).norm().item() if norms else 0.0
            if not math.isfinite(self.grad_norm) or self.grad_norm <= 0:
                event(
                    directory,
                    "invalid_adapter_gradient",
                    step=state.global_step + 1,
                    finite=math.isfinite(self.grad_norm),
                    zero=self.grad_norm == 0,
                )
                raise RuntimeError("Adapter gradient is zero or nonfinite")

        def on_step_end(self, args, state, control, **kwargs):
            if trainer.accelerator.optimizer_step_was_skipped:
                event(directory, "fp16_optimizer_step_skipped", step=state.global_step)
                raise RuntimeError("FP16 overflow skipped an optimizer update")
            if self.examples != batch_size:
                raise RuntimeError("Effective batch did not consume the frozen schedule")
            torch.cuda.synchronize()
            seconds = perf_counter() - self.started
            step = state.global_step
            steps.append(
                {
                    "step": step,
                    "epoch": step / per_epoch,
                    "loss": weighted_loss(self.raw_loss, self.denominator),
                    "learning_rate": self.lr,
                    "clipped_gradient_norm": self.grad_norm,
                    "seconds": seconds,
                    "input_tokens": self.input_tokens,
                    "supervised_tokens": self.denominator,
                    "examples": batch_size,
                    "examples_per_second": batch_size / seconds,
                    "tokens_per_second": self.input_tokens / seconds,
                    "remaining_training_seconds": remaining_training_seconds(
                        total, step, steps, seconds
                    ),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "device_used_bytes": torch.cuda.mem_get_info()[1]
                    - torch.cuda.mem_get_info()[0],
                }
            )
            event(directory, "optimizer_step", **steps[-1])
            if execution == "full" and step % per_epoch == 0:
                evaluations.append(validate_loss(model, validation, tokenizer, step, torch))
                event(directory, "validation", **evaluations[-1])
            if step == boundary:
                control.should_training_stop = True
                control.should_save = True
            if control.should_save:
                self.save_started = perf_counter()

        def on_save(self, args, state, control, **kwargs):
            step = state.global_step
            path = Path(args.output_dir) / f"checkpoint-{step}"
            current = adapter_digest(model)
            if any(r["learning_rate"] > 0 for r in steps[start_step:]) and current == before:
                raise RuntimeError("Adapter did not update despite positive learning rate")
            hashes = artifact_checksums(path)
            if not CHECKPOINT_FILES - {"phase3_state.json"} <= hashes.keys():
                raise RuntimeError("Trainer omitted required checkpoint state")
            saves.append(
                {
                    "step": step,
                    "trainer_write_seconds": perf_counter() - self.save_started,
                    "components_sha256": hashes.copy(),
                }
            )
            write_json(
                path / "phase3_state.json",
                {
                    "identity": identity,
                    "step": step,
                    "next_position": next_position(step, data),
                    "steps": steps,
                    "validation": evaluations,
                    "saves": saves,
                    "restores": restore_events,
                    "initial_adapter_sha256": initial,
                    "adapter_sha256": current,
                    "counts": counts,
                },
            )
            # A checkpoint is usable only after this commit marker is atomically published.
            hashes["phase3_state.json"] = checksum(path / "phase3_state.json")
            write_json(path / "phase3_checksums.json", hashes)
            event(
                directory,
                "checkpoint_committed",
                step=step,
                seconds=perf_counter() - self.save_started,
            )

    monitor = Monitor()
    trainer.add_callback(monitor)
    restoring = perf_counter()
    event(directory, "training_started", method=method, step=start_step, boundary=boundary)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    final = Path(args.output_dir) / f"checkpoint-{boundary}"
    final_state = checkpoint(final, identity)
    write_json(
        directory / "result.json",
        {
            "status": "PASS" if boundary == maximum else "PARTIAL",
            "method": method,
            "execution": execution,
            "global_step": boundary,
            "checkpoint": final.relative_to(directory).as_posix(),
            "adapter_changed": final_state["adapter_sha256"] != initial,
            "wall_seconds_this_segment": perf_counter() - restoring,
        },
    )


def validate_loss(model, rows, tokenizer, step, torch):
    model.eval()
    started = perf_counter()
    observed, count = 0.0, 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for row in rows:
            batch = {
                key: value.to("cuda")
                for key, value in collate([row], tokenizer.pad_token_id, torch).items()
            }
            observed += loss_sum(model, batch, torch).item()
            count += row["target_tokens"]
    model.train()
    return {
        "step": step,
        "examples": len(rows),
        "supervised_tokens": count,
        "loss": weighted_loss(observed, count),
        "seconds": perf_counter() - started,
    }
