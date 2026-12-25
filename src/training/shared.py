def training_arguments(config, directory, total_steps):
    from trl import SFTConfig

    settings = config["training"]
    return SFTConfig(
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


def inspect_adapters(model, method, torch):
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

        quantized = [module for module in model.modules() if isinstance(module, bnb.nn.Linear4bit)]
        if not quantized or any(module.weight.quant_state is None for module in quantized):
            raise RuntimeError("QLoRA weight quantization did not initialize")
        if any(
            module.weight.quant_state.quant_type != "nf4"
            or not module.weight.quant_state.nested
            or module.compute_dtype != torch.float16
            for module in quantized
        ):
            raise RuntimeError("QLoRA quantization differs from NF4 double quantization in FP16")
        counts["quantized_linear_modules"] = len(quantized)
    elif any(p.is_floating_point() and p.dtype != torch.float16 for p in base):
        raise RuntimeError("LoRA base floating-point weights must remain FP16")
    return adapter, base, counts
