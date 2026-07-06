"""Supervised finetuning loop.

Distilled approach: vendor the SFT-specific logic (completion-only masking, chat
templating — see minpipe/data/sft.py) and delegate the loop plumbing
(FSDP/DeepSpeed, grad accumulation, checkpointing, mixed precision) to HF `Trainer`,
which is battle-tested and keeps this file small. Multi-GPU is launched via
accelerate/deepspeed (see scripts/), not reimplemented here.

References: vendor/trl/trl/trainer/sft_trainer.py,
vendor/open-instruct/open_instruct/finetune.py
"""
from __future__ import annotations

from minpipe.config import SFTConfig
from minpipe.data.sft import SFTCollator, build_sft_dataset


def run(config_path: str):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    cfg = SFTConfig.from_yaml(config_path)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float32,
    )
    if cfg.gradient_checkpointing:
        model.config.use_cache = False

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()

    dataset = build_sft_dataset(cfg, tokenizer)
    collator = SFTCollator(pad_token_id=tokenizer.pad_token_id)

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        lr_scheduler_type=cfg.lr_scheduler,
        bf16=cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        seed=cfg.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    if cfg.use_lora:
        # Merge the adapter into the base so the checkpoint is self-contained (loadable by
        # plain AutoModelForCausalLM without peft or the original base path). Training is
        # over, so mutating the base weights is safe here.
        model = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
        model.save_pretrained(cfg.output_dir)
    else:
        trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[minpipe.sft] done → {cfg.output_dir}")
