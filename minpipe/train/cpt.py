"""Continued pretraining loop.

Distilled approach (mirrors minpipe/train/sft.py): vendor the CPT-specific logic
(corpus packing — see minpipe/data/cpt.py) and delegate loop plumbing
(FSDP/DeepSpeed, cosine LR + warmup, grad accumulation, checkpointing) to HF `Trainer`.
Difference from SFT: no label masking — full causal-LM loss on every packed token.

Reference: vendor/litgpt/litgpt/pretrain.py
"""
from __future__ import annotations

from minpipe.config import CPTConfig
from minpipe.data.cpt import CPTCollator, build_cpt_dataset


def run(config_path: str):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    cfg = CPTConfig.from_yaml(config_path)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float32,
    )
    if cfg.gradient_checkpointing:
        model.config.use_cache = False

    dataset = build_cpt_dataset(cfg, tokenizer)
    collator = CPTCollator()

    # Train to a token budget (CPT scaling) if target_tokens is set, else to epochs.
    duration = {"num_train_epochs": cfg.epochs}
    if cfg.target_tokens:
        import os

        from minpipe.scaling import steps_for_tokens

        world = int(os.environ.get("WORLD_SIZE", "1"))
        max_steps = steps_for_tokens(
            cfg.target_tokens, cfg.per_device_batch_size, cfg.grad_accum, cfg.max_seq_length, world
        )
        tok_per_step = cfg.per_device_batch_size * cfg.grad_accum * cfg.max_seq_length * world
        duration = {"max_steps": max_steps}
        print(f"[cpt] target_tokens={cfg.target_tokens:,} world_size={world} "
              f"-> max_steps={max_steps:,} ({tok_per_step:,} tokens/step)")

    args = TrainingArguments(
        output_dir=cfg.output_dir,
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
        **duration,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[minpipe.cpt] done → {cfg.output_dir}")
