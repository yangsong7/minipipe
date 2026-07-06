"""GRPO loop (critic-free RL with group-normalized rewards).

Distilled from TRL's GRPOTrainer (the advantage + clipped-surrogate + k3-KL math) and
OpenRLHF's experience maker (the sample -> score -> update rollout structure). We keep a
single readable training loop instead of TRL's 2.7k-line multi-backend trainer: no critic
(GRPO is critic-free), no Ray, no replay buffer. Generation uses HF `.generate` (or vLLM via
use_vllm). Scales across GPUs with accelerate **DDP** (data parallel): each rank samples its
own prompts and DDP all-reduces gradients. DDP holds a full replica per GPU, so use LoRA for
7B (full-finetune replica + Adam won't fit 80GB); FSDP-for-RL is out of scope here.

The objective (per token, default "grpo" loss):
    ratio  = exp(logp - logp_old)
    L_tok  = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + beta * KL(pi || pi_ref)
    KL     = exp(logp_ref - logp) - (logp_ref - logp) - 1          # k3 estimator
    A      = (r - mean_group(r)) / (std_group(r) + 1e-4)           # group-normalized
    loss   = mean_over_sequences( sum_t(L_tok * mask) / sum_t(mask) )

References: vendor/trl/trl/trainer/grpo_trainer.py (loss ~L2520-2640, advantage ~L2177),
vendor/OpenRLHF/openrlhf/trainer/ppo_utils/experience_maker.py.
"""
from __future__ import annotations

import random

from minpipe.config import GRPOConfig
from minpipe.data.rl import build_prompt_dataset
from minpipe.rewards import get_reward


def group_normalize(rewards, num_generations: int, scale: bool):
    """rewards: (P*G,) -> advantages: (P*G,). Baseline = per-group mean; optional /std."""
    grouped = rewards.view(-1, num_generations)
    mean = grouped.mean(dim=1, keepdim=True)
    adv = grouped - mean
    if scale:
        std = grouped.std(dim=1, keepdim=True)
        adv = adv / (std + 1e-4)
    return adv.view(-1)


def completion_logps(model, seq, attn, prompt_len):
    """Per-token log-probs for the completion portion of `seq`. Returns (B, comp_len).

    logits[i] predicts token i+1, so predictions for completion tokens (indices
    >= prompt_len) come from logits[prompt_len-1 : -1]. We ask the model for only the
    last comp_len+1 positions' logits (`logits_to_keep`): full-sequence full-vocab
    logits are (B, T, ~150k) — several GiB per forward and the main OOM source.
    """
    import torch.nn.functional as F

    comp_len = seq.shape[1] - prompt_len
    logits = model(input_ids=seq, attention_mask=attn, logits_to_keep=comp_len + 1).logits
    if logits.shape[1] == seq.shape[1]:                  # model ignored logits_to_keep
        logits = logits[:, prompt_len - 1 :, :]
    logits = logits[:, :-1, :]                           # (B, comp_len, V)
    targets = seq[:, prompt_len:]                        # (B, comp_len)
    logps = F.log_softmax(logits, dim=-1)
    return logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _ref_logps(unwrapped, use_lora, seq, attn, prompt_len):
    """Reference log-probs for the KL term. With LoRA the reference is the base model, so we
    just disable the adapter (no second full model copy); otherwise `unwrapped` is the frozen
    ref model passed in."""
    import torch

    with torch.no_grad():
        if use_lora:
            with unwrapped.disable_adapter():
                return completion_logps(unwrapped, seq, attn, prompt_len)
        return completion_logps(unwrapped, seq, attn, prompt_len)


def run(config_path: str):
    import torch
    from accelerate import Accelerator
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    cfg = GRPOConfig.from_yaml(config_path)
    if cfg.use_vllm and cfg.use_lora:
        raise ValueError(
            "use_vllm + use_lora is not supported: the weight-sync pushes a PEFT state_dict "
            "(lora_A/B, base_model.* keys) that vLLM cannot load. Disable one of them."
        )
    if cfg.grad_accum > 1 and cfg.num_iterations > 1:
        raise ValueError(
            "grad_accum > 1 with num_iterations > 1 silently degenerates: no optimizer step "
            "happens between inner iterations, so they just scale the gradient. Use one or the other."
        )
    accelerator = Accelerator()
    device = accelerator.device
    # different seed per process so each rank samples different prompts (data parallel)
    torch.manual_seed(cfg.seed + accelerator.process_index)
    rng = random.Random(cfg.seed + accelerator.process_index)
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32

    # left padding: batched generation continues from each prompt's last real token.
    # left truncation: over-long prompts lose their HEAD, never the tail with the latest
    # content + the assistant generation header (right-truncation silently breaks rollouts).
    tok = AutoTokenizer.from_pretrained(cfg.model, padding_side="left", truncation_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype)
    if cfg.gradient_checkpointing:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy.config.use_cache = False

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        policy = get_peft_model(
            policy,
            LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                       bias="none", task_type="CAUSAL_LM"),
        )

    # Reference model for KL. With LoRA we reuse the base via disable_adapter (saves a full
    # copy); without LoRA we load a separate frozen replica (fine for models that fit).
    ref = None
    if cfg.beta != 0.0 and not cfg.use_lora:
        ref = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(device)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)

    reward_fn = get_reward(cfg.reward)
    data = build_prompt_dataset(cfg, tok)

    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, cfg.warmup_steps, cfg.max_steps)
    policy, opt, sched = accelerator.prepare(policy, opt, sched)  # DDP wrap + device placement
    G = cfg.num_generations

    vllm = None
    if cfg.use_vllm:
        if accelerator.num_processes > 1:
            accelerator.print("[grpo] note: vLLM + multi-GPU is experimental (one engine per process).")
        from minpipe.train.vllm_rollout import VLLMRollout

        vllm = VLLMRollout(cfg, device)

    for step in range(cfg.max_steps):
        prompts = rng.sample(data, k=min(cfg.prompts_per_step, len(data)))
        enc = tok(
            [p["prompt"] for p in prompts],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=cfg.max_prompt_length,
        ).to(device)
        unwrapped = accelerator.unwrap_model(policy)   # generate/sync on the raw model, not DDP

        # ---- rollout: G completions per prompt (vLLM or HF .generate) ----
        if vllm is not None:
            from minpipe.train.vllm_rollout import assemble_sequences

            vllm.sync_weights(unwrapped)            # push current policy into the engine
            completions = vllm.generate([p["prompt"] for p in prompts])
            seq, attn, comp_mask, prompt_len = assemble_sequences(enc, completions, tok, G, device)
            comp_ids = seq[:, prompt_len:]
        else:
            prompt_len = enc.input_ids.shape[1]
            unwrapped.eval()
            with torch.no_grad():
                gen = unwrapped.generate(
                    **enc,
                    do_sample=True,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    max_new_tokens=cfg.max_completion_length,
                    num_return_sequences=G,
                    pad_token_id=tok.pad_token_id,
                )
            unwrapped.train()
            seq = gen                               # (P*G, prompt_len + comp_len)
            comp_ids = seq[:, prompt_len:]
            # completion mask: valid until (and including) first EOS, then 0
            comp_mask = (comp_ids != tok.pad_token_id).long()
            is_eos = comp_ids == tok.eos_token_id
            has_eos = is_eos.any(dim=1)
            first_eos = torch.argmax(is_eos.int(), dim=1)
            for i in range(seq.size(0)):
                if has_eos[i]:
                    comp_mask[i, first_eos[i] + 1 :] = 0   # drop everything after the first EOS
                    comp_mask[i, first_eos[i]] = 1         # keep the EOS itself (matters when pad==eos)
            attn = torch.cat([enc.attention_mask.repeat_interleave(G, 0), comp_mask], dim=1)

        # ---- score ----
        texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
        golds = [p["gold"] for p in prompts for _ in range(G)]
        rewards = torch.tensor(
            [reward_fn(t, g) for t, g in zip(texts, golds)], dtype=torch.float32, device=device
        )
        advantages = group_normalize(rewards, G, cfg.scale_rewards)

        # ---- reference logps (fixed across inner updates) ----
        ref_logps = None
        if cfg.beta != 0.0:
            ref_model = ref if ref is not None else unwrapped
            ref_logps = _ref_logps(ref_model, cfg.use_lora, seq, attn, prompt_len)

        # old logps: for num_iterations==1, ratio==1 so we reuse a detached forward pass.
        old_logps = None
        kl = None

        # ---- optimize ----
        for _ in range(cfg.num_iterations):
            logps = completion_logps(policy, seq, attn, prompt_len)
            if old_logps is None:
                old_logps = logps.detach()
            ratio = torch.exp(logps - old_logps)
            clipped = torch.clamp(ratio, 1 - cfg.epsilon_low, 1 + cfg.epsilon_high)
            adv = advantages.unsqueeze(1)
            per_tok = -torch.min(ratio * adv, clipped * adv)
            if ref_logps is not None:
                kl = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1
                per_tok = per_tok + cfg.beta * kl
            loss = ((per_tok * comp_mask).sum(-1) / comp_mask.sum(-1).clamp(min=1.0)).mean()

            accelerator.backward(loss / cfg.grad_accum)
            if (step + 1) % cfg.grad_accum == 0:
                accelerator.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

        # reward gathered across processes for accurate logging (collective: call on all ranks)
        mean_reward = accelerator.gather(rewards).mean().item()
        if accelerator.is_main_process and step % cfg.logging_steps == 0:
            kl_val = "-" if kl is None else f"{(kl * comp_mask).sum().item() / comp_mask.sum().item():.4f}"
            print(f"[grpo] step {step} reward={mean_reward:.3f} loss={loss.item():.4f} kl={kl_val}")

        if cfg.save_steps and (step + 1) % cfg.save_steps == 0:
            _save(accelerator, policy, tok, f"{cfg.output_dir}/step-{step + 1}")

    # Final save merges LoRA into the base so the checkpoint is self-contained (loadable by
    # plain AutoModelForCausalLM anywhere). Intermediate saves stay adapter-only: merging
    # mutates the base weights, which would corrupt continued training.
    _save(accelerator, policy, tok, cfg.output_dir, merge_lora=True)
    accelerator.print(f"[minpipe.grpo] done → {cfg.output_dir}")


def _save(accelerator, policy, tok, path, merge_lora=False):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(policy)
        if merge_lora and hasattr(unwrapped, "merge_and_unload"):
            unwrapped = unwrapped.merge_and_unload()
        unwrapped.save_pretrained(path)
        tok.save_pretrained(path)
