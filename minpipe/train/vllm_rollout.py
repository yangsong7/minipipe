"""vLLM-backed rollout generation for GRPO (colocate mode).

Generation is the GRPO bottleneck; vLLM's paged-attention engine is ~3-5x faster than
HF `.generate`. We run it *colocated* — same process/GPU as the training model — and push
the updated policy weights into the engine each step. This mirrors TRL's `vllm_mode=
"colocate"` and OpenRLHF's weight-sync, minus the Ray/distributed machinery.

VERSION SENSITIVITY: the weight-sync reaches into vLLM internals
(`model_executor.driver_worker.model_runner.model.load_weights`), which has shifted across
vLLM releases. Pin a known-good vLLM (see requirements.txt) and validate on a GPU box —
this path is not exercised by the CPU unit tests. `assemble_sequences` (the tensor glue) IS
unit-tested and engine-free.
"""
from __future__ import annotations


class VLLMRollout:
    """Colocated vLLM engine: generate completions, then sync weights from the policy."""

    def __init__(self, cfg, device):
        from vllm import LLM, SamplingParams

        self.cfg = cfg
        self.device = device
        self.llm = LLM(
            model=cfg.model,
            dtype=cfg.vllm_dtype,
            gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
            enable_prefix_caching=True,
            # one device; multi-GPU vLLM (tensor_parallel) is a later step
        )
        self.sampling = SamplingParams(
            n=cfg.num_generations,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_completion_length,
        )

    def generate(self, prompts: list[str]) -> list[list[list[int]]]:
        """Return, per prompt, a list of G completions as token-id lists."""
        outs = self.llm.generate(prompts, self.sampling, use_tqdm=False)
        return [[list(o.token_ids) for o in req.outputs] for req in outs]

    def sync_weights(self, model):
        """Load the current policy weights into the running vLLM engine.

        Full-finetune path: HF param names line up with vLLM's. For LoRA you'd merge
        adapters first (not handled here). Version-sensitive — see module docstring.
        """
        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        state = model.state_dict()
        llm_model.load_weights(((name, p) for name, p in state.items()))


def assemble_sequences(enc, completions, tok, num_generations, device):
    """Build (seq, attn, comp_mask, prompt_len) from prompt encodings + vLLM completions.

    Matches the HF-path layout: prompts are left-padded to a fixed `prompt_len` (already
    done in `enc`), completions are right-padded to the batch max. This keeps the rest of
    the GRPO loop (completion_logps, masking) identical across rollout backends.

    Args:
        enc: tokenizer output with .input_ids/.attention_mask of shape (P, prompt_len).
        completions: list of length P, each a list of G token-id lists.
    """
    import torch

    P = enc.input_ids.shape[0]
    G = num_generations
    prompt_ids = enc.input_ids.repeat_interleave(G, dim=0)        # (P*G, prompt_len)
    prompt_attn = enc.attention_mask.repeat_interleave(G, dim=0)

    flat = [c for per_prompt in completions for c in per_prompt]  # P*G lists
    assert len(flat) == P * G, f"expected {P*G} completions, got {len(flat)}"
    max_c = max((len(c) for c in flat), default=1) or 1

    comp = torch.full((P * G, max_c), tok.pad_token_id, dtype=torch.long, device=device)
    comp_mask = torch.zeros((P * G, max_c), dtype=torch.long, device=device)
    for i, c in enumerate(flat):
        if c:
            comp[i, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
            comp_mask[i, : len(c)] = 1

    seq = torch.cat([prompt_ids, comp], dim=1)
    attn = torch.cat([prompt_attn, comp_mask], dim=1)
    return seq, attn, comp_mask, prompt_ids.shape[1]
