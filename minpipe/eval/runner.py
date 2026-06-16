"""Benchmark runner: load a model once, generate, score, print a summary.

Native scoring for HumanEval / MBPP / GSM8K / MATH (reuses minpipe.rewards). SWE-bench is
delegated to its official harness (see run_swebench / configs comment) because it needs
per-repo Docker environments we shouldn't reimplement.

Usage:
    python -m minpipe.cli eval --bench humaneval,gsm8k --model <hf-id-or-ckpt>
"""
from __future__ import annotations

from minpipe.eval.benchmarks import get_benchmark


def _generate(model, tok, prompts, chat, max_new_tokens, batch_size, temperature, device):
    import torch

    outputs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        if chat:
            chunk = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in chunk
            ]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        for j in range(len(chunk)):
            comp = gen[j, enc.input_ids.shape[1] :]
            outputs.append(tok.decode(comp, skip_special_tokens=True))
    return outputs


def run(benches: list[str], model: str, max_samples: int | None = None,
        batch_size: int = 8, temperature: float = 0.0,
        ppl_dataset: str = "google-research-datasets/mbpp", ppl_config: str | None = None,
        ppl_text_key: str = "code", ppl_split: str = "test"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    lm.eval()

    results = {}
    for name in benches:
        if name == "swebench":
            print("[eval] swebench: use the official harness — see minpipe/eval/runner.py:run_swebench")
            continue
        if name == "ppl":
            from minpipe.eval.perplexity import compute_perplexity

            cfg = None if ppl_config in ("", "none", "None") else ppl_config
            m = compute_perplexity(
                lm, tok, ppl_dataset, text_key=ppl_text_key, dataset_config=cfg,
                split=ppl_split, max_samples=max_samples or 200, batch_size=batch_size, device=device,
            )
            results["ppl"] = (m["perplexity"], m["tokens"], "perplexity↓")
            continue
        bench = get_benchmark(name)
        examples = bench.load(max_samples)
        prompts = [e["prompt"] for e in examples]
        completions = _generate(
            lm, tok, prompts, bench.chat, bench.max_new_tokens, batch_size, temperature, device
        )
        scores = [bench.score(e, c) for e, c in zip(examples, completions)]
        results[name] = (sum(scores) / len(scores), len(scores), bench.metric)

    print("\n=== eval summary ===")
    for name, (score, n, metric) in results.items():
        print(f"{name:12s} {metric:12s} {score:.4f}  (n={n})")
    return results


def run_swebench(model: str, dataset: str = "princeton-nlp/SWE-bench_Lite"):
    """SWE-bench requires the official harness (per-instance Docker). This is a pointer,
    not a reimplementation:

      1. Generate patches with your model into predictions.jsonl
         (format: {instance_id, model_name_or_path, model_patch}).
      2. Run the harness from vendor/SWE-bench:
         python -m swebench.harness.run_evaluation \\
           --dataset_name princeton-nlp/SWE-bench_Lite \\
           --predictions_path predictions.jsonl --run_id minpipe

    Start with SWE-bench_Lite (300 instances) — the full set is expensive in compute/time.
    """
    raise NotImplementedError(run_swebench.__doc__)
