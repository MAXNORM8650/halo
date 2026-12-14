"""HF vs vLLM parity for a merged Ralston-looped Qwen3 (merge_ralston.py output).

HF side: Qwen3ForCausalLM + submodules.ralston_loop.install_ralston with the merged dir's frozen alphas (what the GRPO
trainer computes). vLLM side: the loopvllm Qwen3RalstonForCausalLM (what the rollout servers compute; run with the
plugin importable, e.g. PYTHONPATH=competition/cascade-loop/plugin). Compares per-token prompt log-probs on the same token ids.

Usage (two processes, one GPU each or sequentially on one):
  python ralston_parity.py hf   --model DIR --out hf.pt      (PYTHONPATH=<halo checkout>)
  python ralston_parity.py vllm --model DIR --out vllm.pt    (PYTHONPATH=<pyplug>)
  python ralston_parity.py diff hf.pt vllm.pt
"""

import argparse
import json
import os

import torch

PROMPTS = [
    "Write a C++ program that reads n integers and prints the length of the longest strictly increasing "
    "subsequence in O(n log n). Explain the idea briefly first.",
    "Codeforces: given a string s of lowercase letters, find the minimum number of deletions so that no two "
    "adjacent characters are equal. Input: t test cases.",
    "def dijkstra(graph, src):\n    import heapq\n    dist = {v: float('inf') for v in graph}\n    dist[src] = 0\n",
    "Prove that the sum of the first n odd numbers is n squared, then give a Python one-liner checking it for n<100.",
]


def token_ids(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             if i % 2 == 0 else p for i, p in enumerate(PROMPTS)]
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def run_hf(a):
    from transformers import AutoModelForCausalLM

    from submodules.ralston_loop import install_ralston, load_ralston_alphas, parse_layer_spec

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    spec = cfg.get("loop_ralston")  # absent on a stock model: the calibration run (no loop on either side)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa").cuda().eval()
    if spec:
        fixed = load_ralston_alphas(a.model, parse_layer_spec(spec)) if cfg.get("loop_ralston_alpha") else None
        print("HF looped layers:", install_ralston(model, spec, fixed_alphas=fixed))
    out = []
    for ids in token_ids(a.model):
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lp = model(x, use_cache=False).logits.float().log_softmax(-1)[0, :-1]
        out.append({"ids": ids, "lp": lp.gather(-1, x[0, 1:, None])[:, 0].cpu(), "top": lp.argmax(-1).cpu()})
    torch.save(out, a.out)


def run_vllm(a):
    from vllm import LLM, SamplingParams

    extra = {}
    if a.no_compile:
        extra["compilation_config"] = {"mode": 0}
    llm = LLM(a.model, dtype={"bf16": "bfloat16", "fp32": "float32"}[a.dtype], max_model_len=4096, gpu_memory_utilization=0.5, enforce_eager=True,
              enable_prefix_caching=not a.no_prefix_cache, **extra)
    print("vLLM architecture:", llm.llm_engine.model_config.architectures)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=1)
    out = []
    for ids in token_ids(a.model):
        res = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
        lp, top = [], []
        for t, d in zip(ids[1:], res.prompt_logprobs[1:]):
            lp.append(d[t].logprob)
            top.append(max(d.items(), key=lambda kv: kv[1].logprob)[0])
        out.append({"ids": ids, "lp": torch.tensor(lp), "top": torch.tensor(top)})
    torch.save(out, a.out)


def diff(a):
    h, v = torch.load(a.hf), torch.load(a.vllm)
    for i, (x, y) in enumerate(zip(h, v)):
        assert x["ids"] == y["ids"], f"prompt {i}: token ids differ"
        d = (x["lp"] - y["lp"]).abs()
        agree = (x["top"] == y["top"]).float().mean().item()
        print(f"prompt {i}: {len(x['ids'])} tok | mean NLL hf {-x['lp'].mean():.4f} vllm {-y['lp'].mean():.4f} | "
              f"|dlogp| mean {d.mean():.4f} max {d.max():.3f} | greedy agree {agree:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("hf", "vllm"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
        s.add_argument("--no-compile", action="store_true", help="vllm: no torch.compile (compilation mode 0)")
        s.add_argument("--no-prefix-cache", action="store_true", help="vllm: prefix caching off")
    s = sub.add_parser("diff")
    s.add_argument("hf")
    s.add_argument("vllm")
    a = p.parse_args()
    {"hf": run_hf, "vllm": run_vllm, "diff": diff}[a.cmd](a)
