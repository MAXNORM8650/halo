"""Pick the static loop program to bake into the Halo entry (option A): score full-repeat loop programs of Qwen3.5-4B
by next-token loss on held-out coding SFT rows, with LoopWrapper (full repeats are bit-exact to make_looped.py output).

Candidates (all keep Qwen3.5's every-4th full-attention pattern, so make_looped.py can export them):
  block (s, s+4) x2 and x3 for every s, block (s, s+8) x2 for even s.
Loss = mean NLL over assistant tokens (think + answer + <|im_end|>), per row kept for paired comparison.

    source /media/mbzuaiser/SSD1/Komal/Documents/llms/qwen35-loop-pi-rl/bin/local_env.sh
    CUDA_VISIBLE_DEVICES=0 python bin/search_program.py score --shard 0 --nshards 3 --out logs/search
    python bin/search_program.py report --out logs/search
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/media/mbzuaiser/SSD1/Komal/Documents/llms/qwen35-loop-pi-rl")
from looprl.loop_wrapper import LoopConfig, LoopWrapper  # noqa: E402

BASE = "Qwen/Qwen3.5-4B"
DATA = "/media/mbzuaiser/SSD1/Komal/Documents/llms/halo-scratch/datasets/loopedqwen-v3/sft_train_2k_coding.jsonl"
N_LAYERS = 32


def candidates():
    out = [("base", None, 0)]
    for s in range(0, N_LAYERS - 3):
        out += [(f"{s}-{s + 3}x2", (s, s + 4), 1), (f"{s}-{s + 3}x3", (s, s + 4), 2)]
    for s in range(0, N_LAYERS - 7, 2):
        out.append((f"{s}-{s + 7}x2", (s, s + 8), 1))
    return out  # (name, block, program id in a 1-block wrapper with max_repeats=2: 1 = x2, 2 = x3)


def load_rows(tok, n, seed):
    rows = [json.loads(line) for line in open(DATA)]
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:n]:
        user, asst = r["prompt"][0], r["prompt"][1]
        assert user["role"] == "user" and asst["role"] == "assistant"
        prefix = tok.apply_chat_template([user], add_generation_prompt=True, tokenize=False)
        content = asst["content"]
        if prefix.endswith("<think>\n") and content.startswith("<think>\n"):
            content = content[len("<think>\n"):]
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        c_ids = tok(content + "<|im_end|>", add_special_tokens=False)["input_ids"]
        out.append((p_ids + c_ids, len(c_ids)))
    return out


@torch.no_grad()
def row_losses(model, rows, program):
    losses = np.empty(len(rows))
    for k, (ids, n_cont) in enumerate(rows):
        x = torch.tensor(ids, device="cuda")[None]
        out = model(input_ids=x, loop_program=torch.tensor([program], device="cuda"))
        logits = out.logits[0, len(ids) - n_cont - 1:len(ids) - 1].float()
        losses[k] = F.cross_entropy(logits, x[0, len(ids) - n_cont:]).item()
    return losses


def score(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    lm = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    rows = load_rows(tok, args.rows, args.seed)
    n_tok = np.array([n for _, n in rows])
    mine = [c for i, c in enumerate(candidates()) if i % args.nshards == args.shard]
    for name, block, program in mine:
        path = out / f"{name}.json"
        if path.exists():
            continue
        cfg = LoopConfig(blocks=[block or (14, 18)], max_repeats=2, gate_levels=(1.0,), feature_layer=16)
        model = LoopWrapper(lm, cfg).to("cuda")
        t = time.perf_counter()
        losses = row_losses(model, rows, program)
        rec = {"name": name, "block": block, "repeats": program + 1, "extra_layers": (block[1] - block[0]) * program
               if block else 0, "loss_tok": float((losses * n_tok).sum() / n_tok.sum()),
               "loss_row": float(losses.mean()), "rows": losses.tolist(), "n_tok": n_tok.tolist(),
               "sec": round(time.perf_counter() - t, 1)}  # fmt: skip
        path.write_text(json.dumps(rec))
        print(f"{name}: loss_tok {rec['loss_tok']:.4f} ({rec['sec']}s)", flush=True)


def report(args):
    recs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in Path(args.out).glob("*.json")}
    base = np.array(recs["base"]["rows"])
    n_tok = np.array(recs["base"]["n_tok"])
    rng = np.random.default_rng(0)
    table = []
    for name, r in recs.items():
        d = np.array(r["rows"]) - base
        boot = [d[i].mean() for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
        table.append((r["loss_tok"] - recs["base"]["loss_tok"], name, r["extra_layers"], r["loss_tok"],
                      d.mean(), *np.quantile(boot, [0.025, 0.975]), (d < 0).mean()))  # fmt: skip
    table.sort()
    print(f"{'program':>10} {'extra':>5} {'loss_tok':>8} {'d_tok':>8} {'d_row':>8} {'ci95_row':>18} {'rows_better':>11}")
    for dt, name, extra, lt, dr, lo, hi, better in table:
        print(f"{name:>10} {extra:>5} {lt:8.4f} {dt:+8.4f} {dr:+8.4f} [{lo:+.4f}, {hi:+.4f}] {better:11.2f}")
    Path(args.out, "report.txt").write_text("\n".join(f"{t[1]} {t[0]:+.4f}" for t in table))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("score", "report"))
    p.add_argument("--out", default="logs/search")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"score": score, "report": report}[args.mode](args)


if __name__ == "__main__":
    main()
