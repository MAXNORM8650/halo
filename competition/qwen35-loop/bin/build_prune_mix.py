"""Balanced reasoning + coding data for top-down loop pruning (bin/prune_loops.py), so the doors that stay open are
the ones both kinds of work need.

    python bin/build_prune_mix.py --out data/prune-mix

Domains and pools (rows <= --max-len tokens under the Qwen3.5 chat template, LCB v6 test overlaps removed, exact
duplicate user prompts removed):
  code    : every non-math/logic row of data/sft-mix/all_4k.jsonl + meromorphic 40K domain=code
  math    : meromorphic domain=math (all_4k's math rows are a subset of it)
  logic   : meromorphic domain=logic
  science : meromorphic domain=science
Train order is interleaved by --weights (default code 0.5, math/logic/science 1/6 each), so every optimizer step
sees both; val.jsonl holds --val-per-domain rows per domain for per-domain NLL.
"""

import argparse
import glob
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path("/media/mbzuaiser/SSD1/Komal/Documents/llms")
MIX4K = ROOT / "halo-qwen-loop/data/sft-mix/all_4k.jsonl"
MERO = ROOT / "halo-scratch/datasets/meromorphic-40k/data"
LCB = ROOT / "halo-qwen-loop/data/lcb_test6.jsonl"
DOMAINS = ("code", "math", "logic", "science")


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/prune-mix")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--weights", default="0.5,0.1667,0.1667,0.1666")
    p.add_argument("--val-per-domain", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

    rows = []
    for line in open(MIX4K):
        r = json.loads(line)
        if not r["source"].endswith((":math", ":logic")):
            rows.append({"prompt": r["prompt"], "source": r["source"], "domain": "code"})
    for f in sorted(glob.glob(str(MERO / "*.parquet"))):
        for r in pq.read_table(f, columns=["messages", "domain", "tokens_total"]).to_pylist():
            if r["tokens_total"] <= a.max_len + 512:  # cheap pre-filter; exact length below
                msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
                rows.append({"prompt": msgs, "source": "meromorphic-40k:" + r["domain"], "domain": r["domain"]})

    lcb = set()
    for line in open(LCB):
        q = json.loads(line).get("question_content", "")
        lcb.update(q[i:i + 200] for i in range(0, max(len(q) - 200, 0) + 1, 100))
    seen, pools, drop = set(), {d: [] for d in DOMAINS}, Counter()
    for r in rows:
        user = r["prompt"][0]["content"]
        k = hashlib.sha256(user.strip().encode()).hexdigest()  # same question, any answer format
        if k in seen:
            drop["duplicate"] += 1
        elif any(user[i:i + 200] in lcb for i in range(0, max(len(user) - 200, 0) + 1, 50)):
            drop["overlaps_lcb_v6"] += 1
        elif len(tok(tok.apply_chat_template(r["prompt"], tokenize=False), add_special_tokens=False)["input_ids"]) > a.max_len:
            drop["too_long"] += 1
        else:
            pools[r["domain"]].append(r)
        seen.add(k)

    rng = random.Random(a.seed)
    val = []
    for d in DOMAINS:
        rng.shuffle(pools[d])
        val += pools[d][:a.val_per_domain]
        pools[d] = pools[d][a.val_per_domain:]
    w = dict(zip(DOMAINS, map(float, a.weights.split(","))))
    n_total = int(min(len(pools[d]) / w[d] for d in DOMAINS))  # the scarcest domain at its weight sets the size
    take = {d: int(n_total * w[d]) for d in DOMAINS}
    order = sorted(((i + 0.5) / take[d], d, i) for d in DOMAINS for i in range(take[d]))  # even interleave
    with open(out / "train.jsonl", "w") as f:
        for _, d, i in order:
            f.write(json.dumps(pools[d][i]) + "\n")
    with open(out / "val.jsonl", "w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")
    manifest = {"dropped": dict(drop), "pool": {d: len(pools[d]) for d in DOMAINS}, "train": take,
                "val_per_domain": a.val_per_domain, "weights": w, "max_len": a.max_len}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
