"""Overlap of training data with the open-r1/codeforces `verifiable` test split (all 422 rows, a superset of the 203
gradable ones). A test problem is matched by a training row when the row shares >= MIN_HITS distinct 12-word shingles
of the problem's statement (description + input/output format); shingles found in more than 3 test problems
(boilerplate) are ignored. GRPO rows are also matched by problem id/aliases.

    python bin/check_contamination.py <out.json>
"""
import json, os, re, sys
from collections import defaultdict
from datasets import load_dataset, load_from_disk

N, MIN_HITS = 12, 5
ROOT = os.path.join(os.environ["LOOP_DATA_ROOT"], "halo-qwen-loop")
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split()
def shingles(words): return {" ".join(words[i:i + N]) for i in range(len(words) - N + 1)}

test = load_dataset("open-r1/codeforces", "verifiable", split="test")
owner = defaultdict(set)
for r in test:
    for s in shingles(norm(" ".join([r["description"] or "", r["input_format"] or "", r["output_format"] or ""]))):
        owner[s].add(r["id"])
owner = {s: next(iter(v)) for s, v in owner.items() if len(v) == 1}  # drop shared boilerplate
test_ids = {r["id"] for r in test} | {a for r in test for a in (r["aliases"] or [])}
print(f"test problems {len(test)}, distinctive shingles {len(owner)}", flush=True)

def scan(text):
    hits = defaultdict(int)
    for s in shingles(norm(text)):
        if s in owner: hits[owner[s]] += 1
    return {p: h for p, h in hits.items() if h >= MIN_HITS}

out = {}
# GRPO data: ids + statements
g = load_from_disk(f"{ROOT}/data/cf-verifiable-r1500-2600")
for split in ("train", "test"):
    ids = [r["id"] for r in g[split] if r["id"] in test_ids]
    txt = {}
    for r in g[split]:
        m = scan(r["prompt"])
        if m: txt[r["id"]] = m
    out[f"grpo_{split}"] = {"rows": len(g[split]), "id_overlap": ids, "text_overlap": txt}
    print(f"GRPO {split}: rows {len(g[split])}, id overlap {len(ids)}, text overlap {len(txt)}", flush=True)
# SFT data: user prompt and full row (reasoning + answer) separately
prompt_hit, full_hit, by_src = {}, {}, defaultdict(set)
with open(f"{ROOT}/data/sft-150m-32k.jsonl") as f:
    for n, line in enumerate(f):
        r = json.loads(line)
        msgs = r["prompt"]
        user = " ".join(m["content"] for m in msgs if m["role"] == "user")
        full = " ".join(m["content"] for m in msgs)
        mp, mf = scan(user), scan(full)
        if mp: prompt_hit[n] = mp
        if mf: full_hit[n] = mf
        for p in set(mp) | set(mf): by_src[r.get("source", "?")].add(p)
        if n % 5000 == 0: print("sft rows", n, flush=True)
probs = sorted({p for m in full_hit.values() for p in m})
out["sft"] = {"rows": n + 1, "rows_hit_in_prompt": len(prompt_hit), "rows_hit_anywhere": len(full_hit),
              "test_problems_hit": probs, "by_source": {k: sorted(v) for k, v in by_src.items()},
              "rows_hit": {str(k): v for k, v in full_hit.items()}}
print(f"SFT: rows {n+1}, rows matching in prompt {len(prompt_hit)}, anywhere {len(full_hit)}, "
      f"test problems hit {len(probs)}", {k: len(v) for k, v in by_src.items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
