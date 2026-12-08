"""Union of every loop-SFT corpus (manifesto/coding_dataset_for_halo.md) into two Halo SFT files by context tier.

    python bin/build_sft_mix.py --out data/sft-mix

Sources: loopedqwen-v2 sft_messages (v2 code-only / code-tooluse / tool-use are subsets of it) and loopedqwen-v3
sft_train_halo (every v3 tier is a subset of it) and the v3 dryrun sft_train_halo (its tier files are subsets). Rows the v3 4k curation dropped (in sft_train_4k_halo,
not in sft_train_4k_curated_halo) are kept: that file is a reweighting (drops 1,099 rows, repeats 1,000). Exact duplicate (user, assistant) pairs are removed, and so is any row
whose user prompt shares a 200-char window with an LCB v6 test question (our eval). Length = tokens of the full
conversation under the Qwen3.5 chat template; tiers keep rows <= 4096 and <= 8192.
Writes all_4k.jsonl / all_8k.jsonl (column `prompt` + `source`) and manifest.json.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/media/mbzuaiser/SSD1/Komal/Documents/llms/halo-scratch/datasets/halo-training-for-loop")
V2 = ROOT / "loopedqwen-v2/sft_messages.jsonl"
V3 = ROOT / "loopedqwen-v3/sft_train_halo.jsonl"
DRYRUN = ROOT / "loopedqwen-v3-dryrun/sft_train_halo.jsonl"  # 40 rows not in V3
SUBSETS = [p for p in ROOT.rglob("*.jsonl")]
LCB = Path("/media/mbzuaiser/SSD1/Komal/Documents/llms/halo-qwen-loop/data/lcb_test6.jsonl")
TIERS = {"all_4k": 4096, "all_8k": 8192}


def key(prompt):
    return hashlib.sha256(json.dumps([(m["role"], m["content"]) for m in prompt]).encode()).hexdigest()


def read(path):
    return [json.loads(line) for line in open(path)]


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sft-mix")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

    rows = [{"prompt": r["prompt"], "source": "loopedqwen-v2"} for r in read(V2)]
    rows += [{"prompt": r["prompt"], "source": r["source"]} for r in read(V3) + read(DRYRUN)]
    union = {key(r["prompt"]) for r in rows}
    missing = Counter()  # rows of any listed file that the two sources do not hold
    for f in SUBSETS:
        missing[str(f.relative_to(ROOT))] += sum(key(r["prompt"]) not in union for r in read(f))
    assert sum(missing.values()) == 0, f"files not covered by the union: {dict(missing)}"

    lcb_windows = set()
    for line in open(LCB):
        q = json.loads(line).get("question_content", "")
        lcb_windows.update(q[i:i + 200] for i in range(0, max(len(q) - 200, 0) + 1, 100))

    seen, kept, drop = set(), [], Counter()
    for r in rows:
        k = key(r["prompt"])
        user = r["prompt"][0]["content"]
        if k in seen:
            drop["duplicate"] += 1
        elif any(user[i:i + 200] in lcb_windows for i in range(0, max(len(user) - 200, 0) + 1, 50)):
            drop["overlaps_lcb_v6"] += 1
        else:
            text = tok.apply_chat_template(r["prompt"], tokenize=False)
            r["tokens"] = len(tok(text, add_special_tokens=False)["input_ids"])
            kept.append(r)
        seen.add(k)

    manifest = {"sources": [str(V2), str(V3), str(DRYRUN)], "dropped": dict(drop), "unique_rows": len(kept), "tiers": {}}
    for name, cap in TIERS.items():
        tier = [r for r in kept if r["tokens"] <= cap]
        with open(out / f"{name}.jsonl", "w") as f:
            for r in tier:
                f.write(json.dumps({"prompt": r["prompt"], "source": r["source"]}) + "\n")
        t = sorted(r["tokens"] for r in tier)
        manifest["tiers"][name] = {"max_tokens": cap, "rows": len(tier), "tokens_total": sum(t),
                                   "p50": t[len(t) // 2], "p90": t[int(len(t) * 0.9)], "max": t[-1],
                                   "sources": Counter(r["source"].split(":")[0] for r in tier).most_common()}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
