"""Draw a token-budgeted SFT set from the code pool (bin/build_code_pool.py) for the Halo SFT.

    python bin/sample_sft.py --out data/sft-150m-32k.jsonl

Rows longer than --max-len tokens (chat template, the pool's `tokens` field) are left out. Each source gets
--budget * its share of tokens; inside a source, rows are drawn in a seeded random order until its budget is
spent. The output is shuffled across sources and keeps the pool's {"prompt", "source", "tokens"} rows, so Halo's
sft.py reads it as it read data/sft-mix/all_4k.jsonl. A manifest is written beside it.
"""

import argparse
import json
import random
from pathlib import Path

POOL = Path("/media/mbzuaiser/SSD1/Komal/Documents/llms/halo-qwen-loop/data/code-pool")
SHARES = "codex=0.30,hunter=0.25,ocr2=0.20,ot3=0.10,meromorphic=0.10,manifesto=0.05"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=150e6, help="total tokens")
    p.add_argument("--max-len", type=int, default=32768)
    p.add_argument("--shares", default=SHARES)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    assert not a.out.exists(), f"{a.out} exists"
    shares = {k: float(v) for k, v in (kv.split("=") for kv in a.shares.split(","))}
    assert abs(sum(shares.values()) - 1) < 1e-6, shares
    rng = random.Random(a.seed)

    chosen, manifest = [], {"budget": a.budget, "max_len": a.max_len, "seed": a.seed, "sources": {}}
    for src, share in shares.items():
        path = POOL / f"{src}.jsonl"
        index = []  # (byte offset, tokens) of rows that fit
        with open(path, "rb") as f:
            off = 0
            for line in f:
                n = json.loads(line)["tokens"]
                if n <= a.max_len:
                    index.append((off, n))
                off += len(line)
        rng.shuffle(index)
        want, got, take = a.budget * share, 0, []
        for off, n in index:
            if got >= want:
                break
            take.append(off)
            got += n
        assert got >= want, f"{src}: only {got:,} tokens <= {a.max_len} for a budget of {want:,.0f}"
        with open(path, "rb") as f:
            for off in sorted(take):
                f.seek(off)
                chosen.append(f.readline())
        manifest["sources"][src] = {"share": share, "rows": len(take), "tokens": got, "eligible_rows": len(index)}
        print(src, manifest["sources"][src], flush=True)

    rng.shuffle(chosen)
    with open(a.out, "wb") as f:
        f.writelines(chosen)
    manifest["rows"] = len(chosen)
    manifest["tokens"] = sum(s["tokens"] for s in manifest["sources"].values())
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"rows": manifest["rows"], "tokens": manifest["tokens"]}))


if __name__ == "__main__":
    main()
