"""Stage-1 SFT pool: every loop-SFT corpus (manifesto/coding_dataset_for_halo.md, via data/sft-mix/all_8k.jsonl) plus
five public coding reasoning sets, in Halo's `prompt` format. No length cap by default (--max-len 0): every row is
kept and its token count under the Qwen3.5 chat template is recorded, so SFT max_length can cover the longest row.

    source /media/mbzuaiser/SSD1/Komal/Documents/llms/qwen35-loop-pi-rl/bin/local_env.sh
    python bin/build_code_pool.py --out data/code-pool

Sources, in priority order (a question kept by an earlier source counts against the per-question cap of later ones):
  manifesto   data/sft-mix/all_8k.jsonl (kept as is)
  meromorphic meromorphic/Qwen3.8-27B-Distillation-40K, domain=code          Apache-2.0  (teacher Qwen3.8-27B)
  hunter      ianncity/Hunter-Alpha-Programming-160000x                      Apache-2.0  (teacher Hunter Alpha)
  codex       Modotte/CodeX-2M-Thinking, first shards up to --cap-codex rows  Apache-2.0
  ot3         open-thoughts/OpenThoughts3-1.2M, domain=code, up to --cap-ot3  Apache-2.0  (teacher QwQ-32B)
  ocr2        nvidia/OpenCodeReasoning-2 python, judgement=right, up to       CC-BY-4.0   (r1_generation)
              --cap-ocr2; questions rebuilt from TACO / APPS / CodeContests by index (the dataset card's recipe),
              each checked against the generation (its distinctive words must appear in the reasoning); a source
              whose check fails for more than 20% of rows stops the build (wrong index mapping), the rest are dropped.
Every assistant turn becomes "<think>\\n{reasoning}\\n</think>\\n\\n{answer}"; rows without a closed think block or an
answer are dropped. Rows whose user prompt shares a 200-char window with an LCB v6 test question are dropped. At most
--per-question rows per (stripped) user prompt across the pool. Raw shards of the large sources are deleted once read.
Writes <source>.jsonl, all.jsonl (columns prompt, source, tokens) and manifest.json (length quantiles per source).
"""

import argparse
import glob
import hashlib
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/media/mbzuaiser/SSD1/Komal/Documents/llms")
RAW = ROOT / "halo-scratch/datasets/code-pool-raw"
MANIFESTO = ROOT / "halo-qwen-loop/data/sft-mix/all_8k.jsonl"
MERO = ROOT / "halo-scratch/datasets/meromorphic-40k/data"
LCB = ROOT / "halo-qwen-loop/data/lcb_test6.jsonl"
CHUNK = 20000
_tok = None


def _init():
    global _tok
    from transformers import AutoTokenizer

    _tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def _length(prompt):
    text = _tok.apply_chat_template(prompt, tokenize=False)
    return len(_tok(text, add_special_tokens=False)["input_ids"])


def norm_answer(text):
    if text is None or text.count("</think>") != 1:
        return None
    reasoning, answer = text.split("</think>")
    reasoning, answer = reasoning.strip(), answer.strip()
    if reasoning.startswith("<think>"):
        reasoning = reasoning[len("<think>"):].strip()
    if not reasoning or not answer or "<think>" in reasoning or "<think>" in answer:
        return None
    return f"<think>\n{reasoning}\n</think>\n\n{answer}"


def words(text):
    return set(re.findall(r"[a-z]{6,}", text.lower()))


def consistent(question, generation):
    q = words(question)
    return len(q) < 5 or len(q & words(generation[:6000])) / len(q) >= 0.15  # TACO: real pairs 98.5%, random 50%


def download(repo, filename, sub):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(RAW / sub))


def repo_files(repo, prefix):
    from huggingface_hub import HfApi

    return sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.startswith(prefix)
                  and s.rfilename.endswith(".parquet"))  # fmt: skip


# --- sources: each yields lists (chunks) of (user, assistant) or (prompt, None) for rows kept as is ---


def src_manifesto(stats):
    rows = [json.loads(line) for line in open(MANIFESTO)]
    yield [(r["prompt"], None) for r in rows]


def src_meromorphic(stats):
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(str(MERO / "*.parquet"))):
        t = pq.read_table(f, columns=["messages", "domain"]).to_pylist()
        yield [(r["messages"][0]["content"], r["messages"][-1]["content"]) for r in t
               if r["domain"] == "code" and [m["role"] for m in r["messages"]] == ["user", "assistant"]]  # fmt: skip


def src_hunter(stats):
    p = download("ianncity/Hunter-Alpha-Programming-160000x", "Hunter-Alpha_s_shuffled.jsonl", "hunter")
    chunk = []
    for line in open(p):
        m = json.loads(line)["messages"]
        if [x["role"] for x in m] != ["user", "assistant"]:
            stats["not_single_turn"] += 1
            continue
        chunk.append((m[0]["content"], m[1]["content"]))
        if len(chunk) == CHUNK:
            yield chunk
            chunk = []
    yield chunk


def src_codex(stats):
    import pyarrow.parquet as pq

    for f in repo_files("Modotte/CodeX-2M-Thinking", "data/"):
        p = download("Modotte/CodeX-2M-Thinking", f, "codex")
        t = pq.read_table(p).to_pylist()
        os.remove(p)
        yield [(r["input"], r["output"]) for r in t]


def src_ot3(stats):
    import pyarrow.parquet as pq

    for f in repo_files("open-thoughts/OpenThoughts3-1.2M", "data/"):
        p = download("open-thoughts/OpenThoughts3-1.2M", f, "ot3")
        t = pq.read_table(p, columns=["domain", "conversations"]).to_pylist()
        os.remove(p)
        code = [r["conversations"] for r in t if r["domain"] == "code"]
        stats["shards_read"] += 1
        if not code:
            stats["shards_without_code"] += 1
            continue
        yield [(c[0]["value"], c[1]["value"]) for c in code if [m["from"] for m in c] == ["human", "gpt"]]


class Ocr2Questions(dict):
    """(dataset, split) -> questions in the split's load order (the OCR-2 card's get_question), loaded on first use."""

    def __missing__(self, key):
        import pyarrow.parquet as pq

        ds, split = key
        if ds == "taco":
            qs = [q for f in repo_files("BAAI/TACO", f"ALL/{split}-")
                  for q in pq.read_table(download("BAAI/TACO", f, "taco"), columns=["question"])["question"].to_pylist()]
        elif ds == "apps":
            qs = [json.loads(line)["question"] for line in open(download("codeparrot/apps", f"{split}.jsonl", "apps"))]
        elif ds == "code_contests":
            qs = [q for f in repo_files("deepmind/code_contests", f"data/{split}-")
                  for q in pq.read_table(download("deepmind/code_contests", f, "code_contests"),
                                         columns=["description"])["description"].to_pylist()]
        elif ds == "open-r1/codeforces":
            qs = []
            for f in repo_files("open-r1/codeforces", f"data/{split}-"):
                for b in pq.read_table(download("open-r1/codeforces", f, "codeforces")).to_pylist():
                    q = b["description"] or ""
                    if q and b["input_format"]:
                        q += "\n\nInput\n\n" + b["input_format"]
                    if q and b["output_format"]:
                        q += "\n\nOutput\n\n" + b["output_format"]
                    if q and b["examples"]:
                        q += "\n\nExamples"
                        for ex in b["examples"]:
                            if "input" in ex:
                                q += "\n\nInput\n\n" + ex["input"]
                            if "output" in ex:
                                q += "\n\nOutput\n\n" + ex["output"]
                    if q and b["note"]:
                        q += "\n\nNote\n\n" + b["note"]
                    qs.append(q or None)
        else:
            raise KeyError(key)
        assert qs, f"no rows for {key}"
        self[key] = qs
        return qs


def src_ocr2(stats):
    import pyarrow.parquet as pq

    qs = Ocr2Questions()
    for f in repo_files("nvidia/OpenCodeReasoning-2", "train/python/"):
        p = download("nvidia/OpenCodeReasoning-2", f, "ocr2")
        t = pq.read_table(p, columns=["dataset", "split", "index", "judgement", "r1_generation"]).to_pylist()
        os.remove(p)
        chunk = []
        for r in t:
            if r["judgement"] != "right":
                stats["judged_wrong"] += 1
                continue
            q = qs[r["dataset"], r["split"]][int(r["index"])]
            stats[f"checked:{r['dataset']}"] += 1
            if not q or not consistent(q, r["r1_generation"]):
                stats[f"question_mismatch:{r['dataset']}"] += 1
                continue
            chunk.append((q, r["r1_generation"]))
        for d in ("taco", "apps", "code_contests", "open-r1/codeforces"):
            n = stats[f"checked:{d}"]
            assert n < 2000 or stats[f"question_mismatch:{d}"] / n <= 0.20, f"{d}: question index mapping looks wrong"
        yield chunk


SOURCES = {"manifesto": src_manifesto, "meromorphic": src_meromorphic, "hunter": src_hunter, "codex": src_codex,
           "ot3": src_ot3, "ocr2": src_ocr2}  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/code-pool")
    p.add_argument("--cap-codex", type=int, default=150000)
    p.add_argument("--cap-ot3", type=int, default=100000)
    p.add_argument("--cap-ocr2", type=int, default=100000)
    p.add_argument("--per-question", type=int, default=2)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--max-len", type=int, default=0, help="0 = keep every row")
    p.add_argument("--sources", default=",".join(SOURCES), help="rebuild these; others are read back from <out>")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caps = {"codex": a.cap_codex, "ot3": a.cap_ot3, "ocr2": a.cap_ocr2}

    lcb = set()
    for line in open(LCB):
        q = json.loads(line).get("question_content", "")
        lcb.update(q[i:i + 200] for i in range(0, max(len(q) - 200, 0) + 1, 100))
    per_q = Counter()
    manifest = {"max_len": a.max_len or None, "per_question": a.per_question, "sources": {}}
    if (out / "manifest.json").exists():
        manifest["sources"] = json.loads((out / "manifest.json").read_text())["sources"]
    todo = a.sources.split(",")
    pool = Pool(a.workers, initializer=_init)
    if True:
        for name, fn in SOURCES.items():
            if name not in todo:  # kept from an earlier build: its questions count against the cap
                for line in open(out / f"{name}.jsonl"):
                    per_q[hashlib.sha256(json.loads(line)["prompt"][0]["content"].strip().encode()).hexdigest()] += 1
                continue
            stats, kept, lengths = Counter(), 0, []
            with open(out / f"{name}.jsonl", "w") as f_src:
                for chunk in fn(stats):
                    cand = []
                    for user, asst in chunk:
                        if asst is None:  # manifesto row, kept as is
                            prompt = user
                            user = prompt[0]["content"]
                        else:
                            asst = norm_answer(asst)
                            if asst is None:
                                stats["no_closed_think_or_answer"] += 1
                                continue
                            prompt = [{"role": "user", "content": user.strip()},
                                      {"role": "assistant", "content": asst}]  # fmt: skip
                        if any(user[i:i + 200] in lcb for i in range(0, max(len(user) - 200, 0) + 1, 50)):
                            stats["overlaps_lcb_v6"] += 1
                            continue
                        if per_q[hashlib.sha256(user.strip().encode()).hexdigest()] >= a.per_question:
                            stats["question_cap"] += 1
                            continue
                        cand.append(prompt)
                    for prompt, n in zip(cand, pool.map(_length, cand, chunksize=64)):
                        k = hashlib.sha256(prompt[0]["content"].strip().encode()).hexdigest()
                        if a.max_len and n > a.max_len:
                            stats["over_max_len"] += 1
                        elif per_q[k] >= a.per_question:
                            stats["question_cap"] += 1
                        elif kept < caps.get(name, 10**9):
                            per_q[k] += 1
                            kept += 1
                            lengths.append(n)
                            line = json.dumps({"prompt": prompt, "source": name, "tokens": n}) + "\n"
                            f_src.write(line)
                    print(name, dict(kept=kept, **stats), flush=True)
                    if kept >= caps.get(name, 10**9):
                        break
            lengths.sort()
            q = {f"p{x}": lengths[min(int(len(lengths) * x / 100), len(lengths) - 1)] for x in (50, 90, 99, 99.9)}
            manifest["sources"][name] = {"rows": kept, "tokens": sum(lengths), **q, "max": lengths[-1],
                                         "over": {k: sum(n > k for n in lengths) for k in (8192, 16384, 32768, 65536)},
                                         "dropped": dict(stats)}  # fmt: skip
            (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with open(out / "all.jsonl", "w") as f_all:
        for name in SOURCES:
            with open(out / f"{name}.jsonl") as f_src:
                for line in f_src:
                    f_all.write(line)
    manifest["total"] = {"rows": sum(s["rows"] for s in manifest["sources"].values()),
                         "tokens": sum(s["tokens"] for s in manifest["sources"].values())}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
