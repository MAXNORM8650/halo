"""Validate the ICPC-Eval and HLCE benchmarks for our eval: gradable rows through Halo's own adapters, test sizes, and
overlap with an SFT file. Overlap rule as in bin/check_contamination.py: a training row matches a problem when it shares
>= 5 distinct 12-word shingles of the statement that occur in no other problem.
Run in the Halo image with PYTHONPATH=/workspace:  python bin/check_suite_extra.py <sft.jsonl> <out.json>
"""
import json, re, sys
from collections import Counter, defaultdict
from halo.environments.tasks.coding.contest_datasets import CODE_DATASET_ADAPTERS, ContestSelection

N, MIN_HITS = 12, 5
SETS = {"icpc": "RUC-AIBOX/ICPC-Eval", "hlce": "HumanLastCodeExam/icpc-world-finals"}
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split()
def shingles(w): return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}

out, owner = {}, defaultdict(set)
for name, ds in SETS.items():
    a = CODE_DATASET_ADAPTERS[name]
    total, groups, probs = 0, Counter(), []
    def counted():
        global total
        for r in a.load_rows(ds, None, a.resolve_split(None, "test")):
            total += 1
            yield r
    for i, r in enumerate(a.scored_rows(counted(), ContestSelection())):
        v = a.pack_verification(r)
        p = a.format_prompt(r)
        mb = sum(len(t["input"]) + len(t["output"]) for t in v["tests"]) / 1e6
        key = f"{name}/{i}/{r.get(a.id_field) or r.get('title')}"
        groups[str(r.get(a.group_field))] += 1
        probs.append({"key": key, "tests": len(v["tests"]), "mb": round(mb, 2), "prompt_chars": len(p)})
        for s in shingles(norm(p)): owner[s].add(key)
    out[name] = {"rows": total, "gradable": len(probs), "groups": dict(groups), "problems": probs}
    print(name, "rows", total, "gradable", len(probs), "tests", sum(p["tests"] for p in probs),
          "MB", round(sum(p["mb"] for p in probs)), "max prompt chars", max(p["prompt_chars"] for p in probs),
          dict(groups), flush=True)
owner = {s: next(iter(k)) for s, k in owner.items() if len(k) == 1}
hit = defaultdict(list)
with open(sys.argv[1]) as f:
    for n, line in enumerate(f):
        c = Counter(owner[s] for s in shingles(norm(" ".join(m["content"] for m in json.loads(line)["prompt"]))) if s in owner)
        for k, h in c.items():
            if h >= MIN_HITS: hit[k].append([n, h])
out["overlap"] = {"file": sys.argv[1], "rows": n + 1, "problems": dict(hit)}
print("SFT rows", n + 1, "benchmark problems overlapping:", {k: v[:3] for k, v in hit.items()}, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
