"""Score a model served on vLLM on LiveCodeBench stdin problems (pass@1 over samples).

    python bin/eval_lcb.py --base-url http://127.0.0.1:8100/v1 --model <served name> --out logs/<name>.json \
        [--data data/lcb_test6.jsonl] [--samples 2] [--max-tokens 28000] [--concurrency 64]

Generation uses the server's chat template (thinking on via the server's default chat-template kwargs). The
answer is the last ```python block of the final content. Each problem's code runs against all its public and
private tests inside a python:3.11-slim container with no network, 1 GB memory, 1 CPU and a process limit
(model-written code never runs on the host). A test passes when the whitespace-split output matches.
"""

import argparse
import asyncio
import base64
import concurrent.futures
import io
import json
import pathlib
import pickle
import random
import re
import subprocess
import tempfile
import time
import zlib

from openai import AsyncOpenAI

PROMPT = (
    "You will be given a competitive programming problem. Write a correct and efficient Python 3 program that reads "
    "the input from standard input and writes the answer to standard output.\n\n{question}\n\n"
    "Put your final program in a single ```python code block."
)
CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
RUNNER = r'''
import json, subprocess, sys
tests = json.load(open("/w/tests.json"))
passed = 0
for t in tests:
    try:
        r = subprocess.run([sys.executable, "/w/sol.py"], input=t["input"], capture_output=True, text=True,
                           timeout=TIMEOUT)
        ok = r.returncode == 0 and r.stdout.split() == t["output"].split()
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        break
    passed += 1
print(json.dumps({"passed": passed, "total": len(tests)}))
'''


class _StrOnly(pickle.Unpickler):
    """LiveCodeBench pickles a JSON string; refuse anything that would construct an object."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def tests_of(row: dict) -> list[dict]:
    tests = json.loads(row["public_test_cases"])
    raw = row["private_test_cases"]
    try:
        private = json.loads(raw)
    except json.JSONDecodeError:
        private = json.loads(_StrOnly(io.BytesIO(zlib.decompress(base64.b64decode(raw)))).load())
    return [t for t in tests + private if t["testtype"] == "stdin"]


def grade(code: str | None, tests: list[dict], timeout_s: float) -> dict:
    if code is None:
        return {"passed": 0, "total": len(tests), "ok": False, "note": "no code block"}
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, "sol.py").write_text(code)
        pathlib.Path(d, "tests.json").write_text(json.dumps(tests))
        pathlib.Path(d, "run.py").write_text(RUNNER.replace("TIMEOUT", str(timeout_s)))
        pathlib.Path(d).chmod(0o755)
        cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "1", "--pids-limit", "64",
               "-v", f"{d}:/w:ro", "python:3.11-slim", "python", "/w/run.py"]  # fmt: skip
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s * len(tests) + 60)
            res = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as exc:  # container failure counts as a fail, with the reason kept
            return {"passed": 0, "total": len(tests), "ok": False, "note": f"grader: {type(exc).__name__}"}
    return {**res, "ok": res["passed"] == res["total"]}


async def generate(clients, model, rows, jobs, samples_file, max_tokens, concurrency, temperature, top_p, top_k,
                   presence_penalty, seed):
    """Run `jobs` ((problem, sample) pairs) over the servers in turn; append each result to `samples_file` as it
    finishes, so an interrupted run loses nothing finished and a rerun resumes. A failed request is recorded with
    its error and graded as a fail rather than aborting the run."""
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(n, i, k):
        async with sem:
            t0 = time.time()
            rec = {"problem": i, "sample": k, "server": n % len(clients)}
            try:
                r = await clients[n % len(clients)].chat.completions.create(
                    model=model, messages=[{"role": "user", "content": PROMPT.format(question=rows[i]["question_content"])}],
                    max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed * 1000 + i * 10 + k,
                    presence_penalty=presence_penalty, extra_body={"top_k": top_k, "min_p": 0.0},
                )  # fmt: skip
                c = r.choices[0]
                blocks = CODE.findall(c.message.content or "")
                rec |= {"finish": c.finish_reason, "tokens": r.usage.completion_tokens,
                        "code": blocks[-1] if blocks else None}  # fmt: skip
            except Exception as exc:
                rec |= {"finish": "error", "tokens": 0, "code": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
            rec["seconds"] = round(time.time() - t0, 1)
            async with lock:
                with samples_file.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] problem {i} sample {k}: {rec['finish']} {rec['tokens']} tok "
                  f"{rec['seconds']} s", flush=True)  # fmt: skip

    await asyncio.gather(*(one(n, i, k) for n, (i, k) in enumerate(jobs)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", action="append", required=True, help="repeat for several servers of one model")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/lcb_test6.jsonl"))
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all)")
    p.add_argument("--max-tokens", type=int, default=60000)
    p.add_argument("--concurrency", type=int, default=64)
    # Qwen3.5 model card, thinking mode for general/reasoning tasks
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-timeout", type=float, default=6.0)
    p.add_argument("--grade-workers", type=int, default=12)
    a = p.parse_args()

    rows = [json.loads(line) for line in a.data.open()]
    rows = sorted((r for r in rows if r["starter_code"] == ""), key=lambda r: r["question_id"])
    if a.limit:
        rows = random.Random(a.seed).sample(rows, a.limit)
    tests = [tests_of(r) for r in rows]
    # A 60k-token thinking trace at ~15 tok/s per sequence takes over an hour: 4 h per request, no client retries
    clients = [AsyncOpenAI(base_url=u, api_key="none", timeout=4 * 3600, max_retries=0) for u in a.base_url]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    samples_file = a.out.with_suffix(".samples.jsonl")
    done = {}
    if samples_file.exists():
        for line in samples_file.open():
            rec = json.loads(line)
            if rec["finish"] != "error":  # errored requests are retried on a rerun
                done[(rec["problem"], rec["sample"])] = rec
    jobs = [(i, k) for i in range(len(rows)) for k in range(a.samples) if (i, k) not in done]
    print(f"{len(done)} samples already done, {len(jobs)} to generate on {len(clients)} server(s)", flush=True)
    t0 = time.time()
    asyncio.run(generate(clients, a.model, rows, jobs, samples_file, a.max_tokens, a.concurrency, a.temperature,
                         a.top_p, a.top_k, a.presence_penalty, a.seed))  # fmt: skip
    gen_s = time.time() - t0
    latest = {}
    for line in samples_file.open():
        rec = json.loads(line)
        latest[(rec["problem"], rec["sample"])] = rec
    gens = [latest[(i, k)] for i in range(len(rows)) for k in range(a.samples)]
    with concurrent.futures.ThreadPoolExecutor(a.grade_workers) as pool:
        graded = list(pool.map(lambda g: grade(g["code"], tests[g["problem"]], a.test_timeout), gens))
    for g, r in zip(gens, graded):
        g.update(r)
        g["question_id"], g["difficulty"] = rows[g["problem"]]["question_id"], rows[g["problem"]]["difficulty"]

    def rate(sel):
        sel = list(sel)
        return round(sum(g["ok"] for g in sel) / len(sel), 4) if sel else None

    summary = {
        "model": a.model, "problems": len(rows), "samples": a.samples, "pass@1": rate(gens),
        "by_difficulty": {d: rate(g for g in gens if g["difficulty"] == d) for d in ("easy", "medium", "hard")},
        "truncated": round(sum(g["finish"] == "length" for g in gens) / len(gens), 4),
        "errors": sum(g["finish"] == "error" for g in gens),
        "no_code": round(sum(g["code"] is None for g in gens) / len(gens), 4),
        "mean_tokens": round(sum(g["tokens"] for g in gens) / len(gens)), "generate_seconds": round(gen_s),
        "settings": {k: v for k, v in vars(a).items() if k not in ("out", "data")} | {"data": str(a.data)},
    }  # fmt: skip
    a.out.write_text(json.dumps({"summary": summary, "samples": gens}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
