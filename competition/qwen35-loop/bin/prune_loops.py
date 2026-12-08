"""Top-down loop pruning for Qwen3.5-4B: start with every loop open, train LoRA + static gates on NTP only, and let the
loss close doors. What stays open is baked (make_looped) into the Halo entry.

Plan (LoopWrapper, repeat step h <- lerp(h, flex(h), g)):
  - blocks: the 6 aligned 4-layer blocks 4-7, ..., 24-27; the first (0-3) and last (28-31) blocks run once, with no
    loop and no extra (virtual) layers; each looped block keeps the every-4th full-attention pattern;
  - up to --max-visits visits per block (default 15 = 14 repeats), all open at start (g = 1);
  - one static gate per (block, repeat): g = clamp(alpha * (sigmoid(b) - T), 0, 1), alpha 4, T 0.5; the gate head's
    weight stays zero (features are zeros), only its bias trains;
  - start half open and staggered: x falls linearly from --init-first (2nd visit, g 0.8) to --init-last (15th visit,
    g 0.2), mean g 0.5, so the deepest visits are the first to close;
  - the gate gradient runs on [T - margin, 1] (PruneLoopWrapper): a fully open gate (x > T + 1/alpha) can still
    be pushed down, which LoopWrapper's band [T - margin, T + 1/alpha + margin] does not allow;
  - loss = NTP on assistant tokens only (no compute term), on a balanced reasoning + coding mix (code 1/2,
    math/logic/science 1/6 each, interleaved); validation NLL is logged per domain;
  - a door closes when its x drops below T - margin (no compute, no gradient there); closed doors stay closed
    (bias pinned) and CONTINUE closes every later repeat of that block.

    source /media/mbzuaiser/SSD1/Komal/Documents/llms/qwen35-loop-pi-rl/bin/local_env.sh
    CUDA_VISIBLE_DEVICES=2 python bin/prune_loops.py --run-dir runs/prune_s0

Per-layer, gates-only variant (--block-size 1 --no-lora): every layer 4-27 is its own loop block, the base model
stays frozen (only the gate biases train, so the model's answer style cannot drift), and alpha is annealed
geometrically from --alpha to --alpha-final over --anneal-steps, so every open gate ends at g = 1, the only
strength a baked (make_looped) Halo checkpoint can run.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/media/mbzuaiser/SSD1/Komal/Documents/llms/qwen35-loop-pi-rl")
from looprl.loop_wrapper import LoopConfig, LoopWrapper, _ShiftedReLU  # noqa: E402

BASE = "Qwen/Qwen3.5-4B"
DATA = "/media/mbzuaiser/SSD1/Komal/Documents/llms/halo-qwen-loop/data/prune-mix"  # bin/build_prune_mix.py
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # the SFT recipe's


class _OpenSideReLU(_ShiftedReLU):
    """Same forward; backward slope alpha on [T - margin, 1] (no dead zone on the open side)."""

    @staticmethod
    def forward(ctx, x, alpha, threshold, margin):
        ctx.save_for_backward(x)
        ctx.alpha, ctx.lo, ctx.hi = alpha, threshold - margin, 1.0
        return (alpha * (x - threshold)).clamp(0, 1)


class PruneLoopWrapper(LoopWrapper):
    def _gate(self, score):
        c = self.cfg
        x = torch.sigmoid(score.float())
        margin = c.gate_probe_margin if self.training else 0.0
        return x, _OpenSideReLU.apply(x, c.gate_alpha, c.gate_threshold, margin)


def tokenize(tok, row):
    """Prompt (with generation prompt) + assistant turn under the chat template; labels on the assistant turn only."""
    text = tok.apply_chat_template(row["prompt"], tokenize=False)
    prefix = tok.apply_chat_template(row["prompt"][:-1], tokenize=False, add_generation_prompt=True)
    assert text.startswith(prefix), "chat template does not extend the generation prompt"
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    c_ids = tok(text[len(prefix):], add_special_tokens=False)["input_ids"]  # tokenized apart: no merge across
    return p_ids + c_ids, len(p_ids)


def build(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    lm = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to("cuda")
    lm.config.use_cache = False
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.no_lora:
        lm.requires_grad_(False)
        peft, inner = None, lm
    else:
        peft = get_peft_model(lm, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))  # fmt: skip
        inner = peft.base_model.model
    b = args.block_size
    cfg = LoopConfig(blocks=[(s, s + b) for s in range(4, 28, b)], max_repeats=args.max_visits - 1,
                     feature_layer=16, gate_mode="continuous", gate_source="row", gate_alpha=args.alpha,
                     gate_threshold=0.5, gate_probe_margin=args.margin, gate_init=args.init_first)  # fmt: skip
    model = PruneLoopWrapper(inner, cfg).to("cuda")
    model.gate_head.float()
    model.gate_head.weight.requires_grad_(False)  # static gates: bias only
    with torch.no_grad():  # staggered start: per block, visit 2 at init_first ... visit 15 at init_last
        x0 = torch.linspace(args.init_first, args.init_last, cfg.max_repeats).repeat(len(cfg.blocks))
        model.gate_head.bias.copy_(torch.logit(x0).to(model.gate_head.bias))
    return peft, model, cfg


def door_state(model, cfg, closed):
    x = torch.sigmoid(model.gate_head.bias.detach().float()).view(len(cfg.blocks), cfg.max_repeats)
    g = (cfg.gate_alpha * (x - cfg.gate_threshold)).clamp(0, 1)
    visits = []
    for b in range(len(cfg.blocks)):
        k = 0
        while k < cfg.max_repeats and not closed[b, k] and g[b, k] > 0:
            k += 1
        visits.append(1 + k)
    return x, g, visits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-visits", type=int, default=15)
    p.add_argument("--alpha", type=float, default=4.0, help="gate slope at step 0")
    p.add_argument("--alpha-final", type=float, default=0.0, help="anneal alpha to this (0 = no anneal)")
    p.add_argument("--anneal-steps", type=int, default=300)
    p.add_argument("--block-size", type=int, default=4, help="layers per loop block (1 = per-layer gates)")
    p.add_argument("--no-lora", action="store_true", help="freeze the whole model: train the gate biases only")
    p.add_argument("--init-first", type=float, default=0.70, help="x of the 2nd visit (g 0.8)")
    p.add_argument("--init-last", type=float, default=0.55, help="x of the last visit (g 0.2)")
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5, help="LoRA (the SFT recipe's)")
    p.add_argument("--lr-gate", type=float, default=1e-2)
    p.add_argument("--tokens-per-step", type=int, default=32768)
    p.add_argument("--max-rows", type=int, default=0, help="0 = all rows of the data")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--data", default=DATA, help="dir with train.jsonl (interleaved by domain) and val.jsonl")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0, help="0 = one epoch")
    args = p.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    tok = AutoTokenizer.from_pretrained(BASE)
    train_rows = [json.loads(line) for line in open(Path(args.data) / "train.jsonl")]  # kept in its interleaved order
    if args.max_rows:
        train_rows = train_rows[:args.max_rows]
    val = [(r["domain"], *tokenize(tok, r)) for r in map(json.loads, open(Path(args.data) / "val.jsonl"))]
    peft, model, cfg = build(args)
    lora = [] if peft is None else [q for q in peft.parameters() if q.requires_grad]
    groups = [{"params": [model.gate_head.bias], "lr": args.lr_gate, "weight_decay": 0.0}]
    if lora:
        groups.append({"params": lora, "lr": args.lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    closed = torch.zeros(len(cfg.blocks), cfg.max_repeats, dtype=torch.bool, device="cuda")
    pinned = math.log(0.2 / 0.8)  # bias of a closed door: x = 0.2, below the probe band
    feats = torch.zeros(1, model.lm.config.get_text_config().hidden_size, device="cuda")
    log = (run / "steps.jsonl").open("a")

    def nll(ids, start):
        x = torch.tensor(ids[:args.max_len], device="cuda")[None]
        out = model(input_ids=x, loop_features=feats)
        logits = out.logits[0, start - 1:-1].float()
        return F.cross_entropy(logits, x[0, start:], reduction="sum"), x.shape[1] - start, out

    @torch.no_grad()
    def validate(step):
        model.eval()
        tot, n = {}, {}
        for dom, ids, start in val:
            s, k, _ = nll(ids, start)
            tot[dom], n[dom] = tot.get(dom, 0.0) + s.item(), n.get(dom, 0) + k
        model.train()
        x, g, visits = door_state(model, cfg, closed)
        rec = {"step": step, "kind": "val", "nll": round(sum(tot.values()) / sum(n.values()), 4),
               "nll_domain": {d: round(tot[d] / n[d], 4) for d in tot}, "visits": visits,
               "layers": 32 + sum(args.block_size * (v - 1) for v in visits), "alpha": round(cfg.gate_alpha, 2)}  # fmt: skip
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("VAL", json.dumps(rec), flush=True)

    def save(tag):
        d = run / tag
        d.mkdir(parents=True, exist_ok=True)
        if peft is not None:
            peft.save_pretrained(d)
        x, g, visits = door_state(model, cfg, closed)
        (d / "doors.json").write_text(json.dumps({"blocks": cfg.blocks, "visits": visits, "x": x.tolist(),
                                                  "g": g.tolist(), "closed": closed.tolist(),
                                                  "alpha": cfg.gate_alpha}))  # fmt: skip

    model.train()
    validate(0)
    step, buf_tokens, t0 = 0, 0, time.perf_counter()
    loss_sum, tok_sum = 0.0, 0
    for i, row in enumerate(train_rows):
        ids, start = tokenize(tok, row)
        s, k, out = nll(ids, start)
        (s / args.tokens_per_step).backward()
        loss_sum, tok_sum, buf_tokens = loss_sum + s.item(), tok_sum + k, buf_tokens + len(ids[:args.max_len])
        if buf_tokens < args.tokens_per_step and i + 1 < len(train_rows):
            continue
        model.gate_head.bias.grad.view(closed.shape)[closed] = 0
        if lora:
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if args.alpha_final > 0:  # geometric anneal: alpha -> alpha_final, gates -> binary
            t = min(step / args.anneal_steps, 1.0)
            cfg.gate_alpha = args.alpha * (args.alpha_final / args.alpha) ** t
        with torch.no_grad():  # close doors: below the band, or after a closed repeat (CONTINUE)
            x = torch.sigmoid(model.gate_head.bias.float()).view(closed.shape)
            newly = (x < cfg.gate_threshold - cfg.gate_probe_margin) & ~closed
            closed |= newly
            closed |= closed.int().cummax(1).values.bool()
            model.gate_head.bias.view(closed.shape)[closed] = pinned
        _, _, visits = door_state(model, cfg, closed)
        rec = {"step": step, "kind": "train", "nll": round(loss_sum / tok_sum, 4), "tokens": buf_tokens,
               "visits": visits, "closed_now": newly.nonzero().tolist(), "alpha": round(cfg.gate_alpha, 2),
               "sec": round(time.perf_counter() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("TRAIN", json.dumps(rec), flush=True)
        loss_sum, tok_sum, buf_tokens, t0 = 0.0, 0, 0, time.perf_counter()
        if step % args.eval_every == 0:
            validate(step)
        if step % args.save_every == 0:
            save(f"step{step}")
        if args.max_steps and step >= args.max_steps:
            break
    validate(step)
    save("final")


if __name__ == "__main__":
    main()
