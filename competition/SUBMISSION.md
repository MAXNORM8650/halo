# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/Nemotron-Cascade-8B-Intermediate-ckpts (the Nemotron-Cascade-8B-CodeRL checkpoint)
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @MAXNORM8650
- Branch of the public fork that holds the final code: cascade-loop

## What changed and why

We post-train an 8B coding model so that 23 of its 36 decoder layers run twice per token on shared weights, to test
whether extra computation can stand in for extra parameters. The two passes are combined with Ralston's second-order
Runge-Kutta rule and trainable per-channel scales. Halo's SFT trainer gains two options, `loop_ralston` and
`loop_ralston_alpha` (`halo/configs/loop.py`, `scripts/training/sft.py`, `submodules/ralston_loop.py`). We train LoRA and
the scales on 150M tokens of public coding traces, merge them, and serve the model with a vLLM plugin
(`competition/cascade-loop/plugin`). The code also holds an untested-at-benchmark variant that picks 1 to 3 passes by
reasoning effort (`submodules/order_loop.py`); it is not part of the result.

## Result

| Benchmark | Halo's score | First written solution |
|---|---|---|
| Codeforces, 203 problems | 0.0% | 13.8% (28 solved) |
| LiveCodeBench v6, 112 problems from 2025 | 0.0% | 20.5% (23 solved) |

Halo's score counts only submissions in its tool-call format, which this model does not follow. The second column grades the first solution in each attempt with Halo's tests; we added it after the run. One run, 1 sample per problem. The base model's run is in progress. These runs used vLLM's stock `hermes` tool parser; `eval.sh` now also reads arguments sent as a string, and no full run has used it yet.

## How to reproduce

```bash
bash competition/cascade-loop/eval.sh loop 0
```

Run it on the host from the root of the checkout: it starts the public Halo and vLLM images with Docker. `eval.sh base`
scores the base model the same way, and leaving out the last argument runs seeds 0, 1 and 2. It uses 8 GPUs by default;
we measured on RTX PRO 6000. `train.sh` in the same folder repeats the training.

## What it builds on

- Base model: [Nemotron-Cascade-8B-CodeRL](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts)
- Eval: [open-r1/codeforces](https://huggingface.co/datasets/open-r1/codeforces)
- Training data: [OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2),
  [CodeX-2M-Thinking](https://huggingface.co/datasets/Modotte/CodeX-2M-Thinking),
  [Hunter-Alpha-Programming](https://huggingface.co/datasets/ianncity/Hunter-Alpha-Programming-160000x),
  [OpenThoughts3](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M),
  [Qwen3.8-27B-Distillation-40K](https://huggingface.co/datasets/meromorphic/Qwen3.8-27B-Distillation-40K),
  [Qwen3.8-27B-multi-turn-agent-sft](https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft), and
  tasks and data scripts from [loopedqwen](https://github.com/jasontitus/loopedqwen) by Jason Titus (MIT). The
  dataset card lists the smaller sources with row counts and licenses; one of them (95 rows) states no license.

## Limits

No control was trained with the same data and no loop, so a difference from the base cannot be credited to the loop
alone. The model does 59 layer passes per token instead of 36. Only competitive programming was evaluated.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MAXNORM8650, 2026-12-14
