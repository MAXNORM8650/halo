"""Merge a Halo Ralston-alpha LoRA checkpoint into a vLLM-servable Qwen3 Ralston model directory.

    python bin/merge_ralston.py --base <base model dir> --adapter <checkpoint dir> --out <dir> --layers 1-2,5-5,7-34

Writes <out>/ with the LoRA merged into the base weights (no ralston_scale tensors), config.json with
architectures = ["Qwen3RalstonForCausalLM"], loop_ralston = the run's spec string, loop_ralston_alpha = true, and
ralston_alphas.safetensors holding alpha_s.<layer> = 1 + ALPHA_LR_SCALE * delta_s (fp32), the values
submodules/ralston_loop.py trains. Serve with the loopvllm plugin (submodules/loopvllm/qwen3_loop.py).
Run inside the Halo image with /workspace = the halo checkout on PYTHONPATH.
"""

import argparse
import json
import os
import re

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from submodules.ralston_loop import ALPHA_FILE, ALPHA_LR_SCALE, parse_layer_spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", required=True, help="the run's loop_ralston, e.g. 1-2,5-5,7-34")
    a = p.parse_args()
    looped = parse_layer_spec(a.layers)

    adapter = load_file(os.path.join(a.adapter, "adapter_model.safetensors"))
    pattern = re.compile(r"layers\.(\d+)\.ralston_scale\.(?:modules_to_save\.default\.)?delta_([01])$")
    alphas = {}
    for name, tensor in adapter.items():
        m = pattern.search(name)
        if m:
            alphas[f"alpha_{m.group(2)}.{int(m.group(1))}"] = 1.0 + ALPHA_LR_SCALE * tensor.float()
    want = {f"alpha_{s}.{i}" for i in looped for s in (0, 1)}
    if set(alphas) != want:
        raise ValueError(f"adapter alphas {sorted(alphas)[:4]}... do not match layers {a.layers}: "
                         f"missing {sorted(want - set(alphas))[:4]}, extra {sorted(set(alphas) - want)[:4]}")
    lora = {k: v for k, v in adapter.items() if "ralston_scale" not in k}
    stripped = os.path.join(a.out, "_adapter_lora_only")
    os.makedirs(stripped, exist_ok=True)
    save_file(lora, os.path.join(stripped, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    cfg["modules_to_save"] = None
    json.dump(cfg, open(os.path.join(stripped, "adapter_config.json"), "w"))

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, stripped).merge_and_unload()
    model.config.loop_ralston = a.layers
    model.config.loop_ralston_alpha = True
    model.save_pretrained(a.out, max_shard_size="5GB")
    # save_pretrained writes architectures from the model's class (Qwen3ForCausalLM), so set it in the saved file.
    cfg_path = os.path.join(a.out, "config.json")
    saved = json.load(open(cfg_path))
    saved["architectures"] = ["Qwen3RalstonForCausalLM"]
    json.dump(saved, open(cfg_path, "w"), indent=2)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    for extra in ("generation_config.json", "chat_template.jinja"):
        if os.path.exists(os.path.join(a.base, extra)) and not os.path.exists(os.path.join(a.out, extra)):
            with open(os.path.join(a.base, extra)) as src, open(os.path.join(a.out, extra), "w") as dst:
                dst.write(src.read())
    save_file({k: v.contiguous() for k, v in alphas.items()}, os.path.join(a.out, ALPHA_FILE))
    for name in os.listdir(stripped):
        os.remove(os.path.join(stripped, name))
    os.rmdir(stripped)
    a0 = torch.stack([alphas[f"alpha_0.{i}"] for i in looped])
    a1 = torch.stack([alphas[f"alpha_1.{i}"] for i in looped])
    print(f"merged -> {a.out}; alpha_0 mean {a0.mean():.4f} [{a0.min():.3f}, {a0.max():.3f}], "
          f"alpha_1 mean {a1.mean():.4f} [{a1.min():.3f}, {a1.max():.3f}]")


if __name__ == "__main__":
    main()
