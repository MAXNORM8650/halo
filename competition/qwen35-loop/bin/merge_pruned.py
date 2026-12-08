"""Fold a prune_loops.py checkpoint (LoRA + doors.json) into a servable Qwen3.5 checkpoint.

    python bin/merge_pruned.py runs/prune_s2/step475 models/prune_s2-step475

The LoRA is merged into the base weights (W += lora_alpha / r * B @ A, in fp32, stored bf16) under the base
snapshot's key names; everything else (vision tower, MTP head, tokenizer) is copied unchanged. The surviving
loop visits and their gate values go into config.json as `loop_blocks` = [[start, end, [g of each extra
visit]], ...]: the vLLM loop plugin (halo/submodules/loopvllm, loop_setting 4) runs each extra visit as
h <- lerp(h, block(h), g), the same step LoopWrapper trained with.
"""

import argparse
import json
import pathlib
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

BASE = "Qwen/Qwen3.5-4B"
LORA_PREFIX = "base_model.model.model.layers."
BASE_PREFIX = "model.language_model.layers."


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=pathlib.Path, help="prune_loops.py save dir (adapter + doors.json)")
    p.add_argument("out", type=pathlib.Path)
    a = p.parse_args()
    assert not a.out.exists(), f"{a.out} exists"
    base = pathlib.Path(snapshot_download(BASE, local_files_only=True))

    acfg = json.loads((a.ckpt / "adapter_config.json").read_text())
    scale = acfg["lora_alpha"] / acfg["r"]
    lora = {}
    with safe_open(a.ckpt / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            assert k.startswith(LORA_PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")), k
            lora[k] = f.get_tensor(k)
    pairs = {}  # base key -> (A, B)
    for k in lora:
        if k.endswith(".lora_A.weight"):
            stem = k[len(LORA_PREFIX):-len(".lora_A.weight")]
            pairs[BASE_PREFIX + stem + ".weight"] = (lora[k], lora[k.replace("lora_A", "lora_B")])

    a.out.mkdir(parents=True)
    index = json.loads((base / "model.safetensors.index.json").read_text())
    merged = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(base / shard, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in pairs:
                    A, B = pairs[k]
                    t = (t.float() + scale * (B.float() @ A.float())).to(t.dtype)
                    merged += 1
                tensors[k] = t
            meta = f.metadata()
        save_file(tensors, a.out / shard, metadata=meta)
    assert merged == len(pairs), f"merged {merged} of {len(pairs)} LoRA pairs"
    shutil.copy(base / "model.safetensors.index.json", a.out / "model.safetensors.index.json")
    for f in base.iterdir():
        if f.name != "config.json" and not f.name.startswith("model.safetensors") and f.is_file():
            shutil.copy(f, a.out / f.name)

    doors = json.loads((a.ckpt / "doors.json").read_text())
    blocks = []
    for (s, e), gs in zip(doors["blocks"], doors["g"]):
        open_g = []
        for g in gs:  # CONTINUE: the first shut visit shuts the rest
            if g <= 0:
                break
            open_g.append(float(g))
        if open_g:
            blocks.append([s, e, open_g])
    config = json.loads((base / "config.json").read_text())
    config["loop_blocks"] = blocks
    config["loop_source"] = {"checkpoint": str(a.ckpt.resolve()), "lora_scale": scale, "visits": doors["visits"]}
    (a.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps({"merged_lora_pairs": merged, "loop_blocks": blocks}, indent=1))


if __name__ == "__main__":
    main()
