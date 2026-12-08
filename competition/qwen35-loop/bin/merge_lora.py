"""Merge a Halo SFT LoRA checkpoint into the local checkpoint it was trained on, for serving with stock vLLM.

    python bin/merge_lora.py runs/sft-code150m-32k/checkpoint-572 models/sft-code150m-32k

The base is the adapter's base_model_name_or_path (e.g. the baked models/qwen35-4b-loop6-9x2). Every LoRA pair is
merged as W += lora_alpha / r * B @ A in fp32 and stored in the base tensor's dtype; adapter key
base_model.model.<k>.lora_{A,B}.weight maps to base key <k>.weight. Other files (config, tokenizer, chat template)
are copied from the base unchanged.
"""

import argparse
import json
import pathlib
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "base_model.model."


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    a = p.parse_args()
    assert not a.out.exists(), f"{a.out} exists"
    acfg = json.loads((a.adapter / "adapter_config.json").read_text())
    base = pathlib.Path(acfg["base_model_name_or_path"])
    scale = acfg["lora_alpha"] / acfg["r"]

    pairs = {}
    with safe_open(a.adapter / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            assert k.startswith(PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")), k
            if k.endswith(".lora_A.weight"):
                stem = k[len(PREFIX):-len(".lora_A.weight")]
                pairs[stem + ".weight"] = (f.get_tensor(k), f.get_tensor(k.replace("lora_A", "lora_B")))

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
    for f in base.iterdir():
        if f.is_file() and not (f.name.startswith("model") and f.name.endswith(".safetensors")):
            shutil.copy(f, a.out / f.name)
    print(json.dumps({"base": str(base), "merged_lora_pairs": merged, "scale": scale}))


if __name__ == "__main__":
    main()
