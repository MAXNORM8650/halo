"""Build a looped Qwen3.5 checkpoint by repeating a block of decoder layers in the weights.

    python bin/make_looped.py <base snapshot dir> <out dir> [--start 14] [--end 18] [--passes 2]

The block [start, end) runs `passes` times: the new layer list is 0..end-1, then (passes-1) more copies of
start..end-1, then end..N-1. Copies start as exact duplicates of their source weights and are separate tensors,
so LoRA/fine-tuning can make passes differ. To Halo, transformers and vLLM the result is an ordinary deeper
Qwen3.5 (`num_hidden_layers` and `layer_types` updated), so stock training and serving run it unchanged.

Default = loop setting 1 of the loop-RL design: layers 14-17 x 2 (32 -> 36 layers). A block of length 4 keeps
Qwen3.5's every-4th-layer full-attention pattern. Vision tower and MTP head are copied unchanged.
"""

import argparse
import json
import pathlib
import re
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "model.language_model.layers."
LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")


def layer_order(n: int, start: int, end: int, passes: int) -> list[int]:
    """Source layer of each new layer."""
    assert 0 <= start < end <= n and passes >= 1
    return list(range(end)) + list(range(start, end)) * (passes - 1) + list(range(end, n))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("base", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--start", type=int, default=14)
    p.add_argument("--end", type=int, default=18)
    p.add_argument("--passes", type=int, default=2)
    a = p.parse_args()
    assert not a.out.exists(), f"{a.out} exists"

    config = json.loads((a.base / "config.json").read_text())
    text = config["text_config"]
    n = text["num_hidden_layers"]
    order = layer_order(n, a.start, a.end, a.passes)
    types = [text["layer_types"][src] for src in order]
    interval = text.get("full_attention_interval")
    if interval:  # vLLM/transformers may derive the pattern from the interval instead of the list
        expected = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(len(order))]
        assert types == expected, "repeated block breaks the full_attention_interval pattern; pick a block of length 4k"
    text["num_hidden_layers"] = len(order)
    text["layer_types"] = types
    config["loop_surgery"] = {"source": str(a.base), "start": a.start, "end": a.end, "passes": a.passes,
                              "layer_source": order}  # fmt: skip

    index = json.loads((a.base / "model.safetensors.index.json").read_text())
    sources: dict[int, list[int]] = {}  # source layer -> new layers
    for new, src in enumerate(order):
        sources.setdefault(src, []).append(new)

    a.out.mkdir(parents=True)
    weight_map = {}
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(a.base / shard, framework="pt") as f:
            for key in f.keys():
                m = LAYER.match(key)
                if not m:
                    tensors[key] = f.get_tensor(key)
                    continue
                t = f.get_tensor(key)
                for new in sources[int(m.group(1))]:
                    tensors[f"{PREFIX}{new}.{m.group(2)}"] = t.clone()
        save_file(tensors, a.out / shard, metadata={"format": "pt"})
        weight_map.update({k: shard for k in tensors})
        print(f"{shard}: {len(tensors)} tensors", flush=True)

    expected = sum(len(sources[int(m.group(1))]) for k in index["weight_map"] if (m := LAYER.match(k)))
    assert sum(1 for k in weight_map if LAYER.match(k)) == expected, "layer tensor count"
    index["weight_map"] = dict(sorted(weight_map.items()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (a.out / "config.json").write_text(json.dumps(config, indent=2))
    for f in a.base.iterdir():
        if f.is_file() and not f.name.startswith("model.safetensors") and f.name != "config.json":
            shutil.copy(f, a.out / f.name)
    print(f"wrote {a.out}: {n} -> {len(order)} layers, order {order}")


if __name__ == "__main__":
    main()
