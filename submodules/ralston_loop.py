"""Ralston (RK2) looping of a contiguous range of decoder layers, trainer-side.

Each layer L in the range is treated as a residual update F(x) = L(x) - x and stepped with
Ralston's second-order rule at step g:

    k1 = F(x)
    k2 = F(x + 2/3 * g * k1)
    x' = x + g * (1/4 * k1 + 3/4 * k2)

so every looped layer runs twice per forward with shared weights. g = 1 was the best training-free
rule on Qwen3-0.6B ARC (experiments/qwen-arc-loop/eval/loop_eval_ralston.py in Scaling-Looped-Transformers).
With trainable alphas (install_ralston(..., trainable_alpha=True)) each looped layer also gets per-channel stage
scales, the RK2LoopedBlock of Scaling-Looped-Transformers experiments/qwen-arc-loop-sft/loop_blocks.py:

    k1 = alpha_0 * F(x)
    k2 = alpha_1 * F(x + 2/3 * g * k1)
    x' = x + g * (1/4 * k1 + 3/4 * k2)

alpha = 1 + ALPHA_LR_SCALE * delta, delta fp32 and zero-initialised, so training starts at the fixed rule and the
alphas move at ALPHA_LR_SCALE times the run's learning rate (Adam's step is scale-free in the gradient: 50 x 2e-5 =
1e-3, the ARC alpha lr). The scales live in a child module `ralston_scale` of each looped layer; name it in
lora_modules_to_save so PEFT keeps it trainable and saves it with the adapter.
Training only (no KV / recurrent cache): a cached decode would write the layer's cache twice, so a call with a cache
raises.
"""

from __future__ import annotations

import torch
import torch.utils.checkpoint

from submodules.loop_implant import backbone_decoder_layers

SCALE_MODULE = "ralston_scale"
ALPHA_LR_SCALE = 50.0


class RalstonScale(torch.nn.Module):
    """Per-channel stage scales alpha_0, alpha_1 = 1 + ALPHA_LR_SCALE * delta (fp32, delta zero-init)."""

    def __init__(self, hidden_size: int, device: torch.device):
        super().__init__()
        self.delta_0 = torch.nn.Parameter(torch.zeros(hidden_size, device=device, dtype=torch.float32))
        self.delta_1 = torch.nn.Parameter(torch.zeros(hidden_size, device=device, dtype=torch.float32))

    def alphas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return 1.0 + ALPHA_LR_SCALE * self.delta_0, 1.0 + ALPHA_LR_SCALE * self.delta_1

    def forward(self, update: torch.Tensor, stage: int) -> torch.Tensor:
        delta = self.delta_0 if stage == 0 else self.delta_1
        return (1.0 + ALPHA_LR_SCALE * delta).to(update.dtype) * update


class FrozenRalstonScale(torch.nn.Module):
    """Fixed alpha_0, alpha_1 from a merged SFT model's ralston_alphas.safetensors (bin/merge_ralston.py), for GRPO.

    Buffers, not parameters: the GRPO weight push sends named_parameters to the rollout servers, which read the same
    alphas from the model dir (loopvllm qwen3_loop), so both sides apply identical fixed scales."""

    def __init__(self, alpha_0: torch.Tensor, alpha_1: torch.Tensor):
        super().__init__()
        self.register_buffer("alpha_0", alpha_0.float(), persistent=False)
        self.register_buffer("alpha_1", alpha_1.float(), persistent=False)

    def forward(self, update: torch.Tensor, stage: int) -> torch.Tensor:
        return (self.alpha_0 if stage == 0 else self.alpha_1).to(update.dtype) * update


ALPHA_FILE = "ralston_alphas.safetensors"


def load_ralston_alphas(model_dir: str, layers: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """{layer: (alpha_0, alpha_1)} from <model_dir>/ralston_alphas.safetensors (keys alpha_<s>.<layer>)."""
    import os  # noqa: PLC0415

    from safetensors.torch import load_file  # noqa: PLC0415

    saved = load_file(os.path.join(model_dir, ALPHA_FILE))
    missing = [f"alpha_{s}.{i}" for i in layers for s in (0, 1) if f"alpha_{s}.{i}" not in saved]
    if missing or len(saved) != 2 * len(layers):
        raise ValueError(f"{model_dir}/{ALPHA_FILE} does not hold exactly the alphas of layers {layers}: "
                         f"missing {missing[:4]}, {len(saved)} tensors")
    return {i: (saved[f"alpha_0.{i}"], saved[f"alpha_1.{i}"]) for i in layers}


def parse_layer_range(spec: str) -> tuple[int, int]:
    start, sep, end = spec.partition("-")
    if not sep or not start.isdigit() or not end.isdigit() or int(start) > int(end):
        raise ValueError(f"loop_ralston must look like '6-9' (start-end, inclusive); got {spec!r}")
    return int(start), int(end)


def parse_layer_spec(spec: str) -> list[int]:
    """'6-9' or several comma-separated ranges such as '0-5,7-30' (skip a layer that must not loop) -> sorted indices."""
    ranges = [parse_layer_range(part.strip()) for part in spec.split(",")]
    layers = sorted({i for start, end in ranges for i in range(start, end + 1)})
    if sum(end - start + 1 for start, end in ranges) != len(layers):
        raise ValueError(f"loop_ralston ranges overlap: {spec!r}")
    return layers


def _ralston_forward(orig_forward, g: float, layer: torch.nn.Module, scaled: bool):
    """scaled: the layer holds a `ralston_scale` child (looked up per call, so a PEFT modules_to_save wrapper installed
    later routes to its trainable copy). Under gradient checkpointing the whole RK2 step is one checkpoint: only the
    step's input is kept, not k1, z, k2 and the scaled updates (6 full-length activations per looped layer)."""

    def step(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        k1 = orig_forward(x, *args, **kwargs) - x
        if scaled:
            k1 = getattr(layer, SCALE_MODULE)(k1, 0)
        z = x + (2.0 / 3.0) * g * k1
        k2 = orig_forward(z, *args, **kwargs) - z
        if scaled:
            k2 = getattr(layer, SCALE_MODULE)(k2, 1)
        return x + g * (0.25 * k1 + 0.75 * k2)

    def forward(hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise RuntimeError("Ralston-looped layers run twice per forward and cannot write a cache; use_cache=False")
        if layer.training and torch.is_grad_enabled() and getattr(layer, "gradient_checkpointing", False):
            return torch.utils.checkpoint.checkpoint(step, hidden_states, *args, use_reentrant=False, **kwargs)
        return step(hidden_states, *args, **kwargs)

    return forward


def install_ralston(
    model: torch.nn.Module,
    spec: str,
    g: float = 1.0,
    trainable_alpha: bool = False,
    fixed_alphas: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> list[int]:
    """fixed_alphas (load_ralston_alphas) installs frozen stage scales instead of trainable ones."""
    if trainable_alpha and fixed_alphas is not None:
        raise ValueError("trainable_alpha and fixed_alphas are exclusive")
    looped = parse_layer_spec(spec)
    layers = backbone_decoder_layers(model)
    if looped[-1] >= len(layers):
        raise ValueError(f"loop_ralston {spec!r} is past the model's {len(layers)} decoder layers")
    if fixed_alphas is not None and sorted(fixed_alphas) != looped:
        raise ValueError(f"fixed alphas cover layers {sorted(fixed_alphas)}, loop_ralston {spec!r} is {looped}")
    for index in looped:
        layer = layers[index]
        device = next(layer.parameters()).device
        if trainable_alpha:
            hidden_size = model.config.get_text_config().hidden_size
            layer.add_module(SCALE_MODULE, RalstonScale(hidden_size, device))
        elif fixed_alphas is not None:
            a0, a1 = fixed_alphas[index]
            layer.add_module(SCALE_MODULE, FrozenRalstonScale(a0.to(device), a1.to(device)))
        scaled = trainable_alpha or fixed_alphas is not None
        layer.forward = _ralston_forward(layer.forward, g, layer, scaled)
    return looped
