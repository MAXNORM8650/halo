"""Ralston loop config shared by SFT and environmental GRPO (submodules/ralston_loop.py)."""

from dataclasses import dataclass, field

from halo.config_validation import ValidatedConfig


@dataclass
class RalstonLoopArguments(ValidatedConfig):
    loop_ralston: str = field(
        default="",
        metadata={
            "help": "Decoder layers 'start-end' (inclusive), or several comma-separated ranges such as '1-2,5-5,7-34', "
            "stepped with Ralston's RK2 rule at g=1: "
            "each layer runs twice per forward on shared weights (submodules/ralston_loop.py). Empty = off."
        },
    )

    loop_ralston_alpha: bool = field(
        default=False,
        metadata={
            "help": "Give every looped layer trainable per-channel stage scales alpha_0, alpha_1 (init 1 = the fixed "
            "rule; submodules/ralston_loop.py RalstonScale). Needs loop_ralston, and 'ralston_scale' in "
            "lora_modules_to_save under LoRA. In GRPO it instead applies the SFT-trained alphas, frozen, read from "
            "<model_name_or_path>/ralston_alphas.safetensors (bin/merge_ralston.py), as the rollout servers do."
        },
    )

    loop_order: str = field(
        default="",
        metadata={
            "help": "Decoder layers (same range syntax as loop_ralston) looped with order-matched routing, capped at 3 "
            "repeats: each document's reasoning effort picks low -> 1 Euler, medium -> 2 Ralston RK2, high -> 3 "
            "SSPRK3, with trainable per-channel stage scales (submodules/order_loop.py). Needs a chat template that "
            "writes the effort line and 'order_scale' in lora_modules_to_save under LoRA. Empty = off."
        },
    )

    loop_order_alpha_init: float = field(
        default=1.0,
        metadata={"help": "Starting value of every loop_order stage scale (1 = plain Euler / Ralston / SSPRK3)."},
    )

    loop_order_warm_alphas: bool = field(
        default=False,
        metadata={
            "help": "Start loop_order's stage 0 / 1 scales at a Ralston SFT's trained alpha_0 / alpha_1, read from "
            "<model_name_or_path>/ralston_alphas.safetensors (bin/merge_ralston.py), for the layers that run looped. "
            "Stage 2 and other layers start at loop_order_alpha_init."
        },
    )

    def _validate_fields(self) -> None:
        if self.loop_order_warm_alphas and not self.loop_order:
            raise ValueError("loop_order_warm_alphas starts loop_order's scales; set loop_order")
        if self.loop_order:
            if self.loop_ralston:
                raise ValueError("loop_order and loop_ralston both loop decoder layers; set one")
            from submodules.ralston_loop import parse_layer_spec  # noqa: PLC0415

            parse_layer_spec(self.loop_order)
        if self.loop_ralston_alpha and not self.loop_ralston:
            raise ValueError("loop_ralston_alpha scales the Ralston stages; set loop_ralston to a layer range")
        if self.loop_ralston:
            from submodules.ralston_loop import parse_layer_spec  # noqa: PLC0415

            parse_layer_spec(self.loop_ralston)
        super()._validate_fields()
