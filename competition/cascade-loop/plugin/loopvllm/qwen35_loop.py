"""Looped Qwen3.5 for vLLM (throwaway spike — see loop_spec.md).

Subclass of vLLM's ``Qwen3_5ForConditionalGeneration``. Layers 14–17 repeat (menu 1: passes=2, menu 2: passes=3);
layers 12–19 repeat (menu 3: passes=2); menu entry 0 = no loop. Menu comes from ``loop_setting`` on the model
config's text config — the same key passed via ``--hf-overrides``.

Extra visits reuse the original layer's weights and LoRA by construction; the damped step (x ← x + 0.5·(L(x) − x))
blends each extra visit. Extra visits are stack entries with their own KV slot / recurrent-state buffers and
weights aliased to the originals' —see model_loop.py.
"""

from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

LOOP_LAYERS = {
    1: (14, 17, 2),
    2: (14, 17, 3),
    3: (12, 19, 2),
}
NO_LOOP = 0
RALSTON = 5  # config `loop_ralston` = [start, end]: each layer in the range takes a Ralston RK2 step (g=1)
GATED = 4  # layout from the config's `loop_blocks` = [[start, end, [g per extra visit]], ...] (bin/merge_pruned.py)
LOOP_FACTOR = 0.5


def damped_step(x, layer_output, factor=LOOP_FACTOR):
    """x ← x + factor·(L(x) − x). factor = 0.5 is the half-step ARC recipe."""
    return x + factor * (layer_output - x)


class Qwen3_5LoopForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """vLLM architecture the plugin registers.

    Stock-construction via the real base class; swaps the inner text model for the looped variant, same
    prefix, same architecture, same weight keys. Menu 0 (no loop) is the stock model.
    """

    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        from .model_loop import LoopedQwen3_5Model

        config = vllm_config.model_config.hf_config
        self.loop_setting = int(getattr(config, "loop_setting", NO_LOOP))
        if self.loop_setting not in (NO_LOOP, 1, 2, 3, GATED, RALSTON):
            raise ValueError(f"unknown loop menu entry {self.loop_setting}")
        if self.loop_setting != NO_LOOP:
            inner_prefix = f"{prefix}.language_model.model"
            self.language_model.model = LoopedQwen3_5Model(
                vllm_config=vllm_config, prefix=inner_prefix
            )
            # The base class tied lm_head to the replaced model's embed_tokens (tie_word_embeddings, e.g. 4B); that
            # module is gone, so its weight would never load and every logit would be 0. Re-tie to the new one.
            text_config = config.get_text_config()
            if getattr(text_config, "tie_word_embeddings", False) or getattr(config, "tie_word_embeddings", False):
                lm = self.language_model
                lm.lm_head = lm.lm_head.tie_weights(lm.model.embed_tokens)

    def forward(self, input_ids=None, positions=None, sampling_metadata=None, **kwargs):
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            sampling_metadata=sampling_metadata,
            **kwargs,
        )
