"""Ralston-looped Qwen3 for vLLM (Qwen3ForCausalLM, e.g. nvidia Nemotron-Cascade-8B), with optional trained alphas.

Architecture ``Qwen3RalstonForCausalLM``. Config keys (in config.json or via ``--hf-overrides``):
    loop_ralston = "1-2,5-5,7-34"    decoder layers stepped with Ralston's RK2 rule (g = 1): inclusive ranges,
                                     comma-separated (a [start, end] list is read as one range)
    loop_ralston_alpha = true        per-channel stage scales from ``ralston_alphas.safetensors`` in the model dir
                                     (keys ``alpha_0.<layer>``, ``alpha_1.<layer>``; written by bin/merge_ralston.py)

Each looped layer i gets one clone with its own KV slot whose parameters are aliased to layer i's, so the weights load
once. The step matches submodules/ralston_loop.py on the training side:
    k1 = a0 * (L_i(x) - x),  z = x + 2/3 k1,  k2 = a1 * (L_i'(z) - z),  x <- x + 1/4 k1 + 3/4 k2
with the alphas cast to the activation dtype as in training. Single pipeline stage only.
"""

import os
from itertools import islice

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3Model
from vllm.model_executor.models.utils import maybe_prefix

from .model_loop import _alias_modules

ALPHA_FILE = "ralston_alphas.safetensors"


def looped_layers(spec) -> list[int]:
    """Same reading as submodules/ralston_loop.parse_layer_spec (not imported: the plugin ships without halo)."""
    if isinstance(spec, (list, tuple)):
        spec = f"{int(spec[0])}-{int(spec[1])}"
    ranges = []
    for part in str(spec).split(","):
        start, sep, end = part.strip().partition("-")
        if not sep or not start.isdigit() or not end.isdigit() or int(start) > int(end):
            raise ValueError(f"loop_ralston must look like '1-2,5-5,7-34'; got {spec!r}")
        ranges.append((int(start), int(end)))
    layers = sorted({i for start, end in ranges for i in range(start, end + 1)})
    if sum(end - start + 1 for start, end in ranges) != len(layers):
        raise ValueError(f"loop_ralston ranges overlap: {spec!r}")
    return layers


class RalstonQwen3Model(Qwen3Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_pp_group().world_size != 1:
            raise ValueError("the Ralston Qwen3 loop supports a single pipeline stage only")
        hf_config = vllm_config.model_config.hf_config
        looped = looped_layers(hf_config.loop_ralston)
        n = len(self.layers)
        if looped[-1] >= n:
            raise ValueError(f"loop_ralston {hf_config.loop_ralston!r} is past the model's {n} decoder layers")
        layers = list(self.layers)
        self._ralston = {}
        for idx in looped:
            self._ralston[idx] = len(layers)
            clone = Qwen3DecoderLayer(
                config=self.config,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.layers.{len(layers)}",
            )
            _alias_modules(layers[idx], clone)
            layers.append(clone)
        self.layers = nn.ModuleList(layers)
        self._n_base = n
        self.start_layer, self.end_layer = 0, n
        self._alphas = None
        if getattr(hf_config, "loop_ralston_alpha", False):
            from safetensors.torch import load_file  # noqa: PLC0415

            path = os.path.join(vllm_config.model_config.model, ALPHA_FILE)
            # vLLM builds the model on its target device and never moves it afterwards, so the buffers go where the
            # weights already are (load_file alone gives CPU tensors).
            saved = load_file(path, device=str(self.embed_tokens.weight.device))
            missing = [f"alpha_{s}.{i}" for i in self._ralston for s in (0, 1) if f"alpha_{s}.{i}" not in saved]
            if missing or len(saved) != 2 * len(self._ralston):
                raise ValueError(f"{path} lacks {missing[:4]}{'...' if len(missing) > 4 else ''}")
            self._alphas = {}
            for i in self._ralston:
                for s in (0, 1):
                    name = f"ralston_alpha_{s}_{i}"
                    self.register_buffer(name, saved[f"alpha_{s}.{i}"].float(), persistent=False)
                    self._alphas[(s, i)] = name

    def _alpha(self, stage, idx, update):
        if self._alphas is None:
            return update
        return getattr(self, self._alphas[(stage, idx)]).to(update.dtype) * update

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        residual = None
        aux_hidden_states: list[torch.Tensor] = []
        self._maybe_add_hidden_state(aux_hidden_states, 0, hidden_states, residual)
        for idx, layer in enumerate(islice(self.layers, 0, self._n_base)):
            clone_idx = self._ralston.get(idx)
            if clone_idx is None:
                hidden_states, residual = layer(positions, hidden_states, residual)
            else:
                x = hidden_states if residual is None else hidden_states + residual
                # The layer aliases residual to its input when residual is None and vLLM's fused add-RMSNorm then
                # updates residual in place, so each pass gets its own copy: x and z are read again below.
                h, r = layer(positions, x.clone(), None)
                k1 = self._alpha(0, idx, (h + r) - x)
                z = x + (2.0 / 3.0) * k1
                h, r = self.layers[clone_idx](positions, z.clone(), None)
                k2 = self._alpha(1, idx, (h + r) - z)
                hidden_states = x + 0.25 * k1 + 0.75 * k2
                residual = torch.zeros_like(hidden_states)
            self._maybe_add_hidden_state(aux_hidden_states, idx + 1, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class Qwen3RalstonForCausalLM(Qwen3ForCausalLM):
    """Qwen3ForCausalLM.__init__ with the looped inner model (built once, so no attention layer registers twice)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        if not getattr(config, "loop_ralston", None):
            raise ValueError("Qwen3RalstonForCausalLM needs loop_ralston (e.g. '1-2,5-5,7-34') in the model config")
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        self.model = RalstonQwen3Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
