"""Literal extra-layer stack — extra visits as new stack entries sharing weights.

A looped layer's extra visits become new ``Qwen3_5DecoderLayer`` instances (fresh modules, fresh KV slots and
recurrent-state buffers) whose ``_parameters``/``_buffers`` are aliased to the original layer's tensors, so the
weights are loaded once and shared by construction. Menu 0 constructs none. The damped step blends each extra
visit's output back into the hidden state.

The stack orders originals at positions 0..N-1 and clones at positions N..end, so checkpoint names
(``layers.N``) always match the original layer. The forward walks a separate visit plan: the originals 0..N-1,
with each range re-visited in place at the position right after the original range.
"""

import torch
from torch import nn
from collections.abc import Iterable

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, tensor_model_parallel_all_gather
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model
from vllm.model_executor.models.qwen3_next import Qwen3NextModel
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.sequence import IntermediateTensors

from .qwen35_loop import GATED, LOOP_LAYERS, NO_LOOP, RALSTON, damped_step


def _alias_modules(src, target):
    for attr in ("_parameters", "_buffers"):
        src_d = getattr(src, attr, None)
        if src_d:
            tgt_d = getattr(target, attr)
            for k, v in src_d.items():
                tgt_d[k] = v
    for name, child in src.named_children():
        target_child = dict(target.named_children()).get(name)
        if target_child is not None:
            _alias_modules(child, target_child)


class LoopedQwen3_5Model(Qwen3_5Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        self.loop_setting = int(getattr(config, "loop_setting", NO_LOOP))
        self._menu = LOOP_LAYERS.get(self.loop_setting)
        if self.loop_setting not in (NO_LOOP, 1, 2, 3, GATED, RALSTON):
            raise ValueError(f"unknown loop menu entry {self.loop_setting}")
        self._vllm_config = vllm_config
        self._visit_order = list(range(len(self.layers)))
        self._gated_plan = None
        self._ralston = None
        if self.loop_setting == RALSTON:
            self._build_ralston_stack(prefix, config.loop_ralston)
        elif self.loop_setting == GATED:
            self._build_gated_stack(prefix, config.loop_blocks)
        elif self._menu is not None:
            self._build_composite_stack(prefix)

    def _build_gated_stack(self, prefix, loop_blocks):
        """Each extra visit of block [s, e) gets its own clones of layers s..e-1 (own KV / recurrent state) and runs
        after layer e-1 as h <- lerp(h, block(h), g) on the full residual stream (LoopWrapper's repeat step)."""
        base_layers = list(self.layers)
        n = len(base_layers)
        all_layers = list(base_layers)
        plan = {}
        for s, e, gates in loop_blocks:
            assert 0 <= s < e <= n and all(0 < g <= 1 for g in gates), (s, e, gates)
            for p, g in enumerate(gates):
                ids = []
                for idx in range(s, e):
                    ids.append(len(all_layers))
                    all_layers.append(self._clone_layer(base_layers[idx], idx, p, f"{prefix}.layers.{len(all_layers)}"))
                plan.setdefault(e - 1, []).append((ids, float(g)))
        self.layers = nn.ModuleList(all_layers)
        self.start_layer = 0
        self.end_layer = len(all_layers)
        self._n_base = n
        self._gated_plan = plan

    def _build_ralston_stack(self, prefix, layer_range):
        """Each layer i in [start, end] gets one clone (own KV / recurrent state, aliased weights) for Ralston's second
        stage: k1 = L_i(x) - x, k2 = L_i'(x + 2/3 k1) - (x + 2/3 k1), x <- x + 1/4 k1 + 3/4 k2 (g = 1), matching
        submodules/ralston_loop.py on the training side."""
        start, end = (int(v) for v in layer_range)
        base_layers = list(self.layers)
        n = len(base_layers)
        assert 0 < start <= end < n, (start, end, n)
        all_layers = list(base_layers)
        plan = {}
        for idx in range(start, end + 1):
            plan[idx] = len(all_layers)
            all_layers.append(self._clone_layer(base_layers[idx], idx, 0, f"{prefix}.layers.{len(all_layers)}"))
        self.layers = nn.ModuleList(all_layers)
        self.start_layer = 0
        self.end_layer = len(all_layers)
        self._n_base = n
        self._ralston = plan

    def _build_composite_stack(self, prefix):
        first, last, passes = self._menu
        base_layers = list(self.layers)
        base_end = len(base_layers)
        clones = []
        for idx in range(first, last + 1):
            for pass_idx in range(passes - 1):
                clones.append(
                    self._clone_layer(base_layers[idx], idx, pass_idx,
                                      f"{prefix}.layers.{base_end + len(clones)}")
                )
        self._extra_visit_plan = [base_end + i for i in range(len(clones))]
        all_layers = base_layers + clones
        self.start_layer = 0
        self.end_layer = len(all_layers)
        self.layers = nn.ModuleList(all_layers)
        order = list(range(first))
        order.extend(range(first, last + 1))
        order.extend(self._extra_visit_plan)
        order.extend(range(last + 1, base_end))
        self._visit_order = order

    def _clone_layer(self, layer, original_idx, pass_idx, clone_prefix):
        clone = Qwen3_5DecoderLayer(
            self._vllm_config, layer_type=layer.layer_type, prefix=clone_prefix
        )
        _alias_modules(layer, clone)
        clone.original_idx = original_idx
        clone.is_extra = True
        return clone

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self._menu is None and self._gated_plan is None and self._ralston is None:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        full_num_tokens = positions.shape[-1]
        if self.use_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)
            if residual is not None:
                residual = sequence_parallel_chunk(residual)

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        if self._gated_plan is not None:
            for layer_idx in range(self._n_base):
                hidden_states, residual = self.layers[layer_idx](
                    positions=positions, hidden_states=hidden_states, residual=residual
                )
                for ids, g in self._gated_plan.get(layer_idx, ()):
                    stream = hidden_states + residual  # the full residual stream after layer e-1
                    h, r = hidden_states, residual
                    for j in ids:
                        h, r = self.layers[j](positions=positions, hidden_states=h, residual=r)
                    hidden_states = torch.lerp(stream, h + r, g)
                    residual = torch.zeros_like(hidden_states)
                self._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)
        if self._ralston is not None:
            for layer_idx in range(self._n_base):
                clone_idx = self._ralston.get(layer_idx)
                if clone_idx is None:
                    hidden_states, residual = self.layers[layer_idx](
                        positions=positions, hidden_states=hidden_states, residual=residual
                    )
                else:
                    x = hidden_states if residual is None else hidden_states + residual
                    # The layer aliases residual to its input when residual is None and vLLM's fused add-RMSNorm then updates
                    # residual in place, so each pass gets its own copy: x and z are read again below.
                    h, r = self.layers[layer_idx](positions=positions, hidden_states=x.clone(), residual=None)
                    k1 = (h + r) - x
                    z = x + (2.0 / 3.0) * k1
                    h, r = self.layers[clone_idx](positions=positions, hidden_states=z.clone(), residual=None)
                    k2 = (h + r) - z
                    hidden_states = x + 0.25 * k1 + 0.75 * k2
                    residual = torch.zeros_like(hidden_states)
                self._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)
        for layer_idx in (() if (self._gated_plan is not None or self._ralston is not None) else self._visit_order):
            layer = self.layers[layer_idx]
            hidden_states_before = hidden_states
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            if getattr(layer, "is_extra", False):
                hidden_states = damped_step(hidden_states_before, hidden_states)
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                packed = torch.cat([hidden_states, residual], dim=-1)
                packed = tensor_model_parallel_all_gather(packed, 0)[:full_num_tokens]
                hidden_states, residual = packed.chunk(2, dim=-1)
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                hidden_states = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states
