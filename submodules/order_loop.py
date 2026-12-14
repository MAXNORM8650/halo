"""Order-matched adaptive looping of decoder layers, trainer-side.

Each looped layer L is a residual update F(u) = L(u) - u. A document's repeat count m (R_MAX = 3) picks the
integrator whose order matches it (Scaling-Looped-Transformers AdaptiveOrderLoopedBlock):

    m = 1  forward Euler        x' = x + g * a0 * F(x)
    m = 2  Ralston RK2          k1 = a0 * F(x),  k2 = a1 * F(x + 2/3 * g * k1),  x' = x + g * (1/4 * k1 + 3/4 * k2)
    m = 3  SSPRK3 (Shu-Osher)   u1 = E0(x),  u2 = 3/4 * x + 1/4 * E1(u1),  x' = 1/3 * x + 2/3 * E2(u2)
                                with E_s(u) = u + g * a_s * F(u)

a_s are per-channel stage scales, a_s = base_s + ALPHA_LR_SCALE * delta_s (fp32, delta zero-initialised). base_s
starts at alpha_init (1 = the plain integrators, so m = 1 is exactly the unlooped layer), or, warm-started from a
Ralston SFT (ralston_alphas.safetensors), at that run's trained alpha_0 / alpha_1 for stages 0 / 1 of the layers it
looped; stage 2 and layers it did not loop keep alpha_init.

m comes from the document itself: its system block carries the chat template's reasoning-effort line
("Reasoning effort: low|medium|high.", jinja-templates/qwen3/cascade-reasoning-effort.jinja) and low -> 1,
medium -> 2, high -> 3. A forward pre-hook on the decoder stack reads input_ids and position_ids once per forward,
finds each packed document's level and works out which tokens take the second and third passes. Documents never
attend to each other in a packed row, so a pass runs on the gathered tokens of the documents that need it, with the
varlen bounds of those documents only: a looped layer costs m passes per token, not R_MAX.
Training only (no KV cache): a call with a cache raises.
"""

from __future__ import annotations

import torch
import torch.utils.checkpoint

from submodules.loop_implant import backbone_decoder_layers
from submodules.ralston_loop import parse_layer_spec

SCALE_MODULE = "order_scale"
ALPHA_LR_SCALE = 50.0
R_MAX = 3
EFFORT_ORDER = {"low": 1, "medium": 2, "high": 3}
EFFORT_PREFIX = "Reasoning effort:"


class OrderScale(torch.nn.Module):
    """Per-channel stage scales a_s = base_s + ALPHA_LR_SCALE * delta_s, s = 0..R_MAX-1 (fp32, delta zero-init).
    base is a saved buffer, so the adapter's modules_to_save copy carries the starting point with the trained delta."""

    def __init__(self, base: torch.Tensor):
        super().__init__()
        self.register_buffer("base", base.float().clone())
        self.delta = torch.nn.Parameter(torch.zeros_like(self.base))

    def alphas(self) -> torch.Tensor:
        return self.base + ALPHA_LR_SCALE * self.delta

    def forward(self, update: torch.Tensor, stage: int) -> torch.Tensor:
        return (self.base[stage] + ALPHA_LR_SCALE * self.delta[stage]).to(update.dtype) * update


def effort_marker_ids(tokenizer) -> tuple[list[int], dict[int, int]]:
    """Token ids of the effort line's fixed prefix as the template renders it (after a blank line), and the token
    that follows it for each level -> its order. Raises if the levels do not differ in exactly that next token."""
    rendered = {lvl: tokenizer("x.\n\n" + EFFORT_PREFIX + " " + lvl + ".", add_special_tokens=False)["input_ids"]
                for lvl in EFFORT_ORDER}
    base = tokenizer("x.\n\n", add_special_tokens=False)["input_ids"]
    seqs = {lvl: ids[len(base):] for lvl, ids in rendered.items()}
    if any(ids[: len(base)] != base for ids in rendered.values()):
        raise ValueError("the effort line's tokens depend on the text before it; cannot locate it by token ids")
    first = next(iter(seqs.values()))
    n = 0
    while all(len(s) > n and s[n] == first[n] for s in seqs.values()):
        n += 1
    level_tokens = {s[n]: EFFORT_ORDER[lvl] for lvl, s in seqs.items()}
    if n == 0 or len(level_tokens) != len(EFFORT_ORDER):
        raise ValueError(f"effort levels do not tokenize to a shared prefix plus one distinct token: {seqs}")
    return first[:n], level_tokens


class OrderRouter:
    """Per-forward routing state, written by the decoder stack's pre-hook and read by every looped layer."""

    def __init__(self, prefix: list[int], level_tokens: dict[int, int], pad_id: int | None):
        self.prefix = prefix
        self.level_tokens = level_tokens
        self.pad_id = pad_id
        self.subsets: dict[int, dict] = {}

    def route(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None) -> None:
        if input_ids is None:
            raise RuntimeError("order loop needs input_ids to read each document's reasoning effort")
        if input_ids.shape[0] != 1:
            raise RuntimeError(f"order loop needs one flattened packed row [1, total], got {tuple(input_ids.shape)}")
        ids = input_ids[0]
        total = ids.shape[0]
        device = ids.device
        pos = position_ids[0] if position_ids is not None else torch.arange(total, device=device)
        starts = (pos == 0).nonzero(as_tuple=True)[0]
        if starts.numel() == 0 or int(starts[0]) != 0:
            raise RuntimeError("packed row does not start a document at token 0")
        k = len(self.prefix)
        prefix = torch.tensor(self.prefix, device=device)
        windows = ids.unfold(0, k + 1, 1)  # [total - k, k + 1]
        hits = (windows[:, :k] == prefix).all(dim=1).nonzero(as_tuple=True)[0]
        bounds = torch.cat([starts, torch.tensor([total], device=device)])
        doc_of_hit = torch.searchsorted(starts, hits, right=True) - 1
        n_docs = starts.numel()
        # First effort line of each document (its system block) decides; later mentions in the text do not.
        hits_h, docs_h, nxt_h = hits.tolist(), doc_of_hit.tolist(), windows[hits, k].tolist() if hits.numel() else []
        orders_h = [0] * n_docs
        for doc, tok in zip(docs_h, nxt_h):
            if orders_h[doc] == 0 and tok in self.level_tokens:
                orders_h[doc] = self.level_tokens[tok]
        lengths = (bounds[1:] - bounds[:-1]).tolist()
        # The collator's pad tail restarts positions every 256 tokens without being a document: one pass for it.
        # Any real document without an effort line is a data error.
        bounds_h = bounds.tolist()
        for d in [d for d, o in enumerate(orders_h) if o == 0]:
            seg = ids[bounds_h[d]: bounds_h[d + 1]]
            if self.pad_id is None or not bool((seg == self.pad_id).all()):
                raise RuntimeError(f"packed document {d} ({lengths[d]} tokens) has no reasoning-effort line")
            orders_h[d] = 1
        orders = torch.tensor(orders_h, device=device)
        token_order = torch.repeat_interleave(orders, torch.tensor(lengths, device=device))
        self.subsets = {}
        for m in range(2, R_MAX + 1):
            docs = [d for d in range(n_docs) if orders_h[d] >= m]
            if not docs:
                self.subsets[m] = None
                continue
            idx = (token_order >= m).nonzero(as_tuple=True)[0]
            sub_len = [lengths[d] for d in docs]
            cu = torch.tensor([0] + list(_cumsum(sub_len)), dtype=torch.int32, device=device)
            self.subsets[m] = {"idx": idx, "full": idx.numel() == total, "cu": cu, "max": max(sub_len),
                               "position_ids": pos[idx].unsqueeze(0)}


def _cumsum(xs):
    s = 0
    for x in xs:
        s += x
        yield s


def _subset_kwargs(kwargs: dict, sub: dict) -> dict:
    out = dict(kwargs)
    idx = sub["idx"]
    if out.get("attention_mask") is not None:
        raise RuntimeError("order loop runs on the varlen flash path; got an explicit attention_mask")
    if "position_embeddings" in out and out["position_embeddings"] is not None:
        cos, sin = out["position_embeddings"]
        out["position_embeddings"] = (cos[:, idx], sin[:, idx])
    out["position_ids"] = sub["position_ids"]
    out["cu_seq_lens_q"] = out["cu_seq_lens_k"] = sub["cu"]
    out["max_length_q"] = out["max_length_k"] = sub["max"]
    return out


def _order_forward(orig_forward, g: float, layer: torch.nn.Module, router: OrderRouter):
    def F(u, *args, **kwargs):
        out = orig_forward(u, *args, **kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out - u

    def scale(update, stage):
        return getattr(layer, SCALE_MODULE)(update, stage)

    def step(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        k1 = scale(F(x, *args, **kwargs), 0)
        euler = x + g * k1  # m = 1, and SSPRK3's u1
        out = euler
        sub2, sub3 = router.subsets.get(2), router.subsets.get(3)
        if sub2 is not None:
            # Ralston on documents with m == 2 exactly; m == 3 documents take SSPRK3 below.
            idx2 = sub2["idx"]
            kw2 = kwargs if sub2["full"] else _subset_kwargs(kwargs, sub2)
            x2, k1_2 = (x, k1) if sub2["full"] else (x[:, idx2], k1[:, idx2])
            z = x2 + (2.0 / 3.0) * g * k1_2
            k2 = scale(F(z, *args, **kw2), 1)
            rk2 = x2 + g * (0.25 * k1_2 + 0.75 * k2)
            out = rk2 if sub2["full"] else out.index_copy(1, idx2, rk2)
        if sub3 is not None:
            idx3 = sub3["idx"]
            kw3 = kwargs if sub3["full"] else _subset_kwargs(kwargs, sub3)
            x3, u1 = (x, euler) if sub3["full"] else (x[:, idx3], euler[:, idx3])
            u2 = 0.75 * x3 + 0.25 * (u1 + g * scale(F(u1, *args, **kw3), 1))
            ssp = (1.0 / 3.0) * x3 + (2.0 / 3.0) * (u2 + g * scale(F(u2, *args, **kw3), 2))
            out = ssp if sub3["full"] else out.index_copy(1, idx3, ssp)
        return out

    def forward(hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise RuntimeError("order-looped layers run up to 3 times per forward and cannot write a cache")
        if layer.training and torch.is_grad_enabled() and getattr(layer, "gradient_checkpointing", False):
            return torch.utils.checkpoint.checkpoint(step, hidden_states, *args, use_reentrant=False, **kwargs)
        return step(hidden_states, *args, **kwargs)

    return forward


def ralston_warm_alphas(model_dir: str) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """{layer: (alpha_0, alpha_1)} of every layer in <model_dir>/ralston_alphas.safetensors (bin/merge_ralston.py)."""
    import os  # noqa: PLC0415

    from safetensors.torch import load_file  # noqa: PLC0415

    saved = load_file(os.path.join(model_dir, "ralston_alphas.safetensors"))
    layers = sorted({int(k.split(".")[1]) for k in saved})
    missing = [f"alpha_{s}.{i}" for i in layers for s in (0, 1) if f"alpha_{s}.{i}" not in saved]
    if missing or len(saved) != 2 * len(layers):
        raise ValueError(f"{model_dir}/ralston_alphas.safetensors is not alpha_0/alpha_1 pairs per layer: {missing[:4]}")
    return {i: (saved[f"alpha_0.{i}"], saved[f"alpha_1.{i}"]) for i in layers}


def install_order_loop(
    model: torch.nn.Module,
    spec: str,
    tokenizer,
    alpha_init: float = 1.0,
    warm_alphas: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    g: float = 1.0,
) -> tuple[list[int], list[int]]:
    """Loop the layers of `spec` with order-matched routing and trainable per-channel stage scales (child module
    `order_scale` of each looped layer: name it in lora_modules_to_save under LoRA). Returns (looped layers, layers
    whose stages 0-1 were warm-started)."""
    looped = parse_layer_spec(spec)
    layers = backbone_decoder_layers(model)
    if looped[-1] >= len(layers):
        raise ValueError(f"loop_order {spec!r} is past the model's {len(layers)} decoder layers")
    prefix, level_tokens = effort_marker_ids(tokenizer)
    router = OrderRouter(prefix, level_tokens, tokenizer.pad_token_id)
    # The decoder stack is the module that owns `layers`; its forward sees input_ids and position_ids.
    owner = next(m for m in model.modules() if getattr(m, "layers", None) is layers)

    def pre_hook(module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        router.route(input_ids, kwargs.get("position_ids"))

    owner.register_forward_pre_hook(pre_hook, with_kwargs=True)
    hidden_size = model.config.get_text_config().hidden_size
    warmed = []
    for index in looped:
        layer = layers[index]
        device = next(layer.parameters()).device
        base = torch.full((R_MAX, hidden_size), float(alpha_init), dtype=torch.float32, device=device)
        if warm_alphas is not None and index in warm_alphas:
            a0, a1 = warm_alphas[index]
            if a0.shape != (hidden_size,) or a1.shape != (hidden_size,):
                raise ValueError(f"warm alphas of layer {index} have shapes {tuple(a0.shape)}, {tuple(a1.shape)}")
            base[0], base[1] = a0.to(device).float(), a1.to(device).float()
            warmed.append(index)
        layer.add_module(SCALE_MODULE, OrderScale(base))
        layer.forward = _order_forward(layer.forward, g, layer, router)
    return looped, warmed
