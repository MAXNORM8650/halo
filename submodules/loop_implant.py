"""Looped-forward + implant plugin for any ``HaloArgumentParser`` SFT-style config.

A menu selects which decoder layers are looped and how many extra visits each gets.
Menu 0 is stock no-loop. Menus 1-19 loop the single layer range 14-17 with
N = menu_id + 1 total visits (menu 19 = 20 visits).

The implant (mean hidden states at the feature layer 16 -> LayerNorm -> Linear(H, 20))
is attached at install time and zero-init-biased; no SFT loss consumes it, so it only
exists in checkpoints as state. ``install_router`` wraps model.forward into a
two-pass routing: pass 1 (no_grad, menu 0) captures the feature-layer tensor through a
forward hook, the implant samples one menu per packed micro-batch, pass 2 runs the
looped forward. One packed micro-batch shares one menu (per-row menus would need per-row
looping). See ``submodules/loop_implant.md``.
"""

from __future__ import annotations

import logging
import os

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

MENU_LAYERS = {0: (), **{i: (14, 17) for i in range(1, 20)}}
MENU_N = {i: i + 1 for i in range(20)}
FEATURE_LAYER = 16
IMPLANT_K = 20


def menu_spec(menu: int) -> tuple[tuple[int, int], int]:
    if menu < 0 or menu > 19 or menu not in MENU_LAYERS:
        raise ValueError(f"menu must be in 0..19; got {menu!r}")
    layers = MENU_LAYERS[menu]
    n = MENU_N[menu] if layers else 1
    return layers, n


def backbone_decoder_layers(model: torch.nn.Module):
    vision_backbone_prefixes = ("model.language_model", "model.model.language_model")
    language_model = None
    for prefix in vision_backbone_prefixes:
        found = model
        for part in prefix.split("."):
            found = getattr(found, part, None)
            if found is None:
                break
        if found is not None:
            language_model = found
            break
    if language_model is None:
        language_model = model.model if hasattr(model, "model") else model
    for attr in ("layers", "decoder", "decoder_layers"):
        found = getattr(language_model, attr, None)
        if found is not None:
            return found
    raise AttributeError(
        "Could not find a decoder-layer list on model; tried model.layers / model.decoder / model.layers"
    )


class Looper:
    def __init__(self, model: torch.nn.Module, menu: int):
        self._model = model
        self._menu = menu
        self._orig_forwards: dict[int, object] = {}
        self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    @property
    def spec(self) -> tuple[tuple[int, int], int]:
        return menu_spec(self._menu)

    def set_menu(self, menu: int) -> None:
        layers, n = menu_spec(menu)
        self._layers = layers
        self._n = n
        self._menu = menu

    @property
    def current(self) -> tuple[tuple[int, int], int]:
        return self._layers, self._n

    def install(self) -> Looper:
        if self._installed:
            return self
        layers_list = backbone_decoder_layers(self._model)
        layers, _ = menu_spec(self._menu)
        if layers:
            self.set_menu(self._menu)
            start, end = layers
            for index in range(start, end + 1):
                layer = layers_list[index]
                self._orig_forwards[index] = layer.forward
                layer.forward = self._gated(index)
        self._installed = True
        return self

    def remove(self) -> None:
        if not self._installed:
            return
        layers_list = backbone_decoder_layers(self._model)
        for index, forward in self._orig_forwards.items():
            layers_list[index].forward = forward
        self._orig_forwards = {}
        self._installed = False

    def _gated(self, index: int):
        def forward(hidden_states, *args, **kwargs):
            orig_forward = self._orig_forwards.get(index)
            if orig_forward is None:
                raise RuntimeError("Looper.installed but layer was uninstalled")
            layers, n = self.current
            if n <= 1:
                return orig_forward(hidden_states, *args, **kwargs)
            x = hidden_states
            for _ in range(n):
                out = orig_forward(x, *args, **kwargs)
                layer_out = out[0] if isinstance(out, tuple) else out
                x = x + 0.5 * (layer_out - x)
            if isinstance(hidden_states, tuple):
                return (x,) + hidden_states[1:]
            return x

        return forward


def install_loop(model: torch.nn.Module, menu: int) -> Looper | None:
    if menu <= 0:
        return None
    return Looper(model, menu).install()


class ImplantHead(nn.Module):
    def __init__(self, hidden_size: int = 2560, num_menu: int = IMPLANT_K):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, num_menu)
        self.head.weight.data.zero_()
        self.head.bias.data.zero_()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mean_hidden = hidden_states.mean(dim=1)
        logits = self.head(self.norm(mean_hidden))
        return F.log_softmax(logits, dim=-1)


def attach_implant(model: torch.nn.Module, hidden_size: int = 2560, menu_count: int = IMPLANT_K) -> ImplantHead:
    head = ImplantHead(hidden_size=hidden_size, num_menu=menu_count)
    dtype = next(model.parameters(), None)
    if dtype is not None:
        head.to(dtype)
    model.implant = head
    return head


class LoopRouter:
    """Routes each packed micro-batch to the menu the implant samples.

    One stock pass (feature capture on the feature layer, ``no_grad``) yields a single
    tensor; the implant returns (1, 20) log-probs; one menu per packed micro-batch is
    sampled and the loop is re-tuned before the second, genuine forward.
    """

    def __init__(
        self, model: torch.nn.Module, looper: Looper, implant: ImplantHead, feature_layer: int = FEATURE_LAYER
    ):
        self._model = model
        self._looper = looper
        self._implant = implant
        self._feature_layer = feature_layer
        self._orig_forward = model.forward
        self._installed = False
        self._captured: dict[str, torch.Tensor] = {}
        self._hook_handle = None

    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> LoopRouter:
        if self._installed:
            return self
        layers = backbone_decoder_layers(self._model)
        target = layers[self._feature_layer]
        self._hook_handle = target.register_forward_hook(self._capture)
        self._looper.install()
        self._model.forward = self._route
        self._installed = True
        return self

    def remove(self) -> None:
        if not self._installed:
            return
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._model.forward = self._orig_forward
        self._looper.remove()
        self._installed = False

    def _capture(self, _module, _input, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor is not None and torch.is_tensor(tensor):
            self._captured["hidden"] = tensor.detach().clone()
        return None

    def _route(self, *args, **kwargs):
        self._looper.set_menu(0)
        self._captured.clear()
        pass1_kwargs = dict(kwargs)
        pass1_kwargs.setdefault("use_cache", False)
        with torch.no_grad():
            self._orig_forward(*args, **pass1_kwargs)
        hidden = self._captured.get("hidden")
        if hidden is None:
            raise RuntimeError("LoopRouter feature layer never fired; stock forward did not run it")
        batch = hidden.shape[0]
        if batch > 1:
            raise RuntimeError(
                f"LoopRouter needs one packed row per micro-batch; got batch={batch}. "
                "Per-row menus need per-row looping and break batching — packed mode only."
            )
        log_probs = self._implant(hidden)
        menu = int(torch.multinomial(torch.softmax(log_probs, dim=-1), 1).item())
        self._looper.set_menu(menu)
        return self._orig_forward(*args, **kwargs)


def install_router(model: torch.nn.Module, looper: Looper, implant: ImplantHead) -> LoopRouter:
    return LoopRouter(model, looper, implant).install()


def save_implant_checkpoint(implant: ImplantHead | None, checkpoint_dir: str) -> bool:
    """Save the implant weights into ``checkpoint_dir`` (a checkpoint directory).

    Returns True when the weights were written; a None implant is a no-op.
    """
    if implant is None:
        return False

    os.makedirs(checkpoint_dir, exist_ok=True)
    safetensors.torch.save_file(implant.state_dict(), os.path.join(checkpoint_dir, "implant.safetensors"))
    return True


class ImplantCheckpointCallback(TrainerCallback):
    """Writes the implant into each checkpoint directory the trainer produces.

    The implant rides on the frozen base model and is not a PEFT adapter, so the stock
    save path never carries it. on_save fires after the trainer has written the checkpoint.
    """

    def __init__(self, implant: ImplantHead):
        super().__init__()
        self._implant = implant

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        save_implant_checkpoint(self._implant, checkpoint_dir)
