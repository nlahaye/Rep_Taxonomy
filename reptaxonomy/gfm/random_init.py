"""Matched random initialisation of a built encoder (``<key>__randinit[_s<seed>]``).

The random-init twin of a pretrained encoder is the *same* module (same gfmtools builder, layer
shapes, input bands, band plan, normalisation and preprocessing) with every trainable parameter
re-drawn from a fixed seed. It isolates what pretraining contributes to a representation from
what the architecture and the input pipeline contribute on their own.

Initialisation rules (applied under ``torch.random.fork_rng`` so the global RNG is untouched):

* modules that define ``reset_parameters`` / ``_reset_parameters`` (Conv, Linear, norms,
  embeddings, multi-head attention, ...) use PyTorch's default initialiser;
* remaining free parameters (class / mask tokens, learned positional embeddings, layer-scale
  gammas, ...): truncated normal (std 0.02) for tensors, ones for 1-D ``*weight`` / ``gamma``
  scales, zeros for biases;
* non-trainable parameters (``requires_grad=False``, e.g. fixed sin-cos positional tables) and
  buffers are kept, because they are part of the architecture rather than learned;
  BatchNorm running statistics are reset (they are learned from the pretraining data).
"""

from __future__ import annotations

import logging
from typing import Dict

import torch
from torch import nn

logger = logging.getLogger(__name__)

_FROZEN_MAX_FRACTION = 0.05   # more frozen than this -> the builder froze the backbone: reset all


def reinitialize_(module: nn.Module, seed: int, std: float = 0.02) -> Dict[str, int]:
    """Re-draw ``module``'s learned weights in place from ``seed``; returns parameter counts."""
    params = dict(module.named_parameters())
    total = sum(p.numel() for p in params.values())
    frozen_n = sum(p.numel() for p in params.values() if not p.requires_grad)
    keep_frozen = total > 0 and frozen_n <= _FROZEN_MAX_FRACTION * total
    if not keep_frozen and frozen_n:
        logger.warning("random init: %.0f%% of parameters are frozen by the builder; re-drawing all of them",
                       100.0 * frozen_n / max(total, 1))

    def fixed(p: torch.Tensor) -> bool:
        return keep_frozen and not p.requires_grad

    covered = set()
    n_module = n_free = 0
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(seed))
        for _, m in module.named_modules():
            own = list(m.parameters(recurse=False))
            reset = getattr(m, "reset_parameters", None) or getattr(m, "_reset_parameters", None)
            if isinstance(m, nn.modules.batchnorm._NormBase):
                m.reset_running_stats()
            if not own or not callable(reset):
                continue
            learn = [p for p in own if not fixed(p)]
            if not learn:
                continue
            keep = {id(p): p.detach().clone() for p in own if fixed(p)}
            reset()
            for p in own:
                if id(p) in keep:
                    p.copy_(keep[id(p)])
            covered.update(id(p) for p in learn)
            n_module += sum(p.numel() for p in learn)
        for name, p in module.named_parameters():
            if id(p) in covered or fixed(p):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if p.ndim <= 1 and (leaf.endswith("bias") or leaf.startswith("beta")):
                nn.init.zeros_(p)
            elif p.ndim <= 1 and (leaf.endswith("weight") or leaf.startswith("gamma") or leaf in ("ls", "scale")):
                nn.init.ones_(p)
            else:
                nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)
            covered.add(id(p))
            n_free += p.numel()
    stats = {"params_total": int(total), "params_module_reset": int(n_module), "params_free_reset": int(n_free),
             "params_kept_fixed": int(total - n_module - n_free), "seed": int(seed)}
    logger.info("random init (seed %d): %d module-reset + %d free parameters re-drawn, %d fixed kept",
                seed, n_module, n_free, stats["params_kept_fixed"])
    return stats
