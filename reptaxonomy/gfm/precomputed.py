"""Pass-through "encoder" for precomputed embedding products (GSE, Tessera, OlmoEarth zarr, ...).

Kept in rep_taxonomy: upstream gfmtools removed ``gfmtools.models.precomputed_embeddings`` and now
exposes precomputed embeddings as extra instruments of a dataset sample
(``gfmtools.precomputed_embeddings.WithPrecomputedEmbeddings``); this module stacks them.

The embedding bands of one instrument in a gfmtools data dictionary are stacked
into patch tokens ``(B, H*W, C)``, the same layout the other encoders return.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from torch import nn

_POOLING = ("nanmean", "zero", "none")


class PrecomputedEmbeddings(nn.Module):
    """``pooling`` controls missing values: ``'nanmean'`` fills NaNs with the
    per-sample channel mean, ``'zero'`` with 0, ``'none'`` leaves them."""

    def __init__(self, instrument: str = "GSE", bands: Sequence[str] | None = None,
                 pooling: str = "nanmean") -> None:
        super().__init__()
        if pooling not in _POOLING:
            raise ValueError(f"pooling must be one of {_POOLING}")
        self.instrument = instrument
        self.bands = list(bands) if bands is not None else None
        self.pooling = pooling
        self.register_buffer("_device_probe", torch.zeros(0), persistent=False)

    def tensorize(self, x: Mapping[str, Any], device=None, permissive: bool = False) -> Tensor:
        inst = x[self.instrument]
        if isinstance(inst, Mapping) and "embeddings" in inst and isinstance(inst["embeddings"], Mapping):
            inst = inst["embeddings"]  # tolerate a nested recipe layout
        names = self.bands or list(inst.get("bands") or [k for k in inst if k not in ("bands", "grid", "time")])
        present = [b for b in names if b in inst]
        if len(present) != len(names) and not permissive:
            raise ValueError(f"Missing embedding bands: {sorted(set(names) - set(present))}")
        data = torch.stack([torch.as_tensor(inst[b]["data"]).float() for b in present], dim=-3)
        if data.ndim == 3:
            data = data.unsqueeze(0)
        return data.to(device) if device is not None else data

    def forward_preprocessed(self, x: Tensor) -> Tensor:
        if self.pooling == "nanmean":
            mean = torch.nanmean(x.flatten(2), dim=-1)[..., None, None]
            x = torch.where(torch.isnan(x), torch.nan_to_num(mean), x)
        elif self.pooling == "zero":
            x = torch.nan_to_num(x)
        return x.flatten(2).transpose(1, 2)  # B C H W -> B (H W) C

    def forward_instruments(self, x: Mapping[str, Any], device=None, permissive: bool = False) -> Tensor:
        return self.forward_preprocessed(self.tensorize(x, device=device, permissive=permissive))

    def forward(self, x):
        if isinstance(x, Tensor):
            return self.forward_preprocessed(x)
        return self.forward_instruments(x, device=self._device_probe.device)
