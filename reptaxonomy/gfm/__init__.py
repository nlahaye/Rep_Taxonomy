"""gfmtools integration for rep_taxonomy (FTW / EPA / MADOS rep sets, encoder catalog,
cross-condition analysis, fine-tuning comparison). See README_GFM.md.

gfmtools compatibility is checked by *capability* rather than by version number: upstream
gfmtools reset ``__version__`` to ``0.1`` and dropped the ``__features__`` flags while keeping
(and extending) the fixes rep_taxonomy depends on. ``require_gfmtools`` therefore accepts either
the legacy ``__features__`` flags or a successful probe of each behaviour, and fails early (instead
of with silently wrong embeddings) only when a behaviour is genuinely missing.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import Callable, Dict, List

GFMTOOLS_MIN_VERSION = "0.2.0 (or upstream main with the same behaviours)"
GFMTOOLS_REQUIRED_FEATURES = frozenset({
    "epa_time_axis", "dofa_final_norm", "prithvi_num_frames", "meta_schema_v1",
})


def _source_has(module: str, needle: str) -> bool:
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin:
        return False
    return needle in Path(spec.origin).read_text(errors="ignore")


def _probe_epa_time_axis() -> bool:
    # EPA arrays are band-first and advertise "time_axis" (read without importing heavy deps)
    return _source_has("gfmtools.data.datasets.epa", "time_axis")


def _probe_dofa_final_norm() -> bool:
    mod = importlib.import_module("gfmtools.models.dofa")
    return "final_norm" in inspect.signature(mod.DOFA.__init__).parameters


def _probe_prithvi_num_frames() -> bool:
    mod = importlib.import_module("gfmtools.models.prithvi")
    return "num_frames" in inspect.signature(mod.PrithviEncoder.__init__).parameters


def _probe_meta_schema() -> bool:
    keys = ("model", "in_chans", "instrument", "bands")
    for module, enum in (("resnet", "ResNet50_Weights"), ("dofa", "DOFABase16_Weights"),
                         ("croma", "CROMABase_Weights"), ("prithvi", "PrithviEO2_Weights")):
        e = getattr(importlib.import_module(f"gfmtools.models.{module}"), enum)
        if any(k not in w.meta for w in e for k in keys):
            return False
    return True


_PROBES: Dict[str, Callable[[], bool]] = {
    "epa_time_axis": _probe_epa_time_axis,
    "dofa_final_norm": _probe_dofa_final_norm,
    "prithvi_num_frames": _probe_prithvi_num_frames,
    "meta_schema_v1": _probe_meta_schema,
}


@functools.lru_cache(maxsize=1)
def gfmtools_features() -> frozenset:
    """Behaviours the installed gfmtools provides (legacy flags, else probed)."""
    import gfmtools

    flags = set(getattr(gfmtools, "__features__", ()) or ())
    for name, probe in _PROBES.items():
        if name in flags:
            continue
        try:
            if probe():
                flags.add(name)
        except Exception:  # missing module / attribute -> behaviour absent
            pass
    return frozenset(flags)


def require_gfmtools() -> None:
    """Fail early (instead of with silently wrong embeddings) on an incompatible gfmtools."""
    import gfmtools

    missing: List[str] = sorted(GFMTOOLS_REQUIRED_FEATURES - gfmtools_features())
    if missing:
        raise ImportError(
            f"rep_taxonomy needs gfmtools {GFMTOOLS_MIN_VERSION} (installed: "
            f"{getattr(gfmtools, '__version__', 'unknown')}; missing behaviours {missing})")
