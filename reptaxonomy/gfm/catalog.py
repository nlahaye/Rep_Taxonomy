"""Catalog of every gfmtools encoder / pretrained-weight combination.

The catalog is generated from the gfmtools weight enums at import time, so new
weights added to gfmtools show up automatically. Each entry is a plain dict
(JSON-serialisable, safe to store in ModelBundle kwargs):

    key          unique model name used throughout rep_taxonomy outputs
    family       resnet | swin | dofa | croma | scalemae | unet | prithvi | olmoearth
    arch         builder / architecture id inside the family
    module       gfmtools.models.<module>
    enum         weights enum class name (None for OlmoEarth / scratch)
    weights      weights enum member name (None => random init)
    sensor       canonical sensor table used for the encoder's input bands
    bands        encoder input band names (sensor-native naming)
    input_size   spatial size fed to the encoder (pixels)
    experimental True for weights whose inputs the rep sets cannot provide (derived bands)

Model names
-----------
* ``<arch>__<weights_lower>``        e.g. ``resnet50__sentinel2_all_moco``
* ``<arch>__scratch``                random-init negative control (S2-native bands)
* ``<key>__randinit[_s<seed>]``      matched random-initialisation twin of ``<key>``: same
                                      architecture, input bands, band plan and preprocessing
                                      as the pretrained encoder; every trainable weight re-drawn
                                      from a fixed seed (default 42, see ``random_init.py``)
* ``<key>__ft__<tag>``                  fine-tuned variant; checkpoint supplied via
                                      ``per_model_overrides[<name>].checkpoint``

Suites
------
* ``core``      one representative per family (+ scratch controls)
* ``optical``   every entry whose bands are optical (drops Sentinel-1-only weights)
* ``full``      every entry in the catalog (incompatible pairs are skipped at
                run time by ``min_band_coverage``)
"""

from __future__ import annotations

import copy
import importlib
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

S2_12 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
HLS6 = ["B2", "B3", "B4", "B5", "B6", "B7"]
OLMOEARTH_S2 = ["B2", "B3", "B4", "B8", "B5", "B6", "B7", "B8A", "B11", "B12", "B1", "B9"]

# family -> (module, [(arch, builder, enum_cls_name, kind, default_input_size)])
_FAMILIES: Dict[str, Any] = {
    "resnet": ("resnet", [
        ("resnet18", "resnet18", "ResNet18_Weights", None),
        ("resnet50", "resnet50", "ResNet50_Weights", None),
        ("resnet152", "resnet152", "ResNet152_Weights", None),
    ]),
    "swin": ("swin", [
        ("swin_v2_t", "swin_v2_t", "Swin_V2_T_Weights", None),
        ("swin_v2_b", "swin_v2_b", "Swin_V2_B_Weights", None),
        ("swin_t", "swin_t", "Swin_T_Weights", None),
        ("swin_s", "swin_s", "Swin_S_Weights", None),
        ("swin_b", "swin_b", "Swin_B_Weights", None),
    ]),
    "dofa": ("dofa", [
        ("dofa_base", "dofa_base_patch16_224", "DOFABase16_Weights", 224),
        ("dofa_large", "dofa_large_patch16_224", "DOFALarge16_Weights", 224),
    ]),
    "croma": ("croma", [
        ("croma_base", "croma_base", "CROMABase_Weights", 120),
        ("croma_large", "croma_large", "CROMALarge_Weights", 120),
    ]),
    "scalemae": ("scale_mae", [
        ("scalemae_large", "scalemae_large_patch16", "ScaleMAELarge16_Weights", 224),
    ]),
    "unet": ("unet", [
        ("unet", "unet", "Unet_Weights", None),
    ]),
    "prithvi": ("prithvi", [
        ("prithvi_eo1", None, "PrithviEO1_Weights", 224),
        ("prithvi_eo2", None, "PrithviEO2_Weights", 224),
    ]),
}

_OLMOEARTH_ARTIFACTS = [
    "OLMOEARTH_V1_NANO", "OLMOEARTH_V1_BASE", "OLMOEARTH_V1_1_NANO",
    "OLMOEARTH_V1_1_BASE", "OLMOEARTH_V1_2_NANO", "OLMOEARTH_V1_2_BASE",
]

_LANDSAT_SENSORS = {"TM": "tm", "ETM+": "etm", "OLI-TIRS": "oli"}


def _sensor_and_bands(meta: Dict[str, Any]) -> tuple[str, Optional[List[str]]]:
    """Canonical sensor table + input bands from the gfmtools weight meta
    (schema guaranteed by gfmtools >= 0.2.0: model/in_chans/instrument/bands,
    ``sensor`` for Landsat, ``wavelength_agnostic`` for DOFA)."""
    inst = str(meta.get("instrument") or "").upper()
    bands = list(meta["bands"]) if meta.get("bands") else None
    if inst == "S1GRD":
        return "sar", bands
    if inst.startswith("S2"):
        return "s2", bands
    if inst == "HLS":
        return "hls", bands
    if inst.startswith("LANDSAT"):
        return _LANDSAT_SENSORS[str(meta["sensor"]).upper()], bands
    if inst in ("RGB", "NAIP", "OAM"):
        return "rgbn", bands
    if inst == "ANY" or meta.get("wavelength_agnostic"):
        return "s2", None
    raise ValueError(f"Unmapped gfmtools instrument {inst!r} ({meta.get('model')})")


def _is_experimental(meta: Dict[str, Any]) -> bool:
    # Derived (non-reflectance) inputs such as NDVI cannot be supplied by the rep sets.
    return bool(meta.get("derived_bands"))


def _build_catalog() -> Dict[str, Dict[str, Any]]:
    from reptaxonomy.gfm import require_gfmtools

    require_gfmtools()  # the meta schema below needs gfmtools >= 0.2.0
    cat: Dict[str, Dict[str, Any]] = {}
    for family, (module, archs) in _FAMILIES.items():
        try:
            mod = importlib.import_module(f"gfmtools.models.{module}")
        except Exception as exc:  # optional deps missing (e.g. segmentation_models_pytorch)
            logger.warning("gfmtools.models.%s unavailable (%s); skipping family %s", module, exc, family)
            continue
        for arch, builder, enum_name, size in archs:
            enum_cls = getattr(mod, enum_name, None)
            if enum_cls is None:
                continue
            for w in enum_cls:
                meta = dict(w.meta)
                sensor, bands = _sensor_and_bands(meta)
                if bands is None:  # DOFA: wavelength-agnostic, fed the S2 L2A bands
                    bands = list(S2_12)
                key = f"{arch}__{w.name.lower()}"
                entry = {
                    "key": key, "family": family, "arch": arch, "module": module,
                    "builder": builder, "enum": enum_name, "weights": w.name,
                    "sensor": sensor, "bands": list(bands), "input_size": size,
                    "experimental": _is_experimental(meta),
                }
                if family == "prithvi":
                    entry["prithvi_cfg"] = {
                        k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items()
                        if k in ("image_size", "patch_size", "num_frames", "embed_dim", "depth",
                                 "num_heads", "mlp_ratio", "coords_encoding", "coords_scale_learn",
                                 "decoder_embed_dim", "decoder_depth", "decoder_num_heads", "in_chans")
                    }
                    entry["input_size"] = int(meta.get("image_size", 224))
                if family == "unet":
                    entry["unet_encoder"] = meta.get("encoder")
                    entry["unet_classes"] = meta.get("num_classes")
                    entry["bitemporal"] = len(bands) == 8
                cat[key] = entry
            # random-init control per architecture (S2-native band set)
            scratch_bands = {"croma": S2_12, "dofa": S2_12, "scalemae": ["R", "G", "B"],
                             "prithvi": HLS6}.get(family, S2_12)
            scratch_sensor = {"scalemae": "rgbn", "prithvi": "hls"}.get(family, "s2")
            first = next(iter(enum_cls))
            entry = {
                "key": f"{arch}__scratch", "family": family, "arch": arch, "module": module,
                "builder": builder, "enum": enum_name, "weights": None, "template_weights": first.name,
                "sensor": scratch_sensor, "bands": list(scratch_bands), "input_size": size,
                "experimental": False,
            }
            if family == "prithvi":
                entry.update({k: v for k, v in cat[f"{arch}__{first.name.lower()}"].items()
                              if k in ("prithvi_cfg", "input_size")})
                entry["prithvi_cfg"] = dict(entry["prithvi_cfg"], coords_encoding=[])
            if family == "unet":
                entry["unet_encoder"] = first.meta.get("encoder")
                entry["unet_classes"] = first.meta.get("num_classes")
                entry["bitemporal"] = False
            cat[entry["key"]] = entry

    for art in _OLMOEARTH_ARTIFACTS:
        key = art.lower().replace("olmoearth_", "olmoearth_")
        cat[key] = {
            "key": key, "family": "olmoearth", "arch": "olmoearth", "module": "olmoearth",
            "builder": "OlmoEarthModel", "enum": None, "weights": art, "sensor": "s2",
            "bands": list(OLMOEARTH_S2), "input_size": None, "experimental": False,
        }
    return cat


_CATALOG: Optional[Dict[str, Dict[str, Any]]] = None


def catalog() -> Dict[str, Dict[str, Any]]:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _build_catalog()
    return _CATALOG


CORE_SUITE = [
    "croma_base__croma_vit", "croma_large__croma_vit",
    "dofa_base__dofa_mae", "dofa_large__dofa_mae",
    "resnet18__sentinel2_all_moco", "resnet50__sentinel2_all_moco", "resnet50__sentinel2_all_dino",
    "resnet50__sentinel2_si_ms_satlas", "resnet50__landsat_oli_sr_moco",
    "swin_v2_t__sentinel2_si_ms_satlas", "swin_v2_b__sentinel2_si_ms_satlas",
    "scalemae_large__fmow_rgb",
    "prithvi_eo1__eo_1_0_100m", "prithvi_eo2__eo_2_0_300m", "prithvi_eo2__eo_2_0_300m_tl",
    "unet__sentinel2_3class_ftw",
    "olmoearth_v1_nano", "olmoearth_v1_base",
    # random-init negative controls
    "resnet50__scratch", "dofa_base__scratch", "croma_base__scratch",
]


RANDINIT_TAG = "__randinit"
DEFAULT_RANDINIT_SEED = 42


def randinit_name(key: str, seed: int = DEFAULT_RANDINIT_SEED) -> str:
    """Catalog key -> its random-init twin name (seed 42 -> ``<key>__randinit``)."""
    seed = int(seed)
    return f"{key}{RANDINIT_TAG}" if seed == DEFAULT_RANDINIT_SEED else f"{key}{RANDINIT_TAG}_s{seed}"


def split_random_init(base: str) -> tuple[str, Optional[int]]:
    """'dofa_base__dofa_mae__randinit_s7' -> ('dofa_base__dofa_mae', 7); no twin -> (base, None)."""
    if RANDINIT_TAG not in base:
        return base, None
    key, rest = base.rsplit(RANDINIT_TAG, 1)
    if rest == "":
        return key, DEFAULT_RANDINIT_SEED
    if rest.startswith("_s") and rest[2:].lstrip("-").isdigit():
        return key, int(rest[2:])
    return base, None


def is_random_init(name: str) -> bool:
    return split_random_init(split_model_name(name)[0])[1] is not None


def pretrained_of(name: str) -> str:
    """Random-init twin (or its fine-tuned variant) -> the pretrained catalog key it mirrors."""
    return split_random_init(split_model_name(name)[0])[0]


def random_init_pairs(models: List[str]) -> List[List[str]]:
    """(pretrained, random-init twin) pairs present in ``models`` (fine-tuned names excluded)."""
    have = set(models)
    return [[pretrained_of(m), m] for m in models
            if "__ft__" not in m and is_random_init(m) and pretrained_of(m) in have]


def split_model_name(name: str) -> tuple[str, Optional[str]]:
    """'dofa_base__dofa_mae__ft__ftw-germany-cambodia_full' -> (base_key, tag)."""
    if "__ft__" in name:
        base, tag = name.split("__ft__", 1)
        return base, tag
    return name, None


def get_entry(name: str) -> Dict[str, Any]:
    base, tag = split_model_name(name)
    key, seed = split_random_init(base)
    cat = catalog()
    if key not in cat:
        raise KeyError(f"Unknown gfmtools model '{base}'. Known: {sorted(cat)[:10]} ... ({len(cat)} total)")
    entry = copy.deepcopy(cat[key])
    if seed is not None:
        if entry.get("weights") is None:
            raise KeyError(f"'{base}': random-init twins need a pretrained key ({key} is already random)")
        entry.update(key=base, random_init=True, random_init_seed=int(seed), random_init_of=key)
    entry["finetune_tag"] = tag
    entry["name"] = name
    return entry


def is_gfm_model(name: str) -> bool:
    try:
        base, _ = split_model_name(name)
        key, seed = split_random_init(base)
        return key in catalog() and (seed is None or catalog()[key].get("weights") is not None)
    except Exception:
        return False


def resolve_suite(suite: str | List[str], include_experimental: bool = False,
                  include: Optional[List[str]] = None, exclude: Optional[List[str]] = None,
                  random_init: bool = False, random_init_seeds: Optional[List[int]] = None) -> List[str]:
    """Model names of a suite. ``random_init`` appends a matched random-init twin (one per seed in
    ``random_init_seeds``, default [42]) after every pretrained, non-fine-tuned entry."""
    cat = catalog()
    if isinstance(suite, (list, tuple)):
        names = list(suite)
    elif suite == "core":
        names = [n for n in CORE_SUITE if n in cat]
    elif suite == "optical":
        names = [k for k, e in cat.items() if e["sensor"] != "sar"]
    elif suite == "full":
        names = list(cat)
    else:
        raise ValueError(f"Unknown suite '{suite}' (core | optical | full | explicit list)")
    if not include_experimental:
        names = [n for n in names if not cat.get(split_model_name(n)[0], {}).get("experimental", False)]
    names += [n for n in (include or []) if n not in names]
    if random_init:
        seeds = [int(x) for x in (random_init_seeds or [DEFAULT_RANDINIT_SEED])]
        twins = [randinit_name(n, sd) for n in names
                 if "__ft__" not in n and not is_random_init(n)
                 and cat.get(n, {}).get("weights") is not None for sd in seeds]
        names += [t for t in twins if t not in names]
    excl = set(exclude or [])
    return [n for n in names if n not in excl]
