"""Weight-matrix spectra (heavy-tailed self-regularization diagnostics) of arbitrary checkpoints.

Companion to :mod:`reptaxonomy.robustness.weight_matrix_analysis`, which runs weightwatcher on one
pipeline model bundle (``build_model_from_bundle``) and writes ww_stats / ww_plots. This module
takes any list of checkpoints (or sweep leaderboards) plus a loader, uses the same weightwatcher
analysis and column names, and relates the per-model aggregates to external metrics. Data-free companion to the representation comparisons: for every Conv/Linear layer of each
checkpoint, the empirical spectral density (ESD) of W^T W is summarised by

  alpha           power-law exponent of the ESD tail (continuous MLE, xmin chosen by minimum
                  KS distance; Clauset, Shalizi & Newman 2009). Smaller alpha = heavier tail;
                  2 < alpha < 6 is the range reported for well-trained layers (Martin & Mahoney 2021)
  alpha_weighted     alpha * log10(lambda_max)
  log_spectral_norm  log10(lambda_max)          log_norm  log10(sum lambda)  (squared Frobenius norm)
  stable_rank        sum lambda / lambda_max    entropy   normalised spectral entropy
  D                  KS distance of the tail fit; xmin, num_pl_spikes (tail size), num_evals

Column names follow weightwatcher. backend: auto (default) uses weightwatcher (a repo dependency;
same analyze() options as weight_matrix_analysis: ww_min_evals, ww_max_evals, ww_randomize,
ww_mp_fit, ww_pool) when the loader returns an nn.Module, and the built-in fit otherwise (plain
state_dicts, or weightwatcher missing). builtin forces the built-in fit: conv kernels
(out, in, kh, kw) reshaped to (out, in*kh*kw); continuous power-law MLE. weightwatcher with
ww_pool: true instead pools conv kernel slices, so absolute values differ between backends;
compare checkpoints within one backend (recorded in the backend column).

Per-model aggregates (median / mean over layers, optionally per layer group) are joined to an
optional metrics table (e.g. a hyperparameter-sweep leaderboard) and Spearman correlations of
aggregates vs metrics are reported, so that "which checkpoints generalise" can be related to
weight structure without data.

Config (YAML, top-level key checkpoint_spectra):
  out_dir: /path
  sys_path: [/path/to/model/repo]         # prepended to sys.path for the loader
  loader: package.module:function         # f(path) -> torch.nn.Module (or state_dict)
  models:                                 # list ...
    - {name: m1, checkpoint: /path/a.ckpt, group: nadir, metrics: {val_rmse: 1.2}}
  models_csv: [/path/leaderboard_*.csv]   # ... and/or tables with columns name/run, checkpoint, metrics
  csv_columns: {name: run, checkpoint: checkpoint, group_from_file: true}
  metrics: [score, val_rmse_cloudy_cot]    # metric columns to correlate (default: all numeric)
  layer_groups: {encoder: "encoder", core: "^(enc[34]|bott|dec[234])", decoder: "decoder"}   # regex on name
  include: "conv|linear"                   # regex on module type (lower case)
  min_eigs: 10                            # ww_min_evals for the weightwatcher backend
  max_models: null
  backend: auto                           # auto | weightwatcher | builtin

Outputs: layers.csv, models.csv, correlations.csv (+ run_state markers; one per model).

  python -m reptaxonomy.robustness.checkpoint_spectra -y spectra.yaml
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from reptaxonomy.util import run_state as rs
from reptaxonomy.util.general_utils import read_yaml

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- spectra
def powerlaw_alpha(evals: np.ndarray, min_tail: int = 5) -> Dict[str, float]:
    """Continuous power-law MLE alpha = 1 + n / sum log(x / xmin), xmin by minimum KS distance."""
    x = np.sort(np.asarray(evals, np.float64))
    x = x[x > 0]
    out = {"alpha": np.nan, "xmin": np.nan, "D": np.nan, "num_pl_spikes": 0}
    if len(x) < max(min_tail, 3):
        return out
    best = (np.inf, None)
    cands = x[: max(1, len(x) - min_tail)]
    if len(cands) > 200:                       # bounded cost on wide layers
        cands = np.unique(np.quantile(cands, np.linspace(0, 1, 200)))
    for xmin in cands:
        t = x[x >= xmin]
        n = len(t)
        if n < min_tail:
            continue
        s = np.sum(np.log(t / xmin))
        if s <= 0:
            continue
        a = 1.0 + n / s
        emp = np.arange(n) / n
        fit = 1.0 - (t / xmin) ** (1.0 - a)
        ks = float(np.max(np.abs(emp - fit)))
        if ks < best[0]:
            best = (ks, (a, xmin, n))
    if best[1] is None:
        return out
    a, xmin, n = best[1]
    return {"alpha": float(a), "xmin": float(xmin), "D": float(best[0]), "num_pl_spikes": int(n)}


def matrix_spectrum(W: np.ndarray) -> np.ndarray:
    """Eigenvalues of W^T W / N (squared singular values / rows), W reshaped to 2-D."""
    W = np.asarray(W, np.float64)
    if W.ndim > 2:
        W = W.reshape(W.shape[0], -1)
    N = max(W.shape)
    s = np.linalg.svd(W, compute_uv=False)
    return np.sort(s ** 2 / N)


def spectrum_summary(ev: np.ndarray, min_eigs: int = 10) -> Dict[str, float]:
    ev = np.asarray(ev, np.float64)
    ev = ev[ev > 0]
    if ev.size == 0:
        return {"num_evals": 0}
    lmax, tot = float(ev.max()), float(ev.sum())
    p = ev / tot
    rec = {"num_evals": int(ev.size), "lambda_max": lmax, "log_spectral_norm": float(np.log10(lmax)),
           "log_norm": float(np.log10(tot)), "stable_rank": tot / lmax,
           "entropy": float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else np.nan}
    if ev.size >= int(min_eigs):
        rec.update(powerlaw_alpha(ev))
        rec["alpha_weighted"] = rec["alpha"] * rec["log_spectral_norm"] if np.isfinite(rec["alpha"]) else np.nan
    return rec


def iter_weights(obj, include: str = "conv|linear"):
    """(name, type, weight ndarray) for modules (nn.Module) or 2-D+ tensors (state_dict)."""
    import torch
    pat = re.compile(include, re.I)
    if isinstance(obj, torch.nn.Module):
        for name, m in obj.named_modules():
            w = getattr(m, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim >= 2 and pat.search(type(m).__name__):
                yield name, type(m).__name__, w.detach().float().cpu().numpy()
        return
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    for k, w in sd.items():
        if hasattr(w, "ndim") and w.ndim >= 2 and k.endswith("weight"):
            typ = "conv" if w.ndim == 4 else "linear"
            if pat.search(typ):
                yield k[: -len(".weight")], typ, w.detach().float().cpu().numpy()


# ----------------------------------------------------------------------------- models
def _loader(spec: Optional[str], sys_path: List[str]):
    for p in reversed(sys_path or []):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not spec:
        import torch
        return lambda path: torch.load(path, map_location="cpu", weights_only=False)
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def collect_models(cfg: Dict[str, Any]) -> pd.DataFrame:
    rows = [dict(m, **(m.get("metrics") or {})) for m in (cfg.get("models") or [])]
    cc = cfg.get("csv_columns") or {}
    pats = cfg.get("models_csv") or []
    for pat in [pats] if isinstance(pats, str) else pats:
        files = sorted(glob.glob(pat))
        if not files:
            logger.warning("[WARN] skip models_csv %s: no files", pat)
        for f in files:
            df = pd.read_csv(f)
            nc, cc_ = cc.get("name", "run"), cc.get("checkpoint", "checkpoint")
            if cc_ not in df.columns:
                logger.warning("[WARN] skip %s: no %s column", f, cc_)
                continue
            grp = os.path.splitext(os.path.basename(f))[0]
            grp = re.sub(r"^leaderboard_", "", grp) if cc.get("group_from_file", True) else None
            for r in df.to_dict("records"):
                r = dict(r)
                r["name"] = f"{grp}/{r.get(nc, len(rows))}" if grp else str(r.get(nc, len(rows)))
                r["checkpoint"] = r[cc_]
                r.setdefault("group", grp)
                rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if cfg.get("max_models"):
        out = out.head(int(cfg["max_models"]))
    return out.drop(columns=["metrics"], errors="ignore")


def _layer_group(name: str, groups: Dict[str, str]) -> str:
    for g, pat in (groups or {}).items():
        if re.search(pat, name):
            return g
    return "other"


WW_COLS = ("alpha", "alpha_weighted", "log_norm", "log_spectral_norm", "stable_rank", "entropy", "D", "xmin",
           "num_pl_spikes", "num_evals", "lambda_max", "N", "M", "layer_type", "warning")


def _builtin_layers(model_obj, cfg: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for i, (name, typ, W) in enumerate(iter_weights(model_obj, cfg.get("include", "conv|linear"))):
        rows.append({"layer": name, "type": typ, "layer_index": i, "shape": "x".join(map(str, W.shape)),
                     **spectrum_summary(matrix_spectrum(W), int(cfg.get("min_eigs", 10)))})
    return pd.DataFrame(rows)


def _ww_layers(model_obj, cfg: Dict[str, Any]) -> pd.DataFrame:
    """weightwatcher details with the options used by weight_matrix_analysis."""
    import weightwatcher as ww
    watcher = ww.WeightWatcher(model=model_obj, log_level=logging.WARNING)
    d = watcher.analyze(model=model_obj, plot=False, savefig=False,
                        min_evals=int(cfg.get("ww_min_evals", cfg.get("min_eigs", 50))),
                        max_evals=int(cfg.get("ww_max_evals", 5000)),
                        randomize=bool(cfg.get("ww_randomize", False)), mp_fit=bool(cfg.get("ww_mp_fit", False)),
                        pool=bool(cfg.get("ww_pool", True)), layers=cfg.get("ww_layers", []))
    d = pd.DataFrame(d)
    pat = re.compile(cfg.get("include", "conv|linear"), re.I)
    types = {n: type(m).__name__ for n, m in model_obj.named_modules()}
    out = pd.DataFrame({"layer": d["longname"].astype(str), "layer_index": np.arange(len(d))})
    out["type"] = out["layer"].map(types).fillna(d.get("layer_type", pd.Series([""] * len(d))).astype(str))
    for c in WW_COLS:
        if c in d.columns:
            out[c] = d[c].to_numpy()
    return out[out["type"].astype(str).str.contains(pat)].reset_index(drop=True)


def model_layers(model_obj, cfg: Dict[str, Any]) -> pd.DataFrame:
    import torch
    backend = str(cfg.get("backend", "auto")).lower()
    if cfg.get("use_weightwatcher") and backend == "auto":     # older configs
        backend = "weightwatcher"
    df, used = None, "builtin"
    if backend in ("auto", "weightwatcher") and isinstance(model_obj, torch.nn.Module):
        try:
            df, used = _ww_layers(model_obj, cfg), "weightwatcher"
        except Exception as e:  # noqa: BLE001 - fall back to the built-in fit
            logger.warning("[WARN] weightwatcher failed (%r); using the built-in fit", e)
    elif backend == "weightwatcher":
        logger.warning("[WARN] loader returned %s, not an nn.Module; weightwatcher needs a module "
                       "(set loader); using the built-in fit", type(model_obj).__name__)
    if df is None:
        df = _builtin_layers(model_obj, cfg)
    if df.empty:
        return df
    df["layer_group"] = [_layer_group(n, cfg.get("layer_groups") or {}) for n in df["layer"]]
    df["backend"] = used
    return df


AGG = ("alpha", "alpha_weighted", "log_spectral_norm", "log_norm", "stable_rank", "entropy")


def aggregate(layers: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, Any] = {"n_layers": int(len(layers))}
    if "backend" in layers.columns and len(layers):
        out["backend"] = str(layers["backend"].iloc[0])
    for c in AGG:
        if c in layers.columns:
            v = layers[c].astype(float)
            out[f"{c}_median"], out[f"{c}_mean"] = float(v.median()), float(v.mean())
    if "layer_group" in layers.columns and "alpha" in layers.columns:
        for g, d in layers.groupby("layer_group"):
            out[f"alpha_median__{g}"] = float(d["alpha"].astype(float).median())
    return out


def correlations(models: pd.DataFrame, metrics: Optional[List[str]] = None, by: Optional[str] = None) -> pd.DataFrame:
    from scipy.stats import spearmanr
    aggs = [c for c in models.columns if any(c.startswith(a + "_") for a in AGG)]
    skip = set(aggs) | {"n_layers", "layer_index"}
    mets = metrics or [c for c in models.columns if c not in skip and pd.api.types.is_numeric_dtype(models[c])]
    rows = []
    groups = [("all", models)] + (list(models.groupby(by)) if by and by in models.columns else [])
    for gname, df in groups:
        for m in mets:
            if m not in df.columns:
                continue
            for a in aggs:
                x, y = df[a].astype(float), pd.to_numeric(df[m], errors="coerce")
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 5:
                    continue
                r = spearmanr(x[ok], y[ok])
                rows.append({"group": gname, "aggregate": a, "metric": m, "n": int(ok.sum()),
                             "spearman": float(r.correlation), "p": float(r.pvalue)})
    return pd.DataFrame(rows)


def run_checkpoint_spectra(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    sc = cfg.get("checkpoint_spectra", cfg)
    out_dir = sc["out_dir"]
    os.makedirs(os.path.join(out_dir, "per_model"), exist_ok=True)
    models = collect_models(sc)
    if models.empty:
        logger.warning("[WARN] no models; nothing to do")
        return {}
    load = _loader(sc.get("loader"), sc.get("sys_path") or [])
    lay_all, mod_rows = [], []
    for r in models.to_dict("records"):
        ck, name = str(r.get("checkpoint", "")), str(r["name"])
        if not ck or not os.path.exists(ck):
            logger.warning("[WARN] skip %s: missing checkpoint %s", name, ck)
            continue
        unit = "spectra__" + re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        path = os.path.join(out_dir, "per_model", unit + ".csv")
        fp = rs.fingerprint(unit, {k: sc.get(k) for k in ("include", "min_eigs", "layer_groups", "loader", "backend",
                                                   "ww_min_evals", "ww_max_evals", "ww_pool", "ww_randomize",
                                                   "ww_mp_fit", "ww_layers")},
                            rs.file_stamp(ck))
        mk = rs.read_marker(out_dir, unit)
        if mk and mk.get("fingerprint") == fp and os.path.exists(path):
            lay = pd.read_csv(path)
        else:
            try:
                lay = model_layers(load(ck), sc)
            except Exception as e:  # noqa: BLE001 - one bad checkpoint should not stop the table
                logger.warning("[WARN] skip %s: %r", name, e)
                rs.mark_failed(out_dir, unit, error=repr(e))
                continue
            rs.to_csv(lay, path, index=False)
            rs.mark_done(out_dir, unit, fp, rows=len(lay))
        lay_all.append(lay.assign(model=name, group=r.get("group")))
        mod_rows.append({**{k: v for k, v in r.items()}, **aggregate(lay)})
        logger.info("spectra %s: %d layers, median alpha %.2f", name, len(lay), mod_rows[-1].get("alpha_median", np.nan))
    if not mod_rows:
        return {}
    layers, mods = pd.concat(lay_all, ignore_index=True), pd.DataFrame(mod_rows)
    corr = correlations(mods, sc.get("metrics"), by="group")
    for nm, df in (("layers", layers), ("models", mods), ("correlations", corr)):
        rs.to_csv(df, os.path.join(out_dir, f"{nm}.csv"), index=False)
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump({k: v for k, v in sc.items() if k != "models"}, f, indent=1, default=str)
    return {"layers": layers, "models": mods, "correlations": corr}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-y", "--yaml", required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_checkpoint_spectra(read_yaml(a.yaml))


if __name__ == "__main__":
    main()
