"""Scoped Demsar ranking: Friedman / Nemenyi over an explicit set of conditions and models.

``demsar_rank.run_demsar`` globs ``**/`` under its root, so on a shared output root it pools every
dataset, every model ever run there and every ``upsample_*`` variant, and it labels conditions
from the wrong path level. This module reads the exact per-(condition, model) files instead::

    <variant_root>/<cond>/<model>/silhouette_stats_recomputed.<model>.<cond>.csv   (fallback silhouette_stats)
    <variant_root>/<cond>/<model>/intrinsic_dimension_summary.<model>.<cond>.csv

Metrics (blocks in brackets; models must be present in every block):

    silhouette_native   [condition]                     native lens only
    silhouette_lenses   [condition x lens]              native + projection lenses
    global_id           [condition x method x k]        lower is ranked better (as in demsar_rank)

Usage (family scope taken from a pooled synthesis manifest; one output folder per variant)::

    python -m reptaxonomy.summarize.demsar_scoped \
        --synthesis-manifest <out>/rep_taxonomy/synthesis_pooled/mados_pretrained/synthesis_manifest.json

or explicitly::

    python -m reptaxonomy.summarize.demsar_scoped --root <out>/rep_taxonomy \
        --conditions mados__train mados__val mados__test --models m1 m2 m3 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from reptaxonomy.summarize.demsar_rank import build_meta_ranking, normalize_block_columns, rank_analysis

logger = logging.getLogger(__name__)


def _read_csv(path) -> pd.DataFrame:
    """read_csv that skips empty / truncated files (an interrupted upstream write) with a warning."""
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        logging.getLogger(__name__).warning("demsar: skipping unreadable %s (%s)", path, exc)
        return pd.DataFrame()

METRICS = {  # name: (frame key, block columns, higher_is_better, projection filter)
    "silhouette_native": ("silhouette", ["dataset"], True, "native"),
    "silhouette_lenses": ("silhouette", ["dataset", "projection"], True, None),
    "global_id": ("global_id", ["dataset", "method", "k"], False, None),
}


def collect_scoped(root: Path, conditions: Sequence[str], models: Sequence[str]) -> Dict[str, pd.DataFrame]:
    sil, gid = [], []
    for c in conditions:
        for m in models:
            d = Path(root, c, m)
            for src in (d / f"silhouette_stats_recomputed.{m}.{c}.csv", d / f"silhouette_stats.{m}.{c}.csv"):
                df = _read_csv(src) if src.exists() else pd.DataFrame()
                col = "mean_sil" if "mean_sil" in df else ("silhouette" if "silhouette" in df else None)
                if col and "projection" in df:   # first readable file wins
                    t = df.groupby("projection", as_index=False)[col].mean().rename(columns={col: "score"})
                    sil.append(t.assign(dataset=c, model=m, source=str(src)))
                    break
            src = d / f"intrinsic_dimension_summary.{m}.{c}.csv"
            if src.exists():
                df = _read_csv(src)
                if {"method", "k", "global_id"}.issubset(df.columns):
                    df["global_id"] = pd.to_numeric(df["global_id"], errors="coerce")
                    t = df.groupby(["method", "k"], as_index=False)["global_id"].mean().rename(columns={"global_id": "score"})
                    gid.append(t.assign(dataset=c, model=m, source=str(src)))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return {"silhouette": cat(sil), "global_id": cat(gid)}


def _complete(df: pd.DataFrame, models: Sequence[str]) -> tuple[pd.DataFrame, List[str]]:
    """Complete block design for Friedman: drop blocks missing any model; if fewer than 2 blocks
    would remain, drop the models that are missing from blocks instead."""
    df = df[np.isfinite(df["score"].astype(float)) & df["model"].isin(models)]
    present = [m for m in models if m in set(df["model"])]
    per_block = df.groupby("block_id")["model"].nunique()
    full = per_block[per_block == len(present)].index
    if len(full) >= 2:
        return df[df["block_id"].isin(full)], [m for m in models if m not in present]
    blocks = df["block_id"].nunique()
    have = df.groupby("model")["block_id"].nunique()
    keep = [m for m in present if have.get(m, 0) == blocks]
    return df[df["model"].isin(keep)], [m for m in models if m not in keep]


def run_scoped_demsar(root: str | Path, conditions: Sequence[str], models: Sequence[str], out_dir: str | Path,
                      alpha: float = 0.05, metrics: Optional[Sequence[str]] = None) -> pd.DataFrame:
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = collect_scoped(root, conditions, models)
    summaries, notes = [], []
    for name in (metrics or METRICS):
        key, bcols, hib, proj = METRICS[name]
        df = frames[key]
        if df.empty:
            notes.append({"metric": name, "status": "no inputs"})
            continue
        if proj is not None:
            df = df[df["projection"].astype(str).str.lower() == proj]
        df = normalize_block_columns(df, bcols)
        df, dropped = _complete(df, models)
        n_blocks, n_models = df["block_id"].nunique(), df["model"].nunique()
        note = {"metric": name, "n_blocks": n_blocks, "n_models": n_models, "dropped_models": ";".join(dropped)}
        try:
            s = rank_analysis(df[["block_id", "model", "score"]], name, hib, alpha, out)
            s.update({"n_conditions": int(df["dataset"].nunique()), "dropped_models": note["dropped_models"],
                      "underpowered": bool(n_blocks < 5)})
            summaries.append(s)
            note["status"] = "ok" + (" (underpowered: < 5 blocks)" if n_blocks < 5 else "")
        except Exception as exc:  # too few blocks / models
            note["status"] = f"skipped: {exc}"
            logger.warning("[demsar_scoped] %s skipped: %s", name, exc)
        notes.append(note)
    summ = pd.DataFrame(summaries)
    summ.to_csv(out / "metric_analysis_summary.csv", index=False)
    pd.DataFrame(notes).to_csv(out / "metric_notes.csv", index=False)
    meta = [x for x in summaries if x["metric_name"] != "silhouette_native"]  # native is a subset of lenses
    if meta:
        build_meta_ranking(meta, out)
    (out / "scope.json").write_text(json.dumps({"root": str(root), "conditions": list(conditions),
                                                "models": list(models), "alpha": alpha}, indent=1))
    logger.info("[demsar_scoped] %d metrics -> %s", len(summaries), out)
    return summ


def variant_roots(manifest: Path) -> Dict[str, Path]:
    """Variant -> root. Paths recorded in the manifest are used when they exist on this machine;
    otherwise they are re-derived from the manifest location (<primary>/synthesis_pooled/<tag>/)."""
    man = json.loads(manifest.read_text())
    cfg = man.get("config", {}) or {}
    variants = cfg.get("variants") or {}
    primary = cfg.get("primary_variant") or (next(iter(variants)) if variants else "primary")
    proot = manifest.resolve().parent.parent.parent
    out = {}
    for m, p in (variants.items() or [(primary, str(proot))]):
        out[m] = Path(p) if Path(p).exists() else (proot if m == primary else proot / f"upsample_{m}")
    return out or {primary: proot}


def main() -> None:
    ap = argparse.ArgumentParser(description="Demsar ranking restricted to explicit conditions / models")
    ap.add_argument("--synthesis-manifest", help="synthesis_manifest.json of a (pooled) synthesis: conditions, "
                                                 "models and variant roots are read from it")
    ap.add_argument("--variants", nargs="*", default=None, help="variant names (default: all in the manifest)")
    ap.add_argument("--root", help="variant root (e.g. <out>/rep_taxonomy) when no manifest is given")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", help="output folder (default: <manifest dir>/demsar/<variant>)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--metrics", nargs="*", choices=list(METRICS))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.synthesis_manifest:
        mp = Path(a.synthesis_manifest)
        man = json.loads(mp.read_text())
        conds = a.conditions or list(man["datasets"])
        models = a.models or list(man["models"])
        roots = variant_roots(mp)
        for v in (a.variants or list(roots)):
            if v not in roots:
                raise SystemExit(f"unknown variant {v!r}; manifest has {sorted(roots)}")
            out = Path(a.out, v) if a.out else mp.parent / "demsar" / v
            run_scoped_demsar(roots[v], conds, models, out, a.alpha, a.metrics)
    else:
        if not (a.root and a.conditions and a.models and a.out):
            raise SystemExit("give --synthesis-manifest, or --root --conditions --models --out")
        run_scoped_demsar(a.root, a.conditions, a.models, a.out, a.alpha, a.metrics)


if __name__ == "__main__":
    main()
