"""
Representation and cluster-assignment collapse diagnostics.

Separates the two failure modes of a self-supervised encoder + clustering head:
  encoder collapse   embeddings concentrate on a few directions (or a point): low effective rank, near-zero
                     per-dimension spread, random pairs nearly parallel
  head collapse      embeddings are spread, but the clustering head uses only a handful of its classes
                     (or one): low assignment perplexity / high top-class share
Healthy views are reported for reference (run every view, so the thresholds are read against the other encoders).

Inputs (any mix)
  --bundle  paired-views bundle (.npz): view__<name> (n, d) embeddings, labels__<name> (n,) assignments
  --npz-dir name=DIR   per-scene .npz files with `embed` (n, d), optional `parent` (n,) and `maxprob` (n,)
                       (e.g. SIT-FUSE embed_views exports); several DIRs per name are concatenated
Per view: n, dim, effective rank (exp of the spectral entropy of the covariance), components for 90 % of the
variance, participation ratio,
top-1 eigenvalue share, median / min per-dimension std, share of dimensions with std < --dead-std, mean |cos|
of random pairs (raw and centred), number of distinct assignments, assignment perplexity, top-class share,
mean max-probability and its finite share. Verdict (see verdict()): ENCODER_COLLAPSE relative to the --reference
view (default pca: the spread of the inputs themselves), HEAD_NAN, HEAD_COLLAPSE, OK.

  python -m reptaxonomy.intercompare.collapse --bundle bundle_viirs.npz --out collapse.csv
  python -m reptaxonomy.intercompare.collapse --npz-dir byol=embeds/byol_snpp --npz-dir mae=embeds/mae_snpp --out c.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def embedding_stats(X: np.ndarray, rng: np.random.Generator, max_rows: int = 50000, n_pairs: int = 20000,
                    dead_std: float = 1e-4) -> dict:
    X = np.asarray(X, np.float64)
    X = X[np.isfinite(X).all(1)]
    if len(X) > max_rows:
        X = X[rng.choice(len(X), max_rows, replace=False)]
    n, d = X.shape
    if n < 3:
        return {"n": n, "dim": d}
    sd = X.std(0)
    Xc = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(Xc.T @ Xc / (n - 1)), 0, None)[::-1]
    tot = ev.sum()
    if tot <= 0:
        er = pr = 0.0
        top1, n90 = 1.0, 0
    else:
        p = ev / tot
        p = p[p > 0]
        er = float(np.exp(-(p * np.log(p)).sum()))
        pr = float(tot ** 2 / (ev ** 2).sum())
        top1 = float(ev[0] / tot)
        n90 = int(np.searchsorted(np.cumsum(ev) / tot, 0.9) + 1)
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    keep = i != j

    def _cos(A):
        a, b = A[i[keep]], A[j[keep]]
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        ok = den > 0
        return float(np.mean(np.abs((a[ok] * b[ok]).sum(1) / den[ok]))) if ok.any() else np.nan

    return {"n": n, "dim": d, "effective_rank": er, "participation_ratio": pr, "top1_var_share": top1,
            "n_comp_90": n90,
            "median_dim_std": float(np.median(sd)), "min_dim_std": float(sd.min()),
            "dead_dim_frac": float((sd < dead_std).mean()), "mean_abs_cos": _cos(X), "mean_abs_cos_centred": _cos(Xc)}


def label_stats(y: np.ndarray, maxprob: np.ndarray | None = None) -> dict:
    y = np.asarray(y)
    y = y[y >= 0]
    if y.size == 0:
        return {}
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    out = {"n_labels_used": int(c.size), "label_perplexity": float(np.exp(-(p * np.log(p)).sum())),
           "top_label_share": float(p.max())}
    if maxprob is not None and np.size(maxprob):
        fin = np.isfinite(maxprob)
        out["maxprob_finite_frac"] = float(fin.mean())
        if fin.any():
            out["mean_maxprob"] = float(np.mean(maxprob[fin]))
    return out


def verdict(r: dict, er_min: float, perp_min: float, ref_er: float | None = None, er_ratio: float = 0.5) -> str:
    """ENCODER_COLLAPSE: effective rank below er_ratio x the reference view's (the spread of the inputs, e.g. PCA;
    low-dimensional inputs such as 5-band Rrs give every healthy encoder an effective rank of ~2-3), or below
    er_min without a reference, or centred |cos| > 0.9. HEAD_NAN: assignment probabilities are not finite (argmax
    of NaN returns one class). HEAD_COLLAPSE: assignment perplexity < perp_min."""
    floor = er_ratio * ref_er if ref_er else er_min
    if r.get("effective_rank", np.inf) < floor or r.get("mean_abs_cos_centred", 0) > 0.9:
        return "ENCODER_COLLAPSE"
    if r.get("maxprob_finite_frac", 1.0) < 0.5:
        return "HEAD_NAN"
    if r.get("label_perplexity", np.inf) < perp_min:
        return "HEAD_COLLAPSE"
    return "OK"


def _load_dirs(dirs: list[str], max_files: int, rng) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.npz")) if not f.endswith(".tmp.npz"))
    if max_files and len(files) > max_files:
        files = [files[k] for k in sorted(rng.choice(len(files), max_files, replace=False))]
    E, L, M = [], [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        if "embed" not in z:
            continue
        E.append(z["embed"].astype(np.float32))
        L.append(z["parent"] if "parent" in z else np.full(len(z["embed"]), -1))
        if "maxprob" in z:                       # files without maxprob do not count as non-finite
            M.append(z["maxprob"])
    if not E:
        raise FileNotFoundError(f"no .npz with 'embed' in {dirs}")
    return np.concatenate(E), np.concatenate(L), (np.concatenate(M) if M else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", action="append", default=[])
    ap.add_argument("--npz-dir", action="append", default=[], help="name=DIR (repeatable; same name concatenates)")
    ap.add_argument("--views", default="", help="comma list of views to keep (default: all)")
    ap.add_argument("--max-files", type=int, default=60, help="scene files sampled per --npz-dir view")
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--dead-std", type=float, default=1e-4)
    ap.add_argument("--er-min", type=float, default=2.0, help="effective rank below which the encoder collapsed")
    ap.add_argument("--reference", default="pca", help="view whose effective rank sets the encoder-collapse floor")
    ap.add_argument("--er-ratio", type=float, default=0.5, help="collapse when effective rank < ratio x reference")
    ap.add_argument("--perp-min", type=float, default=2.0, help="assignment perplexity below which the head collapsed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    keep = {v for v in a.views.split(",") if v}
    rows = []
    for b in a.bundle:
        z = np.load(b, allow_pickle=True)
        for k in z.files:
            if not k.startswith("view__"):
                continue
            name = k[len("view__"):]
            if keep and name not in keep:
                continue
            r = {"view": name, "source": b, **embedding_stats(z[k], rng, a.max_rows, dead_std=a.dead_std)}
            if f"labels__{name}" in z.files:
                r.update(label_stats(z[f"labels__{name}"]))
            rows.append(r)
    groups: dict[str, list[str]] = {}
    for kv in a.npz_dir:
        n, d = kv.split("=", 1)
        if not keep or n in keep:
            groups.setdefault(n, []).append(d)
    for n, dirs in groups.items():
        try:
            E, L, M = _load_dirs(dirs, a.max_files, rng)
        except FileNotFoundError as e:
            print(f"warning: {e}; skipped")
            continue
        rows.append({"view": n, "source": ";".join(dirs), **embedding_stats(E, rng, a.max_rows, dead_std=a.dead_std),
                     **label_stats(L, M)})
    if not rows:
        raise SystemExit("no views found")
    ref = next((r.get("effective_rank") for r in rows if r["view"] == a.reference), None)
    if ref is None:
        print(f"warning: reference view {a.reference!r} not found; absolute --er-min {a.er_min} used")
    for r in rows:
        r["reference_er"] = ref
        r["verdict"] = verdict(r, a.er_min, a.perp_min, ref, a.er_ratio)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump({"er_min": a.er_min, "reference": a.reference, "reference_er": ref, "er_ratio": a.er_ratio, "perp_min": a.perp_min, "dead_std": a.dead_std, "seed": a.seed}, fh)
    cols = [c for c in ["view", "n", "dim", "effective_rank", "n_comp_90", "top1_var_share", "dead_dim_frac", "mean_abs_cos_centred",
                        "n_labels_used", "label_perplexity", "top_label_share", "mean_maxprob", "maxprob_finite_frac",
                        "verdict"] if c in df]
    print(df[cols].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
