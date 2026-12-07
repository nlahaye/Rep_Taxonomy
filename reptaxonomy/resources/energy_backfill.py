"""
Estimated energy for run_ledger records that were not metered (CodeCarbon missing at run time).

Measured records are never changed. For each unmetered record (measured false or energy_kwh 0, returncode 0):
  energy_kwh = wall_h * P_arm / 1000 * duty
  P_arm      mean power (W) of the same arm's metered records of --power-stage (default inference: the bench
             runs, whole budget), else of every metered record of the arm, else --watts
  duty       --duty (default 1.0; training at full GPU load is close to the bench)
The record gets energy_estimate = {watts, duty, basis, wall_h}, carbon (when --carbon-intensity) and water are
recomputed, and the original is kept as <record>.json.orig. run_ledger summary reports energy_estimated per row.
Rerun safe: records already estimated are re-estimated from the original.

  PYTHONPATH={rt} python -m reptaxonomy.resources.energy_backfill --ledger {sw}/resources/ledger [--apply]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

from reptaxonomy.resources.run_ledger import EWIF_RANGE, water_litres


def _metered(r: dict) -> bool:
    return bool(r.get("measured")) and float(r.get("energy_kwh") or 0) > 0 and not r.get("energy_estimate")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--power-stage", default="inference")
    ap.add_argument("--watts", type=float, default=None, help="fallback mean power (W) when an arm has no metered run")
    ap.add_argument("--duty", type=float, default=1.0)
    ap.add_argument("--stages", default="train", help="comma list of stages to backfill")
    ap.add_argument("--carbon-intensity", type=float, default=None, help="g CO2e / kWh")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    recs = {}
    for p in sorted(glob.glob(os.path.join(a.ledger, "*.json"))):
        src = p + ".orig" if os.path.exists(p + ".orig") else p
        recs[p] = json.load(open(src))
    power: dict[str, dict[str, float]] = {}
    for r in recs.values():
        if "arm" in r and _metered(r) and r.get("wall_s"):
            w = float(r["energy_kwh"]) * 3.6e6 / float(r["wall_s"])
            power.setdefault(r["arm"], {}).setdefault(r["stage"], []).append(w)
    stages = {s for s in a.stages.split(",") if s}
    n = 0
    for p, r in recs.items():
        if "arm" not in r or r.get("stage") not in stages or r.get("returncode") != 0 or _metered(r):
            continue
        pa = power.get(r["arm"], {})
        if a.power_stage in pa:
            watts, basis = sum(pa[a.power_stage]) / len(pa[a.power_stage]), f"{r['arm']}.{a.power_stage} metered"
        elif pa:
            allw = [w for v in pa.values() for w in v]
            watts, basis = sum(allw) / len(allw), f"{r['arm']} metered (all stages)"
        elif a.watts:
            watts, basis = a.watts, "--watts"
        else:
            print(f"  skip {os.path.basename(p)}: no metered run of {r['arm']} and no --watts")
            continue
        wall_h = float(r["wall_s"]) / 3600
        kwh = wall_h * watts / 1000 * a.duty
        new = dict(r, energy_kwh=kwh, energy_estimate={"watts": watts, "duty": a.duty, "basis": basis,
                                                      "wall_h": wall_h})
        wa = r.get("water") or {}
        wue, pue, ewif = wa.get("wue_site_l_per_kwh", 0.0), wa.get("pue", 1.0), wa.get("ewif_l_per_kwh", 3.14)
        new["water"] = dict(wa, litres=water_litres(kwh, wue, pue, ewif),
                            litres_low=water_litres(kwh, wue, pue, EWIF_RANGE[0]),
                            litres_high=water_litres(kwh, wue, pue, EWIF_RANGE[1]))
        ci = a.carbon_intensity or r.get("carbon_intensity_g_per_kwh")
        if ci:
            new["carbon_intensity_g_per_kwh"], new["co2e_kg_pinned"] = ci, kwh * ci / 1000
        print(f"  {os.path.basename(p)}: {wall_h:.2f} h x {watts:.0f} W x {a.duty:g} = {kwh:.2f} kWh ({basis})")
        n += 1
        if a.apply:
            if not os.path.exists(p + ".orig"):
                shutil.copy2(p, p + ".orig")
            with open(p + ".tmp", "w") as fh:
                json.dump(new, fh, indent=1, default=str)
            os.replace(p + ".tmp", p)
    print(f"{n} records {'estimated' if a.apply else 'to estimate (dry run)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
