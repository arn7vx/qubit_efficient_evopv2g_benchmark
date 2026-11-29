"""Select calibrated classical-relaxation configurations with the PCE selection rule.

Input : results/cr_calibrate.csv (from `revision_experiments.py cr_calibrate`)
Output: results/cr_selected.json, one configuration per (N, controller)

Rule, applied separately for every (N, controller):
  1. keep the configurations with the largest number of seeds that found a feasible route
  2. rank the median ratio (Q) and the median absolute deviation across seeds (T, smaller is better)
  3. choose the configuration with the highest 0.75 Q + 0.25 T, with deterministic tie-breaking
"""
import os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "results", "cr_calibrate.csv"))
d["ratio"] = d.std_ratio   # selection uses the independent decoder, as for PCE
keys = ["alpha", "beta", "gamma", "shape", "init_scale"]
SHAPE_ORDER = {"balanced": 0, "repeat_heavy": 1, "battery_heavy": 2, "station_heavy": 3}
sel = {}
for (N, ctrl), g in d.groupby(["N", "ctrl"]):
    # summarise the five calibration seeds of every configuration
    rows = []
    for cfg, h in g.groupby(keys):
        r = h.ratio.dropna()
        med = r.median() if len(r) else np.nan
        mad = (r - med).abs().median() if len(r) else np.nan
        rows.append(dict(zip(keys, cfg), feas=int(h.std_feasible_found.sum()), med=med, mad=mad, fdf=h.std_fdf.median()))
    t = pd.DataFrame(rows)
    # feasibility gate
    t = t[t.feas == t.feas.max()].copy()
    # percentile ranks and the selection score
    t["Q"] = t.med.rank(pct=True, method="average"); t["T"] = (-t.mad).rank(pct=True, method="average")
    t["score"] = 0.75 * t.Q + 0.25 * t["T"]
    t["shape_ord"] = t["shape"].map(SHAPE_ORDER)
    # deterministic tie-breaking
    t = t.sort_values(["score", "med", "mad", "fdf", "gamma", "alpha", "beta", "shape_ord"],
                      ascending=[False, False, True, False, True, True, True, True])
    best = t.iloc[0]
    sel[f"{int(N)}_{ctrl}"] = {k: (best[k] if k == "shape" else float(best[k])) for k in keys} | {
        "dev_median": float(best.med), "feasible_seeds": int(best.feas)}
json.dump(sel, open(os.path.join(HERE, "results", "cr_selected.json"), "w"), indent=1)
print(pd.DataFrame(sel).T)
