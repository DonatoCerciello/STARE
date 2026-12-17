"""Validation selection: for every dataset and head, the configuration with the lowest validation MSE
averaged over the seeds, among the runs in --runs.

    # stage 1: run the E head at every prior weight, then select w
    for w in 0.01 0.1 0.3; do for s in 2021 2022 2023; do
        python scripts/run.py --dataset Energy --head E --w $w --seed $s; done; done
    python scripts/select_config.py --runs runs --over w
    # stage 2: run the head at every gamma (and, on XTraffic, persistence 3, 6, 12) with the selected w
    python scripts/select_config.py --runs runs --over gamma persistence
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", default="runs")
ap.add_argument("--over", nargs="+", default=["gamma"], help="hyperparameters to select (w, gamma, persistence)")
a = ap.parse_args()
R = pd.DataFrame([{k: v for k, v in json.loads(p.read_text()).items() if k not in ("history", "robustness")}
                  for p in Path(a.runs, "runs").glob("*.json")])
fixed = [c for c in ("dataset", "year", "head", "arm", "neighbours", "paraphrase", "w", "gamma", "persistence")
         if c in R and c not in a.over]
G = R.groupby(fixed + a.over, dropna=False).agg(val_mse=("val_mse", "mean"), seeds=("seed", "nunique")).reset_index()
best = G.loc[G.groupby(fixed, dropna=False).val_mse.idxmin()]
pd.set_option("display.width", 200)
print(best.to_string(index=False))
