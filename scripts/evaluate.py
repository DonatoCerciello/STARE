"""Summarise the runs in --runs into the quantities of the paper.

    python scripts/evaluate.py --runs runs                       # rel and relMAE per head (mean over seeds)
    python scripts/evaluate.py --runs runs --pair stare one        # D(STARE, One-topic) with a sensor-block bootstrap

rel(X) = 100 (MSE(X) / MSE(E) - 1) with the MSE computed per seed and then averaged over seeds; informed
windows on XTraffic and on the semi-synthetic data, all windows on Time-MMD. D(X, Y) = 100 [MSE(X) - MSE(Y)] /
MSE(E) in points, with a 95 % bootstrap interval that resamples sensors (2,000 resamples) and averages over seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(runs: Path) -> pd.DataFrame:
    R = [json.loads(p.read_text()) for p in sorted((runs / "runs").glob("*.json"))]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("history", "robustness")} for r in R])
    df["group"] = [k.rsplit("_s", 1)[0] for k in df.key]
    return df


def table(df: pd.DataFrame) -> pd.DataFrame:
    traffic_or_synth = df.dataset.str.contains("xtraffic|@")
    df = df.assign(mse=np.where(traffic_or_synth, df.test_mse_inf, df.test_mse),
                   mseE=np.where(traffic_or_synth, df.test_mse_inf_E, df.test_mse_E))
    g = df.groupby("group")
    T = pd.DataFrame(dict(seeds=g.size(), rel=100 * (g.mse.mean() / g.mseE.mean() - 1),
                          rel_sd=g.apply(lambda d: (100 * (d.mse / d.mseE - 1)).std(), include_groups=False),
                          rel_mae=100 * (g.test_mae_inf.mean() / g.test_mae_inf_E.mean() - 1)))
    return T.round(3)


def per_sensor(npz: Path):
    z = np.load(npz)
    e, eb = ((z["pred"] - z["true"]) ** 2).mean(1), ((z["base"] - z["true"]) ** 2).mean(1)
    m = z["inf"]
    S = pd.DataFrame(dict(s=z["s"][m], e=e[m], eb=eb[m])).groupby("s").agg(["sum", "count"])
    return S[("e", "sum")].values, S[("eb", "sum")].values, S[("e", "count")].values


def pair(runs: Path, df: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0):
    """D(a, b) on informed windows, sensor-block bootstrap; a and b are run groups differing only by the head."""
    ka = sorted(df[df.group == a].key)
    kb = sorted(df[df.group == b].key)
    assert len(ka) == len(kb) and ka, "the two groups must have the same seeds"
    rng = np.random.default_rng(seed)
    A = [per_sensor(runs / "preds" / f"{k}.npz") for k in ka]
    B = [per_sensor(runs / "preds" / f"{k}.npz") for k in kb]
    n_s = len(A[0][0])
    d = lambda idx: np.mean([100 * (xa[0][idx].sum() - xb[0][idx].sum()) / xa[1][idx].sum() for xa, xb in zip(A, B)])
    point = d(np.arange(n_s))
    boots = [d(rng.integers(0, n_s, n_s)) for _ in range(n_boot)]
    return point, np.quantile(boots, 0.025), np.quantile(boots, 0.975)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--pair", nargs=2, metavar=("GROUP_A", "GROUP_B"))
    a = ap.parse_args()
    runs = Path(a.runs)
    df = load(runs)
    if a.pair:
        p, lo, hi = pair(runs, df, *a.pair)
        print(f"D({a.pair[0]}, {a.pair[1]}) = {p:+.2f} [{lo:+.2f}, {hi:+.2f}] points of MSE(E)")
    else:
        pd.set_option("display.width", 200)
        print(table(df).to_string())
