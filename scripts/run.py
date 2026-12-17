"""Train and evaluate one configuration (one dataset, head, seed).

    # XTraffic 2023, STARE at the selected configuration (gamma 0, persistence 15 min = 3 steps, w = 0.3)
    python scripts/run.py --dataset xtraffic --year 2023 --head stare --seed 2021
    # a control: calendar placebo, One-topic, Position-2, Identity topics, ...
    python scripts/run.py --dataset xtraffic --year 2023 --head stare --arm calendar --seed 2021
    python scripts/run.py --dataset xtraffic --year 2023 --head one --seed 2021
    # neighbour-aware stage 1 (E-nb) and STARE on top of it
    python scripts/run.py --dataset xtraffic --year 2023 --head stare --neighbours --seed 2021
    # Time-MMD and the semi-synthetic benchmark (variants <base>@<rate><amp>d<rho>, e.g. Energy@r26a10d3)
    python scripts/run.py --dataset Energy --head stare --gamma 0.001 --w 0.01 --seed 2021

"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stare import train as T  # noqa: E402

FIXED = {"one": "one", "position": "position", "identity": "identity", "event_position": "event_position",
         "event": "event"}


def weekly_data(name, work):
    from stare.text import encode
    from stare.weekly import WeeklyData
    D = WeeklyData(work / "timemmd", name, work / "semisynthetic")
    key = hashlib.sha1("\n".join(D.texts.hash).encode()).hexdigest()[:16]
    cache = work / "emb" / f"{name}_{key}.npy"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, encode(D.texts.text.tolist()))
    D.attach_text(np.load(cache), pd.read_csv(work / "llm_signs" / f"weekly_{D.base}.csv"))
    return D


def traffic_data(a, work):
    from stare.xtraffic import XTrafficData
    prep = work / f"xtraffic_{a.year}"
    return XTrafficData(prep, work / "llm_signs" / f"xtraffic_events_{a.year}.csv",
                        sensors_from=work / "xtraffic_2023", neighbours_k=2 if a.neighbours else 0,
                        paraphrases=a.paraphrase)


def robustness(task, E, head, draws=10, seed=0):
    """Inference-time perturbations of a topic head (Fig. 4): facts dropped, LLM signs flipped, constant sign, no LLM
    filter, reports delayed. The head is linear in the facts: p(o) = sum_f s_f q_f A."""
    q, A = head.cached()
    s0 = head.s.cpu().numpy()
    rng = np.random.default_rng(seed)
    traffic = isinstance(task, T.TrafficTask)
    unit = task.data.txt_event if traffic else np.arange(len(s0))          # flips per event type / per text
    inf = task.informed("test")
    W = {k: (v[inf] if isinstance(v, np.ndarray) else v) for k, v in task.W["test"].items()}   # informed windows only

    def text_ids(Wx):
        return np.concatenate([task.batch("test", np.arange(i, min(i + 4096, len(Wx["o"]))), W=Wx)[3]["fi"].cpu().numpy()
                               for i in range(0, len(Wx["o"]), 4096)])
    _, B, Y = T.predict(task, E, None, W=W)
    fi = text_ids(W)
    mseE = ((B - Y) ** 2).mean()

    def rel(s, keep=None, fi_=fi):
        P = (q * s[:, None]) @ A
        m = (fi_ >= 0) if keep is None else (fi_ >= 0) & keep
        p = np.einsum("nf,nfh->nh", m.astype(np.float32), P[np.maximum(fi_, 0)])
        return 100 * (((B + p - Y) ** 2).mean() / mseE - 1)
    out = {"none": rel(s0)}
    for th in (0.25, 0.5, 0.75, 1.0):
        out[f"drop_{th}"] = float(np.mean([rel(s0, rng.random(fi.shape) >= th) for _ in range(draws)]))
    for th in (0.1, 0.25, 0.5):
        vals = []
        for _ in range(draws):
            flip = rng.random(unit.max() + 1) < th
            vals.append(rel(np.where(flip[np.maximum(unit, 0)] & (s0 != 0), -s0, s0)))
        out[f"flip_{th}"] = float(np.mean(vals))
    out["constant_sign"] = rel(np.where(s0 != 0, -1.0, 0.0))
    out["no_llm_filter"] = rel(-np.ones_like(s0))
    for d in ((1, 3, 6, 24) if traffic else (24,)):
        Wd = task.windows_shifted("test", d)
        Wd = {k: (v[inf] if isinstance(v, np.ndarray) else v) for k, v in Wd.items()}
        out[f"delay_{d}"] = rel(s0, fi_=text_ids(Wd))
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="xtraffic | Energy | Public_Health | <base>@<rate><amp>d<rho>")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--head", default="stare")
    ap.add_argument("--arm", default="C", choices=("C", "calendar"))
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--persistence", type=int, default=3, help="XTraffic, in 5-min steps (3 = 15 min)")
    ap.add_argument("--w", type=float, default=0.3, help="prior weight of stage 1")
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument("--neighbours", action="store_true", help="XTraffic: neighbour-aware stage 1 (E-nb)")
    ap.add_argument("--paraphrase", action="store_true", help="XTraffic: paraphrased fact texts")
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--out", default=str(ROOT / "runs"))
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    traffic = a.dataset == "xtraffic"
    if traffic:
        cfg, data = T.TRAFFIC, traffic_data(a, work)
        task = T.TrafficTask(data, a.persistence, a.arm, a.neighbours)
        name = f"xtraffic{a.year}" + ("_nb" if a.neighbours else "")
    else:
        cfg, data = T.WEEKLY, weekly_data(a.dataset, work)
        task = T.WeeklyTask(data, a.arm)
        name = a.dataset
    # one stage 1 per dataset, w and seed (on the semi-synthetic data it does not depend on rho)
    s1 = re.sub(r"d\d$", "", name)
    ck = out / "stage1" / f"{s1}_w{a.w:g}_s{a.seed}.pt"
    if ck.exists():
        E = T.Stage1(task.L, task.H, a.w, traffic, 8 if a.neighbours else 0).to(cfg.device)
        E.load_state_dict(torch.load(ck, map_location=cfg.device, weights_only=True))
        print("stage 1 loaded from", ck, flush=True)
    else:
        E = T.train_stage1(task, a.w, a.seed, cfg, bias=traffic)
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save(E.state_dict(), ck)
    head = None
    if a.head != "E":
        kind = "fixed" if a.head in FIXED else a.head
        head = T.make_head(kind, task, a.seed, a.gamma, a.w, FIXED.get(a.head))
        head = T.train_stage2(task, E, head, a.seed, cfg)
    key = f"{name}_{a.head}_{a.arm}_g{a.gamma:g}_w{a.w:g}" + (f"_p{a.persistence}" if traffic else "") + \
          ("_para" if a.paraphrase else "") + f"_s{a.seed}"
    info = dict(vars(a), key=key)
    arrays = {}
    for split in ("val", "test"):
        P, B, Y = T.predict(task, E, head, split)
        inf = task.informed(split)
        info[f"{split}_mse"], info[f"{split}_mse_inf"] = float(((P - Y) ** 2).mean()), float(((P - Y) ** 2)[inf].mean())
        info[f"{split}_mse_E"], info[f"{split}_mse_inf_E"] = float(((B - Y) ** 2).mean()), float(((B - Y) ** 2)[inf].mean())
        info[f"{split}_mae_inf"], info[f"{split}_mae_inf_E"] = float(np.abs(P - Y)[inf].mean()), float(np.abs(B - Y)[inf].mean())
        if split == "test":
            W = task.W["test"]
            arrays = dict(pred=P, base=B, true=Y, s=W["s"], o=W["o"], inf=inf)
    info["rel_test_inf"] = 100 * (info["test_mse_inf"] / info["test_mse_inf_E"] - 1)
    info["rel_test_all"] = 100 * (info["test_mse"] / info["test_mse_E"] - 1)
    if head is not None and hasattr(head, "cached"):
        info["robustness"] = robustness(task, E, head)
        arrays["q"], arrays["A"] = head.cached()
    if head is not None:
        info["history"] = head.history
    T.save_run(out, key, info, arrays)
    print(json.dumps({k: v for k, v in info.items() if k not in ("history", "robustness")}, indent=1))


if __name__ == "__main__":
    main()
