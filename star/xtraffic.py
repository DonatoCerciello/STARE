"""XTraffic, District 4: 200 freeway speed sensors and CHP incident reports.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DISTRICT, MAX_MI, N_SENS = 4, 2.0, 200
L, H, WEEK, N_WEEKS = 24, 12, 2016, 4                       # 5-min steps; prior = same time, previous 4 weeks
STRIDE = {"train": 6, "val": 3, "test": 3}
FMAX, INFORMED_AGE = 16, 12                                 # facts per window; informed = known < 12 steps (60 min)
DIST_BINS = [(0.0, 0.5, "within 0.5 mile"), (0.5, 1.0, "0.5 to 1 mile"), (1.0, 2.0, "1 to 2 miles")]
POS_TXT = {"downstream": "downstream of the sensor (ahead, in the direction of travel)",
           "upstream": "upstream of the sensor (behind it, before traffic reaches the sensor)"}
ABBR = [("Trfc", "Traffic"), ("Unkn Inj", "unknown injuries"), ("No Inj", "no injuries"), ("Minor Inj", "minor injuries"),
        ("Major Inj", "major injuries"), ("1141 Enrt", "ambulance en route"), ("1141Enrt", "ambulance en route"),
        ("Inc", "incident"), ("Req ", "request "), ("Veh", "vehicle"), ("SIG Alert", "SigAlert (major lane blockage)"),
        ("CT ", "Caltrans "), ("FSP", "Freeway Service Patrol")]


# ---------------------------------------------------------------------------------------------- text rendering
def label_text(desc: str) -> str:
    """'1183-Trfc Collision-Unkn Inj' -> 'Trfc Collision-Unkn Inj' (the numeric CHP code is dropped)."""
    head, _, tail = desc.partition("-")
    is_code = tail and " " not in head.strip() and (any(ch.isdigit() for ch in head) or head.isupper())
    return tail.strip() if is_code else desc.strip()


def plain(label: str) -> str:
    for a, b in ABBR:
        label = re.sub(rf"(?<![A-Za-z]){re.escape(a.strip())}(?![A-Za-z])", b.strip(), label)
    return label.replace("-", ", ")


def canonical(desc: str, pos: str, dist: float) -> str:
    band = next(lbl for lo, hi, lbl in DIST_BINS if lo <= dist <= hi)
    return f"CHP incident report: {plain(label_text(desc))}, {band} {POS_TXT[pos]}."


def event_text(desc: str) -> str:
    """Event only (no position, no distance): the text the LLM signs."""
    return f"CHP incident report on a California freeway: {plain(label_text(desc))}."


# ---------------------------------------------------------------------------------------------- preparation
def prepare(raw: Path, year: int, out: Path) -> None:
    """Raw XTraffic -> out/: series.npy (sensors x steps, speed), sensors.csv, facts.csv.gz, texts.csv, events.csv,
    info.json (split steps), norm_stats.json (train mean and std of every sensor)."""
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, step = pd.Timestamp(year, 1, 1), pd.Timedelta(minutes=5)
    split = dict(train=(f"{year}-01-01", f"{year}-08-01"), val=(f"{year}-08-01", f"{year}-10-01"),
                 test=(f"{year}-10-01", f"{year + 1}-01-01"))
    step_of = lambda ts: ((pd.to_datetime(ts) - t0) / step).astype(int)
    meta = pd.read_csv(raw / "sensor_meta_feature.csv", sep="\t")
    node = np.load(raw / "node_order.npy")
    meta["node"] = meta.station_id.map(pd.Series(np.arange(len(node)), index=node))
    ml = meta[(meta.Type == "Mainline") & (meta.District == DISTRICT)].copy()
    inc = pd.read_csv(raw / f"incidents_y{year}.csv", sep="\t", low_memory=False)
    inc = inc.dropna(subset=["Abs PM", "Freeway_direction", "DESCRIPTION", "dt"]).drop_duplicates("incident_id")
    inc["t"] = pd.to_datetime(inc.dt, format="%m/%d/%Y %H:%M:%S")
    inc = inc[(inc.t >= t0) & (inc.t < t0 + pd.DateOffset(years=1))]
    recs = []
    for (fwy, d), g in ml.groupby(["Fwy", "Direction"]):
        I = inc[(inc.Fwy == fwy) & (inc.Freeway_direction == d)]
        if I.empty:
            continue
        sgn = 1 if d in ("N", "E") else -1
        Dm = sgn * (I["Abs PM"].values[:, None] - g["Abs PM"].values[None, :])    # > 0: incident downstream
        for i, j in zip(*np.nonzero(np.abs(Dm) <= MAX_MI)):
            r, s = I.iloc[i], g.iloc[j]
            recs.append((int(s.station_id), str(r.incident_id), r.t, r.DESCRIPTION,
                         "downstream" if Dm[i, j] >= 0 else "upstream", float(abs(Dm[i, j]))))
    F = pd.DataFrame(recs, columns=["station_id", "incident_id", "dt", "description", "position", "dist_mi"])
    n_tr = F[F.dt < pd.Timestamp(split["train"][1])].groupby("station_id").size()
    sel = ml[ml.station_id.isin(n_tr.index)].sort_values(["Fwy", "Direction", "Abs PM"]).reset_index(drop=True)
    sel["idx"] = np.arange(len(sel))
    sel["n_facts_train"] = sel.station_id.map(n_tr).astype(int)
    F = F[F.station_id.isin(sel.station_id)].copy()
    F["sensor"] = F.station_id.map(sel.set_index("station_id").idx)
    F["known_from"] = step_of(F.dt) + 1
    F["fact_text"] = [canonical(a, p, x) for a, p, x in zip(F.description, F.position, F.dist_mi)]
    F["event_text"] = F.description.map(event_text)
    texts = pd.DataFrame({"fact_text": sorted(F.fact_text.unique())})
    texts["text_id"] = np.arange(len(texts))
    events = pd.DataFrame({"event_text": sorted(F.event_text.unique())})
    events["event_id"] = np.arange(len(events))
    F["text_id"] = F.fact_text.map(texts.set_index("fact_text").text_id)
    F["event_id"] = F.event_text.map(events.set_index("event_text").event_id)
    F = F.sort_values(["sensor", "known_from", "incident_id"]).reset_index(drop=True)
    parts = []
    for m in range(1, 13):                                  # speed channel of the selected sensors
        arr = np.load(raw / f"year_{year}/year_{year}/{year}_p{m:02d}.npy", mmap_mode="r")
        parts.append(np.stack([np.asarray(arr[int(n)][:, 2], dtype=np.float32) for n in sel.node]))
    S = np.concatenate(parts, 1)
    S = pd.DataFrame(S.T).interpolate(limit_direction="both").to_numpy().T.astype(np.float32)
    sp = {k: [int(step_of(pd.Series([a]))[0]), int(step_of(pd.Series([b]))[0])] for k, (a, b) in split.items()}
    sp["test"][1] = min(sp["test"][1], S.shape[1])
    tr = slice(*sp["train"])
    np.save(out / "series.npy", S)
    (out / "norm_stats.json").write_text(json.dumps(dict(mean=S[:, tr].mean(1).tolist(), std=S[:, tr].std(1).tolist())))
    (out / "info.json").write_text(json.dumps(dict(year=year, split_steps=sp, n_sensors=len(sel), n_facts=len(F))))
    sel.to_csv(out / "sensors.csv", index=False)
    F.drop(columns=["dt"]).to_csv(out / "facts.csv.gz", index=False)
    texts.to_csv(out / "texts.csv", index=False)
    events.to_csv(out / "events.csv", index=False)


def neighbours(sens: pd.DataFrame, allsens: pd.DataFrame, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """For each target sensor: rows of the k nearest downstream and k nearest upstream sensors on the same freeway
    and direction (-1 if missing). -> (n, 2k) indices into allsens.idx and (n, 2k) missing flags."""
    idx, miss = [], []
    for _, t in sens.iterrows():
        g = allsens[(allsens.Fwy == t.Fwy) & (allsens.Direction == t.Direction) & (allsens.station_id != t.station_id)]
        dl = (1.0 if t.Direction in ("N", "E") else -1.0) * (g["Abs PM"].values - t["Abs PM"])
        row = []
        for m in (dl > 0, dl < 0):
            order = np.argsort(np.abs(dl[m]), kind="stable")[:k]
            ids = list(g.idx.values[m][order]) + [-1] * k
            row += ids[:k]
        idx.append(row)
        miss.append([r < 0 for r in row])
    return np.array(idx), np.array(miss, np.float32)


# ---------------------------------------------------------------------------------------------- data
class XTrafficData:
    """The 200 sensors with the most training facts in 2023 (the same station ids in 2024), their standardized speed,
    facts, text tables and windows.

    signs: CSV with event_text, event_sign, severity (LLM labels per event type).
    paraphrases: if True, every fact uses paraphrase j of its canonical text (embeddings in para_emb_bert.npy,
                 row text_id * 8 + j), j drawn uniformly per (station, incident) with a fixed seed."""

    def __init__(self, prep: Path, signs: Path, sensors_from: Path | None = None, neighbours_k: int = 0,
                 paraphrases: bool = False, emb_dir: Path | None = None):
        prep = Path(prep)
        info = json.loads((prep / "info.json").read_text())
        st = json.loads((prep / "norm_stats.json").read_text())
        allsens = pd.read_csv(prep / "sensors.csv")
        ref = pd.read_csv(Path(sensors_from or prep) / "sensors.csv")
        keep = set(ref.sort_values("n_facts_train", ascending=False).head(N_SENS).station_id)
        self.sens = allsens[allsens.station_id.isin(keep)].sort_values("idx").reset_index(drop=True)
        rows = self.sens.idx.values
        S = np.load(prep / "series.npy", mmap_mode="r")
        mu, sd = np.array(st["mean"]), np.array(st["std"])
        self.z = ((np.asarray(S[rows]) - mu[rows, None]) / sd[rows, None]).astype(np.float32)
        self.split = info["split_steps"]
        self.year = info["year"]
        if neighbours_k:
            nb, self.nb_missing = neighbours(self.sens, allsens, neighbours_k)
            Z = []
            for i, r in enumerate(nb):
                Z.append([self.z[i] if j < 0 else ((np.asarray(S[j]) - mu[j]) / sd[j]).astype(np.float32) for j in r])
            self.nb = np.array(Z, np.float32)                          # (n, 2k, T)
        F = pd.read_csv(prep / "facts.csv.gz")
        F = F[F.sensor.isin(rows)].copy()
        F["s"] = F.sensor.map(pd.Series(np.arange(len(rows)), index=rows))
        self.F = F = F.sort_values(["s", "known_from"]).reset_index(drop=True)
        ev = pd.read_csv(prep / "events.csv").merge(pd.read_csv(signs), on="event_text", how="left")
        assert ev.event_sign.notna().all(), "event types without an LLM sign"
        self.texts = pd.read_csv(prep / "texts.csv").set_index("text_id").sort_index()
        t2e = F.groupby("text_id").event_id.first()
        self.f_kf, self.f_tid, self.f_event = F.known_from.values, F.text_id.values.astype(np.int64), F.event_id.values
        self.f_pos = np.where(F.position == "downstream", 1.0, -1.0).astype(np.float32)
        self.f_dist = (F.dist_mi.values / 2.0).astype(np.float32)
        self.ev_sign = ev.set_index("event_id").event_sign.sort_index().values.astype(np.float32)
        self.ev_sev = (ev.set_index("event_id").severity.sort_index().values / 3.0).astype(np.float32)
        self.f_sign, self.f_sev = self.ev_sign[self.f_event], self.ev_sev[self.f_event]
        n_txt = len(self.texts)
        self.txt_sign = np.zeros(n_txt, np.float32)
        self.txt_sign[t2e.index.values] = self.ev_sign[t2e.values]
        self.txt_event = np.full(n_txt, -1)
        self.txt_event[t2e.index.values] = t2e.values
        self.txt_down = self.texts.fact_text.str.contains("downstream").values
        emb_dir = Path(emb_dir or prep)
        self.txt_emb = np.load(emb_dir / "text_emb_bert.npy")
        self.ev_emb = np.load(emb_dir / "event_emb_bert.npy")
        if paraphrases:
            self._paraphrase(pd.read_csv(prep / "facts.csv.gz", usecols=["station_id", "incident_id"]), emb_dir)
        self.s_start = np.searchsorted(F.s.values, np.arange(len(rows)))
        self.s_end = np.searchsorted(F.s.values, np.arange(len(rows)), side="right")

    def _paraphrase(self, all_facts: pd.DataFrame, emb_dir: Path, M: int = 8):
        """Paraphrase j of every (station, incident) fact of the prepared year, uniform with a fixed seed; the text
        table becomes the n_texts x M paraphrases (sign and position of the canonical text are kept)."""
        key = all_facts.drop_duplicates().sort_values(["station_id", "incident_id"]).reset_index(drop=True)
        key["j"] = np.random.default_rng(20261206 + self.year).integers(0, M, len(key))
        j = self.F.merge(key, on=["station_id", "incident_id"], how="left").j.values
        n = len(self.texts)
        self.f_tid = self.f_tid * M + j
        self.txt_sign, self.txt_down = np.repeat(self.txt_sign, M), np.repeat(self.txt_down, M)
        self.txt_event = np.repeat(self.txt_event, M)
        self.txt_emb = np.load(emb_dir / "para_emb_bert.npy")
        assert len(self.txt_emb) == n * M

    def origins(self, split: str) -> np.ndarray:
        a, b = self.split[split]
        lo = max(a, N_WEEKS * WEEK + L)
        hi = b - H - (H if split in ("train", "val") else 0)        # gap of H before the next block
        return np.arange(lo, hi + 1, STRIDE[split])

    def windows(self, split: str, persistence: int, shift: int = 0) -> dict:
        """s, o, fi (n, FMAX): the most recent facts with known_from <= o - shift and age < persistence (steps);
        inf: an incident known for < 60 min at o."""
        O = self.origins(split)
        S, OO, FI, INF = [], [], [], []
        for s in range(len(self.sens)):
            kf = self.f_kf[self.s_start[s]:self.s_end[s]]
            src = O - shift
            lo = np.searchsorted(kf, src - (persistence - 1), "left")
            hi = np.searchsorted(kf, src, "right")
            idx = hi[:, None] - 1 - np.arange(FMAX)[None, :]
            FI.append(np.where(idx >= lo[:, None], idx + self.s_start[s], -1))
            INF.append(np.searchsorted(kf, O, "right") > np.searchsorted(kf, O - (INFORMED_AGE - 1), "left"))
            S.append(np.full(len(O), s))
            OO.append(O)
        return dict(s=np.concatenate(S), o=np.concatenate(OO), fi=np.concatenate(FI).astype(np.int64),
                    inf=np.concatenate(INF), shift=shift)

    def dev_text_ids(self) -> np.ndarray:
        """Texts seen in the training period (k-means initialisation and L_cl sample)."""
        return np.unique(self.f_tid[self.f_kf < self.split["train"][1]])

    def onehot(self, kind: str) -> np.ndarray:
        """Fixed memberships of the controls: One-topic, Position-2, Identity topics, Event x position, Event-only."""
        n = len(self.txt_emb)
        if kind == "one":
            return np.ones((n, 1), np.float32)
        if kind == "position":
            return np.stack([self.txt_down, ~self.txt_down], 1).astype(np.float32)
        used = np.unique(self.f_tid)
        cat = {"identity": lambda t: t, "event_position": lambda t: (self.txt_event[t], bool(self.txt_down[t])),
               "event": lambda t: self.txt_event[t]}[kind]
        labels = sorted({cat(int(t)) for t in used})
        col = {c: j for j, c in enumerate(labels)}
        Q = np.zeros((n, len(labels)), np.float32)
        for t in used:
            Q[t, col[cat(int(t))]] = 1.0
        return Q
