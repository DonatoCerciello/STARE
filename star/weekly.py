"""Weekly data: Time-MMD Energy and Public Health, and the semi-synthetic benchmark built on them.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

L, H = 24, 12
TEXT_COL = "Final_Search_4"
RAW = {"Energy": "Energy/US_GasolinePrice_Week.csv", "Public_Health": "Public_Health/US_FLURATIO_Week.csv"}
PRIOR_K = {"Energy": 1, "Public_Health": None}        # years averaged by the seasonal prior (None = all earlier years)
VAL_WINDOWS, TEST_FRAC = 26, 0.2

# ---------------------------------------------------------------------------------------------- report parsing
PREFIX = "Available facts are as follows: "
HDR_RE = re.compile(r"(?:(?<=^)|(?<= ))(\d{4}-\d{2}-\d{2}): ")
TAG_RE = re.compile(r"\[Source[^\]]*\]|\(Source:[^)]*\)|\[[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?:/[^\]]*)?\]")
SEP_RE = re.compile(r"[.;\s]*")
TAIL_RE = re.compile(r"(.*?)([.;\s]*)$", re.S)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
SEASON_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-/–]\s*$")
PROJ_RE = re.compile(r"\b(by|until|through|expected|expects?|projected|projects?|projection|forecasts?|forecasted|"
                     r"will|plans?|planned|target(?:s|ed)?|goal|estimated?|predict\w*|outlook|scheduled|deadline|"
                     r"anticipated?|aims?)\b[^.]{0,40}$", re.I)


def _norm(text: str) -> str:
    t = TAG_RE.sub(" ", unicodedata.normalize("NFKC", text)).lower()
    return re.sub(r"\s+", " ", t).strip(" .;:,")


def parse_report(s) -> list[tuple[str | None, str]]:
    """Split a report into (date, fact text) pairs: a dated block per 'YYYY-MM-DD: ' header, a fact per source tag."""
    if s is None or (isinstance(s, float) and np.isnan(s)) or s == "":
        return []
    body = s[len(PREFIX):] if s.startswith(PREFIX) else s
    hs = list(HDR_RE.finditer(body))
    blocks = [] if hs and hs[0].start() == 0 else [(None, 0, hs[0].start() if hs else len(body))]
    blocks += [(m.group(1), m.end(), hs[j + 1].start() if j + 1 < len(hs) else len(body)) for j, m in enumerate(hs)]
    out = []
    for date, a, b in blocks:
        c, pos, facts = body[a:b], 0, []
        for t in TAG_RE.finditer(c):
            if t.start() < pos:
                continue
            facts.append(c[pos:t.end()])
            pos = SEP_RE.match(c, t.end()).end()
        rest = c[pos:]
        if rest or not facts:
            m = TAIL_RE.match(rest)
            if m.group(1) or not facts:
                facts.append(m.group(1))
        out += [(date, f) for f in facts]
    return out


def future_years(text: str, end_year: int) -> list[int]:
    """Years cited after the end of the row, except projections ('expected by 2030') and seasons ('2008-2009')."""
    fut, benign = [], True
    t = TAG_RE.sub(" ", text)
    for m in YEAR_RE.finditer(t):
        y = int(m.group(0))
        if y > end_year:
            fut.append(y)
            season = SEASON_RE.search(t[max(0, m.start() - 8):m.start()])
            ok = bool(season) and int(season.group(1)) <= end_year and y == int(season.group(1)) + 1
            if not (ok or PROJ_RE.search(t[max(0, m.start() - 60):m.start()])):
                benign = False
    return sorted(set(fut))


def _mmwr_week_start(year: int, week: int) -> dt.date:
    jan1 = dt.date(year, 1, 1)
    wd = (jan1.weekday() + 1) % 7
    first = jan1 - dt.timedelta(days=wd) if wd <= 3 else jan1 + dt.timedelta(days=7 - wd)
    return first + dt.timedelta(days=7 * (week - 1))


def prepare(raw_dir: Path, domain: str, out_dir: Path) -> None:
    """Raw Time-MMD CSV -> <domain>_series.csv (chronological rows) and <domain>_facts.csv (one fact per record)."""
    df = pd.read_csv(Path(raw_dir) / RAW[domain])
    txt = pd.read_csv(Path(raw_dir) / RAW[domain], usecols=[TEXT_COL], dtype=str, keep_default_na=False)[TEXT_COL]
    df[TEXT_COL] = txt.where(txt != "", None)
    if domain == "Public_Health":            # MMWR epidemiological weeks
        df["t_start"] = pd.to_datetime([_mmwr_week_start(int(y), int(w)) for y, w in zip(df.YEAR, df.WEEK)])
        df["t_end"] = df.t_start + pd.Timedelta(days=6)
        df["season_year"], df["season_week"] = df.YEAR.astype(int), np.minimum(df.WEEK.astype(int), 52)
    else:
        df["t_start"], df["t_end"] = pd.to_datetime(df.start_date), pd.to_datetime(df.end_date)
        iso = (df.t_start + pd.Timedelta(days=3)).dt.isocalendar()
        df["season_year"], df["season_week"] = iso.year.astype(int).values, np.minimum(iso.week.astype(int), 52).values
    df["row_id"] = np.arange(len(df))
    df = df.iloc[np.lexsort((df.row_id.values, df.t_start.values))].reset_index(drop=True)
    assert (df.t_start.diff().dropna() > pd.Timedelta(0)).all()
    end_year = pd.to_datetime(df.end_date).dt.year.values
    recs = []
    for g, (s, ey, rend) in enumerate(zip(df[TEXT_COL], end_year, pd.to_datetime(df.end_date))):
        for date, f in parse_report(s):
            n = _norm(f or "")
            na = n in ("na", "n/a", "none", "")
            fy = [] if na else future_years(f, int(ey))
            fdate = pd.to_datetime(date, errors="coerce")
            after = pd.notna(fdate) and fdate > rend
            recs.append(dict(row=g, fact_date=fdate, fact_text=f, is_na=na,
                             fact_hash=None if na else hashlib.sha1(n.encode("utf-8")).hexdigest(),
                             admissible=(not na) and not (bool(fy) or after), max_year=max(fy) if fy else -1))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df[["row_id", "t_start", "t_end", "season_year", "season_week", "OT"]].to_csv(out_dir / f"{domain}_series.csv",
                                                                                   index=False)
    pd.DataFrame(recs).to_csv(out_dir / f"{domain}_facts.csv.gz", index=False)


# ---------------------------------------------------------------------------------------------- causal prior
def causal_prior(y: np.ndarray, year: np.ndarray, week: np.ndarray, k: int | None, origins: np.ndarray) -> np.ndarray:
    """pi(r | o) for r = o..o+H-1: mean of the target in the same calendar week of the k previous years (all if k is
    None), using only rows before o; falls back to the mean of the last 52 rows. -> (len(origins), H)."""
    n = len(y)
    first = {}
    for i in range(n):
        first.setdefault((week[i], year[i]), i)
    by_week = {}
    for (wk, yr), i in sorted(first.items(), key=lambda kv: kv[1]):
        by_week.setdefault(wk, []).append((yr, i))
    out = np.zeros((len(origins), H))
    for a, o in enumerate(origins):
        for j in range(H):
            r = o + j
            vals = [y[i] for yr, i in by_week[week[r]] if yr < year[r] and i < o]
            if k is not None:
                vals = vals[-k:]
            if vals:
                out[a, j] = np.mean(vals)
            else:
                end = min(o, r)
                out[a, j] = y[max(end - 52, 0):end].mean()
    return out


# ---------------------------------------------------------------------------------------------- data
def overlay_tag(base: str, rate: str, amp: str, rho: int) -> str:
    """Semi-synthetic variant name, e.g. Energy@r26a10d3 (rate 1/26 or 1/6, amplitude 1 or 4 sd, rho distractors)."""
    return f"{base}@{rate}{amp}d{rho}"


class WeeklyData:
    """Rows, facts and splits of a weekly dataset, optionally with a semi-synthetic overlay.

    texts: distinct fact texts (one row per fact hash) -> 'text', 'clean'; row_facts[g]: text ids admissible at
    origin g (deduplicated, report order). Splits (target rows): test = last 20 %; validation = the 26 windows before
    it; train = the rows before, with a gap of H rows."""

    def __init__(self, data_dir: Path, domain: str, synth_dir: Path | None = None):
        base, _, tag = domain.partition("@")
        self.name, self.base = domain, base
        S = pd.read_csv(Path(data_dir) / f"{base}_series.csv", parse_dates=["t_start", "t_end"])
        Fx = pd.read_csv(Path(data_dir) / f"{base}_facts.csv.gz", parse_dates=["fact_date"])
        self.n = len(S)
        self.y = S.OT.to_numpy(float)
        self.t_end = S.t_end.to_numpy()
        self.year, self.week = S.season_year.to_numpy(), S.season_week.to_numpy()
        self.events = self.distractors = None
        if tag:
            Fx = pd.concat([Fx, self._overlay(Path(synth_dir), tag)], ignore_index=True)
        cut = np.r_[S.t_start.to_numpy()[:1] - np.timedelta64(1, "D"), self.t_end[:-1]]   # cutoff(g) = end of row g - 1
        ok = Fx.admissible.astype(bool) & Fx.fact_date.notna()
        ok &= Fx.fact_date.to_numpy() <= cut[Fx.row.to_numpy()]
        ok &= Fx.max_year.to_numpy() <= pd.DatetimeIndex(cut[Fx.row.to_numpy()]).year.to_numpy()
        A = Fx[ok]
        hashes = list(dict.fromkeys(Fx[~Fx.is_na.astype(bool)].fact_hash))
        hid = {h: i for i, h in enumerate(hashes)}
        first_text = Fx[~Fx.is_na.astype(bool)].drop_duplicates("fact_hash", keep="last").set_index("fact_hash").fact_text
        from .text import clean
        self.texts = pd.DataFrame(dict(hash=hashes, text=[first_text[h] for h in hashes]))
        self.texts["clean"] = self.texts.text.map(clean)
        self.row_facts = [[] for _ in range(self.n)]
        for g, h in zip(A.row, A.fact_hash):
            if hid[h] not in self.row_facts[g]:
                self.row_facts[g].append(hid[h])
        # splits
        n_test = int(self.n * TEST_FRAC)
        dev_end = self.n - n_test
        val0 = dev_end - (VAL_WINDOWS + H - 1)
        self.split_rows = dict(train=(0, val0 - H), val=(val0, dev_end), test=(dev_end, self.n))
        tr = slice(*self.split_rows["train"])
        self.mu, self.sd = self.y[tr].mean(), self.y[tr].std()
        self.z = (self.y - self.mu) / self.sd

    def _overlay(self, sdir: Path, tag: str) -> pd.DataFrame:
        """Inject the events of a semi-synthetic variant: shift the series and add the news (and distractors) as facts
        dated at the end of row g - 1, repeated on rows g..g+3."""
        m = re.match(r"(r26|r6)(a10|a40)d(\d)", tag)
        rate, amp, rho = m.group(1), m.group(2), int(m.group(3))
        A = {"a10": 1.0, "a40": 4.0}[amp]
        ev = pd.read_csv(sdir / "events.csv")
        ev = ev[(ev.base == self.base) & (ev.rate == rate)]
        n60 = int(0.6 * self.n)
        sig12 = float(np.std(self.y[12:n60] - self.y[:n60 - 12]))
        for r in ev.itertuples():
            self.y[r.row + r.lag: min(r.row + r.lag + 8, self.n)] += r.direction * A * sig12
        recs = []

        def add(g, text, name):
            h = hashlib.sha1(f"synthetic|{name}|{g}|{text}".encode()).hexdigest()
            for k in range(4):
                if g + k < self.n:
                    recs.append(dict(row=g + k, fact_date=pd.Timestamp(self.t_end[g - 1]), fact_text=text, is_na=False,
                                     fact_hash=h, admissible=True, max_year=-1))

        v3 = f"{self.base}@q{rate}{amp}"
        for r in ev.itertuples():
            add(int(r.row), f"{r.news} [Source: {r.source}]", v3)
        D = pd.read_csv(sdir / "distractors.csv")
        D = D[(D.base == self.base) & (D.rate == rate) & (D.order < rho * len(ev))]
        for r in D.itertuples():
            add(int(r.row), f"{r.news} [Source: {r.source}]", f"{self.base}@v{rate}{amp}d{rho}")
        self.events, self.distractors = ev.reset_index(drop=True), D.reset_index(drop=True)
        return pd.DataFrame(recs)

    def informed(self, origins: np.ndarray) -> np.ndarray:
        """Semi-synthetic: origins whose row carries a news item; Time-MMD: all windows."""
        if self.events is None:
            return np.ones(len(origins), bool)
        rows = {g + k for g in self.events.row.astype(int) for k in range(4)}
        return np.isin(origins, sorted(rows))

    def origins(self, split: str) -> np.ndarray:
        a, b = self.split_rows[split]
        return np.arange(max(a, L), b - H + 1)

    def windows(self, split: str, shift: int = 0) -> dict:
        """x (n, L), y (n, H), prior (n, H) in standardized units and fact ids fi (n, F) of row o - shift."""
        o = self.origins(split)
        k = np.arange(H)
        pr = (causal_prior(self.y, self.year, self.week, PRIOR_K[self.base], o) - self.mu) / self.sd
        F = max(1, max(len(r) for r in self.row_facts))
        fi = np.full((len(o), F), -1, np.int64)
        for i, g in enumerate(o - shift):
            if g >= 0:
                fi[i, :len(self.row_facts[g])] = self.row_facts[g]
        return dict(o=o, s=np.zeros(len(o), np.int64), x=self.z[o[:, None] - L + np.arange(L)],
                    y=self.z[o[:, None] + k], prior=pr.astype(np.float32), fi=fi, inf=self.informed(o))

    def attach_text(self, emb: np.ndarray, signs: pd.DataFrame) -> None:
        """BERT embedding (n_texts, 768) and LLM sign (Eq. 5) of every distinct text; signs: text, temporal, relevant,
        direction, keyed by the cleaned text."""
        from .text import weekly_sign
        S = signs.drop_duplicates("text").set_index("text")
        miss = set(self.texts.clean) - set(S.index)
        assert not miss, f"{len(miss)} texts without an LLM label"
        S = S.loc[self.texts.clean]
        self.txt_emb = emb.astype(np.float32)
        self.txt_sign = np.array([weekly_sign(t, r, d) for t, r, d in zip(S.temporal, S.relevant, S.direction)], np.float32)

    def dev_text_ids(self) -> np.ndarray:
        """Texts of the rows before the test period (k-means initialisation and L_cl sample)."""
        ids = {i for g in range(self.split_rows["test"][0]) for i in self.row_facts[g]}
        return np.array(sorted(ids), np.int64)

    def prompts(self, fi: np.ndarray) -> list[str]:
        """MM-TSFlib prompt of each window."""
        out = []
        for row in fi:
            f = [self.texts.text[j] for j in row if j >= 0]
            out.append("Make predictions about the future based on the following information: " +
                       ("Available facts are as follows: " + "; ".join(f) + ";" if f else "NA"))
        return out
