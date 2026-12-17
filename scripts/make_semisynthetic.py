"""Build the semi-synthetic benchmark on the Time-MMD Energy and Public Health series.

    python scripts/make_semisynthetic.py events        # sample the events (rows, directions, lags, sources)
    python scripts/make_semisynthetic.py news          # one LLM news item per event          (needs the LLM server)
    python scripts/make_semisynthetic.py distractors   # same-genre distractors, no effect    (needs the LLM server)
"""
from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stare.weekly import WeeklyData  # noqa: E402

OUT = ROOT / "work" / "semisynthetic"
WORK = ROOT / "work" / "timemmd"
BASES = ["Energy", "Public_Health"]
RATES = {"r26": (1 / 26, 14), "r6": (1 / 6, 4)}
START, LAG_MAX, SEED, RHO_MAX = 30, 3, 0, 3
SOURCES = {"Energy": ["www.reuters.com", "www.eia.gov", "www.bloomberg.com", "www.cnbc.com", "www.marketwatch.com"],
           "Public_Health": ["www.cdc.gov", "www.who.int", "www.nih.gov", "www.reuters.com", "www.statnews.com"]}
SERVER = "http://127.0.0.1:8091"       # Qwen3.8-27B (Q8_0) behind llama.cpp's llama-server
TARGET_TEXT = {"Energy": "U.S. retail gasoline prices", "Public_Health": "influenza-like illness activity in the U.S."}
STYLES = ["a wire-service news report", "a quote attributed to a named industry analyst or epidemiologist",
          "an official statement by a government agency", "a one-sentence item from a daily news digest"]
BANNED = ["in the coming weeks", "signaling", "in the near term", "weeks ahead", "next few weeks"]
SYSTEM = "You write realistic, varied one-sentence news items for a forecasting benchmark. Answer only with JSON."
USER = ('Write one news sentence (15 to 40 words) in the style of {style}. It must report {cause}, and make clear that '
        'this is expected to make {target} {verb} over the following weeks. Do not use any of these phrases: {banned}. '
        'Vary vocabulary and structure; you may mention a plausible place, organisation or person. '
        'Answer with JSON: {{"news": "..."}}')
# causes of the informative news
CAUSES = {
    ("Energy", 1): ["a refinery outage", "a hurricane approaching Gulf Coast refineries", "a major pipeline shutdown",
                    "new sanctions on a large oil exporter", "an OPEC+ production cut", "a surge in summer driving demand",
                    "a fire at a large refinery", "a strike by refinery workers", "escalating conflict in the Middle East",
                    "unusually low gasoline inventories", "a new state fuel tax taking effect", "a jump in fuel exports"],
    ("Energy", -1): ["an OPEC+ production increase", "a slump in fuel demand during an economic slowdown",
                     "record-high crude oil inventories", "refineries returning to full capacity after maintenance",
                     "a collapse in crude oil prices", "a release from the Strategic Petroleum Reserve",
                     "a temporary suspension of the federal gas tax", "a strong dollar lowering import costs",
                     "a new pipeline easing supply bottlenecks", "a price war among large retailers",
                     "falling demand after the summer driving season", "a glut of refined products in storage"],
    ("Public_Health", 1): ["a fast-spreading new influenza strain", "outbreaks in schools across several states",
                           "a poorly matched seasonal vaccine", "an unusually early start of the flu season",
                           "a cold snap across the Midwest", "holiday travel spreading infections",
                           "hospitals reporting a surge of flu admissions", "low vaccination uptake this year",
                           "a sharp rise in positive laboratory tests", "outbreaks in nursing homes",
                           "reports from emergency departments of more flu-like symptoms",
                           "a strain that is causing severe illness in children"],
    ("Public_Health", -1): ["the flu season passing its peak", "a successful vaccination campaign", "warmer spring weather",
                            "school outbreaks winding down", "a steady drop in positive laboratory tests",
                            "wide use of antiviral treatment", "falling hospital admissions for influenza",
                            "high population immunity after an early wave", "schools closing for the summer break",
                            "a well-matched vaccine this season", "declining emergency department visits for flu-like illness",
                            "health departments reporting fewer outbreaks"],
}
# causes of the distractors: other topics, same announced effect on the target
DCAUSES = {
    ("Energy", 1): ["a rally in technology stocks on Wall Street", "rising battery costs for electric vehicles",
                    "a heat wave pushing up electricity demand in Texas", "a jump in natural gas futures in Europe",
                    "a surge in airline ticket sales", "higher wages for retail workers",
                    "a new trade agreement with Asian partners", "a jump in consumer confidence",
                    "rising prices of used cars", "a cold winter forecast for Europe",
                    "growth in online shopping deliveries", "a weaker Japanese yen"],
    ("Energy", -1): ["a slowdown in new home construction", "falling prices of solar panels",
                     "record electric vehicle sales", "a drop in consumer confidence", "a decline in airline bookings",
                     "lower natural gas prices in Asia", "an interest-rate cut by the European Central Bank",
                     "a mild winter forecast for Europe", "weaker retail sales of household appliances",
                     "a fall in shipping container rates", "rising unemployment claims", "a stronger Japanese yen"],
    ("Public_Health", 1): ["a high pollen count at the start of allergy season", "a measles outbreak in a neighboring country",
                           "a shortage of pediatric pain relievers", "a new COVID-19 subvariant detected in Asia",
                           "rising prescription drug prices", "a heat wave increasing dehydration cases",
                           "a spike in Lyme disease cases", "nurse staffing shortages at large hospitals",
                           "an increase in food poisoning reports", "a rise in RSV cases in Europe",
                           "a surge in sports injuries among teenagers", "a dengue outbreak in South America"],
    ("Public_Health", -1): ["the approval of a new allergy medication", "a drop in measles cases",
                            "cheaper generic drugs reaching pharmacies", "shorter wait times in hospital clinics",
                            "lower pollen counts after heavy rain", "a successful anti-smoking campaign",
                            "fewer foodborne illness reports", "new hospital beds opening in rural areas",
                            "better air quality in large cities", "a decline in sports injuries",
                            "falling dengue cases abroad", "lower premiums for health insurance"],
}


def chat(user: str, seed: int, temperature: float = 0.9) -> str:
    schema = {"type": "object", "properties": {"news": {"type": "string"}}, "required": ["news"]}
    body = dict(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                temperature=temperature, seed=int(seed), max_tokens=160, chat_template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "news", "schema": schema}})
    req = urllib.request.Request(SERVER + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])["news"].strip()


def prompt(base, cause, style, direction):
    return USER.format(style=style, cause=cause, target=TARGET_TEXT[base], verb="rise" if direction > 0 else "fall",
                       banned="; ".join(f'"{b}"' for b in BANNED))


def events():
    """Event rows per (base, rate), with the original random draws (seed 0)."""
    rows = []
    for base in BASES:
        D = WeeklyData(WORK, base)
        eligible = [g for g in range(D.n) if D.row_facts[g]]
        for rate, (p, gap) in RATES.items():
            rng = np.random.default_rng(SEED)
            ev, last = [], -10 ** 9
            for g in eligible:
                if g < START or g - last < gap:
                    continue
                if rng.random() < p:
                    ev.append(g)
                    last = g
            n = len(ev)
            direction = rng.choice([-1, 1], n)
            lag = rng.integers(0, LAG_MAX + 1, n)
            rng.integers(0, 6, n)                                    # (template index of an earlier version)
            source = rng.integers(0, len(SOURCES[base]), n)
            crng = np.random.default_rng(BASES.index(base) * 10 + list(RATES).index(rate))
            for g, d, l, s in zip(ev, direction, lag, source):
                cause = CAUSES[(base, int(d))][int(crng.integers(0, 12))]
                style = STYLES[int(crng.integers(0, 4))]
                rows.append(dict(base=base, rate=rate, row=g, direction=int(d), lag=int(l), source=SOURCES[base][s],
                                 cause=cause, style=style, seed=g * 100 + list(RATES).index(rate)))
    return pd.DataFrame(rows)


def main(step):
    OUT.mkdir(parents=True, exist_ok=True)
    if step == "events":
        E = events()
        old = OUT / "events.csv"
        if old.exists():
            O = pd.read_csv(old)
            same = (O[["base", "rate", "row", "direction", "lag", "source", "cause", "style"]].reset_index(drop=True)
                    .equals(E[["base", "rate", "row", "direction", "lag", "source", "cause", "style"]]))
            print("events identical to the existing work/semisynthetic/events.csv:", same)
            return
        E.to_csv(old, index=False)
    elif step == "news":
        E = pd.read_csv(OUT / "events.csv")
        with ThreadPoolExecutor(16) as ex:
            E["news"] = list(ex.map(lambda r: chat(prompt(r.base, r.cause, r.style, r.direction), r.seed),
                                    E.itertuples()))
        E.to_csv(OUT / "events.csv", index=False)
    elif step == "distractors":
        E = pd.read_csv(OUT / "events.csv")
        rows = []
        for base in BASES:
            for rate in RATES:
                ev = E[(E.base == base) & (E.rate == rate)]
                rng = np.random.default_rng(4000 + BASES.index(base) * 10 + list(RATES).index(rate))
                n = RHO_MAX * len(ev)
                cand = np.setdiff1d(np.arange(ev.row.min(), ev.row.max() + 1), ev.row.to_numpy())
                rr = np.sort(rng.choice(cand, size=n, replace=False))
                dirs = rng.permutation(np.r_[np.ones(n - n // 2), -np.ones(n // 2)]).astype(int)
                order = rng.permutation(n)                           # rho = k: the distractors with order < k * n_events
                for i, (g, d) in enumerate(zip(rr, dirs)):
                    cause = DCAUSES[(base, int(d))][int(rng.integers(0, 12))]
                    style = STYLES[int(rng.integers(0, 4))]
                    src = SOURCES[base][int(rng.integers(0, len(SOURCES[base])))]
                    rows.append(dict(base=base, rate=rate, row=int(g), direction=int(d), cause=cause, style=style,
                                     source=src, order=int(order[i]), seed=7000 + int(g) * 10 + list(RATES).index(rate)))
        Dd = pd.DataFrame(rows)
        with ThreadPoolExecutor(16) as ex:
            Dd["news"] = list(ex.map(lambda r: chat(prompt(r.base, r.cause, r.style, r.direction), r.seed),
                                     Dd.itertuples()))
        Dd.to_csv(OUT / "distractors.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
