"""Prepare XTraffic (District 4) for one year: series, sensors, facts, canonical texts, event texts and their frozen
BERT embeddings.

    python scripts/prepare_xtraffic.py --raw /path/to/xtraffic --year 2023
    python scripts/prepare_xtraffic.py --raw /path/to/xtraffic --year 2024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stare import xtraffic as X  # noqa: E402
from stare.text import encode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--year", type=int, required=True)
ap.add_argument("--work", default=str(ROOT / "work"))
a = ap.parse_args()
out = Path(a.work) / f"xtraffic_{a.year}"
X.prepare(Path(a.raw), a.year, out)
texts, events = pd.read_csv(out / "texts.csv"), pd.read_csv(out / "events.csv")
np.save(out / "text_emb_bert.npy", encode(texts.fact_text.tolist()))
np.save(out / "event_emb_bert.npy", encode(events.event_text.tolist()))
print(out, len(texts), "texts,", len(events), "event types")
