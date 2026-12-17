"""Prepare the Time-MMD Energy and Public Health series and split their reports into dated facts.

    python scripts/prepare_timemmd.py --raw /path/to/Time-MMD/data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stare.weekly import prepare  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--work", default=str(ROOT / "work"))
a = ap.parse_args()
for d in ("Energy", "Public_Health"):
    prepare(Path(a.raw), d, Path(a.work) / "timemmd")
    print(d, "done")
