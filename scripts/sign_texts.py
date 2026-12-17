"""LLM signs of the texts; outputs in work/llm_signs. Run after prepare_* and make_semisynthetic.

    python scripts/sign_texts.py weekly Energy          # Qwen3.8-27B, every fact text of Time-MMD and the overlays
    python scripts/sign_texts.py weekly Public_Health
    python scripts/sign_texts.py xtraffic 2023          # Qwen3.8-27B, one call per CHP event type
    python scripts/sign_texts.py xtraffic 2024          # reuses the 2023 labels (no LLM call)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stare import text as TX  # noqa: E402
from stare.weekly import WeeklyData, overlay_tag  # noqa: E402

OUT = ROOT / "work" / "llm_signs"


def weekly(base: str):
    names = [base] + [overlay_tag(base, r, a, rho) for r in ("r26", "r6") for a in ("a10", "a40") for rho in (0, 1, 3)]
    texts = sorted({t for n in names for t in WeeklyData(ROOT / "work" / "timemmd", n,
                                                         ROOT / "work" / "semisynthetic").texts.clean})
    users = [TX.USER_WEEKLY.format(target=TX.TARGET[base], fact=t) for t in texts]
    ans = TX.chat_many(TX.SYSTEM_WEEKLY, users, TX.SCHEMA_WEEKLY)
    df = pd.DataFrame([dict(text=t, **TX.parse_weekly(a)) for t, a in zip(texts, ans)])
    OUT.mkdir(parents=True, exist_ok=True)
    df[["text", "temporal", "relevant", "direction"]].to_csv(OUT / f"weekly_{base}.csv", index=False)


def reuse_2023(year: str):
    import numpy as np
    prep, ref = ROOT / "work" / f"xtraffic_{year}", ROOT / "work" / "xtraffic_2023"
    ev, R = pd.read_csv(prep / "events.csv"), pd.read_csv(OUT / "xtraffic_events_2023.csv")
    A, B = np.load(prep / "event_emb_bert.npy"), np.load(ref / "event_emb_bert.npy")
    A, B = A / np.linalg.norm(A, axis=1, keepdims=True), B / np.linalg.norm(B, axis=1, keepdims=True)
    ref_text = pd.read_csv(ref / "events.csv").event_text.values
    nearest = ref_text[(A @ B.T).argmax(1)]
    src = np.where(ev.event_text.isin(R.event_text), ev.event_text, nearest)
    lab = R.set_index("event_text").loc[src]
    ev["event_sign"], ev["severity"] = lab.event_sign.values, lab.severity.values
    ev[["event_text", "event_sign", "severity"]].to_csv(OUT / f"xtraffic_events_{year}.csv", index=False)


def xtraffic(year: str):
    if year != "2023":
        return reuse_2023(year)
    ev = pd.read_csv(ROOT / "work" / f"xtraffic_{year}" / "events.csv")
    users = [TX.USER_EVENT.format(fact=t) for t in ev.event_text]
    ans = TX.chat_many(TX.SYSTEM_EVENT, users, TX.SCHEMA_EVENT, max_tokens=64)
    P = [TX.parse_event(a) for a in ans]
    ev["event_sign"] = [p["relevant"] * p["direction"] for p in P]
    ev["severity"] = [p["severity"] for p in P]
    OUT.mkdir(parents=True, exist_ok=True)
    ev[["event_text", "event_sign", "severity"]].to_csv(OUT / f"xtraffic_events_{year}.csv", index=False)


if __name__ == "__main__":
    {"weekly": weekly, "xtraffic": xtraffic}[sys.argv[1]](sys.argv[2])
