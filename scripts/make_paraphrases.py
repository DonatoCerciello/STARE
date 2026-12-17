"""Paraphrase control on XTraffic: eight meaning-preserving paraphrases of every canonical fact text.

    python scripts/make_paraphrases.py generate    # LLM server on 127.0.0.1:8091 (Qwen3.8-27B), 2023 + 2024 texts
    python scripts/make_paraphrases.py embed       # BERT embeddings -> work/xtraffic_<year>/para_emb_bert.npy
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"
OUT = WORK / "xtraffic_paraphrases"
YEARS = (2023, 2024)
M, TEMP, MAX_ROUNDS = 8, 0.8, 6
SERVER = "http://127.0.0.1:8091"
CANON = re.compile(r"^CHP incident report: (.*), (within 0\.5 mile|0\.5 to 1 mile|1 to 2 miles) (downstream|upstream) "
                   r"of the sensor")
BAND = {"within 0.5 mile": {0.5}, "0.5 to 1 mile": {0.5, 1.0}, "1 to 2 miles": {1.0, 2.0}}
NUMS = {"within 0.5 mile": "0.5", "0.5 to 1 mile": "0.5 and 1", "1 to 2 miles": "1 and 2"}
WITHIN_Q = ("within", "less than", "under ", "up to", "no more than", "no farther than", "no further than",
            "closer than", "inside", "at most", "at or under", "below", "<")
STOP = {"with", "the", "and", "of", "a", "an", "on", "en", "route", "w/injuries"}
QUAL = {"no", "minor", "major", "unknown"}
ADDED = ("delay", "congest", "slow", "expect", "avoid", "caution", "lane", "block", "clos", "detour", "backup",
         "back-up", "queue", "speed", "jam", "fatal", "injur", "ambulance", "fire", "police", "tow")
POSMEAN = {"downstream": "ahead of the sensor, in the direction of travel",
           "upstream": "behind the sensor, before traffic reaches it"}
SYSTEM = ("You rewrite short traffic incident reports. You produce paraphrases that keep exactly the same facts and add "
          "nothing. Answer only with the requested JSON.")
USER = """Original report:
"{text}"

Facts that every paraphrase must keep:
- incident type: "{event}". Keep all of its words (you may change capitalisation, punctuation or word order).
- position relative to the traffic sensor: {posword} ({posmean}). Use the word "{posword}" literally.
- distance from the sensor: {band}. Keep these numbers ({nums}).

Write {n} different paraphrases of the report. Vary the wording, the order of the information and the style (for example a terse log entry, a dispatcher note, a plain sentence, a passive sentence, a headline). Do not add consequences, delays, lanes, injuries, causes or advice that are not in the original. Each paraphrase is one sentence of at most 40 words.{avoid}"""


def parse_canon(text):
    m = CANON.match(text)
    assert m, text
    return dict(event=m.group(1), band=m.group(2), pos=m.group(3))


def _norm_nums(t):
    t = t.lower()
    for a, b in ((r"\bone[- ]half\b", "0.5"), (r"\bhalf[- ]a[- ]mile\b", "0.5 mile"), (r"\bhalf[- ]mile\b", "0.5 mile"),
                 (r"\b1/2\b", "0.5"), (r"\bone\b", "1"), (r"\btwo\b", "2"), (r"\ba mile\b", "1 mile"), (r"½", "0.5")):
        t = re.sub(a, b, t)
    return t


def _tokens(s):
    return re.findall(r"[a-z]+", s.lower())


def validate(par, info, canon):
    """-> (ok, reason): mechanical checks of meaning preservation."""
    p = par.strip()
    low = p.lower()
    if not (5 <= len(p.split()) <= 60):
        return False, "length"
    if low.rstrip(" .") == canon.lower().rstrip(" ."):
        return False, "identical_to_original"
    other = "upstream" if info["pos"] == "downstream" else "downstream"
    if info["pos"] not in low:
        return False, "position_missing"
    if other in low:
        return False, "position_opposite"
    if {float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", _norm_nums(p))} != BAND[info["band"]]:
        return False, "distance_numbers"
    if info["band"].startswith("within") and not any(q in _norm_nums(p) for q in WITHIN_Q):
        return False, "distance_within_qualifier"
    words = set(_tokens(p))
    for t in [w for w in _tokens(info["event"]) if (len(w) >= 3 and w not in STOP) or w in QUAL]:
        if (t not in words) if (t in QUAL or len(t) < 5) else not any(w.startswith(t[:5]) for w in words):
            return False, f"event_word {t}"
    for a in ADDED:
        if a in low and a not in canon.lower():
            return False, f"added_content {a}"
    return True, ""


def ask(text, info, n, avoid, seed):
    av = ("\nThey must differ from these existing paraphrases:\n" + "\n".join(f"- {a}" for a in avoid)) if avoid else ""
    user = USER.format(text=text, event=info["event"], posword=info["pos"], posmean=POSMEAN[info["pos"]],
                       band=info["band"], nums=NUMS[info["band"]], n=n, avoid=av)
    schema = {"type": "object", "required": ["paraphrases"],
              "properties": {"paraphrases": {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}}}
    body = dict(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                temperature=TEMP, top_p=0.95, seed=int(seed), max_tokens=1200,
                chat_template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "para", "schema": schema}})
    req = urllib.request.Request(SERVER + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())["choices"][0]["message"]["content"]
    try:
        return [str(x) for x in json.loads(out)["paraphrases"]][:n]
    except Exception:
        return []


def para_for(text, uid, good=(), offset=0):
    info, good = parse_canon(text), list(good)
    for rnd in range(MAX_ROUNDS):
        if len(good) >= M:
            break
        for c in ask(text, info, M - len(good), good, seed=1000 * uid + rnd + 100 * offset):
            ok, _ = validate(c, info, text)
            if ok and c.strip().lower() not in {g.lower() for g in good}:
                good.append(c.strip())
    return good[:M]


def generate(workers=16):
    T = pd.concat([pd.read_csv(WORK / f"xtraffic_{y}" / "texts.csv") for y in YEARS]).fact_text
    T = T.drop_duplicates().tolist()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda i: para_for(T[i], i), range(len(T))))
    for off in range(1, 20):                                     # new seeds until every text has M valid paraphrases
        todo = [i for i, g in enumerate(res) if len(g) < M]
        if not todo:
            break
        for i in todo:
            res[i] = para_for(T[i], i, res[i], off)
    assert all(len(g) == M for g in res), "texts with fewer than M valid paraphrases"
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(canon=t, j=j, paraphrase=p) for t, g in zip(T, res) for j, p in enumerate(g)]) \
        .to_csv(OUT / "paraphrases.csv", index=False)


def embed():
    from stare.text import encode
    P = pd.read_csv(OUT / "paraphrases.csv").set_index(["canon", "j"]).paraphrase
    for y in YEARS:
        prep = WORK / f"xtraffic_{y}"
        texts = pd.read_csv(prep / "texts.csv").sort_values("text_id")
        para = [P[(t, j)] for t in texts.fact_text for j in range(M)]          # row text_id * M + j
        np.save(prep / "para_emb_bert.npy", encode(para))


if __name__ == "__main__":
    {"generate": generate, "embed": embed}[sys.argv[1]]()
