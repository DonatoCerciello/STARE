"""Text side of STARE: frozen BERT embeddings and LLM signs.

Everything here depends only on the text, so it is computed once per distinct text and cached.
"""
from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BERT = "google-bert/bert-base-uncased"
MAX_TOK = 512


# ---------------------------------------------------------------------------------------------- BERT
def encode(texts: list[str], device: str = "cuda", batch: int = 32) -> np.ndarray:
    """Mean of the last-layer token states of a frozen bert-base-uncased (special tokens included, padding
    excluded). Texts longer than 512 tokens are split into chunks whose token states are pooled together.
    -> (n, 768) float32."""
    import torch
    from transformers import BertModel, BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(BERT)
    model = BertModel.from_pretrained(BERT).to(device).eval()
    cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    chunks, owner = [], []
    for i, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        for s in range(0, max(len(ids), 1), MAX_TOK - 2):
            chunks.append([cls] + ids[s:s + MAX_TOK - 2] + [sep])
            owner.append(i)
    owner = np.asarray(owner)
    sums = np.zeros((len(texts), 768))
    cnt = np.zeros(len(texts))
    order = np.argsort([len(c) for c in chunks])
    with torch.no_grad():
        for s in range(0, len(order), batch):
            sel = order[s:s + batch]
            L = max(len(chunks[j]) for j in sel)
            ids = torch.tensor([chunks[j] + [pad] * (L - len(chunks[j])) for j in sel], device=device)
            mask = (ids != pad).float()
            mask[:, 0] = 1.0
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            sh = (h * mask[..., None]).sum(1).double().cpu().numpy()
            m = mask.sum(1).double().cpu().numpy()
            for k, j in enumerate(sel):
                sums[owner[j]] += sh[k]
                cnt[owner[j]] += m[k]
    return (sums / cnt[:, None]).astype(np.float32)


# ---------------------------------------------------------------------------------------------- LLM
# The LLM runs behind an OpenAI-compatible server (llama.cpp `llama-server` was used), greedy decoding,
# thinking disabled, JSON constrained by a schema.
SERVER = "http://127.0.0.1:8091"

# Weekly data (Time-MMD and semi-synthetic): Qwen3.8-27B, prompt "P3" (relevance, direction, temporal status).
SYSTEM_WEEKLY = "You label short news facts for a forecasting study. Answer only with JSON."
TARGET = {"Energy": "weekly U.S. retail gasoline price",
          "Public_Health": "weekly percentage of outpatient visits for influenza-like illness in the U.S."}
USER_WEEKLY = ('Target variable: {target}. Fact: "{fact}".\n'
               'Answer with JSON with three fields.\n'
               '"temporal": "past" if the fact reports something that already happened or was already measured; "ongoing" if '
               'it describes a condition or trend still in progress when written, without an explicit forecast; "future" if it '
               'announces, forecasts or expects a future change; "background" if it is general knowledge, a causal relation, a '
               'definition or distant history.\n'
               '"direction": "up" or "down" if the fact implies that the target variable will go up or down in the coming '
               'weeks; otherwise "none". Use "none" for facts that are only about the past or are background.\n'
               '"relevant": true or false.')
SCHEMA_WEEKLY = {"type": "object", "properties": {"temporal": {"enum": ["past", "ongoing", "future", "background"]},
                                                  "direction": {"enum": ["up", "down", "none"]},
                                                  "relevant": {"type": "boolean"}},
                 "required": ["temporal", "direction", "relevant"]}

# XTraffic:Qwen3.8-27B, one call per CHP event type (the text without position and distance).
SYSTEM_EVENT = "You label traffic incident reports for a forecasting study. Answer only with JSON."
USER_EVENT = ('Event on a California freeway: "{fact}". Target variable: average speed of the vehicles passing the '
              'location of the event. Will this event make the traffic at the location of the event go faster or slower '
              'over the next hour? Answer with JSON: {{"relevant": true or false, "direction": "up" or "down" or "none", '
              '"severity": "low" or "medium" or "high"}}. Use "none" if the event does not affect the traffic flow.')
SCHEMA_EVENT = {"type": "object", "properties": {"relevant": {"type": "boolean"},
                                                 "direction": {"enum": ["up", "down", "none"]},
                                                 "severity": {"enum": ["low", "medium", "high"]}},
                "required": ["relevant", "direction", "severity"]}

_SOURCE = re.compile(r"\s*\[Source:[^\]]*\]\s*$")


def clean(text: str) -> str:
    """The LLM reads a fact without its trailing source tag."""
    return _SOURCE.sub("", str(text)).strip()


def chat(system: str, user: str, schema: dict, max_tokens: int = 96, server: str = SERVER, **extra) -> str:
    body = dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0, max_tokens=max_tokens, chat_template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "label", "schema": schema}})
    body.update(extra)
    req = urllib.request.Request(server + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def chat_many(system: str, users: list[str], schema: dict, workers: int = 16, **kw) -> list[str]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda u: chat(system, u, schema, **kw), users))


def _json(ans: str) -> dict:
    m = re.search(r"\{.*\}", ans, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def _bool(v) -> int:
    return int(v.lower() == "true") if isinstance(v, str) else int(bool(v))


def parse_weekly(ans: str) -> dict:
    j = _json(ans)
    t = str(j.get("temporal", "")).lower()
    return dict(temporal=t if t in ("past", "ongoing", "future", "background") else "", relevant=_bool(j.get("relevant")),
                direction={"up": 1, "down": -1}.get(str(j.get("direction", "none")).lower(), 0))


def parse_event(ans: str) -> dict:
    j = _json(ans)
    return dict(relevant=_bool(j.get("relevant")),
                direction={"up": 1, "down": -1}.get(str(j.get("direction", "none")).lower(), 0),
                severity={"low": 1, "medium": 2, "high": 3}.get(str(j.get("severity", "")).lower(), 0))


def weekly_sign(temporal: str, relevant: int, direction: int) -> int:
    """Eq. (5): s_f = u_f * r_f * 1[temporal in {ongoing, future}]."""
    return int(direction) * int(relevant) * int(temporal in ("ongoing", "future"))
