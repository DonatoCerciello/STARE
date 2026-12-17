"""Two-stage training: stage 1 fits the text-free forecaster E on the series alone; stage 2 keeps it frozen
and trains only a text head. Since a head without admissible facts returns zero, every difference from E is caused
by the text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .model import AttentionHead, MMTSFHead, Stage1, TopicHead


@dataclass
class Config:
    """Optimisation settings. Weekly data: batch 4, up to 100 epochs, patience 5 (MM-TSFlib's loop);
    traffic: batch 512, up to 15 epochs, patience 3. Adam: 1e-4 for DLinear, 1e-3 for text heads and beta."""
    batch: int
    epochs: int
    patience: int
    lr_ts: float = 1e-4
    lr_head: float = 1e-3
    device: str = "cuda"
    batched_val: bool = False     # MM-TSFlib: shuffled batches, last incomplete batch dropped, mean of batch MSEs


WEEKLY = Config(batch=4, epochs=100, patience=5, batched_val=True)
TRAFFIC = Config(batch=512, epochs=15, patience=3)


# ---------------------------------------------------------------------------------------------- tasks
class WeeklyTask:
    """Windows of a weekly dataset. arm 'C' = facts admissible at o; 'calendar' = facts admissible at o - 2H."""
    L, H = 24, 12

    def __init__(self, data, arm: str = "C", device: str = "cuda"):
        self.data, self.dev = data, device
        shift = 2 * self.H if arm == "calendar" else 0
        self.W = {sp: data.windows(sp, shift) for sp in ("train", "val", "test")}
        self.text_sign = None

    def n(self, split):
        return len(self.W[split]["o"])

    def informed(self, split):
        return self.W[split]["inf"]

    def batch(self, split, idx, text=True, W=None):
        W = W or self.W[split]
        t = lambda a, dt=torch.float32: torch.as_tensor(a[idx], dtype=dt, device=self.dev)
        fi = W["fi"][idx] if text else np.full((len(idx), 0), -1)
        f = dict(fi=torch.as_tensor(fi, device=self.dev))
        f["prompts"] = (lambda: self.data.prompts(fi))
        return t(W["x"]), t(W["y"]), t(W["prior"]), f

    def windows_shifted(self, split, shift):
        return self.data.windows(split, shift)


class TrafficTask:
    """Windows of XTraffic. persistence in 5-min steps; arm 'calendar' reads the facts at o - 2H; neighbours adds the
    four neighbouring sensors and their missing flags to the stage-1 input (E-nb)."""
    L, H = 24, 12

    def __init__(self, data, persistence: int, arm: str = "C", neighbours: bool = False, device: str = "cuda"):
        self.data, self.dev, self.pers, self.nbr = data, device, persistence, neighbours
        self.shift = 2 * self.H if arm == "calendar" else 0
        self.W = {sp: data.windows(sp, persistence, self.shift) for sp in ("train", "val", "test")}
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
        self.z = t(data.z)
        self.kf, self.tid, self.event = t(data.f_kf, torch.long), t(data.f_tid, torch.long), t(data.f_event, torch.long)
        self.sign, self.sev, self.pos, self.dist = t(data.f_sign), t(data.f_sev), t(data.f_pos), t(data.f_dist)
        if neighbours:
            self.nb, self.nbm = t(data.nb), t(data.nb_missing)

    def n(self, split):
        return len(self.W[split]["o"])

    def informed(self, split):
        return self.W[split]["inf"]

    def windows_shifted(self, split, shift):
        return self.data.windows(split, self.pers, shift)

    def batch(self, split, idx, text=True, W=None):
        from .xtraffic import N_WEEKS, WEEK, INFORMED_AGE
        W = W or self.W[split]
        dev, L, H = self.dev, self.L, self.H
        s, o = torch.as_tensor(W["s"][idx], device=dev), torch.as_tensor(W["o"][idx], device=dev)
        k = torch.arange(H, device=dev)
        tt = o[:, None] - L + torch.arange(L, device=dev)[None, :]
        x = self.z[s[:, None], tt]
        y = self.z[s[:, None], o[:, None] + k[None, :]]
        pr = torch.stack([self.z[s[:, None], o[:, None] + k[None, :] - j * WEEK] for j in range(1, N_WEEKS + 1)]).mean(0)
        if self.nbr:
            c = torch.arange(self.nb.shape[1], device=dev)
            xn = self.nb[s[:, None, None], c[None, :, None], tt[:, None, :]]
            m = self.nbm[s][:, :, None].expand(-1, -1, L)
            x = torch.cat([x[:, None, :], xn, m], 1).permute(0, 2, 1).contiguous()
        fi = torch.as_tensor(W["fi"][idx], device=dev)
        if not text:
            fi = torch.full_like(fi, -1)
        mask = fi >= 0
        g = fi.clamp(min=0)
        age = ((o - W["shift"])[:, None] - self.kf[g]).float()
        sg, ps = self.sign[g], self.pos[g]
        struct = torch.stack([(age == 0).float(), sg, self.sev[g], ps, self.dist[g], age / (INFORMED_AGE - 1), sg * ps], -1)
        f = dict(fi=torch.where(mask, self.tid[g], -1), mask=mask, event=self.event[g],
                 struct=struct * mask.unsqueeze(-1))
        D = self.data
        fi_np, src = W["fi"][idx], W["o"][idx] - W["shift"]

        def prompts():
            out = []
            for row, oo in zip(fi_np, src):
                facts = [f"{5 * (oo - D.f_kf[j])} minutes ago: {D.texts.fact_text[D.F.text_id.values[j]]}" for j in row if j >= 0]
                out.append("Make predictions about the future based on the following information: " +
                           ("Available facts are as follows: " + "; ".join(facts) + ";" if text and facts else "NA"))
            return out
        f["prompts"] = prompts
        return x, y, pr, f


# ---------------------------------------------------------------------------------------------- heads
def make_head(kind: str, task, seed: int, gamma: float = 0.0, w: float = 0.0, fixed: str | None = None):
    """kind: 'stare' (learned topics), 'permuted' (STARE, memberships of another text), 'fixed' (memberships given by
    `fixed`: one | position | identity | event_position | event; weekly data: one only), 'attention', 'mmtsflib'."""
    torch.manual_seed(seed)
    d = task.data
    emb, sign = d.txt_emb, d.txt_sign
    if kind in ("stare", "permuted"):
        return TopicHead(task.H, emb, sign, d.dev_text_ids(), seed, gamma, permute=kind == "permuted", device=task.dev)
    if kind == "fixed":
        Q = d.onehot(fixed) if hasattr(d, "onehot") else np.ones((len(emb), 1), np.float32)
        return TopicHead(task.H, emb, sign, d.dev_text_ids(), seed, gamma, fixed_q=Q, device=task.dev)
    if kind == "attention":
        return AttentionHead(task.H, d.ev_emb).to(task.dev)
    if kind == "mmtsflib":
        return MMTSFHead(task.H, w).to(task.dev)
    raise ValueError(kind)


class Tokens:
    """Token ids of the MM-TSFlib prompts (cached per prompt)."""

    def __init__(self, device):
        from transformers import BertTokenizerFast
        from .text import BERT
        self.tok, self.cache, self.dev = BertTokenizerFast.from_pretrained(BERT), {}, device

    def __call__(self, prompts):
        ids = []
        for p in prompts:
            if p not in self.cache:
                self.cache[p] = self.tok(f"<|start_prompt|{p}<|<end_prompt>|>", truncation=True, max_length=1024)["input_ids"]
            ids.append(self.cache[p])
        T = max(len(i) for i in ids)
        return torch.tensor([i + [self.tok.pad_token_id] * (T - len(i)) for i in ids], device=self.dev)


def head_forward(head, f, tokens=None):
    if isinstance(head, TopicHead):
        return head(f["fi"])
    if isinstance(head, AttentionHead):
        return head(f)
    return head(tokens(f["prompts"]()))


# ---------------------------------------------------------------------------------------------- loops
def _loop(task, cfg: Config, seed: int, forward, params_groups, early_tol: float):
    """Shared training loop with early stopping on the validation MSE; returns the best state of `modules`."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(params_groups)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(cfg.epochs):
        perm = rng.permutation(task.n("train"))
        if cfg.batched_val:                                   # MM-TSFlib drops the last incomplete batch
            perm = perm[: len(perm) // cfg.batch * cfg.batch]
        losses = []
        for i in range(0, len(perm), cfg.batch):
            out, y, pen = forward("train", perm[i:i + cfg.batch], True)
            loss = ((out - y) ** 2).mean() + (pen if pen is not None else 0.0)
            if loss.requires_grad:
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(float(loss))
        if cfg.batched_val:
            vp = rng.permutation(task.n("val"))
            with torch.no_grad():
                v = float(np.mean([float(((o - y) ** 2).mean()) for o, y, _ in
                                   (forward("val", vp[i:i + cfg.batch], False)
                                    for i in range(0, len(vp) // cfg.batch * cfg.batch, cfg.batch))]))
        else:
            v = evaluate_mse(task, lambda sp, idx: forward(sp, idx, False)[:2], "val")
        hist.append(dict(epoch=ep + 1, train=float(np.mean(losses)), val=v))
        print(hist[-1], flush=True)
        if v < best - early_tol:
            best, bad, best_state = v, 0, forward.state()
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    forward.load(best_state)
    return hist


def evaluate_mse(task, fwd, split, chunk=2048):
    with torch.no_grad():
        err = [((o - y) ** 2).mean(1).cpu().numpy() for o, y in
               (fwd(split, np.arange(i, min(i + chunk, task.n(split)))) for i in range(0, task.n(split), chunk))]
    return float(np.concatenate(err).mean())


class _Fwd:
    def __init__(self, fn, modules):
        self.fn, self.modules = fn, modules

    def __call__(self, split, idx, train):
        for m in self.modules:
            m.train(train)
        return self.fn(split, idx)

    def state(self):
        return [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in self.modules]

    def load(self, st):
        for m, s in zip(self.modules, st):
            m.load_state_dict(s)


def train_stage1(task, w: float, seed: int, cfg: Config, bias: bool) -> Stage1:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_extra = 8 if getattr(task, "nbr", False) else 0
    E = Stage1(task.L, task.H, w, bias, n_extra).to(cfg.device)

    def fn(split, idx):
        x, y, pr, _ = task.batch(split, idx, text=False)
        return E(x, pr), y, None
    groups = [dict(params=E.ts.parameters(), lr=cfg.lr_ts)] + ([dict(params=[E.beta], lr=cfg.lr_head)] if bias else [])
    E.history = _loop(task, cfg, seed, _Fwd(fn, [E]), groups, early_tol=1e-6 if bias else 0.0)
    return E


def train_stage2(task, E: Stage1, head, seed: int, cfg: Config):
    E.eval()
    for p in E.parameters():
        p.requires_grad_(False)
    tokens = Tokens(cfg.device) if isinstance(head, MMTSFHead) else None

    def fn(split, idx):
        x, y, pr, f = task.batch(split, idx)
        with torch.no_grad():
            b = E(x, pr)
        p, pen = head_forward(head, f, tokens)
        return b + p, y, pen
    params = [p for p in head.parameters() if p.requires_grad]
    head.history = _loop(task, cfg, seed, _Fwd(fn, [head]), [dict(params=params, lr=cfg.lr_head)],
                         early_tol=1e-6 if isinstance(task, TrafficTask) else 0.0)
    head.tokens = tokens
    return head


def predict(task, E: Stage1, head=None, split="test", W=None, text=True, chunk=2048):
    """-> forecast, stage-1 forecast, target (n, H) in standardized units."""
    E.eval()
    if head is not None:
        head.eval()
    W = W or task.W[split]
    n = len(W["o"])
    P, B, Y = [], [], []
    with torch.no_grad():
        for i in range(0, n, chunk):
            idx = np.arange(i, min(i + chunk, n))
            x, y, pr, f = task.batch(split, idx, text=text, W=W)
            b = E(x, pr)
            p = head_forward(head, f, getattr(head, "tokens", None))[0] if head is not None else torch.zeros_like(b)
            P.append((b + p).cpu().numpy()); B.append(b.cpu().numpy()); Y.append(y.cpu().numpy())
    return np.concatenate(P), np.concatenate(B), np.concatenate(Y)


def save_run(out: Path, key: str, info: dict, arrays: dict):
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "preds" / f"{key}.npz", **arrays)
    (out / "runs" / f"{key}.json").write_text(json.dumps(info, indent=1))
