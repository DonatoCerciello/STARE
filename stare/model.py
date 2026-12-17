"""Models: the text-free stage 1 (E, E-nb) and the stage-2 text heads (STARE and its controls, Attention+features,
MM-TSFlib-style fusion).

Every head maps the facts admissible at an origin to a correction p(o) in R^H that is added to the frozen stage-1
forecast b(o). Facts enter as integer ids into per-text tables (embedding, LLM sign); -1 marks an empty slot.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# STARE defaults
K, D_Z, TAU = 32, 64, 0.1                      # topics, projection size, softmax temperature
N_AUX, N_NEIGH, ENT_W, LAM_CL = 512, 5, 2.0, 0.1   # L_cl: facts per step, BERT neighbours, entropy weight, weight


# ---------------------------------------------------------------------------------------------- stage 1
class Decomp(nn.Module):
    """Moving-average trend / remainder decomposition with edge padding (Autoformer, as used by DLinear)."""

    def __init__(self, k: int = 25):
        super().__init__()
        self.k, self.avg = k, nn.AvgPool1d(k, 1)

    def forward(self, x):                      # x (B, L, C)
        pad = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, pad, 1), x, x[:, -1:].repeat(1, pad, 1)], 1)
        trend = self.avg(xp.permute(0, 2, 1)).permute(0, 2, 1)
        return x - trend, trend


class DLinear(nn.Module):
    """DLinear (Zeng et al., AAAI 2023): two linear maps L -> H, on the remainder and on the trend (600 parameters
    for L = 24, H = 12). With n_extra > 0 it also reads extra channels (E-nb: four neighbouring sensors and four
    missing-neighbour flags) through their own maps, initialised at zero so that it starts as DLinear."""

    def __init__(self, L: int, H: int, n_extra: int = 0):
        super().__init__()
        self.decomp = Decomp(25)
        self.lin_s, self.lin_t = nn.Linear(L, H), nn.Linear(L, H)
        self.lin_s.weight = nn.Parameter(torch.ones(H, L) / L)
        self.lin_t.weight = nn.Parameter(torch.ones(H, L) / L)
        self.n_extra = n_extra
        if n_extra:
            self.W_s = nn.Parameter(torch.zeros(n_extra, H, L))
            self.W_t = nn.Parameter(torch.zeros(n_extra, H, L))

    def forward(self, x):                      # x (B, L) or (B, L, 1 + n_extra)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        s, t = self.decomp(x)
        s, t = s.permute(0, 2, 1), t.permute(0, 2, 1)
        out = self.lin_s(s[:, 0]) + self.lin_t(t[:, 0])
        if self.n_extra:
            out = out + torch.einsum("bcl,chl->bh", s[:, 1:], self.W_s) + torch.einsum("bcl,chl->bh", t[:, 1:], self.W_t)
        return out


class Stage1(nn.Module):
    """b(o) = (1 - w) DLinear(x_o) + w pi(o) + beta   (Eq. 2). beta is a learned constant (traffic only)."""

    def __init__(self, L: int, H: int, w: float, bias: bool, n_extra: int = 0):
        super().__init__()
        self.w = w
        self.ts = DLinear(L, H, n_extra)
        self.beta = nn.Parameter(torch.zeros(H)) if bias else None

    def forward(self, x, prior):
        b = (1 - self.w) * self.ts(x) + self.w * prior
        return b + self.beta if self.beta is not None else b


# ---------------------------------------------------------------------------------------------- text heads
class TopicHead(nn.Module):
    """STARE and the topic controls (Sec. III-C/D and IV-B).

    learned memberships (STARE):  z_f = MLP(e_f)/||.||, q_fk = softmax_k(z_f . c_k / tau), shaped by L_cl (Eq. 4);
    fixed memberships (controls): q given as a (n_texts, K) matrix (One-topic, Position-2, Identity topics,
                                  Event x position, Event-only);
    permuted (Permuted topics):   each text enters with the memberships of another text (fixed permutation),
                                  with its own sign.
    Readout (Eq. 6): S_k(o) = sum_f q_fk s_f, p(o) = sum_k S_k(o) a_k; profiles start at zero and there is no bias, so
    a window without signed facts receives exactly the stage-1 forecast. Group lasso gamma * sum_k ||a_k|| (Eq. 7).
    """

    def __init__(self, H: int, emb: np.ndarray, sign: np.ndarray, dev_ids: np.ndarray, seed: int, gamma: float = 0.0,
                 fixed_q: np.ndarray | None = None, permute: bool = False, device: str = "cuda"):
        super().__init__()
        self.register_buffer("E", torch.as_tensor(emb, dtype=torch.float32))
        self.register_buffer("s", torch.as_tensor(sign, dtype=torch.float32))
        self.gamma, self.learned = gamma, fixed_q is None
        n = len(emb)
        rng = np.random.default_rng(seed)
        self.register_buffer("perm", torch.as_tensor(rng.permutation(n) if permute else np.arange(n)))
        if self.learned:
            self.register_buffer("dev", torch.as_tensor(dev_ids))
            Ed = F.normalize(self.E[self.dev], dim=1)
            S = Ed @ Ed.T
            S.fill_diagonal_(-2)
            self.register_buffer("neigh", S.topk(N_NEIGH, dim=1).indices)
            self.proj = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, D_Z))
            self.protos = nn.Parameter(torch.zeros(K, D_Z))
            self.a = nn.Parameter(torch.zeros(K, H))
            self.gen = torch.Generator(device=device).manual_seed(int(seed))
            self.to(device)
            from sklearn.cluster import KMeans
            with torch.no_grad():
                z = self.z(self.E[self.dev]).cpu().numpy()
            c = KMeans(n_clusters=K, n_init=4, random_state=int(seed)).fit(z).cluster_centers_
            self.protos.data.copy_(F.normalize(torch.as_tensor(c, dtype=torch.float32, device=device), dim=1))
        else:
            self.register_buffer("Q", torch.as_tensor(fixed_q, dtype=torch.float32))
            self.a = nn.Parameter(torch.zeros(fixed_q.shape[1], H))
            self.to(device)

    def z(self, e):
        return F.normalize(self.proj(e), dim=-1)

    def q_from_z(self, z):
        return torch.softmax(z @ F.normalize(self.protos, dim=1).T / TAU, dim=-1)

    def memberships(self, f=None):
        """q of the texts f (all texts if None), permutation applied."""
        f = torch.arange(len(self.E), device=self.E.device) if f is None else f
        ff = self.perm[f]
        return self.q_from_z(self.z(self.E[ff])) if self.learned else self.Q[ff]

    def topic_votes(self, fi):
        mask = (fi >= 0).float()
        f = fi.clamp(min=0)
        q = self.memberships(f) * mask.unsqueeze(-1)                      # (B, F, K)
        return torch.einsum("bf,bfk->bk", self.s[f] * mask, q)            # S_k(o)

    def forward(self, fi):
        """fi (B, F) text ids of the admissible facts (-1 = empty) -> p (B, H), penalty."""
        if fi.shape[1] == 0 or not bool((fi >= 0).any()):
            return torch.zeros(fi.shape[0], self.a.shape[1], device=self.a.device), self.a.new_zeros(())
        p = self.topic_votes(fi) @ self.a
        pen = self.gamma * self.a.norm(dim=1).sum() if self.gamma else p.new_zeros(())
        if self.training and self.learned:
            pen = pen + LAM_CL * self.l_cl()
        return p, pen

    def contributions(self, fi):
        """Exact per-topic decomposition v_k(o) = S_k(o) a_k: (B, K, H); sums to p."""
        return self.topic_votes(fi)[:, :, None] * self.a[None]

    def l_cl(self):
        """Neighbour-consistency loss (Eq. 4) on N_AUX development texts; f+ among the 5 BERT neighbours of f."""
        dev = self.E.device
        pos = torch.randint(0, len(self.dev), (N_AUX,), device=dev, generator=self.gen)
        qs = self.q_from_z(self.z(self.E[self.dev[pos]]))
        j = torch.randint(0, N_NEIGH, (N_AUX,), device=dev, generator=self.gen)
        qn = self.q_from_z(self.z(self.E[self.dev[self.neigh[pos, j]]]))
        cons = -torch.log((qs * qn).sum(1).clamp_min(1e-8)).mean()
        pm = qs.mean(0)
        ent = -(pm * torch.log(pm.clamp_min(1e-8))).sum()
        return cons - ENT_W * ent

    def cached(self):
        """Deployment table: memberships (n_texts x K, permutation applied) and profiles A (K x H)."""
        with torch.no_grad():
            return self.memberships().cpu().numpy(), self.a.detach().cpu().numpy()


class AttentionHead(nn.Module):
    """Attention+features (XTraffic reference): per fact x_f = LN(W e_event) + V [is_new, sign, severity, position,
    distance, age, sign*position]; attention pooling over the admissible facts; [pooled; log(1+n); log(1+n_new)] ->
    MLP -> p (last layer at zero). p = 0 without facts."""

    def __init__(self, H: int, event_emb: np.ndarray, d: int = 128):
        super().__init__()
        self.register_buffer("emb", torch.as_tensor(event_emb, dtype=torch.float32))
        self.proj, self.ln, self.struct = nn.Linear(768, d), nn.LayerNorm(d), nn.Linear(7, d)
        self.att, self.qv = nn.Linear(d, d), nn.Parameter(0.02 * torch.randn(d))
        self.empty = nn.Parameter(torch.zeros(d))
        self.mlp = nn.Sequential(nn.Linear(d + 2, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, H))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, f):
        mask = f["mask"]
        if mask.shape[1] == 0 or not bool(mask.any()):
            return torch.zeros(mask.shape[0], self.mlp[-1].out_features, device=mask.device), None
        x = self.ln(self.proj(self.emb[f["event"]])) + self.struct(f["struct"])
        sc = (torch.tanh(self.att(x)) @ self.qv).masked_fill(~mask, -1e9)
        a = torch.softmax(sc, 1) * mask
        has = mask.any(1, keepdim=True)
        pooled = torch.where(has, (a.unsqueeze(-1) * x).sum(1), self.empty.expand(len(x), -1))
        cnt = torch.stack([torch.log1p(mask.sum(1).float()),
                           torch.log1p((mask & (f["struct"][..., 0] > 0)).sum(1).float())], 1)
        return self.mlp(torch.cat([pooled, cnt], 1)) * has, None


class MMTSFHead(nn.Module):
    """MM-TSFlib-style embedding fusion (Liu et al., NeurIPS 2024), trained in two stages: the prompt
    "Make predictions about the future based on the following information: <facts>" -> frozen BERT input-token
    embeddings -> MLP([768, 96, H], dropout 0.3) -> mean over tokens (padding included) -> z-score over the horizon.
    The fused forecast is (1 - w) DLinear + w (norm(p) + prior), i.e. stage 1 plus w * norm(p)."""

    def __init__(self, H: int, w: float):
        super().__init__()
        from transformers import BertModel
        from .text import BERT
        self.w = w
        self.wemb = BertModel.from_pretrained(BERT).get_input_embeddings().requires_grad_(False)
        self.l1, self.l2, self.drop = nn.Linear(768, 96), nn.Linear(96, H), nn.Dropout(0.3)

    def forward(self, ids):
        pe = self.l2(self.drop(F.relu(self.l1(self.wemb(ids)))))          # (B, T, H)
        p = pe.mean(1)
        p = p - p.mean(1, keepdim=True).detach()
        p = p / torch.sqrt(p.var(1, keepdim=True, unbiased=False) + 1e-5)
        return self.w * p, None
