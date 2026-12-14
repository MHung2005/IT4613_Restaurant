"""PyTorch network shared by MVNR-Rating and ST-MVNR-Rating (Step 3: the MVNR path).

Architecture (``mvnr_rating_algorithm (1).md`` section 3):

* :class:`ItemEncoder`   three views -> ``R^d`` (categories: Linear+ReLU, attributes & price: 2-layer MLP with Dropout,
  frozen Sentence-BERT text: Linear+ReLU), fused by view-level additive attention into ``r_i``.
* :class:`UserEncoder`   ``r~_m = LayerNorm(r_{i_m} + E_star[s_m])``; multi-head self-attention with a padding mask;
  ``h_m = LayerNorm(r~_m + MHSA)``; additive-attention pooling into ``u``. **No user id**: ``u`` only depends on the
  history, so a new user is handled by fold-in.
* :class:`MVNRNet`       ``y_hat = sigmoid(u . r_c + b_c + b_0)`` with a free per-item bias ``b_i = nn.Embedding(N, 1)``
  over the CF universe (an item without training signal has no learned bias: unseen items are out of scope).

Empty history (``|H_u| = 0``): the spec sets ``u = 0``. Rows without any valid history item skip the softmax entirely
(it would be NaN on an all-masked row) and their ``u`` is exactly zero, so ``y_hat = sigmoid(b_c + b_0)``.

Item features (``cat``, ``attr``, ``txt``) are **buffers**, not parameters: they are frozen inputs and are not part of
``Theta``. ``named_theta()`` lists the regularised parameters explicitly (Q9): every trainable parameter of the item
encoder, ``E_star``, the user encoder, the item biases and ``b_0``.

ST-MVNR (``st_mvnr_rating_algorithm.md``) is a separate pair of classes, :class:`STMVNRConfig` /
:class:`STMVNRNet`, that extend the MVNR path (Step 5):

* time-aware pooling: ``beta = softmax(a_m + ln(w_m + eps))`` with ``w_m = exp(-ln2 / H_t * max(0, t_ref - t_m))``;
* :class:`GeoReEncoder`: single-head attention of the candidate ``r_c`` over the rating-augmented history ``r~_m`` with
  the penalty ``gamma * log(1 + d(c, i_m))`` (``gamma = softplus(gamma~)``), ``r_geo = LayerNorm(r_c + g_c)``;
* ``y_hat = sigmoid(u . r_geo + b_c + b_0)`` and a two-tier ranking (:meth:`STMVNRNet.score_two_tier`).

``MVNRConfig(use_time=True)`` / ``MVNRConfig(use_geo=True)`` keep raising ``NotImplementedError`` (use
``STMVNRConfig``), so that nobody mistakes an MVNR network for an ST-MVNR one; ``MVNRNet`` and
``UserEncoder.forward`` behave exactly as before.
A missing coordinate (NaN in ``xy``) makes the distance unknown: its geo penalty is 0 (that pair is attended by content
only), never NaN. An empty history gives ``g_c = 0`` and ``u = 0``, as in MVNR.

Everything here is index-space agnostic: item ids are CF columns (``split.items``), the same space as the features of
:mod:`recsys.data.mvnr_features` and the histories of :mod:`recsys.models.mvnr_data`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)

N_STARS = 5  # E_star has one row per star level 1..5


@dataclass(frozen=True)
class MVNRConfig:
    d: int = 64
    heads: int = 4
    dropout: float = 0.1  # only inside the attribute MLP, as in the spec
    hidden: int | None = None  # width of the attribute MLP; None -> d
    use_time: bool = False  # ST-MVNR time-aware pooling (Step 5)
    use_geo: bool = False  # ST-MVNR geo re-encoder (Step 5)

    def _check_architecture(self) -> None:
        if self.d < 1 or self.heads < 1 or self.d % self.heads:
            raise ValueError(f"d={self.d} must be a positive multiple of heads={self.heads}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def __post_init__(self):
        self._check_architecture()
        if self.use_time or self.use_geo:
            raise NotImplementedError("use_time / use_geo belong to ST-MVNR: use STMVNRConfig")


@dataclass(frozen=True)
class STMVNRConfig(MVNRConfig):
    """ST-MVNR architecture: MVNR plus time-aware pooling (``use_time``) and the geo re-encoder (``use_geo``)."""

    use_time: bool = True
    use_geo: bool = True
    half_life: float = 365.0  # H_t in days (spec: 180 or 365)
    gamma_init: float = 1.0  # initial gamma = softplus(gamma~) (spec: 1.0, then learned)
    time_eps: float = 1e-8  # eps of ln(w + eps)

    def __post_init__(self):
        self._check_architecture()
        if not self.half_life > 0 or not self.gamma_init > 0 or not self.time_eps > 0:
            raise ValueError("half_life, gamma_init and time_eps must be > 0")


class ItemEncoder(nn.Module):
    """Multi-view item encoder: ``r_i = sum_m alpha_i^(m) v_i^(m)`` over the views (cat, attr, txt)."""

    def __init__(self, cat: np.ndarray, attr: np.ndarray, txt: np.ndarray, cfg: MVNRConfig):
        super().__init__()
        if not (len(cat) == len(attr) == len(txt)):
            raise ValueError("cat, attr and txt must have one row per item")
        d, hidden = cfg.d, cfg.hidden or cfg.d
        for name, m in (("cat", cat), ("attr", attr), ("txt", txt)):
            self.register_buffer(name, torch.as_tensor(np.asarray(m), dtype=torch.float32), persistent=True)
        self.cat_proj = nn.Linear(cat.shape[1], d)
        self.attr_mlp = nn.Sequential(nn.Linear(attr.shape[1], hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(hidden, d))
        self.txt_proj = nn.Linear(txt.shape[1], d)
        self.view_w = nn.Linear(d, d)  # W_v, b_v
        self.view_q = nn.Linear(d, 1, bias=False)  # q_v

    @property
    def n_items(self) -> int:
        return self.cat.shape[0]

    def views(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``v`` of shape ``(*ids.shape, 3, d)`` (cat, attr, txt) and the view weights ``alpha`` ``(*ids.shape, 3)``."""
        v = torch.stack([torch.relu(self.cat_proj(self.cat[ids])), self.attr_mlp(self.attr[ids]),
                         torch.relu(self.txt_proj(self.txt[ids]))], dim=-2)
        alpha = torch.softmax(self.view_q(torch.tanh(self.view_w(v))).squeeze(-1), dim=-1)
        return v, alpha

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        v, alpha = self.views(ids)
        return (alpha.unsqueeze(-1) * v).sum(dim=-2)


class UserEncoder(nn.Module):
    """Rating-aware history encoder (NRMS-style, no user id). Returns ``u`` of shape ``(B, d)``."""

    def __init__(self, cfg: MVNRConfig):
        super().__init__()
        d = cfg.d
        self.star_emb = nn.Embedding(N_STARS, d)  # E_star
        self.norm_in = nn.LayerNorm(d)
        self.mhsa = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.norm_out = nn.LayerNorm(d)
        self.pool_w = nn.Linear(d, d)  # W_u, b_u
        self.pool_q = nn.Linear(d, 1, bias=False)  # q_u

    def encode(self, r_hist: torch.Tensor, star: torch.Tensor, mask: torch.Tensor,
               log_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(u, r~)``: ``r_hist`` (B, L, d) item vectors, ``star`` (B, L) in 1..5 at valid slots, ``mask`` (B, L) True
        = real. ``log_w`` (B, L) is the optional ST-MVNR time bias ``ln(w_m + eps)`` added to the pooling logits."""
        has = mask.any(dim=1)
        s = star.round().long() - 1
        if (mask & ((s < 0) | (s >= N_STARS))).any():
            raise ValueError("history stars must be in 1..5 at every valid slot")
        s = torch.where(mask, s, torch.zeros_like(s))
        rt = self.norm_in(r_hist + self.star_emb(s))
        # A row with no valid item would be fully masked (NaN output): leave it unmasked, its result is discarded below.
        att, _ = self.mhsa(rt, rt, rt, key_padding_mask=~mask & has[:, None], need_weights=False)
        h = self.norm_out(rt + att)
        a = self.pool_q(torch.tanh(self.pool_w(h))).squeeze(-1)
        if log_w is not None:
            a = a + log_w
        a = a.masked_fill(~mask, float("-inf"))
        a = torch.where(has[:, None], a, torch.zeros_like(a))  # empty rows: finite logits, result zeroed below
        beta = torch.softmax(a, dim=1)
        return (beta.unsqueeze(-1) * h).sum(dim=1) * has.unsqueeze(-1), rt  # u = 0 for an empty history

    def forward(self, r_hist: torch.Tensor, star: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.encode(r_hist, star, mask)[0]


class MVNRNet(nn.Module):
    """Item encoder + user encoder + predictor with item biases ``b_i`` and a global bias ``b_0``."""

    def __init__(self, cat: np.ndarray, attr: np.ndarray, txt: np.ndarray, cfg: MVNRConfig | None = None):
        super().__init__()
        self.cfg = cfg or MVNRConfig()
        self.item_enc = ItemEncoder(cat, attr, txt, self.cfg)
        self.item_bias = nn.Embedding(self.item_enc.n_items, 1)  # b_i, free per-item scalar over the CF universe
        nn.init.zeros_(self.item_bias.weight)
        self.user_enc = UserEncoder(self.cfg)
        self.b0 = nn.Parameter(torch.zeros(()))  # global bias

    @classmethod
    def from_features(cls, features, cfg: MVNRConfig | None = None) -> MVNRNet:
        """Build from :class:`recsys.data.mvnr_features.ItemFeatures` (attributes first-class, text frozen)."""
        return cls(features.cat, features.attr, features.txt, cfg)

    @property
    def n_items(self) -> int:
        return self.item_enc.n_items

    # ---- encoders ----
    def encode_items(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(r, b)`` for CF columns ``ids`` of any shape: ``r`` is ``(*ids.shape, d)``, ``b`` is ``ids.shape``."""
        return self.item_enc(ids), self.item_bias(ids).squeeze(-1)

    def encode_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Offline item cache of the spec: ``R`` (N, d) and ``b`` (N,)."""
        return self.encode_items(torch.arange(self.n_items, device=self.b0.device))

    def encode_user(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                    R: torch.Tensor | None = None) -> torch.Tensor:
        """``u`` (B, d). ``R`` is an optional cache from :meth:`encode_all` (inference); otherwise items are encoded."""
        r_hist = self.item_enc(hist_item) if R is None else R[hist_item]
        return self.user_enc(r_hist, hist_star, hist_mask)

    # ---- predictor ----
    def logits(self, u: torch.Tensor, cand: torch.Tensor, R: torch.Tensor | None = None,
               b: torch.Tensor | None = None) -> torch.Tensor:
        """``u . r_c + b_c + b_0`` for candidates ``cand`` (B, C): returns (B, C) pre-sigmoid scores."""
        r_c, b_c = self.encode_items(cand) if R is None else (R[cand], b[cand])
        return (u.unsqueeze(1) * r_c).sum(dim=-1) + b_c + self.b0

    def forward(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                cand: torch.Tensor) -> torch.Tensor:
        """Pre-sigmoid scores (B, C) of the candidates; ``y_hat = sigmoid(forward(...))``."""
        return self.logits(self.encode_user(hist_item, hist_star, hist_mask), cand)

    def score_all(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                  R: torch.Tensor | None = None, b: torch.Tensor | None = None) -> torch.Tensor:
        """Full-ranking scores ``sigmoid(U R^T + b + b_0)`` of shape (B, N). Seen items are masked by the caller."""
        if R is None or b is None:
            R, b = self.encode_all()
        u = self.encode_user(hist_item, hist_star, hist_mask, R)
        return torch.sigmoid(u @ R.T + b + self.b0)

    @staticmethod
    def to_rating(y_hat: torch.Tensor) -> torch.Tensor:
        """``r_hat = clip(5 * y_hat, 1, 5)``."""
        return torch.clamp(5.0 * y_hat, 1.0, 5.0)

    # ---- regularisation scope ----
    def named_theta(self) -> dict[str, nn.Parameter]:
        """The parameters of ``Theta`` in ``lambda * ||Theta||^2``, listed module by module (Q9)."""
        theta: dict[str, nn.Parameter] = {}
        for prefix, module in (("item_enc", self.item_enc), ("item_bias", self.item_bias),
                               ("user_enc", self.user_enc)):  # user_enc includes E_star, LayerNorms, MHSA, pooling
            theta.update({f"{prefix}.{n}": p for n, p in module.named_parameters()})
        theta["b0"] = self.b0
        return theta

    def theta_sq_norm(self) -> torch.Tensor:
        """``sum ||theta||_2^2`` over :meth:`named_theta` (the caller multiplies by lambda; no batch-size division)."""
        return sum((p**2).sum() for p in self.named_theta().values())


# ---- ST-MVNR -----------------------------------------------------------------------------------------------------

class GeoContext(NamedTuple):
    """What the geo re-encoder reads from a history: ``r~_m`` (B, L, d), plane coordinates (B, L, 2), mask (B, L)."""

    rt: torch.Tensor
    xy: torch.Tensor
    mask: torch.Tensor


class GeoReEncoder(nn.Module):
    """``r_geo = LayerNorm(r_c + g_c)``: the candidate attends the rating-augmented history by content and distance.

    ``e_{c,m} = (W_q r_c)(W_k r~_m) / sqrt(d) - gamma * log(1 + dist)``, ``g_c = sum_m softmax(e)_m W_v r~_m``,
    ``gamma = softplus(gamma~) > 0``. Single head, no bias in the projections (as in the spec). NaN distances (a missing
    coordinate) get a zero penalty; an empty history gives ``g_c = 0`` (no NaN from an all-masked softmax).
    """

    def __init__(self, cfg: STMVNRConfig):
        super().__init__()
        d = cfg.d
        self.d = d
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.gamma_init))))  # softplus^-1(gamma_init)
        self.norm = nn.LayerNorm(d)

    @property
    def gamma(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.gamma_raw)

    def attention(self, r_c: torch.Tensor, rt: torch.Tensor, mask: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        """``omega`` (B, C, L): rows sum to 1 over the valid history slots (all zeros for an empty history)."""
        known = torch.isfinite(dist)
        penalty = torch.log1p(torch.where(known, dist, torch.zeros_like(dist))) * known  # unknown distance: no penalty
        e = self.w_q(r_c) @ self.w_k(rt).transpose(1, 2) / math.sqrt(self.d) - self.gamma * penalty
        has = mask.any(dim=1)
        e = e.masked_fill(~mask[:, None, :], float("-inf"))
        e = torch.where(has[:, None, None], e, torch.zeros_like(e))  # empty rows: finite logits, result zeroed below
        return torch.softmax(e, dim=-1) * has[:, None, None]

    def forward(self, r_c: torch.Tensor, rt: torch.Tensor, mask: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        """``r_c`` (B, C, d) candidates, ``rt`` (B, L, d), ``mask`` (B, L), ``dist`` (B, C, L) km -> (B, C, d)."""
        g = self.attention(r_c, rt, mask, dist) @ self.w_v(rt)
        return self.norm(r_c + g)


class STMVNRNet(MVNRNet):
    """MVNR network with time-aware pooling and the geo re-encoder (``cfg`` is an :class:`STMVNRConfig`).

    ``xy`` is the (N, 2) km plane of the CF items (NaN = unknown location), a frozen buffer like the item features.
    Methods take the review days ``hist_t`` (B, L) of the history and the reference day ``t_ref`` (scalar or (B,)).
    Whenever ``R`` (an item cache, possibly compacted to the items of a batch) is passed together with ``use_geo``, the
    matching coordinates ``xy`` must be passed too: both are indexed by the same ids.
    """

    def __init__(self, cat: np.ndarray, attr: np.ndarray, txt: np.ndarray, xy: np.ndarray,
                 cfg: STMVNRConfig | None = None):
        cfg = cfg or STMVNRConfig()
        if not isinstance(cfg, STMVNRConfig):
            raise TypeError("STMVNRNet needs an STMVNRConfig")
        super().__init__(cat, attr, txt, cfg)
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape != (self.n_items, 2):
            raise ValueError(f"xy must have shape ({self.n_items}, 2), got {xy.shape}")
        if np.isinf(xy).any():
            raise ValueError("xy must be finite or NaN (unknown location)")
        self.register_buffer("xy", torch.as_tensor(xy, dtype=torch.float32), persistent=True)
        self.geo_enc = GeoReEncoder(cfg) if cfg.use_geo else None

    @classmethod
    def from_features(cls, features, cfg: STMVNRConfig | None = None, xy: np.ndarray | None = None) -> STMVNRNet:
        if xy is None:
            raise ValueError("STMVNRNet.from_features needs the item coordinates xy")
        return cls(features.cat, features.attr, features.txt, xy, cfg)

    # ---- time ----
    def decay_weights(self, hist_t: torch.Tensor, t_ref) -> torch.Tensor:
        """``w_m = exp(-ln2 / H_t * max(0, t_ref - t_m))`` in (0, 1], shape (B, L)."""
        t_ref = torch.as_tensor(t_ref, dtype=hist_t.dtype, device=hist_t.device)
        if t_ref.ndim == 0:
            t_ref = t_ref.expand(hist_t.shape[0])
        age = torch.clamp(t_ref[:, None] - hist_t, min=0.0)
        return torch.exp(-math.log(2.0) / self.cfg.half_life * age)

    def _time_bias(self, hist_t, t_ref) -> torch.Tensor | None:
        if not self.cfg.use_time:
            return None
        if hist_t is None or t_ref is None:
            raise ValueError("ST-MVNR with use_time needs the review days hist_t and the reference day t_ref")
        return torch.log(self.decay_weights(hist_t, t_ref) + self.cfg.time_eps)

    # ---- encoders ----
    def encode_history(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                       R: torch.Tensor | None = None, xy: torch.Tensor | None = None,
                       hist_t: torch.Tensor | None = None, t_ref=None) -> tuple[torch.Tensor, GeoContext]:
        """``u`` (B, d) and the :class:`GeoContext` of the history (``r~_m``, coordinates, mask)."""
        r_hist = self.item_enc(hist_item) if R is None else R[hist_item]
        u, rt = self.user_enc.encode(r_hist, hist_star, hist_mask, self._time_bias(hist_t, t_ref))
        return u, GeoContext(rt, (self.xy if xy is None else xy)[hist_item], hist_mask)

    def encode_user(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                    R: torch.Tensor | None = None, hist_t: torch.Tensor | None = None, t_ref=None) -> torch.Tensor:
        return self.encode_history(hist_item, hist_star, hist_mask, R, None, hist_t, t_ref)[0]

    def distances(self, cand: torch.Tensor, geo: GeoContext, xy: torch.Tensor | None = None) -> torch.Tensor:
        """``d(c, i_m)`` in km, (B, C, L); NaN where either location is unknown."""
        c_xy = (self.xy if xy is None else xy)[cand]
        return torch.linalg.vector_norm(c_xy[:, :, None, :] - geo.xy[:, None, :, :], dim=-1)

    # ---- predictor ----
    def logits(self, u: torch.Tensor, cand: torch.Tensor, R: torch.Tensor | None = None,
               b: torch.Tensor | None = None, geo: GeoContext | None = None,
               xy: torch.Tensor | None = None) -> torch.Tensor:
        """``u . r_geo_c + b_c + b_0`` (B, C); with ``use_geo`` each candidate is re-encoded against ``geo``."""
        r_c, b_c = self.encode_items(cand) if R is None else (R[cand], b[cand])
        if self.cfg.use_geo:
            if geo is None or (R is not None and xy is None):
                raise ValueError("use_geo needs the history GeoContext and, with a cache R, the matching xy")
            r_c = self.geo_enc(r_c, geo.rt, geo.mask, self.distances(cand, geo, xy))
        return (u.unsqueeze(1) * r_c).sum(dim=-1) + b_c + self.b0

    def forward(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor, cand: torch.Tensor,
                hist_t: torch.Tensor | None = None, t_ref=None) -> torch.Tensor:
        u, geo = self.encode_history(hist_item, hist_star, hist_mask, hist_t=hist_t, t_ref=t_ref)
        return self.logits(u, cand, geo=geo)

    def score_all(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                  R: torch.Tensor | None = None, b: torch.Tensor | None = None, hist_t: torch.Tensor | None = None,
                  t_ref=None) -> torch.Tensor:
        """Tier-1 scores ``sigmoid(U R_base^T + b + b_0)`` (B, N): time-aware ``u``, **no** geo re-encoding."""
        if R is None or b is None:
            R, b = self.encode_all()
        u = self.encode_user(hist_item, hist_star, hist_mask, R, hist_t, t_ref)
        return torch.sigmoid(u @ R.T + b + self.b0)

    def score_two_tier(self, hist_item: torch.Tensor, hist_star: torch.Tensor, hist_mask: torch.Tensor,
                       seen: torch.Tensor, m: int, hist_t: torch.Tensor | None = None, t_ref=None,
                       R: torch.Tensor | None = None, b: torch.Tensor | None = None) -> torch.Tensor:
        """Spec section 5: tier 1 keeps the ``m`` best *unseen* items by the base score, tier 2 re-scores only those
        with the geo re-encoder. Returns (B, N): tier-1 ``y`` everywhere (in (0, 1)) except the reranked items, which
        hold ``1 + y_geo``, so every reranked item outranks every other one; only the ordering is meaningful.
        ``seen`` (B, N) bool marks the items of each history."""
        if R is None or b is None:
            R, b = self.encode_all()
        u, geo = self.encode_history(hist_item, hist_star, hist_mask, R, self.xy, hist_t, t_ref)
        y1 = torch.sigmoid(u @ R.T + b + self.b0)
        top_y, top = torch.topk(y1.masked_fill(seen, float("-inf")), min(m, y1.shape[1]), dim=1)
        y2 = torch.sigmoid(self.logits(u, top, R, b, geo, self.xy))
        out = y1.clone()
        out.scatter_(1, top, torch.where(torch.isfinite(top_y), 1.0 + y2, y1.gather(1, top)))  # seen filler: unchanged
        return out

    # ---- regularisation scope ----
    def named_theta(self) -> dict[str, nn.Parameter]:
        theta = super().named_theta()
        if self.geo_enc is not None:  # W_q, W_k, W_v, gamma~ and the LayerNorm of the re-encoder
            theta.update({f"geo_enc.{n}": p for n, p in self.geo_enc.named_parameters()})
        return theta
