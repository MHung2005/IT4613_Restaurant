"""MVNR-Rating and ST-MVNR-Rating: trainer and :class:`~recsys.models.base.Recommender` wrappers.

:class:`MVNR` is the no-time, no-geo model. :class:`STMVNR` (bottom of the file) subclasses it and only overrides what
differs: the network (:class:`~recsys.models.mvnr_net.STMVNRNet`), the training logits (time-aware pooling with
``t_ref = t_c`` of each example, geo re-encoding of the positive and the ``K`` negatives against the same history) and
the inference entry points. The two models are fitted independently: each owns its network, optimiser and best
checkpoint, and nothing is shared between instances.

Training (spec section 4 plus the recorded decisions):

* examples = every observed fit-period interaction ``(u, c, s)``; the history of an example is its strictly earlier
  interactions, most recent ``max_len`` kept (:class:`~recsys.models.mvnr_data.HistoryIndex`, so ``u`` is built
  without the target and without same-timestamp reviews); ``y_obs = s / 5`` and no star is filtered out;
* ``K`` distinct negatives per example from the items the user never interacted with in the fit period, fresh each
  epoch (:class:`~recsys.models.mvnr_data.NegativeSampler`, which fails fast when a pool is smaller than ``K``);
* loss ``mean_batch[ l(y_hat, y_obs) + alpha/K * sum_k l(y_hat_k, 0) ] + lambda * sum ||theta||^2`` with ``l`` = BCE or
  MSE on the sigmoid output; the penalty is **not** divided by the batch size and covers exactly
  :meth:`MVNRNet.named_theta`;
* ``torch.optim.Adam`` with a **constant** learning rate (no warmup, decay or plateau logic), the same schedule in
  validation training and in the final fit.

Two ways to stop, never mixed:

* ``fit(split, evaluator=...)``: early stopping on the evaluator's NDCG@10, evaluated every epoch; an epoch improves
  only if NDCG@10 is **strictly** greater than the best so far (``min_delta = 0``), so ties never reset patience and the
  earliest of tied epochs is kept; stop after ``patience`` epochs without improvement or at ``max_epochs`` (then the
  run is flagged as potentially truncated); the best epoch's weights are restored. The evaluator belongs to the
  *validation* split: the trainer never reads ``split.target`` itself.
* ``fit(split)`` with ``epochs=n``: exactly ``n`` epochs, no evaluation (the final fit; ``n`` comes from the median
  best epoch of the validation runs, an assumption and not a proven optimum).

A non-finite loss stops training at once with :class:`NonFiniteLossError`.

Ratings must be exactly 1..5 wherever they enter (training matrix, histories, rating predictions): the network rounds
star values, so the wrapper validates them first instead of silently rounding.

Serialization (Q11): :meth:`MVNR.compact` turns a fitted model into plain NumPy arrays (the network's ``state_dict``,
buffers included) plus ordinary configuration and metadata, dropping the network, the optimiser, the item features and
the split; :meth:`MVNR.attach` rebuilds the network from that state against a split with the same items. A compacted
model therefore pickles without any PyTorch object, and ``attach`` restores identical predictions.

Inference (Step 6.2). ``score_history`` keeps returning full score matrices for the evaluators; ``rank`` is the API of
the serving layer: it returns the top-k eligible items with their **actual** predictions ``y_hat`` (a :class:`Ranking`),
never the ``+1`` lifted ranking scores of the two-tier ``STMVNR.score_history``. An ``exclude`` mask (items that must
never be recommended: closed, too far, ...) is added to the seen items before tier 1 selects its candidates. Histories
are cut to the ``max_len`` most recent items **by review time**; ``T`` must be finite, and a history longer than
``max_len`` without ``T`` is rejected instead of being cut by item index.

Defaults in :data:`MVNR_DEFAULTS` are **provisional placeholders**, not tuned values.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import SEED
from recsys.data.dataset import Split
from recsys.data.mvnr_features import ItemFeatures
from recsys.models.base import Recommender
from recsys.models.mvnr_data import HistoryIndex, NegativeSampler, PaddedHistory, latest_history
from recsys.models.mvnr_net import MVNRConfig, MVNRNet, STMVNRConfig, STMVNRNet
from recsys.models.spatiotemporal import day_of, to_km_plane

MVNR_DEFAULTS = {
    "d": 64, "heads": 4, "dropout": 0.1, "hidden": None,  # architecture (hidden None -> d)
    "lr": 1e-3, "l2": 1e-4,  # constant Adam learning rate and lambda: placeholders until Stage A
    "alpha": 0.5, "k": 4, "loss": "bce",  # alpha = 0 trains without negatives (no sampler, no pool check)
    "batch_size": 512, "max_len": 20, "seed": SEED,
    "max_epochs": 50, "patience": 5,  # early stopping (used when an evaluator is given)
    "epochs": None,  # fixed number of epochs (final fit, no evaluator)
}
STMVNR_DEFAULTS = {
    **MVNR_DEFAULTS,
    "half_life": 365.0, "gamma_init": 1.0,  # H_t (days) and initial gamma (spec defaults, provisional like the rest)
    "m": 200,  # tier-1 retrieval size at inference only (it does not influence training)
}
RATINGS = (1.0, 2.0, 3.0, 4.0, 5.0)


@dataclasses.dataclass(frozen=True)
class Ranking:
    """Top-k of :meth:`MVNR.rank`, best first, one row per history.

    ``items`` (B, k): CF columns, ``-1`` where fewer than k eligible items exist. ``scores`` (B, k): the actual model
    prediction ``y_hat`` in (0, 1) of each item (NaN where ``items`` is -1), never a lifted ranking score."""

    items: np.ndarray
    scores: np.ndarray

    @property
    def n_valid(self) -> np.ndarray:
        return (self.items >= 0).sum(axis=1)

    def ratings(self) -> np.ndarray:
        """``clip(5 * y_hat, 1, 5)``, the same transform as ``predict_ratings`` (NaN stays NaN)."""
        return np.clip(5.0 * self.scores, 1.0, 5.0)


class NonFiniteLossError(FloatingPointError):
    """The training loss became NaN or infinite."""


def check_ratings(values, what: str) -> None:
    """Raise unless every value is exactly one of 1, 2, 3, 4, 5 (NaN and fractions are invalid, never rounded)."""
    v = np.asarray(values, dtype=np.float64)
    bad = ~np.isin(v, RATINGS)
    if bad.any():
        raise ValueError(f"{what}: {int(bad.sum())} rating(s) not in {{1, 2, 3, 4, 5}}, e.g. {v[bad][:3].tolist()}")


def data_loss(z: torch.Tensor, y_obs: torch.Tensor, loss: str, alpha: float) -> torch.Tensor:
    """Batch mean of ``l(y_hat, y_obs) + alpha/K * sum_k l(y_hat_k, 0)``; ``z`` is (B, 1 + K), column 0 observed."""
    if loss == "bce":
        def ell(zz, yy):
            return F.binary_cross_entropy_with_logits(zz, yy, reduction="none")
    else:
        def ell(zz, yy):
            return (torch.sigmoid(zz) - yy) ** 2
    per_example = ell(z[:, 0], y_obs)
    if z.shape[1] > 1 and alpha > 0:
        per_example = per_example + alpha * ell(z[:, 1:], torch.zeros_like(z[:, 1:])).mean(dim=1)  # alpha/K * sum
    return per_example.mean()


def batch_logits(net: MVNRNet, item: torch.Tensor, star: torch.Tensor, mask: torch.Tensor,
                 cand: torch.Tensor) -> torch.Tensor:
    """Same scores as ``net(item, star, mask, cand)`` but every distinct item of the batch is encoded only once."""
    uniq, inv = torch.unique(torch.cat([item.flatten(), cand.flatten()]), return_inverse=True)
    r, b = net.encode_items(uniq)
    inv_item = inv[: item.numel()].view_as(item)
    inv_cand = inv[item.numel():].view_as(cand)
    u = net.encode_user(inv_item, star, mask, R=r)
    return net.logits(u, inv_cand, R=r, b=b)


def st_batch_logits(net: STMVNRNet, item: torch.Tensor, star: torch.Tensor, mask: torch.Tensor, cand: torch.Tensor,
                    hist_t: torch.Tensor, t_ref: torch.Tensor) -> torch.Tensor:
    """Same scores as ``net(item, star, mask, cand, hist_t, t_ref)`` with every distinct item encoded only once.

    The cache ``R`` is compacted to the batch's items, so the coordinates are compacted the same way (``xy[uniq]``).
    The positive item and the negatives of an example are all re-encoded against that example's one history."""
    uniq, inv = torch.unique(torch.cat([item.flatten(), cand.flatten()]), return_inverse=True)
    r, b = net.encode_items(uniq)
    xy = net.xy[uniq]
    inv_item = inv[: item.numel()].view_as(item)
    inv_cand = inv[item.numel():].view_as(cand)
    u, geo = net.encode_history(inv_item, star, mask, R=r, xy=xy, hist_t=hist_t, t_ref=t_ref)
    return net.logits(u, inv_cand, R=r, b=b, geo=geo, xy=xy)


class MVNR(Recommender):
    name = "MVNR"
    DEFAULTS = MVNR_DEFAULTS

    def __init__(self, features: ItemFeatures, **params):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"unknown {self.name} parameters: {sorted(unknown)}")
        p = {**self.DEFAULTS, **params}
        if p["loss"] not in ("bce", "mse"):
            raise ValueError("loss must be 'bce' or 'mse'")
        for key, low in (("k", 1), ("batch_size", 1), ("max_len", 1), ("max_epochs", 1), ("patience", 1)):
            if p[key] < low:
                raise ValueError(f"{key} must be >= {low}")
        if p["lr"] <= 0 or p["l2"] < 0 or p["alpha"] < 0:
            raise ValueError("lr must be > 0, l2 >= 0 and alpha >= 0")
        if p["epochs"] is not None and p["epochs"] < 1:
            raise ValueError("epochs must be >= 1")
        self.features, self.params = features, p
        self._check_params(p)
        self._config()  # validates the architecture
        self.net: MVNRNet | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.fit_log: list[dict] = []
        self.fit_info: dict = {}
        self.best_epoch: int | None = None
        self.best_ndcg: float | None = None
        self.stop_reason: str | None = None
        self.item_ids: np.ndarray | None = None  # business_id per CF column of the fit split (checked by ``attach``)
        self._state: dict[str, np.ndarray] | None = None  # compacted network (state_dict as NumPy arrays)
        self._net_config: dict | None = None  # compacted network configuration (plain dict)

    # ---- hooks that STMVNR overrides ----
    def _check_params(self, p: dict) -> None:
        """Extra validation of the model-specific parameters."""

    def _config(self) -> MVNRConfig:
        p = self.params
        return MVNRConfig(d=p["d"], heads=p["heads"], dropout=p["dropout"], hidden=p["hidden"])

    def _build_net(self, cfg: MVNRConfig, split: Split) -> MVNRNet:
        return MVNRNet.from_features(self.features, cfg)

    def _train_logits(self, h: PaddedHistory, cand: np.ndarray, hist: HistoryIndex, ids: np.ndarray) -> torch.Tensor:
        """Pre-sigmoid scores (B, 1 + K) of the positive and the negatives of training examples ``ids``."""
        return batch_logits(self.net, torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                            torch.from_numpy(cand))

    # ---- training ----
    def fit(self, split: Split, evaluator=None, log: Callable[[str], None] | None = None):
        p = self.params
        if self.features is None:
            raise RuntimeError(f"{self.name} was compacted: it has no item features and cannot be refitted")
        if evaluator is None and p["epochs"] is None:
            raise ValueError("fit needs an evaluator (early stopping) or a fixed `epochs` (final fit)")
        if evaluator is not None and p["epochs"] is not None:
            raise ValueError("pass either an evaluator (early stopping) or a fixed `epochs`, not both")
        if split.T is None:
            raise ValueError("review times split.T are required")
        if getattr(evaluator, "split", split) is not split:
            raise ValueError("the evaluator was built on another split: user and item indices would not match")
        self.features.assert_matches(split)
        self.item_ids = np.asarray(split.items).copy()
        check_ratings(split.X.data, "training matrix X")
        super().fit(split)
        say = log or (lambda msg: None)
        torch.manual_seed(p["seed"])

        hist = HistoryIndex(split.X, split.T, p["max_len"])
        sampler = NegativeSampler(split.X, p["k"], p["seed"]) if p["alpha"] > 0 else None  # fails fast on small pools
        self.fit_info = {"history": hist.stats(), "min_pool": sampler.min_pool if sampler else None,
                         "params": dict(p)}
        say(f"{self.name}: {hist.n_examples} training examples, empty-history rate "
            f"{self.fit_info['history']['empty_rate']:.4f}, truncated {self.fit_info['history']['truncated_rate']:.4f}")

        self.net = self._build_net(self._config(), split)
        theta = self.net.named_theta()
        if {id(x) for x in theta.values()} != {id(x) for x in self.net.parameters()}:
            raise RuntimeError("the regularised parameters Theta differ from the trainable parameters")
        self.optimizer = torch.optim.Adam(list(theta.values()), lr=p["lr"])  # Adam + explicit L2, never AdamW
        self.fit_log, self.best_epoch, self.best_ndcg, self.stop_reason = [], None, None, None

        n_epochs = p["max_epochs"] if evaluator is not None else p["epochs"]
        best_state, stale = None, 0
        for epoch in range(1, n_epochs + 1):
            row = self._train_epoch(epoch, hist, sampler)
            if evaluator is not None:
                self._evaluate(evaluator, row)
                ndcg = row["ndcg@10"]
                if not np.isfinite(ndcg):
                    raise ValueError(f"epoch {epoch}: NDCG@10 is {ndcg} (no evaluation users?): cannot select an epoch")
                row["improved"] = self.best_ndcg is None or ndcg > self.best_ndcg  # strict: ties never improve
                if row["improved"]:
                    self.best_epoch, self.best_ndcg, stale = epoch, ndcg, 0
                    best_state = {n: x.detach().clone() for n, x in self.net.named_parameters()}
                else:
                    stale += 1
            self.fit_log.append(row)
            say(self._describe(row))
            if evaluator is not None and stale >= p["patience"]:
                self.stop_reason = "patience"
                break
        else:
            self.stop_reason = "max_epochs" if evaluator is not None else "fixed_epochs"
        if evaluator is not None:
            with torch.no_grad():
                for n, x in self.net.named_parameters():
                    x.copy_(best_state[n])
            self.fit_info["truncated"] = self.best_epoch == p["max_epochs"]  # best epoch at the cap: maybe truncated
            if self.fit_info["truncated"]:
                say(f"{self.name}: the best epoch is the cap ({p['max_epochs']}): training is potentially truncated")
        self.net.eval()
        return self

    def _train_epoch(self, epoch: int, hist: HistoryIndex, sampler: NegativeSampler | None) -> dict:
        p = self.params
        t0 = time.perf_counter()
        self.net.train()
        order = np.random.default_rng([p["seed"], epoch, 1]).permutation(hist.n_examples)
        neg_rng = sampler.epoch_rng(epoch) if sampler else None
        total, reg = 0.0, 0.0
        for start in range(0, len(order), p["batch_size"]):
            ids = order[start:start + p["batch_size"]]
            h = hist.batch(ids)
            cand = hist.item[ids][:, None]
            if sampler:
                cand = np.concatenate([cand, sampler.sample(hist.user[ids], neg_rng)], axis=1)
            z = self._train_logits(h, cand, hist, ids)
            data = data_loss(z, torch.from_numpy(hist.star[ids] / 5.0).float(), p["loss"], p["alpha"])
            penalty = p["l2"] * self.net.theta_sq_norm()  # lambda * sum ||theta||^2, no batch-size division
            loss = data + penalty
            if not torch.isfinite(loss):
                self.stop_reason = "non_finite_loss"
                self.fit_log.append({"epoch": epoch, "non_finite_loss": True})
                raise NonFiniteLossError(f"epoch {epoch}, batch starting at example {start}: loss is {loss.item()}")
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += data.item() * len(ids)
            reg = penalty.item()
        return {"epoch": epoch, "train_loss": total / len(order), "penalty": reg,
                "train_seconds": time.perf_counter() - t0}

    def _evaluate(self, evaluator, row: dict) -> None:
        summary, _ = evaluator.evaluate(self, self.name)  # self.score() runs the net in eval mode without grad
        row.update({"eval_users": int(len(evaluator.users)), "ndcg@10": float(summary["ndcg@10"]),
                    "recall@20": float(summary["recall@20"]), "eval_seconds": float(summary["seconds"])})

    def _describe(self, row: dict) -> str:
        text = f"{self.name} epoch {row['epoch']}: loss {row['train_loss']:.4f} (+ penalty {row['penalty']:.4f})"
        if "ndcg@10" in row:
            text += (f", NDCG@10 {row['ndcg@10']:.4f} Recall@20 {row['recall@20']:.4f} on {row['eval_users']} users "
                     f"[{row['eval_seconds']:.1f}s]{' *' if row['improved'] else ''}")
        return text

    # ---- serialization ----
    def _rebuild_net(self, state: dict[str, np.ndarray], config: dict) -> MVNRNet:
        return MVNRNet(state["item_enc.cat"], state["item_enc.attr"], state["item_enc.txt"], MVNRConfig(**config))

    def _check_split(self, split: Split, state: dict[str, np.ndarray]) -> None:
        """Extra consistency checks of ``attach`` (none for MVNR)."""

    def compact(self):
        """Replace the network, optimiser, item features and split by plain NumPy / ordinary data, in place.

        Kept: the ``state_dict`` as NumPy arrays (parameters and the frozen feature / coordinate buffers), the network
        configuration as a dict, the hyper-parameters, the training log and the item ids. Idempotent. After this the
        model cannot score until :meth:`attach` is called."""
        if self._state is not None:
            return self
        self._require_fit()
        self._state = {name: t.detach().cpu().numpy().copy() for name, t in self.net.state_dict().items()}
        self._net_config = dataclasses.asdict(self.net.cfg)
        self.net, self.optimizer, self.features, self.split = None, None, None, None
        return self

    def attach(self, split: Split):
        """Rebuild a compacted model's network for ``split`` (same CF items, same order) and bind the split."""
        if self._state is None:
            raise RuntimeError(f"{self.name} has no compacted state: call compact() on a fitted model first")
        if len(split.items) != len(self.item_ids) or not np.array_equal(split.items, self.item_ids):
            raise ValueError("the split's items differ from the items this model was fitted on")
        self._check_split(split, self._state)
        with torch.random.fork_rng(devices=[]):  # building the module draws random weights: keep the global RNG intact
            net = self._rebuild_net(self._state, self._net_config)
        net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in self._state.items()}, strict=True)
        self.net, self.split = net.eval(), split
        self._state, self._net_config = None, None
        return self

    # ---- inference ----
    def _require_fit(self) -> None:
        if self.net is None:
            raise RuntimeError(f"{self.name} is compacted: call attach(split) first" if self._state is not None
                               else f"{self.name} is not fitted")

    @contextlib.contextmanager
    def _inference(self):
        self._require_fit()
        was_training = self.net.training
        self.net.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.net.train(was_training)

    def _padded(self, H: sp.csr_matrix, T: sp.csr_matrix | None) -> PaddedHistory:
        """Latest ``max_len`` items of every row, chosen by review time (see :func:`latest_history`).

        Review times must be finite. Without ``T`` the "most recent" items are unknown, so a row longer than
        ``max_len`` is an error (shorter rows are fine: the encoder does not depend on the order of the items)."""
        check_ratings(H.data, "history")
        if T is None:
            if (np.diff(H.indptr) > self.params["max_len"]).any():
                raise ValueError(f"review times T are required for a history longer than max_len="
                                 f"{self.params['max_len']}: without them the most recent items cannot be chosen")
        elif not np.isfinite(T.data).all():
            raise ValueError("review times T must be finite")
        return latest_history(H, T, self.params["max_len"])

    def _history_inputs(self, H, T) -> tuple[sp.csr_matrix, sp.csr_matrix | None]:
        H = sp.csr_matrix(H)
        if H.shape[1] != self.net.n_items:
            raise ValueError(f"history has {H.shape[1]} item columns, expected {self.net.n_items}")
        return H, None if T is None else sp.csr_matrix(T)

    @staticmethod
    def _exclude_array(exclude, shape: tuple[int, int]) -> np.ndarray | None:
        """``exclude`` as a (rows, n_items) bool view; a 1-D mask applies to every row."""
        if exclude is None:
            return None
        ex = np.asarray(exclude)
        if ex.dtype != bool:
            raise ValueError("exclude must be a boolean array")
        if ex.shape not in ((shape[1],), shape):
            raise ValueError(f"exclude must have shape ({shape[1]},) or {shape}, got {ex.shape}")
        return np.broadcast_to(ex, shape)

    @staticmethod
    def _blocked(Hc: sp.csr_matrix, exclude: np.ndarray | None) -> np.ndarray:
        """Items that tier 1 / the ranking may not pick: the seen items of each row plus the excluded ones."""
        blocked = np.zeros(Hc.shape, dtype=bool)
        blocked[np.repeat(np.arange(Hc.shape[0]), np.diff(Hc.indptr)), Hc.indices] = True
        return blocked if exclude is None else blocked | exclude

    @staticmethod
    def _top_k(cand: np.ndarray, y: np.ndarray, ok: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Best ``k`` eligible candidates by ``y`` (ties: lower item index first); ``-1`` / NaN padding."""
        order = np.argsort(cand, axis=1, kind="stable")  # item index order, so the stable sort below breaks ties by it
        cand, y, ok = (np.take_along_axis(a, order, axis=1) for a in (cand, y, ok))
        sel = np.argsort(np.where(ok, -y.astype(np.float64), np.inf), axis=1, kind="stable")[:, :k]
        good = np.take_along_axis(ok, sel, axis=1)
        items = np.where(good, np.take_along_axis(cand, sel, axis=1), -1)
        scores = np.where(good, np.take_along_axis(y, sel, axis=1), np.nan).astype(np.float32)
        return items.astype(np.int64), scores

    @staticmethod
    def _check_k(k: int, limit: int) -> None:
        if k < 1 or k > limit:
            raise ValueError(f"k must be in [1, {limit}], got {k}")

    def rank(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None, k: int = 20,
             exclude: np.ndarray | None = None, batch_size: int = 1024) -> Ranking:
        """Top-``k`` unseen, non-excluded items per history row with their actual predictions ``y_hat``.

        ``exclude``: bool mask (n_items,) or (rows, n_items) of items that must never be returned. ``t_ref`` is
        accepted for the timed-model interface and unused (MVNR has no time weighting)."""
        self._require_fit()
        H, T = self._history_inputs(H, T)
        self._check_k(k, self.net.n_items)
        ex = self._exclude_array(exclude, H.shape)
        items = np.full((H.shape[0], k), -1, dtype=np.int64)
        scores = np.full((H.shape[0], k), np.nan, dtype=np.float32)
        with self._inference():
            R, b = self.net.encode_all()
            for s in range(0, H.shape[0], batch_size):
                Hc = H[s:s + batch_size]
                h = self._padded(Hc, None if T is None else T[s:s + batch_size])
                blocked = torch.from_numpy(self._blocked(Hc, None if ex is None else ex[s:s + batch_size]))
                y = self.net.score_all(torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                                       R, b)
                top_y, top = torch.topk(y.masked_fill(blocked, float("-inf")), k, dim=1)
                items[s:s + batch_size], scores[s:s + batch_size] = self._top_k(
                    top.numpy(), y.gather(1, top).numpy(), torch.isfinite(top_y).numpy(), k)
        return Ranking(items, scores)

    def score_history(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None,
                      batch_size: int = 1024) -> np.ndarray:
        """``y_hat`` of every item of the CF universe for each history row (rows = users, values = stars).

        ``T`` (review days, same sparsity as ``H``, finite) decides which ``max_len`` interactions are the most recent;
        it is required for a row longer than ``max_len``. ``t_ref`` is accepted for the timed-model interface and
        unused: MVNR has no time weighting. Seen items are not masked here (callers such as the Evaluator do it).
        """
        self._require_fit()
        H = sp.csr_matrix(H)
        if H.shape[1] != self.net.n_items:
            raise ValueError(f"history has {H.shape[1]} item columns, expected {self.net.n_items}")
        T = None if T is None else sp.csr_matrix(T)
        out = np.empty(H.shape, dtype=np.float32)
        with self._inference():
            R, b = self.net.encode_all()
            for s in range(0, H.shape[0], batch_size):
                h = self._padded(H[s:s + batch_size], None if T is None else T[s:s + batch_size])
                y = self.net.score_all(torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                                       R, b)
                out[s:s + batch_size] = y.numpy()
        return out

    def score(self, uidx: np.ndarray) -> np.ndarray:
        self._require_fit()
        uidx = np.asarray(uidx)
        return self.score_history(self.split.X[uidx], self.split.T[uidx] if self.split.T is not None else None)

    def predict_ratings(self, uidx: np.ndarray, iidx: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """``r_hat = clip(5 * y_hat, 1, 5)`` for the pairs ``(uidx[j], iidx[j])`` and the user's fit-period history."""
        self._require_fit()
        uidx, iidx = np.asarray(uidx, dtype=np.int64), np.asarray(iidx, dtype=np.int64)
        if uidx.shape != iidx.shape or uidx.ndim != 1:
            raise ValueError("uidx and iidx must be 1-D arrays of the same length")
        if len(iidx) and (iidx.min() < 0 or iidx.max() >= self.net.n_items):
            raise ValueError("iidx must be CF item columns in [0, n_items)")
        out = np.empty(len(uidx), dtype=np.float32)
        with self._inference():
            for s in range(0, len(uidx), batch_size):
                u, i = uidx[s:s + batch_size], iidx[s:s + batch_size]
                h = self._padded(self.split.X[u], self.split.T[u] if self.split.T is not None else None)
                z = self.net(torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                             torch.from_numpy(i)[:, None])
                out[s:s + batch_size] = MVNRNet.to_rating(torch.sigmoid(z))[:, 0].numpy()
        return out


class STMVNR(MVNR):
    """ST-MVNR-Rating: MVNR with time-aware pooling and the geo-aware item re-encoder.

    * Item coordinates come from the split (``item_lat`` / ``item_lon`` -> the km plane of
      :func:`~recsys.models.spatiotemporal.to_km_plane`); a NaN coordinate makes that distance unknown (zero penalty).
    * Training: ``t_ref = t_c`` of each example (Q4), so the age of a history item is ``t_c - t_m`` (> 0, histories are
      strictly earlier).
    * Evaluation / serving: ``t_ref`` defaults to ``day_of(split.fit_end)``; ``score_history`` and ``predict_ratings``
      accept an explicit ``t_ref``. Review times ``T`` are mandatory (the time bias cannot be built without them).
    * Ranking is two-tier (:meth:`STMVNRNet.score_two_tier`); rating prediction is exact per ``(u, c)`` pair.
    """

    name = "STMVNR"
    DEFAULTS = STMVNR_DEFAULTS

    def _check_params(self, p: dict) -> None:
        if p["half_life"] <= 0 or p["gamma_init"] <= 0:
            raise ValueError("half_life and gamma_init must be > 0")
        if p["m"] < 1:
            raise ValueError("m must be >= 1")

    def _config(self) -> STMVNRConfig:
        p = self.params
        return STMVNRConfig(d=p["d"], heads=p["heads"], dropout=p["dropout"], hidden=p["hidden"],
                            half_life=p["half_life"], gamma_init=p["gamma_init"])

    def _build_net(self, cfg: STMVNRConfig, split: Split) -> STMVNRNet:
        xy = to_km_plane(split.item_lat, split.item_lon)
        missing = int((~np.isfinite(xy).all(axis=1)).sum())
        xy[~np.isfinite(xy).all(axis=1)] = np.nan  # a half-known location is unknown
        self.fit_info["missing_coordinates"] = missing
        return STMVNRNet.from_features(self.features, cfg, xy)

    def _rebuild_net(self, state: dict[str, np.ndarray], config: dict) -> STMVNRNet:
        return STMVNRNet(state["item_enc.cat"], state["item_enc.attr"], state["item_enc.txt"], state["xy"],
                         STMVNRConfig(**config))

    def _check_split(self, split: Split, state: dict[str, np.ndarray]) -> None:
        """The stored km plane must be the one the split's coordinates give (NaN = unknown must match too)."""
        xy = to_km_plane(split.item_lat, split.item_lon)
        xy[~np.isfinite(xy).all(axis=1)] = np.nan
        stored = state["xy"].astype(np.float64)
        if xy.shape != stored.shape or not np.array_equal(np.isnan(xy), np.isnan(stored)) or not np.allclose(
                np.nan_to_num(xy), np.nan_to_num(stored), atol=1e-3):
            raise ValueError("the split's item coordinates differ from those the model was fitted with")

    def _train_logits(self, h: PaddedHistory, cand: np.ndarray, hist: HistoryIndex, ids: np.ndarray) -> torch.Tensor:
        return st_batch_logits(self.net, torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                               torch.from_numpy(cand), torch.from_numpy(h.t), torch.from_numpy(hist.t[ids]))

    # ---- inference ----
    def _reference_day(self, t_ref: float | None) -> float:
        return day_of(self.split.fit_end) if t_ref is None else float(t_ref)

    def _st_inputs(self, H, T, t_ref, m):
        """Validated ``(H, T, t_ref, m)``: ST-MVNR cannot work without finite review times."""
        self._require_fit()
        if T is None:
            raise ValueError("STMVNR needs the review times T of the history")
        H, T = self._history_inputs(H, T)
        m = self.params["m"] if m is None else m
        if m < 1:
            raise ValueError("m must be >= 1")
        return H, T, self._reference_day(t_ref), m

    def score_history(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None,
                      batch_size: int = 1024, m: int | None = None, exclude: np.ndarray | None = None) -> np.ndarray:
        """Ranking scores of every CF item for each history row (see :meth:`STMVNRNet.score_two_tier`).

        ``T`` (review days, same sparsity as ``H``, finite) is required. ``t_ref`` defaults to the end of the fit
        period; ``m`` (tier-1 size) defaults to ``params["m"]``. The reranked items hold ``1 + y_geo``: **ranking
        scores only, not predictions** (use :meth:`rank` or :meth:`predict_ratings` for those). ``exclude`` (bool,
        (n_items,) or (rows, n_items)) keeps items out of tier 1 and out of the ranking: their score is ``-inf``.
        Seen items are never reranked and keep their tier-1 value (callers such as the Evaluator mask them)."""
        H, T, ref, m = self._st_inputs(H, T, t_ref, m)
        ex = self._exclude_array(exclude, H.shape)
        out = np.empty(H.shape, dtype=np.float32)
        with self._inference():
            R, b = self.net.encode_all()
            for s in range(0, H.shape[0], batch_size):
                Hc = H[s:s + batch_size]
                h = self._padded(Hc, T[s:s + batch_size])
                ex_c = None if ex is None else ex[s:s + batch_size]
                y = self.net.score_two_tier(torch.from_numpy(h.item), torch.from_numpy(h.star),
                                            torch.from_numpy(h.mask), torch.from_numpy(self._blocked(Hc, ex_c)), m,
                                            hist_t=torch.from_numpy(h.t), t_ref=ref, R=R, b=b)
                out[s:s + batch_size] = y.numpy()
                if ex_c is not None:
                    out[s:s + batch_size][ex_c] = -np.inf
        return out

    def rank(self, H: sp.csr_matrix, T: sp.csr_matrix | None = None, t_ref: float | None = None, k: int = 20,
             exclude: np.ndarray | None = None, batch_size: int = 1024, m: int | None = None) -> Ranking:
        """Two-tier top-``k`` with actual predictions: tier 1 keeps the ``m`` best items among those that are neither
        seen nor excluded, tier 2 re-scores only those with the geo re-encoder, and the ``k`` best by the resulting
        ``y_geo`` are returned (ties: lower index first). Needs ``k <= min(m, n_items)``; fewer than ``k`` eligible
        items give ``-1`` / NaN padding."""
        H, T, ref, m = self._st_inputs(H, T, t_ref, m)
        self._check_k(k, min(m, self.net.n_items))
        ex = self._exclude_array(exclude, H.shape)
        items = np.full((H.shape[0], k), -1, dtype=np.int64)
        scores = np.full((H.shape[0], k), np.nan, dtype=np.float32)
        with self._inference():
            net = self.net
            R, b = net.encode_all()
            for s in range(0, H.shape[0], batch_size):
                Hc = H[s:s + batch_size]
                h = self._padded(Hc, T[s:s + batch_size])
                blocked = torch.from_numpy(self._blocked(Hc, None if ex is None else ex[s:s + batch_size]))
                u, geo = net.encode_history(torch.from_numpy(h.item), torch.from_numpy(h.star),
                                            torch.from_numpy(h.mask), R, net.xy, torch.from_numpy(h.t), ref)
                y1 = torch.sigmoid(u @ R.T + b + net.b0)  # tier 1: time-aware u against the base item vectors
                top_y, top = torch.topk(y1.masked_fill(blocked, float("-inf")), min(m, y1.shape[1]), dim=1)
                y2 = torch.sigmoid(net.logits(u, top, R, b, geo, net.xy))  # tier 2: the actual y_geo
                items[s:s + batch_size], scores[s:s + batch_size] = self._top_k(
                    top.numpy(), y2.numpy(), torch.isfinite(top_y).numpy(), k)
        return Ranking(items, scores)

    def score(self, uidx: np.ndarray) -> np.ndarray:
        self._require_fit()
        uidx = np.asarray(uidx)
        return self.score_history(self.split.X[uidx], self.split.T[uidx])

    def predict_ratings(self, uidx: np.ndarray, iidx: np.ndarray, batch_size: int = 4096,
                        t_ref: float | None = None) -> np.ndarray:
        """``r_hat = clip(5 * y_hat, 1, 5)`` for the pairs ``(uidx[j], iidx[j])``: exact geo re-encoding, no tier 1."""
        self._require_fit()
        uidx, iidx = np.asarray(uidx, dtype=np.int64), np.asarray(iidx, dtype=np.int64)
        if uidx.shape != iidx.shape or uidx.ndim != 1:
            raise ValueError("uidx and iidx must be 1-D arrays of the same length")
        if len(iidx) and (iidx.min() < 0 or iidx.max() >= self.net.n_items):
            raise ValueError("iidx must be CF item columns in [0, n_items)")
        ref = self._reference_day(t_ref)
        out = np.empty(len(uidx), dtype=np.float32)
        with self._inference():
            for s in range(0, len(uidx), batch_size):
                u, i = uidx[s:s + batch_size], iidx[s:s + batch_size]
                h = self._padded(self.split.X[u], self.split.T[u])
                z = self.net(torch.from_numpy(h.item), torch.from_numpy(h.star), torch.from_numpy(h.mask),
                             torch.from_numpy(i)[:, None], torch.from_numpy(h.t), ref)
                out[s:s + batch_size] = STMVNRNet.to_rating(torch.sigmoid(z))[:, 0].numpy()
        return out
