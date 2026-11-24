"""The recommenders of the project, their hyper-parameters and how to build them.

Single source for the offline evaluation (:mod:`recsys.experiments.run`) and the served models
(:mod:`recsys.serving.build`): changing ``PARAMS`` changes both.
"""

from __future__ import annotations

from recsys.config import ST_HFT, ST_SHARED
from recsys.models.base import Popularity, Recommender
from recsys.models.st_als import SpatioTemporalALS
from recsys.models.st_hft import SpatioTemporalHFT
from recsys.models.st_lightgcn import SpatioTemporalLightGCN

# hyper-parameters chosen on a validation period (fit < 2019-01-01, target 2019-01..06)
PARAMS = {
    "Popularity": {},
    # not tuned on a validation period yet: K, half-life, lambda_text, bandwidth and beta come from config.ST_HFT
    "STHFT": {**ST_HFT, "alpha": 15.0, "pivot": 3.0, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300,
              "n_rounds": 4, "lbfgs_iter": 150},
    # ST-ALS trains its own ALS item factors (factors/alpha/reg/iterations) and folds every user in
    "STALS": {"factors": 256, "alpha": 20, "reg": 0.05, "iterations": 20, **ST_SHARED},
    # not tuned on a validation period yet; the standalone LightGCN row reuses these embeddings (no decay, no KDE)
    "STLightGCN": {"dim": 64, "layers": 3, "epochs": 30, "batch_size": 32768, "lr": 0.01, "reg": 1e-4,
                   **ST_SHARED},
}

MODELS: dict[str, type[Recommender]] = {"Popularity": Popularity, "STHFT": SpatioTemporalHFT,
                                        "STALS": SpatioTemporalALS, "STLightGCN": SpatioTemporalLightGCN}

# the models the web app serves (the Popularity baseline is only evaluated offline)
SERVED = ("STHFT", "STALS", "STLightGCN")


def build(name: str, **overrides) -> Recommender:
    """Unfitted model ``name`` with ``PARAMS[name]``, some of them replaced by ``overrides``."""
    return MODELS[name](**(PARAMS[name] | overrides))
