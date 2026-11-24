"""The recommenders of the project, their hyper-parameters and how to build them.

Single source for the offline evaluation (:mod:`recsys.experiments.run`) and the served models
(:mod:`recsys.serving.build`): changing ``PARAMS`` changes both.
"""

from __future__ import annotations

from recsys.config import ST_HFT
from recsys.models.base import Popularity, Recommender
from recsys.models.knn import ItemKNN
from recsys.models.st_hft import HFT, SpatioTemporalHFT

# shared by HFT and ST-HFT, so the two differ only by the confidence weights, the time-decay and the KDE
HFT_COMMON = {"K": ST_HFT["K"], "lambda_text": ST_HFT["lambda_text"], "reg": 5.0, "vocab_size": 8000,
              "max_tokens": 300, "n_rounds": 4, "lbfgs_iter": 150}

# The evolution of the project (the knowledge-based recommender, method 1, has no learned parameters):
# Popularity (baseline) -> Item-kNN (method 2) -> HFT (method 3) -> ST-HFT (method 4).
# Item-kNN keeps the settings of the earlier version; HFT / ST-HFT are not tuned on a validation period yet.
PARAMS = {
    "Popularity": {},
    "ItemKNN": {"k": 200, "shrink": 10.0, "similarity": "cosine"},
    "HFT": dict(HFT_COMMON),
    "STHFT": {**HFT_COMMON, "half_life_days": ST_HFT["half_life_days"], "kde_bandwidth_km": ST_HFT["kde_bandwidth_km"],
              "beta_geo": ST_HFT["beta_geo"], "alpha": 15.0, "pivot": 3.0},
}

MODELS: dict[str, type[Recommender]] = {"Popularity": Popularity, "ItemKNN": ItemKNN, "HFT": HFT,
                                        "STHFT": SpatioTemporalHFT}

# the models the web app serves, each as a hybrid with the knowledge-based filter (Popularity is offline only)
SERVED = ("ItemKNN", "HFT", "STHFT")


def build(name: str, **overrides) -> Recommender:
    """Unfitted model ``name`` with ``PARAMS[name]``, some of them replaced by ``overrides``."""
    return MODELS[name](**(PARAMS[name] | overrides))
