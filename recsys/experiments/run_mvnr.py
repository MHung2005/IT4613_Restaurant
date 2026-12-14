"""Experiment runner of MVNR and ST-MVNR (validation search stages, inference-only M study, final fit).

Protocol (the agreed validation plan, Q10-Q18):

* **Validation** split: fit on interactions before ``2019-01-01``, targets in ``[2019-01-01, 2019-07-01)``, item text
  embedded from text before ``2019-01-01``. The model is trained with early stopping on **NDCG@10** of a fixed
  subsample of at most 5,000 validation users (the same users at every epoch); the best epoch's weights are restored and
  then evaluated on **all** validation users (NDCG@10, Recall@20, ...), plus RMSE / MAE (:func:`rating_metrics`).
* **Final** split: the project split (fit before ``CUTOFF``, targets up to ``TEST_END``), text before ``CUTOFF``. The
  model is fitted for a fixed number of epochs (:func:`choose_epochs`: the median best epoch of >= 3 validation
  seeds) and evaluated on the test window. Search stages can never run on this split.
* The ranking protocol is the project's :class:`~recsys.eval.protocol.Evaluator`, unchanged. RMSE / MAE are computed
  here, on the valid *unseen* target pairs only (the pair is not in ``split.X``; any star level counts).

Stages (each is invoked on its own and takes the winners of the earlier ones as ``base``; nothing is chained
implicitly): ``A`` lr x lambda, ``B`` loss x alpha x K, ``C`` d x L (both models), ``D`` half-life H_t (ST-MVNR
only), ``M`` inference-only evaluation of the tier-1 size M (ST-MVNR, one trained model), ``final``. MVNR and ST-MVNR
are always configured, trained and recorded separately. The winner of a search stage is the candidate with the best mean
**full-validation NDCG@10** over the seeds; ties keep the first candidate of the grid.

Every run is one JSON record (configuration, seed, split and feature provenance, best epoch, per-epoch history,
metrics, times, versions) named after a hash of what defines it, so a record is never overwritten: running the same
thing again reuses the file. Records go to ``experiments/results/mvnr/`` by default (outside the files of
``experiments.run``).

Usage (examples; nothing here has been run on real data)::

    python -m recsys.experiments.run_mvnr --stage A --model MVNR --text artifacts/text/validation --dry-run
    python -m recsys.experiments.run_mvnr --stage A --model MVNR --text artifacts/text/validation --seeds 42,43,44
    python -m recsys.experiments.run_mvnr --stage B --model MVNR --text ... --base-from <summary of stage A>.json

``--text PREFIX`` points to ``PREFIX.parquet`` (``business_id``, ``embedding``) and ``PREFIX.manifest.json`` (a
:class:`~recsys.data.mvnr_features.TextManifest`), produced by the separate embedding step.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import CUTOFF, RESULTS, SEED, TEST_END
from recsys.data.dataset import Split, make_split
from recsys.data.mvnr_features import ItemFeatures, TextManifest, build_features
from recsys.eval.metrics import rmse_mae
from recsys.eval.protocol import Evaluator
from recsys.models.mvnr import MVNR, MVNR_DEFAULTS, STMVNR, STMVNR_DEFAULTS

SCHEMA_VERSION = 1
OUT_DIR = RESULTS / "mvnr"
MAX_VALIDATION_USERS = 5000
SPLITS = {"validation": {"fit_end": "2019-01-01", "target_end": "2019-07-01"},
          "final": {"fit_end": CUTOFF, "target_end": TEST_END}}
MODELS = {"MVNR": MVNR, "STMVNR": STMVNR}
DEFAULTS = {"MVNR": MVNR_DEFAULTS, "STMVNR": STMVNR_DEFAULTS}
M_VALUES = (200, 300, 500)  # tier-1 sizes of stage M (spec: 200-500)
STAGES = {
    "A": {"axes": {"lr": (3e-4, 1e-3, 3e-3), "l2": (0.0, 1e-5, 1e-4, 1e-3)}},
    "B": {"axes": {"loss": ("bce", "mse"), "alpha": (0.0, 0.2, 0.5, 1.0), "k": (4, 8)}},
    "C": {"axes": {"d": (64, 128), "max_len": (20, 30)}},
    "D": {"axes": {"half_life": (180.0, 365.0)}, "models": ("STMVNR",)},
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- what a run needs ---------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Setup:
    """A split with its item features and evaluators. ``kind`` is ``"validation"`` or ``"final"``."""

    kind: str
    split: Split
    features: ItemFeatures
    full_eval: Evaluator  # every evaluation user of the split's target window
    search_eval: Evaluator | None = None  # the fixed <= 5,000-user subsample used for early stopping (validation only)


def make_setup(kind: str, split: Split, features: ItemFeatures, max_users: int = MAX_VALIDATION_USERS) -> Setup:
    """Evaluators for ``split``. The subsample is fixed by ``SEED`` inside :class:`Evaluator`, so it is the same
    set of users at every epoch and in every run."""
    if kind not in SPLITS:
        raise ValueError(f"kind must be one of {sorted(SPLITS)}")
    features.assert_matches(split)
    search = Evaluator(split, max_users=max_users) if kind == "validation" else None
    return Setup(kind, split, features, Evaluator(split), search)


def read_text_artifact(prefix: str | Path) -> tuple[pd.DataFrame, TextManifest]:
    """Read ``PREFIX.parquet`` and ``PREFIX.manifest.json`` (the output of the embedding step)."""
    prefix = str(prefix)
    table = pd.read_parquet(f"{prefix}.parquet")
    raw = json.loads(Path(f"{prefix}.manifest.json").read_text(encoding="utf-8"))
    for key in ("cutoff", "text_start", "text_end"):
        if raw.get(key) is not None:
            raw[key] = pd.Timestamp(raw[key])
    return table, TextManifest(**raw)


def load_setup(kind: str, text_prefix: str | Path, max_users: int = MAX_VALIDATION_USERS) -> Setup:
    """Real-data setup: the split of ``kind``, features from the embedding artifact, evaluators. (Not used by tests.)

    ``make_split`` caches a single split: alternating validation and final setups in one process recomputes it."""
    split = make_split(**SPLITS[kind])
    table, manifest = read_text_artifact(text_prefix)
    return make_setup(kind, split, build_features(table, manifest, split), max_users)


# ---- RMSE / MAE on valid unseen target pairs ---------------------------------------------------------------------

def rating_metrics(model, split: Split, batch_size: int = 4096) -> dict:
    """RMSE / MAE of ``model.predict_ratings`` on the target pairs that are valid and unseen.

    Valid: the user and the restaurant are both in the fit universe (``uidx, iidx >= 0``). Unseen: the pair is not in
    ``split.X``. Every star level counts (not only likes) and the model only sees the fit-period history."""
    t = split.target
    t = t[(t.uidx >= 0) & (t.iidx >= 0)]
    u, i = t.uidx.to_numpy(np.int64), t.iidx.to_numpy(np.int64)
    unseen = np.asarray(split.X[u, i]).ravel() == 0
    u, i, true = u[unseen], i[unseen], t.stars.to_numpy(np.float64)[unseen]
    if not len(u):
        return {"rmse": float("nan"), "mae": float("nan"), "n_pairs": 0, "n_users": 0}
    rmse, mae = rmse_mae(model.predict_ratings(u, i, batch_size=batch_size), true)
    return {"rmse": rmse, "mae": mae, "n_pairs": int(len(u)), "n_users": int(len(np.unique(u)))}


# ---- configuration, identity and persistence ---------------------------------------------------------------------

def candidates(stage: str, model: str, base: dict | None = None) -> list[dict]:
    """The configurations of ``stage`` for ``model``: the grid of the stage laid over ``base`` (a dict of overrides).

    ``alpha = 0`` trains without negatives, so ``K`` does not matter there: those candidates are merged into one."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; stages: {sorted(STAGES)}")
    if model not in MODELS or model not in STAGES[stage].get("models", MODELS):
        raise ValueError(f"stage {stage} does not apply to {model}")
    base = dict(base or {})
    if set(base) - set(DEFAULTS[model]):
        raise ValueError(f"{model} has no parameters {sorted(set(base) - set(DEFAULTS[model]))}")
    axes = STAGES[stage]["axes"]
    out, seen = [], set()
    for values in itertools.product(*axes.values()):
        cfg = {**base, **dict(zip(axes, values, strict=True))}
        if "k" in axes and cfg["alpha"] == 0:
            cfg["k"] = base.get("k", DEFAULTS[model]["k"])
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


def resolve_params(model: str, config: dict, seed: int, epochs: int | None = None) -> dict:
    unknown = set(config) - set(DEFAULTS[model])
    if unknown:
        raise ValueError(f"{model} has no parameters {sorted(unknown)}")
    params = {**DEFAULTS[model], **config, "seed": seed}
    if epochs is not None:
        params["epochs"] = epochs
    return params


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _dumps(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, default=_json_default, allow_nan=True)


def feature_provenance(features: ItemFeatures) -> dict:
    return {"manifest": dataclasses.asdict(features.manifest), "n_items": features.n_items,
            "n_categories": int(features.cat.shape[1]), "n_attributes": int(features.attr.shape[1]),
            "text_dim": int(features.txt.shape[1])}


def config_id(model: str, kind: str, params: dict, features: ItemFeatures) -> str:
    """Short hash of everything that defines a run except its seed (kept in the file name)."""
    body = {"model": model, "split": SPLITS[kind], "params": {k: v for k, v in params.items() if k != "seed"},
            "features": feature_provenance(features)}
    return hashlib.sha1(_dumps(body).encode()).hexdigest()[:10]


def _write_new(path: Path, text: str) -> None:
    """Write ``path`` atomically; an existing file is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if path.exists():
        tmp.unlink()
        raise FileExistsError(path)
    os.replace(tmp, path)


def record_path(out_dir: Path, model: str, kind: str, cid: str, seed: int, suffix: str = "") -> Path:
    return out_dir / f"{model}__{kind}__{cid}__s{seed}{suffix}.json"


def environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__, "platform": platform.platform()}


# ---- single runs ---------------------------------------------------------------------------------------------------

def fit_model(model: str, setup: Setup, config: dict, seed: int, epochs: int | None = None,
              log: Callable[[str], None] | None = None):
    """Fit one model. ``epochs=None``: early stopping on the validation subsample; otherwise exactly ``epochs`` epochs
    with no evaluation (final fit; also allowed on the validation split, e.g. to check a chosen epoch count)."""
    if epochs is None and setup.kind != "validation":
        raise ValueError("early stopping and search runs are only allowed on the validation split")
    params = resolve_params(model, config, seed, epochs)
    m = MODELS[model](setup.features, **params)
    t0 = time.perf_counter()
    m.fit(setup.split, evaluator=setup.search_eval if epochs is None else None, log=log)
    return m, time.perf_counter() - t0


def _model_record(model: str, setup: Setup, m, config: dict, seed: int, fit_s: float, stage: str) -> dict:
    row, per_user = setup.full_eval.evaluate(m, model)  # all evaluation users, the restored (best) weights
    rating = rating_metrics(m, setup.split)
    return {
        "schema_version": SCHEMA_VERSION, "model": model, "stage": stage, "kind": setup.kind, "seed": seed,
        "config": config, "params": m.params, "split": SPLITS[setup.kind],
        "data": {"n_users": setup.split.n_users, "n_items": setup.split.n_items, "n_train": int(setup.split.X.nnz),
                 "full_eval_users": int(len(setup.full_eval.users)),
                 "search_eval_users": None if setup.search_eval is None else int(len(setup.search_eval.users))},
        "features": feature_provenance(setup.features), "environment": environment(),
        "best_epoch": m.best_epoch, "best_ndcg_search": m.best_ndcg, "stop_reason": m.stop_reason,
        "truncated": bool(m.fit_info.get("truncated", False)), "epochs_run": len(m.fit_log),
        "history": m.fit_log, "fit_info": m.fit_info,
        "metrics": {k: v for k, v in row.items() if k not in ("model", "seconds")}, "rating": rating,
        "seconds": {"fit": fit_s, "evaluation": float(row["seconds"])},
        "_per_user": per_user,
    }


def run_one(model: str, setup: Setup, config: dict, seed: int, *, epochs: int | None = None,
            out_dir: Path | None = None, stage: str = "adhoc", log: Callable[[str], None] | None = None) -> dict:
    """Fit and evaluate one configuration with one seed; return (and store) its record.

    An existing record of the same run is reused instead of retraining or overwritten."""
    say = log or _log
    params = resolve_params(model, config, seed, epochs)
    cid = config_id(model, setup.kind, params, setup.features)
    path = None if out_dir is None else record_path(Path(out_dir), model, setup.kind, cid, seed)
    if path is not None and path.exists():
        say(f"{model} {cid} seed {seed}: reusing {path.name}")
        return {**json.loads(path.read_text(encoding="utf-8")), "reused": True}
    m, fit_s = fit_model(model, setup, config, seed, epochs, say)
    rec = _model_record(model, setup, m, config, seed, fit_s, stage)
    per_user = rec.pop("_per_user")
    rec["config_id"] = cid
    text = _dumps(rec)
    rec = json.loads(text)  # the returned record has exactly the shape of a stored one (Timestamps -> ISO strings ...)
    if path is not None:
        if setup.kind == "final":  # per-user metrics of the test window, for paired bootstrap later
            per_user.to_parquet(path.with_suffix(".per_user.parquet"), index=False)
        _write_new(path, text)
    say(f"{model} {cid} seed {seed}: NDCG@10 {rec['metrics']['ndcg@10']:.4f}, Recall@20 "
        f"{rec['metrics']['recall@20']:.4f}, RMSE {rec['rating']['rmse']:.4f}, best epoch {rec['best_epoch']}")
    rec["reused"] = False
    return rec


def choose_epochs(records: list[dict]) -> int:
    """Final-fit epoch count: the median best epoch of >= 3 validation seeds of ONE configuration of ONE model.

    For an even number of seeds the upper median is used. Refuses runs that stopped at the epoch cap: the cap is not
    raised automatically (Q18); report and decide instead."""
    if len({(r["model"], r["config_id"]) for r in records}) != 1:
        raise ValueError("the records must be seeds of a single model and configuration")
    if len(records) < 3:
        raise ValueError("at least 3 validation seeds are needed to choose the number of epochs")
    if any(r["truncated"] or r["best_epoch"] is None for r in records):
        raise ValueError("a run reached the epoch cap (best epoch = max_epochs): training is potentially truncated")
    best = sorted(r["best_epoch"] for r in records)
    return int(best[len(best) // 2])


# ---- stages --------------------------------------------------------------------------------------------------------

def _mean(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def aggregate(config: dict, runs: list[dict]) -> dict:
    ndcg = [r["metrics"]["ndcg@10"] for r in runs]
    best = [r["best_epoch"] for r in runs]
    return {"config": config, "config_id": runs[0]["config_id"], "seeds": [r["seed"] for r in runs],
            "ndcg@10_mean": _mean(ndcg), "ndcg@10_std": float(np.std(ndcg)),
            "recall@20_mean": _mean([r["metrics"]["recall@20"] for r in runs]),
            "rmse_mean": _mean([r["rating"]["rmse"] for r in runs]),
            "mae_mean": _mean([r["rating"]["mae"] for r in runs]),
            "best_epochs": best, "median_best_epoch": int(sorted(best)[len(best) // 2]),
            "any_truncated": any(r["truncated"] for r in runs),
            "fit_seconds_mean": _mean([r["seconds"]["fit"] for r in runs])}


def run_stage(stage: str, model: str, setup: Setup, base: dict | None = None, seeds: tuple[int, ...] = (SEED,),
              out_dir: Path | None = OUT_DIR, log: Callable[[str], None] | None = None) -> dict:
    """Run every candidate of ``stage`` for ``model`` on the validation split and name the winner.

    ``base``: overrides held fixed (the winners of earlier stages). Each (candidate, seed) is one stored run."""
    if setup.kind != "validation":
        raise ValueError("search stages run on the validation split only")
    say = log or _log
    grid = candidates(stage, model, base)
    say(f"{model} stage {stage}: {len(grid)} candidates x {len(seeds)} seeds")
    results = [aggregate(cfg, [run_one(model, setup, cfg, s, out_dir=out_dir, stage=stage, log=say) for s in seeds])
               for cfg in grid]
    win = 0
    for i, r in enumerate(results):
        if r["ndcg@10_mean"] > results[win]["ndcg@10_mean"] or np.isnan(results[win]["ndcg@10_mean"]):
            win = i
    summary = {"schema_version": SCHEMA_VERSION, "model": model, "stage": stage, "base": base or {},
               "seeds": list(seeds), "selection": "mean full-validation NDCG@10 over seeds (first candidate on ties)",
               "winner": results[win]["config"], "winner_index": win, "results": results,
               "any_truncated": any(r["any_truncated"] for r in results)}
    if summary["any_truncated"]:
        say(f"WARNING {model} stage {stage}: at least one run reached the epoch cap (potentially truncated)")
    if out_dir is not None:
        name = hashlib.sha1(_dumps({k: summary[k] for k in ("model", "stage", "base", "seeds")}
                                   | {"ids": [r["config_id"] for r in results]}).encode()).hexdigest()[:10]
        path = Path(out_dir) / f"{model}__{stage}__summary__{name}.json"
        if not path.exists():
            _write_new(path, _dumps(summary))
    return summary


def run_m_study(model: str, setup: Setup, config: dict, seed: int = SEED, m_values: tuple[int, ...] = M_VALUES,
                out_dir: Path | None = OUT_DIR, log: Callable[[str], None] | None = None) -> dict:
    """Stage M: evaluate the tier-1 size M at inference time on ONE trained ST-MVNR (M is not trained)."""
    if model != "STMVNR":
        raise ValueError("the tier-1 size M exists only for STMVNR")
    if setup.kind != "validation":
        raise ValueError("stage M runs on the validation split only")
    say = log or _log
    m, fit_s = fit_model(model, setup, config, seed, log=say)
    rows, original = [], m.params["m"]
    try:
        for value in m_values:
            m.params["m"] = int(value)
            row, _ = setup.full_eval.evaluate(m, model)
            rows.append({"m": int(value), "metrics": {k: v for k, v in row.items() if k not in ("model", "seconds")},
                         "evaluation_seconds": float(row["seconds"])})
            say(f"STMVNR M={value}: NDCG@10 {row['ndcg@10']:.4f} [{row['seconds']:.1f}s]")
    finally:
        m.params["m"] = original
    rec = {"schema_version": SCHEMA_VERSION, "model": model, "stage": "M", "seed": seed, "config": config,
           "params": m.params, "best_epoch": m.best_epoch, "truncated": bool(m.fit_info.get("truncated", False)),
           "fit_seconds": fit_s, "rating": rating_metrics(m, setup.split), "results": rows,
           "winner_m": max(rows, key=lambda r: r["metrics"]["ndcg@10"])["m"], "environment": environment(),
           "features": feature_provenance(setup.features), "split": SPLITS[setup.kind]}
    text = _dumps(rec)
    rec = json.loads(text)
    if out_dir is not None:
        cid = config_id(model, setup.kind, resolve_params(model, config, seed), setup.features)
        path = record_path(Path(out_dir), model, setup.kind, cid, seed, "__M")
        if not path.exists():
            _write_new(path, text)
    return rec


def run_final(model: str, setup: Setup, config: dict, epochs: int, seed: int = SEED, out_dir: Path | None = OUT_DIR,
              log: Callable[[str], None] | None = None) -> dict:
    """Final fit on the final split for exactly ``epochs`` epochs, evaluated on its test window."""
    if setup.kind != "final":
        raise ValueError("the final fit runs on the final split")
    return run_one(model, setup, config, seed, epochs=epochs, out_dir=out_dir, stage="final", log=log)


# ---- command line ----------------------------------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", required=True, choices=[*STAGES, "M", "final"])
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--text", help="prefix of the text embedding artifact (PREFIX.parquet + PREFIX.manifest.json)")
    p.add_argument("--seeds", default=str(SEED), help="comma-separated seeds (use >= 3 to choose epochs)")
    p.add_argument("--base", help="JSON dict of overrides held fixed (winners of earlier stages)")
    p.add_argument("--base-from", help="a stage summary JSON: its winner becomes the base")
    p.add_argument("--config", help="JSON dict: the configuration of stage M / final")
    p.add_argument("--epochs", type=int, help="number of epochs of the final fit (choose_epochs of validation runs)")
    p.add_argument("--m-values", default=",".join(map(str, M_VALUES)))
    p.add_argument("--max-users", type=int, default=MAX_VALIDATION_USERS)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--dry-run", action="store_true", help="only print the plan; load no data, fit nothing")
    return p


def _base(args) -> dict:
    base = json.loads(Path(args.base_from).read_text(encoding="utf-8"))["winner"] if args.base_from else {}
    return {**base, **(json.loads(args.base) if args.base else {})}


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    kind = "final" if args.stage == "final" else "validation"
    if args.stage in STAGES:
        plan = candidates(args.stage, args.model, _base(args))
    else:
        plan = [json.loads(args.config) if args.config else {}]
    if args.dry_run:
        print(f"{args.model} stage {args.stage} on the {kind} split {SPLITS[kind]}: {len(plan)} configuration(s) "
              f"x {len(seeds)} seed(s)")
        for cfg in plan:
            print(" ", json.dumps(cfg, sort_keys=True))
        return
    if not args.text:
        raise SystemExit("--text PREFIX is required to run")
    setup = load_setup(kind, args.text, args.max_users)
    if args.stage in STAGES:
        run_stage(args.stage, args.model, setup, _base(args), seeds, args.out)
    elif args.stage == "M":
        run_m_study(args.model, setup, plan[0], seeds[0], tuple(int(v) for v in args.m_values.split(",")), args.out)
    else:
        if args.epochs is None:
            raise SystemExit("--epochs is required for the final fit")
        run_final(args.model, setup, plan[0], args.epochs, seeds[0], args.out)


if __name__ == "__main__":
    main()
