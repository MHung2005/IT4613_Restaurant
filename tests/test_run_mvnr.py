"""Experiment runner of MVNR / ST-MVNR (Step 6.4) on synthetic data only: nothing here touches Yelp data or SBERT."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from test_st_mvnr import make_features, make_split

from recsys.experiments import run_mvnr
from recsys.experiments.run_mvnr import (
    STAGES,
    candidates,
    choose_epochs,
    config_id,
    feature_provenance,
    make_setup,
    rating_metrics,
    read_text_artifact,
    resolve_params,
    run_final,
    run_m_study,
    run_one,
    run_stage,
)

BASE = dict(d=16, heads=4, dropout=0.0, batch_size=64, max_len=6, k=3, lr=1e-2, l2=0.0, max_epochs=3, patience=2)
ST_BASE = {**BASE, "m": 5, "half_life": 120.0}
MODELS = pytest.mark.parametrize("model", ["MVNR", "STMVNR"])


def base_for(model: str) -> dict:
    return ST_BASE if model == "STMVNR" else BASE


@pytest.fixture(scope="module")
def split():
    return make_split()


@pytest.fixture(scope="module")
def feats(split):
    return make_features(split)


@pytest.fixture(scope="module")
def setup(split, feats):
    return make_setup("validation", split, feats, max_users=8)


@pytest.fixture(scope="module")
def final_setup(split, feats):
    return make_setup("final", split, feats)


# ---- RMSE / MAE on valid unseen pairs ----------------------------------------------------------------------

class StubModel:
    def __init__(self):
        self.calls = []

    def predict_ratings(self, u, i, batch_size=4096):
        self.calls.append((u.copy(), i.copy()))
        return np.full(len(u), 4.0)


def unseen_item(split, user: int, nth: int = 0) -> int:
    return int(np.setdiff1d(np.arange(split.n_items), split.X[user].indices)[nth])


def test_rating_metrics_use_only_valid_unseen_pairs_of_any_star_level(split):
    seen = int(split.X[0].indices[0])
    a, b, c = (unseen_item(split, u) for u in (0, 1, 2))
    target = pd.DataFrame({"uidx": [0, 0, 1, -1, 2, 2], "iidx": [a, seen, b, 3, -1, c],
                           "stars": [3.0, 5.0, 1.0, 5.0, 4.0, 5.0]})
    s = dataclasses.replace(split, target=target)
    model = StubModel()
    r = rating_metrics(model, s)
    assert r["n_pairs"] == 3 and r["n_users"] == 3  # the seen pair, the unknown user and the unknown item are out
    (u, i), = model.calls
    assert u.tolist() == [0, 1, 2] and i.tolist() == [a, b, c]
    errors = np.array([4.0 - 3.0, 4.0 - 1.0, 4.0 - 5.0])  # a 1-star and a 3-star pair count: not only likes
    assert r["rmse"] == pytest.approx(np.sqrt((errors**2).mean())) and r["mae"] == pytest.approx(np.abs(errors).mean())
    nothing = dataclasses.replace(split, target=target.iloc[[1, 3, 4]])  # only seen / unknown pairs
    out = rating_metrics(StubModel(), nothing)
    assert out["n_pairs"] == 0 and np.isnan(out["rmse"]) and np.isnan(out["mae"])


# ---- stages and configuration ------------------------------------------------------------------------------

def test_the_agreed_stage_grids():
    assert STAGES["A"]["axes"] == {"lr": (3e-4, 1e-3, 3e-3), "l2": (0.0, 1e-5, 1e-4, 1e-3)}
    assert len(candidates("A", "MVNR")) == len(candidates("A", "STMVNR")) == 12
    b = candidates("B", "MVNR")
    assert len(b) == 14  # 2 losses x (alpha = 0 once + 3 alphas x 2 K)
    assert [c for c in b if c["alpha"] == 0 and c["loss"] == "bce"] == [{"loss": "bce", "alpha": 0.0, "k": 4}]
    assert {(c["alpha"], c["k"]) for c in b if c["alpha"] > 0} == {(a, k) for a in (0.2, 0.5, 1.0) for k in (4, 8)}
    assert {(c["d"], c["max_len"]) for c in candidates("C", "MVNR")} == {(64, 20), (64, 30), (128, 20), (128, 30)}
    assert [c["half_life"] for c in candidates("D", "STMVNR")] == [180.0, 365.0]


def test_stages_are_model_specific_and_never_change_the_base():
    with pytest.raises(ValueError, match="does not apply"):
        candidates("D", "MVNR")  # the half-life belongs to ST-MVNR only
    with pytest.raises(ValueError, match="no parameters"):
        candidates("A", "MVNR", {"half_life": 365.0})  # MVNR and ST-MVNR are configured separately
    with pytest.raises(ValueError, match="unknown stage"):
        candidates("Z", "MVNR")
    base = {"lr": 1e-3, "loss": "mse"}
    grid = candidates("C", "STMVNR", base)
    assert base == {"lr": 1e-3, "loss": "mse"} and all(c["lr"] == 1e-3 and c["loss"] == "mse" for c in grid)
    assert candidates("B", "MVNR", {"k": 8})[0]["k"] == 8  # alpha = 0 keeps the base K
    with pytest.raises(ValueError, match="no parameters"):
        resolve_params("MVNR", {"m": 5}, 1)
    assert resolve_params("STMVNR", {"m": 7}, 3, epochs=4)["m"] == 7 and resolve_params("MVNR", {}, 3)["seed"] == 3


def test_config_id_depends_on_what_defines_a_run(feats):
    p = resolve_params("MVNR", {"lr": 1e-3}, 1)
    cid = config_id("MVNR", "validation", p, feats)
    assert cid == config_id("MVNR", "validation", {**p, "seed": 99}, feats)  # the seed is part of the file name instead
    assert cid != config_id("MVNR", "final", p, feats)
    assert cid != config_id("MVNR", "validation", {**p, "lr": 3e-3}, feats)
    assert cid != config_id("STMVNR", "validation", resolve_params("STMVNR", {"lr": 1e-3}, 1), feats)
    other = dataclasses.replace(feats, manifest=dataclasses.replace(feats.manifest, source_hash="another table"))
    assert cid != config_id("MVNR", "validation", p, other)  # another embedding table is another experiment


def test_text_artifact_round_trip(tmp_path, feats):
    ids = ["a", "b", "c"]
    table = pd.DataFrame({"business_id": ids, "embedding": [np.arange(4, dtype=np.float32) + i for i in range(3)]})
    table.to_parquet(tmp_path / "t.parquet", index=False)
    manifest = {"cutoff": "2019-01-01T00:00:00", "reviews_per_doc": 5, "tips_per_doc": None, "text_start": None,
                "text_end": "2018-12-31T00:00:00", "source_hash": "abc", "model": "all-MiniLM-L6-v2", "dim": 4}
    (tmp_path / "t.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    got, man = read_text_artifact(tmp_path / "t")
    assert man.cutoff == pd.Timestamp("2019-01-01") and man.text_end == pd.Timestamp("2018-12-31") and man.dim == 4
    assert man.text_start is None and man.source_hash == "abc" and list(got.business_id) == ids
    np.testing.assert_array_equal(np.stack(got.embedding.to_list()), np.stack(table.embedding.to_list()))


# ---- a single run ------------------------------------------------------------------------------------------

def test_the_validation_setup_uses_a_fixed_subsample_and_the_full_user_set(split, feats, setup):
    assert setup.kind == "validation" and len(setup.search_eval.users) == 8 and setup.search_eval.split is split
    assert set(setup.search_eval.users) <= set(setup.full_eval.users) and len(setup.full_eval.users) > 8
    again = make_setup("validation", split, feats, max_users=8)
    assert np.array_equal(again.search_eval.users, setup.search_eval.users)  # the same users in every run
    assert run_mvnr.SPLITS["validation"] == {"fit_end": "2019-01-01", "target_end": "2019-07-01"}
    assert run_mvnr.SPLITS["final"] == {"fit_end": "2019-07-01", "target_end": "2020-01-01"}
    assert run_mvnr.MAX_VALIDATION_USERS == 5000
    assert make_setup("final", split, feats).search_eval is None
    with pytest.raises(ValueError, match="kind"):
        make_setup("test", split, feats)


@MODELS
def test_a_validation_run_records_everything_needed_to_reproduce_it(model, setup, tmp_path):
    users = setup.search_eval.users.copy()
    rec = run_one(model, setup, base_for(model), 7, out_dir=tmp_path, stage="A", log=lambda s: None)
    assert rec["model"] == model and rec["seed"] == 7 and rec["stage"] == "A" and rec["kind"] == "validation"
    assert rec["config"] == base_for(model) and rec["params"]["seed"] == 7 and rec["params"]["lr"] == 1e-2
    assert ("half_life" in rec["params"]) == (model == "STMVNR")  # independent configurations
    assert rec["split"] == {"fit_end": "2019-01-01", "target_end": "2019-07-01"}
    assert 1 <= rec["best_epoch"] <= BASE["max_epochs"] and rec["stop_reason"] in ("patience", "max_epochs")
    assert len(rec["history"]) == rec["epochs_run"] and all("ndcg@10" in h for h in rec["history"])  # training history
    assert rec["data"]["search_eval_users"] == 8 and rec["data"]["full_eval_users"] == len(setup.full_eval.users)
    assert {"ndcg@10", "recall@20"} <= set(rec["metrics"]) and 0.0 <= rec["metrics"]["ndcg@10"] <= 1.0
    r = rec["rating"]
    assert r["n_pairs"] > 0 and np.isfinite([r["rmse"], r["mae"]]).all() and 0 <= r["mae"] <= r["rmse"] <= 4.0
    assert rec["seconds"]["fit"] > 0 and rec["seconds"]["evaluation"] >= 0
    assert rec["features"] == json.loads(run_mvnr._dumps(feature_provenance(setup.features)))
    assert {"python", "numpy", "torch"} <= set(rec["environment"]) and rec["reused"] is False
    assert np.array_equal(setup.search_eval.users, users)  # the subsample did not move
    path = next(tmp_path.glob(f"{model}__validation__*__s7.json"))
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["config_id"] == rec["config_id"] and stored["metrics"] == rec["metrics"]
    assert stored["history"] == json.loads(json.dumps(rec["history"]))


@MODELS
def test_a_stored_run_is_reused_never_retrained_or_overwritten(model, setup, tmp_path, monkeypatch):
    first = run_one(model, setup, base_for(model), 1, out_dir=tmp_path, log=lambda s: None)
    path = next(tmp_path.glob("*__s1.json"))
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("retrained")

    monkeypatch.setattr(run_mvnr, "fit_model", forbidden)
    second = run_one(model, setup, base_for(model), 1, out_dir=tmp_path, log=lambda s: None)
    assert second["reused"] is True and second["metrics"] == first["metrics"] and path.read_bytes() == before
    assert len(list(tmp_path.iterdir())) == 1
    with pytest.raises(FileExistsError):
        run_mvnr._write_new(path, "{}")  # nothing can replace an existing record
    assert path.read_bytes() == before and not list(tmp_path.glob("*.tmp"))


@MODELS
def test_the_same_seed_gives_the_same_run(model, setup, tmp_path):
    a = run_one(model, setup, base_for(model), 5, out_dir=tmp_path / "a", log=lambda s: None)
    b = run_one(model, setup, base_for(model), 5, out_dir=tmp_path / "b", log=lambda s: None)
    assert (a["best_epoch"], a["metrics"], a["rating"]) == (b["best_epoch"], b["metrics"], b["rating"])
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]


def test_search_runs_are_refused_outside_the_validation_split(final_setup, setup):
    with pytest.raises(ValueError, match="validation split"):
        run_one("MVNR", final_setup, BASE, 1, log=lambda s: None)  # early stopping on the test window is not allowed
    with pytest.raises(ValueError, match="validation split only"):
        run_stage("A", "MVNR", final_setup, BASE)
    with pytest.raises(ValueError, match="validation split only"):
        run_m_study("STMVNR", final_setup, ST_BASE)
    with pytest.raises(ValueError, match="final split"):
        run_final("MVNR", setup, BASE, 2)
    with pytest.raises(ValueError, match="only for STMVNR"):
        run_m_study("MVNR", setup, BASE)


# ---- stages ------------------------------------------------------------------------------------------------

def test_a_stage_runs_every_candidate_seed_and_names_the_best_mean_ndcg(setup, tmp_path, monkeypatch):
    monkeypatch.setitem(STAGES, "A", {"axes": {"lr": (1e-2, 1e-3)}})
    calls = []
    original = run_mvnr.fit_model
    monkeypatch.setattr(run_mvnr, "fit_model", lambda *a, **k: calls.append(a[3]) or original(*a, **k))
    base = {k: v for k, v in BASE.items() if k != "lr"}
    summary = run_stage("A", "MVNR", setup, base, seeds=(0, 1), out_dir=tmp_path, log=lambda s: None)
    assert calls == [0, 1, 0, 1] and summary["model"] == "MVNR" and summary["seeds"] == [0, 1]
    assert [r["config"]["lr"] for r in summary["results"]] == [1e-2, 1e-3] and summary["base"] == base
    means = [r["ndcg@10_mean"] for r in summary["results"]]
    assert summary["winner_index"] == int(np.argmax(means)) and summary["winner"] == summary["results"][
        summary["winner_index"]]["config"]
    for r in summary["results"]:
        assert len(r["best_epochs"]) == 2 and r["median_best_epoch"] in r["best_epochs"] and r["rmse_mean"] > 0
        assert r["ndcg@10_std"] >= 0 and r["any_truncated"] in (True, False)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 5 and sum("__summary__" in f for f in files) == 1  # 4 runs + 1 summary
    calls.clear()
    again = run_stage("A", "MVNR", setup, base, seeds=(0, 1), out_dir=tmp_path, log=lambda s: None)
    assert calls == [] and again["results"] == summary["results"]  # a second invocation reuses everything
    assert sorted(p.name for p in tmp_path.iterdir()) == files
    nxt = tmp_path / "next.json"  # the winner of a stage is the base of the next one (--base-from)
    nxt.write_text(json.dumps(summary), encoding="utf-8")
    args = run_mvnr._parser().parse_args(["--stage", "C", "--model", "MVNR", "--base-from", str(nxt)])
    assert run_mvnr._base(args) == summary["winner"]
    assert candidates("C", "MVNR", run_mvnr._base(args))[0]["lr"] == summary["winner"]["lr"]


def test_ties_keep_the_first_candidate(setup, monkeypatch):
    monkeypatch.setitem(STAGES, "A", {"axes": {"l2": (0.0, 0.0 + 1e-30)}})  # two different configs, ~identical training
    monkeypatch.setattr(run_mvnr, "run_one", lambda *a, **k: {
        "config_id": "x", "seed": 0, "best_epoch": 2, "truncated": False,
        "metrics": {"ndcg@10": 0.5, "recall@20": 0.1}, "rating": {"rmse": 1.0, "mae": 0.8}, "seconds": {"fit": 1.0}})
    summary = run_stage("A", "MVNR", setup, {k: v for k, v in BASE.items() if k != "l2"}, out_dir=None,
                        log=lambda s: None)
    assert summary["winner_index"] == 0


def test_epoch_count_is_the_median_best_epoch_of_at_least_three_seeds():
    def rec(best, cid="c", model="MVNR", truncated=False, seed=0):
        return {"model": model, "config_id": cid, "best_epoch": best, "truncated": truncated, "seed": seed}

    assert choose_epochs([rec(7), rec(12), rec(9)]) == 9
    assert choose_epochs([rec(5), rec(8), rec(30), rec(6), rec(9)]) == 8
    assert choose_epochs([rec(4), rec(10), rec(6), rec(8)]) == 8  # even count: the upper median, an integer
    with pytest.raises(ValueError, match="at least 3"):
        choose_epochs([rec(7), rec(9)])
    with pytest.raises(ValueError, match="epoch cap"):
        choose_epochs([rec(7), rec(9), rec(50, truncated=True)])  # the cap is never raised silently
    with pytest.raises(ValueError, match="single model"):
        choose_epochs([rec(7), rec(9), rec(8, cid="other")])
    with pytest.raises(ValueError, match="single model"):
        choose_epochs([rec(7), rec(9), rec(8, model="STMVNR")])  # one number per model, never pooled


def test_the_m_study_evaluates_inference_sizes_on_one_trained_model(setup, tmp_path, monkeypatch):
    fits = []
    original = run_mvnr.fit_model
    monkeypatch.setattr(run_mvnr, "fit_model", lambda *a, **k: fits.append(1) or original(*a, **k))
    rec = run_m_study("STMVNR", setup, ST_BASE, seed=3, m_values=(2, 5, 24), out_dir=tmp_path, log=lambda s: None)
    assert len(fits) == 1 and [r["m"] for r in rec["results"]] == [2, 5, 24]  # M is not trained: one fit
    assert rec["params"]["m"] == 5 and rec["winner_m"] in (2, 5, 24)  # the model's own M is restored
    assert all(0.0 <= r["metrics"]["ndcg@10"] <= 1.0 and r["evaluation_seconds"] >= 0 for r in rec["results"])
    assert rec["rating"]["n_pairs"] > 0 and (tmp_path / next(p.name for p in tmp_path.iterdir())).exists()
    run_m_study("STMVNR", setup, ST_BASE, seed=3, m_values=(2, 5, 24), out_dir=tmp_path, log=lambda s: None)
    assert len(list(tmp_path.glob("*__M.json"))) == 1  # the stored study is not overwritten


@MODELS
def test_the_final_fit_uses_a_fixed_number_of_epochs_and_the_test_window(model, final_setup, tmp_path):
    rec = run_final(model, final_setup, base_for(model), 2, seed=4, out_dir=tmp_path, log=lambda s: None)
    assert rec["kind"] == "final" and rec["stage"] == "final" and rec["split"]["fit_end"] == "2019-07-01"
    assert rec["stop_reason"] == "fixed_epochs" and rec["best_epoch"] is None and rec["epochs_run"] == 2
    assert rec["params"]["epochs"] == 2 and all("ndcg@10" not in h for h in rec["history"])  # nothing selected on test
    assert rec["data"]["search_eval_users"] is None and rec["rating"]["n_pairs"] > 0
    per_user = pd.read_parquet(next(tmp_path.glob("*.per_user.parquet")))
    assert len(per_user) == len(final_setup.full_eval.users) and {"uidx", "ndcg@10", "recall@20"} <= set(per_user)
    assert per_user["ndcg@10"].mean() == pytest.approx(rec["metrics"]["ndcg@10"])  # for the paired bootstrap later


# ---- command line ------------------------------------------------------------------------------------------

def test_dry_run_prints_the_plan_without_loading_data(capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("data loaded")

    monkeypatch.setattr(run_mvnr, "load_setup", forbidden)
    monkeypatch.setattr(run_mvnr, "make_split", forbidden)
    run_mvnr.main(["--stage", "A", "--model", "MVNR", "--seeds", "1,2,3", "--dry-run"])
    out = capsys.readouterr().out
    assert "12 configuration(s) x 3 seed(s)" in out and "validation split" in out and '"lr": 0.0003' in out
    run_mvnr.main(["--stage", "B", "--model", "STMVNR", "--base", '{"lr": 0.001}', "--dry-run"])
    assert "14 configuration(s)" in capsys.readouterr().out
    run_mvnr.main(["--stage", "final", "--model", "STMVNR", "--config", '{"d": 64}', "--dry-run"])
    assert "final split" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--text"):
        run_mvnr.main(["--stage", "A", "--model", "MVNR"])  # a real run needs the embedding artifact
    with pytest.raises(ValueError, match="does not apply"):
        run_mvnr.main(["--stage", "D", "--model", "MVNR", "--dry-run"])
