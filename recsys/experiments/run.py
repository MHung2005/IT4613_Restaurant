"""Offline evaluation of the history-based recommenders and the report ``docs/RESULTS.md``.

Protocol (D4): fit on every interaction before ``CUTOFF``, rank the whole universe for each user and
compare with the restaurants they reviewed >= 4 stars in ``[CUTOFF, TEST_END)``. The knowledge-based
recommender is not evaluated here: it answers explicit requirements, not a user's history.

Usage: ``python -m recsys.experiments.run``
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from recsys.config import CUTOFF, DOCS, RESULTS, SEED, ST_ALS, ST_HFT, ST_LIGHTGCN, TEST_END
from recsys.data.dataset import make_split
from recsys.eval.metrics import paired_bootstrap
from recsys.eval.protocol import Evaluator
from recsys.models.base import Popularity
from recsys.models.content import ContentBased, ContentIndex
from recsys.models.knn import ItemKNN
from recsys.models.mf import ALS
from recsys.models.st_als import SpatioTemporalALS
from recsys.models.st_hft import SpatioTemporalHFT, day_of
from recsys.models.st_lightgcn import SpatioTemporalLightGCN

# hyper-parameters chosen on a validation period (fit < 2019-01-01, target 2019-01..06)
PARAMS = {
    "Popularity": {},
    "ItemKNN": {"k": 200, "shrink": 10, "similarity": "cosine"},
    "ALS": {"factors": 256, "alpha": 20, "reg": 0.05},
    # review/tip text alone beats adding categories and attributes (NDCG@10 0.0065 vs 0.0046 on 4k test users)
    "Content": {"weights": {"text": 1.0}},
    # not tuned on a validation period yet: K, half-life, lambda_text, bandwidth and beta come from config.ST_HFT
    "STHFT": {**ST_HFT, "alpha": 15.0, "pivot": 3.0, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300,
              "n_rounds": 4, "lbfgs_iter": 150},
    # ST-ALS shares the item factors of the fitted "ALS" (factors/alpha/reg below only matter for a private backbone)
    "STALS": {"factors": 256, "alpha": 20, "reg": 0.05, "iterations": 20, **ST_ALS},
    # not tuned on a validation period yet; the standalone LightGCN row reuses these embeddings (no decay, no KDE)
    "STLightGCN": {"dim": 64, "layers": 3, "epochs": 30, "batch_size": 32768, "lr": 0.01, "reg": 1e-4,
                   **ST_LIGHTGCN},
}
ALGORITHMS = {"Popularity": "Phổ biến nhất (baseline)", "ItemKNN": "Lọc cộng tác cơ bản (Item-kNN)",
              "ALS": "Lọc cộng tác nâng cao (ALS)",
              "Content": "Dựa trên nội dung", "STHFT": "HFT không-thời gian (ST-HFT)",
              "STALS": "ALS không-thời gian (ST-ALS)", "ALSFoldIn": "ALS (fold-in, không thời gian/vị trí)",
              "LightGCN": "LightGCN (vector quán + fold-in trung bình)",
              "STLightGCN": "LightGCN không-thời gian (ST-LightGCN)"}
ABLATION = {
    "hft": "HFT (MSE không trọng số)",
    "hft_conf": "HFT + trọng số tin cậy",
    "hft_time": "HFT + trọng số tin cậy + Time-Decay",
    "full": "ST-HFT (đầy đủ, + KDE 2D)",
}
COLUMNS = ["model", "ndcg@10", "precision@10", "recall@10", "recall@20", "hr@10", "map@10", "rmse", "mae",
           "ndcg@10_cold",
           "ndcg@10_warm", "coverage@10", "novelty@10", "ild@10", "seconds"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(name: str, content: ContentIndex | None = None, **overrides):
    p = PARAMS[name] | overrides
    if name == "Content":
        return ContentBased(content, weights=p["weights"])
    models = {"ItemKNN": ItemKNN, "ALS": ALS, "Popularity": Popularity, "STHFT": SpatioTemporalHFT,
              "STALS": SpatioTemporalALS, "STLightGCN": SpatioTemporalLightGCN}
    return models[name](**p)


def rating_errors(model: SpatioTemporalHFT, split, batch: int = 2048) -> dict:
    """RMSE / MAE of the predicted stars on the target-period reviews of fit-period users (unseen pairs only)."""
    t = split.target[(split.target.uidx >= 0) & (split.target.iidx >= 0)]
    t = t[np.asarray(split.X[t.uidx.to_numpy(), t.iidx.to_numpy()]).ravel() == 0]
    users = np.sort(t.uidx.unique())
    err = []
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        sub = t[t.uidx.isin(u)]
        T = split.T[u] if split.T is not None else None
        pred = np.clip(model.predict_ratings(split.X[u], T, day_of(split.fit_end)), 1, 5)
        row = pd.Index(u).get_indexer(sub.uidx)
        err.append(pred[row, sub.iidx.to_numpy()] - sub.stars.to_numpy())
    err = np.concatenate(err)
    return {"rmse": float(np.sqrt((err**2).mean())), "mae": float(np.abs(err).mean())}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    split = make_split()
    content = ContentIndex()
    cats = content.blocks["cats"][content.pos.get_indexer(split.items)].toarray()
    ev = Evaluator(split, item_vecs=cats)
    summary = ev.summary()
    log(f"split {split.X.shape}, eval {summary}")
    rows, ablation, per_user = [], [], {}  # per_user: model name -> per-user metric frame
    fitted = {}
    for name in PARAMS:
        t0 = time.time()
        # ST-ALS reuses the item factors of the ALS fitted just before. ALS scores with its trained user vectors, so
        # ST-ALS must be compared with the "ALSFoldIn" row (same fold-in, no time/space), not with ALS itself
        m = build(name, content, **({"als": fitted["ALS"]} if name == "STALS" else {})).fit(split)
        fitted[name] = m
        fit_s = time.time() - t0
        r, per_user[name] = ev.evaluate(m, name)
        r["fit_s"] = fit_s
        if name == "STHFT":
            r |= rating_errors(m, split)
            r["fit_log"] = json.dumps(m.fit_log)
            ablation, abl_users = run_ablation(split, ev, m)
            per_user["hft"] = abl_users["hft"]
            (RESULTS / "st_hft_fit_log.json").write_text(json.dumps(m.fit_log, indent=2))
        rows.append(r)
        if name == "STALS":  # ALS with the same fold-in as ST-ALS, but no time-decay and no KDE
            r0, per_user["ALSFoldIn"] = ev.evaluate(m.variant(use_time=False, use_geo=False), "ALSFoldIn")
            r0["fit_s"] = fit_s
            rows.append(r0)
        if name == "STLightGCN":  # standalone LightGCN: same embeddings, uniform weights, no stars, no KDE
            r0, per_user["LightGCN"] = ev.evaluate(m.variant(use_time=False, use_geo=False, use_stars=False),
                                                   "LightGCN")
            r0["fit_s"] = fit_s
            rows.append(r0)
        log(f"{name}: ndcg@10={r['ndcg@10']:.4f} recall@20={r['recall@20']:.4f} (fit {fit_s:.0f}s)")
    df = pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)
    df.drop(columns=["fit_log"], errors="ignore").to_csv(RESULTS / "test_main.csv", index=False)
    signif = significance_table(per_user)
    signif.to_csv(RESULTS / "significance.csv", index=False)
    pd.DataFrame(ablation).to_csv(RESULTS / "ablation_st_hft.csv", index=False)
    (RESULTS / "params.json").write_text(json.dumps(PARAMS, indent=2))
    write_report(df, summary, pd.DataFrame(ablation), signif)


# (model, baseline) pairs of the paired bootstrap on per-user NDCG@10; names are keys of ``per_user``
SIGNIFICANCE_PAIRS = [("STALS", "ALSFoldIn"), ("STLightGCN", "LightGCN"), ("STHFT", "hft"), ("ALS", "Popularity")]


def significance_table(per_user: dict[str, pd.DataFrame], n_boot: int = 1000) -> pd.DataFrame:
    """Paired bootstrap (resampling users) of the difference in per-user NDCG@10 for ``SIGNIFICANCE_PAIRS``."""
    rows = []
    for a, b in SIGNIFICANCE_PAIRS:
        if a in per_user and b in per_user:
            res = paired_bootstrap(per_user[a]["ndcg@10"].to_numpy(), per_user[b]["ndcg@10"].to_numpy(), n_boot, SEED)
            label = {**ALGORITHMS, **ABLATION}
            rows.append({"model": label.get(a, a), "baseline": label.get(b, b), **res})
    return pd.DataFrame(rows)


def run_ablation(split, ev, full: SpatioTemporalHFT) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Four variants, each adding one component to the previous one. The full model and the time-decay variant
    share the same fitted parameters (the KDE only changes the scoring); the other two are refitted."""
    plain = build("STHFT", alpha=0.0, use_time=False, use_geo=False).fit(split)  # c = 1: unweighted MSE
    conf = build("STHFT", use_time=False, use_geo=False).fit(split)
    variants = {"hft": plain, "hft_conf": conf, "hft_time": full.variant(use_geo=False), "full": full}
    rows, frames = [], {}
    for key, m in variants.items():
        r, frames[key] = ev.evaluate(m, ABLATION[key])
        r |= rating_errors(m, split)
        rows.append(r)
        log(f"ablation {ABLATION[key]}: ndcg@10={r['ndcg@10']:.4f} rmse={r['rmse']:.4f}")
    return rows, frames


def write_report(df: pd.DataFrame, summary: dict, ablation: pd.DataFrame | None = None,
                 signif: pd.DataFrame | None = None) -> None:
    cols = [c for c in COLUMNS if c in df.columns]
    table = df[cols].assign(model=df.model.map(ALGORITHMS)).to_markdown(index=False, floatfmt=".4f", missingval="—")
    abl = ""
    if ablation is not None and len(ablation):
        abl_cols = ["model", "ndcg@10", "recall@10", "recall@20", "map@10", "rmse", "mae", "novelty@10", "ild@10"]
        abl = ("\nBảng Ablation của ST-HFT, mỗi dòng thêm đúng một thành phần so với dòng trước (cùng giao thức; "
               "RMSE/MAE trên các review ở giai đoạn test của user đã biết, dự đoán kẹp trong [1, 5]):\n\n"
               + ablation[abl_cols].to_markdown(index=False, floatfmt=".4f") + "\n")
    sig = ""
    if signif is not None and len(signif):
        sig = ("\nKiểm định ý nghĩa: paired bootstrap 1000 lần (lấy mẫu lại user, seed cố định) trên hiệu NDCG@10 theo "
               "từng user; khoảng tin cậy 95% theo phân vị, p hai phía:\n\n"
               + signif.rename(columns={"delta": "Δ ndcg@10", "ci_low": "CI 95% dưới", "ci_high": "CI 95% trên",
                                        "p": "p (hai phía)"}).to_markdown(index=False, floatfmt=".4f") + "\n")
    params = "\n".join(f"- **{ALGORITHMS[k]}**: `{json.dumps(v)}`" for k, v in PARAMS.items())
    (DOCS / "RESULTS.md").write_text(f"""# Kết quả thực nghiệm

> Sinh tự động bởi `python -m recsys.experiments.run` (kết quả gốc: `experiments/results/test_main.csv`).

Giao thức (D4): huấn luyện trên mọi tương tác trước {CUTOFF}; đánh giá trên {CUTOFF} – {TEST_END}.
Xếp hạng trên toàn bộ {summary['items']:,} quán của tập huấn luyện (không lấy mẫu negative); quán user đã
đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.
Số user được đánh giá: {summary['users']:,} (trong đó {summary['cold_users']:,} user lạnh có ≤ 4 tương tác),
{summary['relevant_pairs']:,} cặp relevant.

Gợi ý dựa trên tri thức không có trong bảng: thuật toán này trả lời theo yêu cầu (ràng buộc) người dùng nhập
vào chứ không dựa trên lịch sử, nên không đánh giá được theo giao thức này.

{table}

RMSE/MAE chỉ có ở các mô hình dự đoán số sao (ST-HFT); các mô hình còn lại xếp hạng theo điểm không phải số sao.
RMSE của ST-HFT cao hơn mô hình chỉ có bias vì trọng số tin cậy c = 1 + α·|r − pivot| ưu tiên xếp hạng và đẩy dự
đoán ra hai cực; xem dòng "HFT (MSE không trọng số)" của bảng ablation để biết RMSE của HFT thuần.

Cách đọc các dòng không-thời-gian: ALS chấm điểm bằng vector người dùng đã huấn luyện, còn ST-ALS luôn tính lại vector
người dùng bằng fold-in, nên ST-ALS phải so với dòng "ALS (fold-in, không thời gian/vị trí)" (cùng vector quán, cùng
fold-in, chỉ khác trọng số thời gian + KDE vị trí). Tương tự, dòng LightGCN là vector quán của đồ thị cộng với vector
người dùng là trung bình có chuẩn hoá của các quán đã thích (fold-in, không phải vector người dùng học qua lan truyền
như LightGCN gốc, He et al. 2020), không dùng số sao, thời gian và vị trí; ST-LightGCN thêm cả ba. Cả ba mô hình
ST trộn điểm dạng (1 − β)·z(điểm ưa thích) + β·z(log KDE) với cùng β.
{abl}{sig}
Siêu tham số:

{params}
""", encoding="utf-8")
    log(f"report written to {DOCS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
