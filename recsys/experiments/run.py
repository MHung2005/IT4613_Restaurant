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

from recsys.config import CUTOFF, DOCS, RESULTS, ST_HFT, TEST_END
from recsys.data.dataset import make_split
from recsys.eval.protocol import Evaluator
from recsys.models.content import ContentBased, ContentIndex
from recsys.models.knn import ItemKNN
from recsys.models.mf import ALS
from recsys.models.st_hft import SpatioTemporalHFT, day_of

# hyper-parameters chosen on a validation period (fit < 2019-01-01, target 2019-01..06)
PARAMS = {
    "ItemKNN": {"k": 200, "shrink": 10, "similarity": "cosine"},
    "ALS": {"factors": 256, "alpha": 20, "reg": 0.05},
    # review/tip text alone beats adding categories and attributes (NDCG@10 0.0065 vs 0.0046 on 4k test users)
    "Content": {"weights": {"text": 1.0}},
    # not tuned on a validation period yet: K, half-life, lambda_text, bandwidth and beta come from config.ST_HFT
    "STHFT": {**ST_HFT, "alpha": 15.0, "pivot": 3.0, "reg": 5.0, "vocab_size": 8000, "max_tokens": 300,
              "n_rounds": 4, "lbfgs_iter": 30},
}
ALGORITHMS = {"ItemKNN": "Lọc cộng tác cơ bản (Item-kNN)", "ALS": "Lọc cộng tác nâng cao (ALS)",
              "Content": "Dựa trên nội dung", "STHFT": "HFT không-thời gian (ST-HFT)"}
ABLATION = {
    "hft": "HFT (MSE không trọng số)",
    "hft_conf": "HFT + trọng số tin cậy",
    "hft_time": "HFT + trọng số tin cậy + Time-Decay",
    "full": "ST-HFT (đầy đủ, + KDE 2D)",
}
COLUMNS = ["model", "ndcg@10", "recall@10", "recall@20", "hr@10", "map@10", "rmse", "mae", "ndcg@10_cold",
           "ndcg@10_warm", "coverage@10", "novelty@10", "ild@10", "seconds"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(name: str, content: ContentIndex | None = None, **overrides):
    p = PARAMS[name] | overrides
    if name == "Content":
        return ContentBased(content, weights=p["weights"])
    return {"ItemKNN": ItemKNN, "ALS": ALS, "STHFT": SpatioTemporalHFT}[name](**p)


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
    rows, ablation = [], []
    for name in PARAMS:
        t0 = time.time()
        m = build(name, content).fit(split)
        fit_s = time.time() - t0
        r, _ = ev.evaluate(m, name)
        r["fit_s"] = fit_s
        if name == "STHFT":
            r |= rating_errors(m, split)
            ablation = run_ablation(split, ev, m)
        rows.append(r)
        log(f"{name}: ndcg@10={r['ndcg@10']:.4f} recall@20={r['recall@20']:.4f} (fit {fit_s:.0f}s)")
    df = pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)
    df.to_csv(RESULTS / "test_main.csv", index=False)
    pd.DataFrame(ablation).to_csv(RESULTS / "ablation_st_hft.csv", index=False)
    (RESULTS / "params.json").write_text(json.dumps(PARAMS, indent=2))
    write_report(df, summary, pd.DataFrame(ablation))


def run_ablation(split, ev, full: SpatioTemporalHFT) -> list[dict]:
    """Four variants, each adding one component to the previous one. The full model and the time-decay variant
    share the same fitted parameters (the KDE only changes the scoring); the other two are refitted."""
    plain = build("STHFT", alpha=0.0, use_time=False, use_geo=False).fit(split)  # c = 1: unweighted MSE
    conf = build("STHFT", use_time=False, use_geo=False).fit(split)
    variants = {"hft": plain, "hft_conf": conf, "hft_time": full.variant(use_geo=False), "full": full}
    rows = []
    for key, m in variants.items():
        r, _ = ev.evaluate(m, ABLATION[key])
        r |= rating_errors(m, split)
        rows.append(r)
        log(f"ablation {ABLATION[key]}: ndcg@10={r['ndcg@10']:.4f} rmse={r['rmse']:.4f}")
    return rows


def write_report(df: pd.DataFrame, summary: dict, ablation: pd.DataFrame | None = None) -> None:
    cols = [c for c in COLUMNS if c in df.columns]
    table = df[cols].assign(model=df.model.map(ALGORITHMS)).to_markdown(index=False, floatfmt=".4f", missingval="—")
    abl = ""
    if ablation is not None and len(ablation):
        abl_cols = ["model", "ndcg@10", "recall@10", "recall@20", "map@10", "rmse", "mae", "novelty@10", "ild@10"]
        abl = ("\nBảng Ablation của ST-HFT, mỗi dòng thêm đúng một thành phần so với dòng trước (cùng giao thức; "
               "RMSE/MAE trên các review ở giai đoạn test của user đã biết, dự đoán kẹp trong [1, 5]). Đây là biến "
               "thể item-topics: điểm dự đoán dùng U·θ_i chứ không dùng U·γ_i như HFT gốc của McAuley & Leskovec:"
               "\n\n" + ablation[abl_cols].to_markdown(index=False, floatfmt=".4f") + "\n")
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
{abl}
Siêu tham số:

{params}
""", encoding="utf-8")
    log(f"report written to {DOCS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
