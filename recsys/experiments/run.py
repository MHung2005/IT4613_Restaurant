"""Offline evaluation of the history-based recommenders and the report ``docs/RESULTS.md``.

Protocol (D4): fit on every interaction before ``CUTOFF``, rank the whole universe for each user and
compare with the restaurants they reviewed >= 4 stars in ``[CUTOFF, TEST_END)``. The models are the ranking steps
of the evolution of the project: Popularity (baseline) -> Item-kNN -> HFT -> ST-HFT. The knowledge-based recommender
(and the knowledge-based filter of the hybrids) is not evaluated here: it answers explicit requirements, not a
user's history.

Usage: ``python -m recsys.experiments.run``
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from recsys import log
from recsys.config import CUTOFF, DOCS, RESULTS, SEED, TEST_END
from recsys.data.dataset import load_restaurants, make_split
from recsys.eval.metrics import paired_bootstrap
from recsys.eval.protocol import Evaluator
from recsys.models.kb import category_vectors
from recsys.models.registry import PARAMS, build
from recsys.models.spatiotemporal import day_of
from recsys.models.st_hft import HFT, SpatioTemporalHFT

ALGORITHMS = {"Popularity": "Phổ biến nhất (baseline)",
              "ItemKNN": "Lọc cộng tác Item-kNN (PP 2)",
              "HFT": "HFT thuần (PP 3)",
              "STHFT": "HFT không-thời gian ST-HFT (PP 4)"}
ABLATION = {
    "hft": "HFT thuần (MSE không trọng số)",
    "hft_conf": "HFT + trọng số tin cậy",
    "hft_time": "HFT + trọng số tin cậy + Time-Decay",
    "full": "ST-HFT (đầy đủ, + KDE 2D)",
}
COLUMNS = ["model", "ndcg@10", "precision@10", "recall@10", "recall@20", "hr@10", "map@10", "rmse", "mae",
           "ndcg@10_cold",
           "ndcg@10_warm", "coverage@10", "novelty@10", "ild@10", "seconds"]


def rating_errors(model: SpatioTemporalHFT, split, batch: int = 2048) -> dict:
    """RMSE / MAE of the predicted stars on the target-period reviews of fit-period users (unseen pairs only)."""
    t = split.heldout(liked_only=False)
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
    rest = load_restaurants().set_index("business_id").loc[split.items]
    cats = category_vectors(rest.categories).toarray()  # item vectors of the ILD metric
    ev = Evaluator(split, item_vecs=cats)
    summary = ev.summary()
    log(f"split {split.X.shape}, eval {summary}")
    rows, per_user, fitted = [], {}, {}  # per_user: model name -> per-user metric frame
    for name in PARAMS:
        t0 = time.time()
        m = build(name).fit(split)
        fit_s = time.time() - t0
        r, per_user[name] = ev.evaluate(m, name)
        r["fit_s"] = fit_s
        if isinstance(m, SpatioTemporalHFT):  # HFT and ST-HFT predict stars
            r |= rating_errors(m, split)
            r["fit_log"] = json.dumps(m.fit_log)
            fitted[name] = m
        if name == "STHFT":
            (RESULTS / "st_hft_fit_log.json").write_text(json.dumps(m.fit_log, indent=2))
        rows.append(r)
        log(f"{name}: ndcg@10={r['ndcg@10']:.4f} recall@20={r['recall@20']:.4f} (fit {fit_s:.0f}s)")
    ablation = run_ablation(split, ev, fitted["HFT"], fitted["STHFT"])
    order = {name: n for n, name in enumerate(PARAMS)}  # the order of the evolution, not of the scores
    df = pd.DataFrame(rows).sort_values("model", key=lambda c: c.map(order))
    df.drop(columns=["fit_log"], errors="ignore").to_csv(RESULTS / "test_main.csv", index=False)
    signif = significance_table(per_user)
    signif.to_csv(RESULTS / "significance.csv", index=False)
    pd.DataFrame(ablation).to_csv(RESULTS / "ablation_st_hft.csv", index=False)
    (RESULTS / "params.json").write_text(json.dumps(PARAMS, indent=2))
    write_report(df, summary, pd.DataFrame(ablation), signif)


# (model, baseline) pairs of the paired bootstrap on per-user NDCG@10; names are keys of ``per_user``: every step of
# the evolution against the previous one, and ST-HFT against Item-kNN
SIGNIFICANCE_PAIRS = [("ItemKNN", "Popularity"), ("HFT", "ItemKNN"), ("STHFT", "HFT"), ("STHFT", "ItemKNN")]


def significance_table(per_user: dict[str, pd.DataFrame], n_boot: int = 1000) -> pd.DataFrame:
    """Paired bootstrap (resampling users) of the difference in per-user NDCG@10 for ``SIGNIFICANCE_PAIRS``."""
    rows = []
    for a, b in SIGNIFICANCE_PAIRS:
        if a in per_user and b in per_user:
            res = paired_bootstrap(per_user[a]["ndcg@10"].to_numpy(), per_user[b]["ndcg@10"].to_numpy(), n_boot, SEED)
            rows.append({"model": ALGORITHMS[a], "baseline": ALGORITHMS[b], **res})
    return pd.DataFrame(rows)


def run_ablation(split, ev, plain: HFT, full: SpatioTemporalHFT) -> list[dict]:
    """From HFT (method 3) to ST-HFT (method 4), each row adding one component to the previous one. HFT and ST-HFT
    are the fitted models of the main table; the full model and the time-decay variant share the same fitted
    parameters (the KDE only changes the scoring); the confidence-weight variant is refitted."""
    conf = build("STHFT", use_time=False, use_geo=False).fit(split)
    variants = {"hft": plain, "hft_conf": conf, "hft_time": full.variant(use_geo=False), "full": full}
    rows = []
    for key, m in variants.items():
        r, _ = ev.evaluate(m, ABLATION[key])
        r |= rating_errors(m, split)
        rows.append(r)
        log(f"ablation {ABLATION[key]}: ndcg@10={r['ndcg@10']:.4f} rmse={r['rmse']:.4f}")
    return rows


def reading_notes(df: pd.DataFrame) -> str:
    """Comparisons of consecutive steps of the evolution, written from the numbers (no claim is hard-coded)."""
    r = df.set_index("model")
    if not {"Popularity", "ItemKNN", "HFT", "STHFT"} <= set(r.index):
        return ""

    def cmp(a: str, b: str, col: str = "ndcg@10") -> str:
        x, y = r.at[a, col], r.at[b, col]
        return f"{'cao hơn' if x > y else 'thấp hơn'} ({x:.4f} so với {y:.4f})"

    return "\n".join([
        f"- **Item-kNN so với Phổ biến nhất**: NDCG@10 {cmp('ItemKNN', 'Popularity')}; cá nhân hoá theo lịch sử "
        f"thay cho một danh sách chung (coverage@10 {r.at['ItemKNN', 'coverage@10']:.3f} so với "
        f"{r.at['Popularity', 'coverage@10']:.3f}).",
        f"- **HFT so với Item-kNN**: NDCG@10 {cmp('HFT', 'ItemKNN')}. HFT tối ưu sai số số sao (RMSE "
        f"{r.at['HFT', 'rmse']:.3f}) chứ không tối ưu thứ hạng, nên điểm xếp hạng không chắc tăng; cái HFT thêm vào là "
        "thông tin từ review (chủ đề giải thích được từng gợi ý) và dự đoán số sao.",
        f"- **ST-HFT so với HFT**: NDCG@10 {cmp('STHFT', 'HFT')}; bảng ablation bên dưới tách phần đóng góp của trọng "
        "số tin cậy, Time-Decay và KDE 2D.",
        f"- **ST-HFT so với Item-kNN**: NDCG@10 {cmp('STHFT', 'ItemKNN')}; user lạnh "
        f"{cmp('STHFT', 'ItemKNN', 'ndcg@10_cold')}, user ấm {cmp('STHFT', 'ItemKNN', 'ndcg@10_warm')}.",
    ])


def write_report(df: pd.DataFrame, summary: dict, ablation: pd.DataFrame | None = None,
                 signif: pd.DataFrame | None = None) -> None:
    (DOCS / "RESULTS.md").write_text(render_report(df, summary, ablation, signif), encoding="utf-8")
    log(f"report written to {DOCS / 'RESULTS.md'}")


def render_report(df: pd.DataFrame, summary: dict, ablation: pd.DataFrame | None = None,
                  signif: pd.DataFrame | None = None) -> str:
    """Markdown of ``docs/RESULTS.md`` from the main table, the eval summary, the ablation and the significance."""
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
    notes = reading_notes(df)
    params = "\n".join(f"- **{ALGORITHMS[k]}**: `{json.dumps(v)}`" for k, v in PARAMS.items())
    return f"""# Kết quả thực nghiệm

> Sinh tự động bởi `python -m recsys.experiments.run` (kết quả gốc: `experiments/results/test_main.csv`).

Giao thức (D4): huấn luyện trên mọi tương tác trước {CUTOFF}; đánh giá trên {CUTOFF} – {TEST_END}.
Xếp hạng trên toàn bộ {summary['items']:,} quán của tập huấn luyện (không lấy mẫu negative); quán user đã
đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.
Số user được đánh giá: {summary['users']:,} (trong đó {summary['cold_users']:,} user lạnh có ≤ 4 tương tác),
{summary['relevant_pairs']:,} cặp relevant.

Gợi ý dựa trên tri thức thuần (PP 1) không có trong bảng: thuật toán này trả lời theo yêu cầu (ràng buộc) người
dùng nhập vào chứ không dựa trên lịch sử, nên không đánh giá được theo giao thức này. Ba bản lai (PP 2–4) dùng bộ lọc
tri thức đó rồi xếp hạng bằng mô hình; bảng dưới đo riêng bước xếp hạng, trên toàn bộ quán (không có bộ lọc).

{table}

RMSE/MAE chỉ có ở các mô hình dự đoán số sao (HFT, ST-HFT); Phổ biến nhất và Item-kNN xếp hạng theo điểm không phải
số sao. RMSE của ST-HFT cao hơn HFT thuần vì trọng số tin cậy c = 1 + α·|r − pivot| ưu tiên xếp hạng và đẩy dự đoán
ra hai cực.

Cách đọc theo trục tiến hoá (mỗi phương pháp thay bước xếp hạng của phương pháp trước; bộ lọc tri thức giống nhau ở
cả ba bản lai nên không đổi kết quả của bảng này):

{notes}
{abl}{sig}
Siêu tham số:

{params}
"""


if __name__ == "__main__":
    main()
