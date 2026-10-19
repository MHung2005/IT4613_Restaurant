"""Turn experiments/results/*.csv into docs/RESULTS.md (tables + figures).

Usage: ``python -m recsys.experiments.report``
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recsys.config import DOCS, RESULTS
from recsys.viz import GRID, INK2, SERIES, save, style

FIG = DOCS / "figures"


def md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def read(name: str) -> pd.DataFrame | None:
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def main() -> None:
    style()
    out: list[str] = ["# Kết quả thực nghiệm\n",
                      "> Sinh tự động bởi `python -m recsys.experiments.report` từ `experiments/results/*.csv`.\n",
                      "Giao thức chính (D4): huấn luyện trên dữ liệu trước 2019-01-01, tinh chỉnh trên "
                      "01–06/2019; đánh giá cuối trên 07–12/2019 với model huấn luyện lại trên toàn bộ dữ liệu "
                      "trước 2019-07-01. Xếp hạng trên toàn bộ catalog (không lấy mẫu negative); quán user đã "
                      "đánh giá trước đó bị loại khỏi danh sách; relevant = review ≥ 4★ trong giai đoạn test.\n"]
    w = out.append
    main_df = read("test_main")
    if main_df is not None:
        cols = ["model", "ndcg@10", "recall@10", "recall@20", "hr@10", "map@10", "ndcg@10_cold", "ndcg@10_warm",
                "coverage@10", "novelty@10", "ild@10", "arp@10"]
        cols = [c for c in cols if c in main_df.columns]
        t = main_df[cols].sort_values("ndcg@10", ascending=False)
        w("## E1. So sánh tổng thể trên tập test\n")
        w(md(t) + "\n")
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        tt = t.iloc[::-1]
        ax.barh(tt.model, tt["ndcg@10"], color=SERIES[0], height=0.65)
        for y, v in enumerate(tt["ndcg@10"]):
            ax.text(v, y, f" {v:.4f}", va="center", fontsize=8, color=INK2)
        ax.set_title("NDCG@10 trên tập test (07–12/2019)")
        ax.grid(axis="y", visible=False)
        w(f"![ndcg]({save(fig, FIG, 'e1_ndcg10.png')})\n")

        sig = read("test_significance")
        if sig is not None:
            w("Kiểm định Wilcoxon (NDCG@10 theo từng user) giữa mô hình tốt nhất và các mô hình khác:\n")
            w(md(sig, ".2e") + "\n")

        w("## E5. Người dùng lạnh và người dùng quen\n")
        g = main_df.sort_values("ndcg@10", ascending=False)[["model", "ndcg@10_cold", "ndcg@10_warm", "recall@20_cold",
                                                             "recall@20_warm"]]
        w(md(g) + "\n")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["ndcg@10_cold"], 0.38, color=SERIES[0], label="lạnh (≤ 4 tương tác)")
        ax.bar(x + 0.2, t["ndcg@10_warm"], 0.38, color=SERIES[1], label="quen (≥ 5 tương tác)")
        ax.set_xticks(x, t.model, rotation=45, ha="right", fontsize=8)
        ax.set_title("NDCG@10 theo nhóm người dùng")
        ax.legend()
        w(f"![cold warm]({save(fig, FIG, 'e5_cold_warm.png')})\n")

    tune = read("tune_val")
    if tune is not None:
        w("## E2. Lọc cộng tác lân cận: ảnh hưởng của siêu tham số (validation)\n")
        knn = tune[tune.family.isin(["ItemKNN", "UserKNN", "EASE"])][["family", "params", "ndcg@10", "recall@20",
                                                                       "coverage@10", "fit_s"]]
        w(md(knn) + "\n")
        w("## E3. Tối ưu RMSE và tối ưu xếp hạng (validation)\n")
        mf = tune[tune.family.isin(["FunkSVD", "SVD++", "ALS", "BPR"])]
        mf = mf[["family", "params", "rmse", "ndcg@10", "recall@20", "fit_s"]]
        w(md(mf) + "\n")
        w("*FunkSVD với `factors=1, init_std=0` là mô hình chỉ có bias (μ + b_u + b_i).*\n")
        w("## E4. Ablation đặc trưng nội dung (validation)\n")
        cb = tune[tune.family == "Content"].copy()
        cb["cấu hình"] = cb.params.apply(lambda p: json.loads(p).get("name"))
        w(md(cb[["cấu hình", "ndcg@10", "recall@20", "ndcg@10_cold", "ndcg@10_warm", "coverage@10"]]) + "\n")
        tips = tune[tune.family == "ALS+tips"]
        if len(tips):
            w("### Ablation: dùng tip như tín hiệu ẩn cho ALS (D2)\n")
            w(md(tips[["model", "ndcg@10", "recall@20", "ndcg@10_cold", "ndcg@10_warm"]]) + "\n")
        base = tune[tune.family.isin(["Pop", "BayesRating", "GeoPop"])][["family", "params", "ndcg@10", "recall@20"]]
        w("### Baseline (validation)\n")
        w(md(base) + "\n")

    hyb = RESULTS / "hybrid_params.json"
    if hyb.exists():
        h = json.loads(hyb.read_text())
        w("## E7. Hybrid\n")
        w("Trọng số tối ưu trên validation (điểm z-score theo từng user):\n")
        wt = pd.DataFrame({"weighted": h["weighted"], "switching (lạnh)": h["switching_cold"],
                           "switching (quen)": h["switching_warm"]}).reset_index(names="nguồn")
        w(md(wt, ".2f") + "\n")
        abl = read("test_ltr_ablation")
        if abl is not None:
            w("Ablation LambdaMART (bỏ từng nguồn ứng viên, ranker huấn luyện lại trên validation):\n")
            w(md(abl) + "\n")
        imp = read("ltr_feature_importance")
        if imp is not None:
            imp.columns = ["đặc trưng", "gain"]
            imp["gain %"] = 100 * imp.gain / imp.gain.sum()
            w("Độ quan trọng đặc trưng của ranker (gain, 15 đặc trưng đầu):\n")
            w(md(imp.head(15)[["đặc trưng", "gain %"]], ".1f") + "\n")

    mmr = read("test_mmr_tradeoff")
    if mmr is not None:
        w("## E8. Độ chính xác và độ đa dạng (MMR)\n")
        w(md(mmr) + "\n")
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        ax.plot(mmr["ild_cats@10"], mmr["ndcg@10"], marker="o", color=SERIES[0], markersize=8)
        for _, r in mmr.iterrows():
            ax.annotate(f"λ={r['lambda']}", (r["ild_cats@10"], r["ndcg@10"]), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color=INK2)
        ax.set_xlabel("đa dạng trong danh sách (ILD theo loại món)")
        ax.set_ylabel("NDCG@10")
        ax.set_title(f"Đánh đổi MMR — {mmr.model.iloc[0]}")
        ax.grid(color=GRID)
        w(f"![mmr]({save(fig, FIG, 'e8_mmr.png')})\n")

    ses = read("test_sessions")
    if ses is not None:
        w("## E6. Gợi ý theo phiên (dự đoán quán tiếp theo trong phiên, tập test)\n")
        w(md(ses[["gap_days", "model", "hr@20", "mrr@20", "events", "train_sessions", "test_sessions"]]) + "\n")
        w("*Dòng “shuffled test order”: xáo trộn thứ tự quán trong mỗi phiên test. Nếu kết quả gần như không đổi "
          "thì thứ tự trong phiên mang rất ít tín hiệu (D6).*\n")

    cov = read("test_covid")
    if cov is not None:
        w("## E10. Dịch chuyển phân phối: giai đoạn COVID (03/2020 – 01/2022)\n")
        w(md(cov[["model", "ndcg@10", "recall@20", "ndcg@10_cold", "ndcg@10_warm", "coverage@10"]]) + "\n")

    (DOCS / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {DOCS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
