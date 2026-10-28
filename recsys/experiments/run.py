"""Offline evaluation of the history-based recommenders and the report ``docs/RESULTS.md``.

Protocol (D4): fit on every interaction before ``CUTOFF``, rank the whole universe for each user and
compare with the restaurants they reviewed >= 4 stars in ``[CUTOFF, TEST_END)``. The knowledge-based
recommender is not evaluated here: it answers explicit requirements, not a user's history.

Usage: ``python -m recsys.experiments.run``
"""

from __future__ import annotations

import json
import time

import pandas as pd

from recsys.config import CUTOFF, DOCS, RESULTS, TEST_END
from recsys.data.dataset import make_split
from recsys.eval.protocol import Evaluator
from recsys.models.content import ContentBased, ContentIndex
from recsys.models.knn import ItemKNN
from recsys.models.mf import ALS

# hyper-parameters chosen on a validation period (fit < 2019-01-01, target 2019-01..06)
PARAMS = {
    "ItemKNN": {"k": 200, "shrink": 10, "similarity": "cosine"},
    "ALS": {"factors": 256, "alpha": 20, "reg": 0.05},
    # review/tip text alone beats adding categories and attributes (NDCG@10 0.0065 vs 0.0046 on 4k test users)
    "Content": {"weights": {"text": 1.0}},
}
ALGORITHMS = {"ItemKNN": "Lọc cộng tác cơ bản (Item-kNN)", "ALS": "Lọc cộng tác nâng cao (ALS)",
              "Content": "Dựa trên nội dung"}
COLUMNS = ["model", "ndcg@10", "recall@10", "recall@20", "hr@10", "map@10", "ndcg@10_cold", "ndcg@10_warm",
           "coverage@10", "novelty@10", "ild@10", "seconds"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(name: str, content: ContentIndex | None = None):
    p = PARAMS[name]
    if name == "Content":
        return ContentBased(content, weights=p["weights"])
    return {"ItemKNN": ItemKNN, "ALS": ALS}[name](**p)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    split = make_split()
    content = ContentIndex()
    cats = content.blocks["cats"][content.pos.get_indexer(split.items)].toarray()
    ev = Evaluator(split, item_vecs=cats)
    summary = ev.summary()
    log(f"split {split.X.shape}, eval {summary}")
    rows = []
    for name in PARAMS:
        t0 = time.time()
        m = build(name, content).fit(split)
        fit_s = time.time() - t0
        r, _ = ev.evaluate(m, name)
        r["fit_s"] = fit_s
        rows.append(r)
        log(f"{name}: ndcg@10={r['ndcg@10']:.4f} recall@20={r['recall@20']:.4f} (fit {fit_s:.0f}s)")
    df = pd.DataFrame(rows).sort_values("ndcg@10", ascending=False)
    df.to_csv(RESULTS / "test_main.csv", index=False)
    (RESULTS / "params.json").write_text(json.dumps(PARAMS, indent=2))
    write_report(df, summary)


def write_report(df: pd.DataFrame, summary: dict) -> None:
    table = df[COLUMNS].assign(model=df.model.map(ALGORITHMS)).to_markdown(index=False, floatfmt=".4f")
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

Siêu tham số:

{params}
""", encoding="utf-8")
    log(f"report written to {DOCS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
