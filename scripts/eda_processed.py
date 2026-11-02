"""EDA of the ETL output: the four processed tables in ``data/processed/`` (built by ``recsys.data.etl``).

Companion of ``scripts/eda_philadelphia.py`` (which describes the ETL *input*). This one checks what the ETL
produced: key integrity, parsed attributes and hours (D7, D8), timestamps after the UTC -> local conversion,
the time periods of the split protocol (D4) and the leakage-free text features of ``item_context`` (D9).

Outputs: ``docs/eda/processed/stats.json`` and ``docs/eda/processed/EDA_PROCESSED.md``.

Usage: ``python -m scripts.eda_processed``  (or ``python scripts/eda_processed.py`` from the repo root)
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from recsys.config import CUTOFF, DOCS, LIKE_THRESHOLD, LOCAL_TZ, MIN_ITEM_TRAIN, TABLES, TEST_END  # noqa: E402
from recsys.data.parsing import DAYS, MINUTES_PER_DAY  # noqa: E402

OUT = DOCS / "eda" / "processed"
QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.99)

# D4: main (pre-COVID) protocol and the distribution-shift protocol
PERIODS = {
    "train (< 2019-01-01)": ("2000-01-01", "2019-01-01"),
    "val (2019-01 → 2019-06)": ("2019-01-01", "2019-07-01"),
    "test (2019-07 → 2019-12)": ("2019-07-01", "2020-01-01"),
    "gap (2020-01 → 2020-02)": ("2020-01-01", "2020-03-01"),
    "covid test (2020-03 → 2022-01)": ("2020-03-01", "2023-01-01"),
}
ID_COLS = {"business_id", "name", "address", "city", "state", "postal_code", "latitude", "longitude",
           "yelp_stars", "yelp_review_count", "is_open", "categories", "hours_json"}


def quantiles(s: pd.Series) -> dict:
    out = {f"p{int(q * 100)}": float(s.quantile(q)) for q in QUANTILES}
    out.update(mean=float(s.mean()), max=float(s.max()))
    return out


def restaurant_stats(rest: pd.DataFrame) -> dict:
    attr_cols = [c for c in rest.columns if c not in ID_COLS]
    bool_cols = [c for c in attr_cols if rest[c].dropna().map(type).eq(bool).all() and c != "price"]
    enum_cols = [c for c in attr_cols if c not in bool_cols and c != "price"]
    known = (rest[attr_cols].notna().mean() * 100).round(1)
    true_share = {c: round(100 * float(rest[c].dropna().astype(bool).mean()), 1) if rest[c].notna().any() else None
                  for c in bool_cols}

    hours = rest.hours_json.map(lambda h: json.loads(h) if isinstance(h, str) else None)
    day_status = Counter()
    overnight = intervals = 0
    for h in hours.dropna():
        for d in h:
            if d is None:
                day_status["unknown (0:0-0:0)"] += 1
            elif not d:
                day_status["closed"] += 1
            else:
                day_status["open"] += 1
                intervals += 1
                overnight += d[1] > MINUTES_PER_DAY
    open_by_day = {DAYS[i]: round(100 * float(hours.dropna().map(lambda h, i=i: bool(h[i])).mean()), 1)
                   for i in range(7)}
    cats = Counter(c for lst in rest.categories for c in lst)
    return {
        "restaurants": len(rest),
        "unique_business_id": bool(rest.business_id.is_unique),
        "open_now": int(rest.is_open.sum()),
        "states": rest.state.value_counts().to_dict(),
        "n_attribute_columns": len(attr_cols),
        "attribute_known_%": known.sort_values(ascending=False).to_dict(),
        "bool_true_share_of_known_%": true_share,
        "enum_values": {c: rest[c].value_counts(dropna=False).rename(str).to_dict() for c in enum_cols
                        if not c.startswith(("ambience_", "meal_", "parking_"))},
        "price": {str(k): int(v) for k, v in rest.price.value_counts(dropna=False).sort_index().items()},
        "attributes_known_per_restaurant": quantiles(rest[attr_cols].notna().sum(axis=1)),
        "restaurants_without_any_attribute": int((rest[attr_cols].notna().sum(axis=1) == 0).sum()),
        "has_hours_%": float(100 * hours.notna().mean()),
        "day_status": dict(day_status),
        "overnight_share_of_open_days_%": 100 * overnight / max(intervals, 1),
        "open_by_weekday_%": open_by_day,
        "n_categories": len(cats),
        "categories_per_restaurant": quantiles(rest.categories.map(len)),
        "restaurants_without_category": int((rest.categories.map(len) == 0).sum()),
        "top_categories": dict(cats.most_common(15)),
        "yelp_stars": {str(k): int(v) for k, v in rest.yelp_stars.value_counts().sort_index().items()},
    }


def interaction_stats(inter: pd.DataFrame, rest: pd.DataFrame, users: pd.DataFrame) -> dict:
    pairs = inter.groupby(["user_id", "business_id"]).size()
    per_user = inter.groupby("user_id").size()
    per_item = inter.groupby("business_id").size()
    periods = {}
    for name, (a, b) in PERIODS.items():
        p = inter[(inter.date >= a) & (inter.date < b)]
        periods[name] = {"reviews": len(p), "users": int(p.user_id.nunique()),
                         "restaurants": int(p.business_id.nunique()),
                         "like_%": 100 * float((p.stars >= LIKE_THRESHOLD).mean()) if len(p) else 0.0}
    train = inter[inter.date < pd.Timestamp(CUTOFF)].drop_duplicates(["user_id", "business_id"], keep="last")
    item_users = train.groupby("business_id").size()
    universe = item_users[item_users >= MIN_ITEM_TRAIN].index
    tr_u = train[train.business_id.isin(universe)].groupby("user_id").size()
    tgt = inter[(inter.date >= pd.Timestamp(CUTOFF)) & (inter.date < pd.Timestamp(TEST_END))]
    return {
        "reviews": len(inter),
        "unique_review_id": bool(inter.review_id.is_unique),
        "users": int(inter.user_id.nunique()), "restaurants": int(inter.business_id.nunique()),
        "user_id_not_in_users": int((~inter.user_id.isin(users.user_id)).sum()),
        "business_id_not_in_restaurants": int((~inter.business_id.isin(rest.business_id)).sum()),
        "users_without_review": int((~users.user_id.isin(inter.user_id)).sum()),
        "restaurants_without_review": int((~rest.business_id.isin(inter.business_id)).sum()),
        "nulls": {c: int(v) for c, v in inter.isna().sum().items()},
        "date_min": str(inter.date.min()), "date_max": str(inter.date.max()),
        "distinct_pairs": len(pairs), "dup_pairs": int((pairs > 1).sum()),
        "dup_pairs_%": 100 * float((pairs > 1).mean()),
        "density_%": 100 * len(pairs) / (per_user.size * per_item.size),
        "reviews_per_user": quantiles(per_user), "reviews_per_restaurant": quantiles(per_item),
        "users_with_1_review_%": 100 * float((per_user == 1).mean()),
        "stars": {int(k): int(v) for k, v in inter.stars.value_counts().sort_index().items()},
        "like_%": 100 * float((inter.stars >= LIKE_THRESHOLD).mean()),
        "reviews_per_year": {int(k): int(v) for k, v in inter.date.dt.year.value_counts().sort_index().items()},
        "reviews_by_local_hour": {int(k): int(v) for k, v in inter.date.dt.hour.value_counts().sort_index().items()},
        "reviews_by_weekday": {DAYS[k]: int(v) for k, v in inter.date.dt.weekday.value_counts().sort_index().items()},
        "periods": periods,
        "cutoff_fit_pairs": len(train),
        "cutoff_item_universe": len(universe),
        "cutoff_fit_users": int(tr_u.size),
        "cutoff_cold_users_%": 100 * float((tr_u <= 4).mean()),
        "cutoff_target_reviews": len(tgt),
        "cutoff_target_items_in_universe_%": 100 * float(tgt.business_id.isin(universe).mean()),
        "cutoff_target_users_seen_%": 100 * float(tgt.user_id.isin(tr_u.index).mean()),
    }


def user_stats(users: pd.DataFrame) -> dict:
    return {
        "users": len(users), "unique_user_id": bool(users.user_id.is_unique),
        "missing_name": int(users.name.isna().sum()),
        "yelping_since_min": str(users.yelping_since.min()), "yelping_since_max": str(users.yelping_since.max()),
        "join_year": {int(k): int(v) for k, v in users.yelping_since.dt.year.value_counts().sort_index().items()},
    }


def context_stats(ctx: pd.DataFrame, inter: pd.DataFrame) -> dict:
    before = inter[inter.date < pd.Timestamp(CUTOFF)].groupby("business_id")
    check = ctx.set_index("business_id").join(before.size().rename("n_inter"), how="left").fillna({"n_inter": 0})
    rlen, tlen = ctx.review_doc.str.len(), ctx.tip_doc.str.len()
    return {
        "restaurants": len(ctx),
        "with_review_text_%": 100 * float((ctx.n_reviews > 0).mean()),
        "with_tip_text_%": 100 * float((ctx.n_tips > 0).mean()),
        "without_any_text": int(((ctx.n_reviews == 0) & (ctx.n_tips == 0)).sum()),
        "n_reviews": quantiles(ctx.n_reviews), "n_tips": quantiles(ctx.n_tips),
        "avg_review_stars": quantiles(ctx.avg_review_stars.dropna()),
        "review_doc_chars": quantiles(rlen[rlen > 0]), "tip_doc_chars": quantiles(tlen[tlen > 0]),
        "snippets_per_restaurant": {int(k): int(v)
                                    for k, v in ctx.snippets.map(len).value_counts().sort_index().items()},
        "n_reviews_minus_interactions_before_cutoff": int((check.n_reviews - check.n_inter).sum()),
        "restaurants_n_reviews_mismatch": int((check.n_reviews != check.n_inter).sum()),
    }


def fmt(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}" if isinstance(x, float) else f"{x:,}"


def q3(q: dict, d: int = 1) -> str:
    return f"trung vị {fmt(q['p50'], d)}, p90 {fmt(q['p90'], d)}, max {fmt(q['max'], d)}"


def report(s: dict) -> str:
    r, i, u, c = s["restaurants"], s["interactions"], s["users"], s["item_context"]
    peak = max(i["reviews_by_local_hour"], key=i["reviews_by_local_hour"].get)
    bool_rows = [f"| `{k}` | {r['attribute_known_%'][k]:.1f} | {v:.1f} |"
                 for k, v in r["bool_true_share_of_known_%"].items() if v is not None]
    lines = [
        "# EDA — đầu ra của ETL (`data/processed/`)",
        "",
        "> Sinh tự động bởi `scripts/eda_processed.py` từ 4 bảng do `python -m recsys.data.etl` tạo ra. "
        "Bổ sung cho [EDA_PHILADELPHIA.md](../philadelphia/EDA_PHILADELPHIA.md) (đầu vào của ETL): ở đây kiểm tra "
        f"kết quả sau khi parse attributes/hours, đổi giờ UTC → `{LOCAL_TZ}` và cắt văn bản theo `CUTOFF = {CUTOFF}`.",
        "",
        "## 1. Quy mô và toàn vẹn khoá",
        "",
        "| bảng | số dòng | khoá duy nhất |", "|:--|--:|:--:|",
        f"| `restaurants` | {fmt(r['restaurants'])} | {'✅' if r['unique_business_id'] else '❌'} |",
        f"| `users` | {fmt(u['users'])} | {'✅' if u['unique_user_id'] else '❌'} |",
        f"| `interactions` | {fmt(i['reviews'])} | {'✅' if i['unique_review_id'] else '❌'} |",
        f"| `item_context` | {fmt(c['restaurants'])} | — |",
        "",
        f"- `interactions.user_id` không có trong `users`: {i['user_id_not_in_users']}; "
        f"`business_id` không có trong `restaurants`: {i['business_id_not_in_restaurants']}.",
        f"- User không có review nào: {i['users_without_review']}; quán không có review nào: "
        f"{i['restaurants_without_review']}.",
        f"- Giá trị null trong `interactions`: {sum(i['nulls'].values())}. User thiếu tên: {u['missing_name']}.",
        "",
        "## 2. Nhà hàng sau khi parse (D7, D8)",
        "",
        f"- {fmt(r['open_now'])} quán còn mở. Bang: {', '.join(f'{k} {v:,}' for k, v in r['states'].items())}.",
        f"- {r['n_attribute_columns']} cột thuộc tính đã chuẩn hoá. Số thuộc tính biết giá trị mỗi quán: "
        f"{q3(r['attributes_known_per_restaurant'], 0)}; {r['restaurants_without_any_attribute']} quán không có "
        "thuộc tính nào.",
        f"- Giá (`price`): {', '.join(f'{k}: {v:,}' for k, v in r['price'].items())} (`nan` = không rõ).",
        "",
        "### Thuộc tính boolean: tỉ lệ biết giá trị và tỉ lệ True (trong số đã biết)",
        "",
        "| cột | biết giá trị % | True % |", "|:--|--:|--:|",
        *bool_rows,
        "",
        "### Thuộc tính enum",
        "",
        *[f"- `{k}`: {', '.join(f'{a} {b:,}' for a, b in v.items())}" for k, v in r["enum_values"].items()],
        "",
        "### Giờ mở cửa",
        "",
        f"- {fmt(r['has_hours_%'])}% quán có `hours`. Trạng thái theo (quán, ngày): "
        f"{', '.join(f'{k} {v:,}' for k, v in r['day_status'].items())}.",
        f"- {fmt(r['overnight_share_of_open_days_%'])}% ngày mở cửa là ca qua đêm (đóng sau 0h).",
        "- Tỉ lệ quán (có `hours`) mở theo thứ: "
        + ", ".join(f"{k[:3]} {v}%" for k, v in r["open_by_weekday_%"].items()) + ".",
        "",
        "### Category",
        "",
        f"- {r['n_categories']} loại (đã bỏ `Restaurants`, `Food`); mỗi quán {q3(r['categories_per_restaurant'], 0)}; "
        f"{r['restaurants_without_category']} quán không còn category nào.",
        f"- Phổ biến nhất: {', '.join(f'{k} ({v:,})' for k, v in list(r['top_categories'].items())[:10])}.",
        "",
        "## 3. Tương tác (review)",
        "",
        f"- {i['date_min'][:10]} → {i['date_max'][:10]} (giờ địa phương). {fmt(i['users'])} user × "
        f"{fmt(i['restaurants'])} quán, mật độ {i['density_%']:.4f}%.",
        f"- Review/user: {q3(i['reviews_per_user'])}; {fmt(i['users_with_1_review_%'])}% user chỉ có 1 review.",
        f"- Review/quán: {q3(i['reviews_per_restaurant'])}.",
        f"- Cặp (user, quán) lặp: {fmt(i['dup_pairs'])} ({i['dup_pairs_%']:.2f}%), được gộp ở bước chia tập.",
        f"- Sao: {', '.join(f'{k}★ {v:,}' for k, v in i['stars'].items())}; relevant (≥ {LIKE_THRESHOLD}★) "
        f"{fmt(i['like_%'])}%.",
        f"- Giờ địa phương có nhiều review nhất: {peak}h. Theo thứ: "
        + ", ".join(f"{k[:3]} {v:,}" for k, v in i["reviews_by_weekday"].items()) + ".",
        "",
        "| giờ (local) | review |", "|--:|--:|",
        *[f"| {k} | {fmt(v)} |" for k, v in i["reviews_by_local_hour"].items()],
        "",
        "## 4. Các giai đoạn của giao thức đánh giá (D4)",
        "",
        "| giai đoạn | review | user | quán | ≥ 4★ % |", "|:--|--:|--:|--:|--:|",
        *[f"| {k} | {fmt(v['reviews'])} | {fmt(v['users'])} | {fmt(v['restaurants'])} | {v['like_%']:.1f} |"
          for k, v in i["periods"].items()],
        "",
        f"Với mốc `CUTOFF = {CUTOFF}` (model trên web và lần fit cho test):",
        f"- {fmt(i['cutoff_fit_pairs'])} cặp fit sau khi gộp; không gian item (≥ {MIN_ITEM_TRAIN} user) = "
        f"{fmt(i['cutoff_item_universe'])} quán; {fmt(i['cutoff_fit_users'])} user, trong đó "
        f"{fmt(i['cutoff_cold_users_%'])}% là user lạnh (≤ 4 tương tác).",
        f"- Target {CUTOFF} → {TEST_END}: {fmt(i['cutoff_target_reviews'])} review; "
        f"{fmt(i['cutoff_target_items_in_universe_%'])}% thuộc không gian item, "
        f"{fmt(i['cutoff_target_users_seen_%'])}% đến từ user đã có trong tập fit.",
        "",
        "## 5. Người dùng",
        "",
        f"- `yelping_since`: {u['yelping_since_min'][:10]} → {u['yelping_since_max'][:10]}.",
        "- Năm tham gia: " + ", ".join(f"{k} {v:,}" for k, v in u["join_year"].items()) + ".",
        "",
        f"## 6. Ngữ cảnh văn bản của quán (`item_context`, chỉ văn bản trước {CUTOFF}, D9)",
        "",
        f"- {fmt(c['with_review_text_%'])}% quán có review, {fmt(c['with_tip_text_%'])}% có tip; "
        f"{fmt(c['without_any_text'])} quán không có văn bản nào (chỉ dựa được vào thuộc tính/category).",
        f"- Số review/quán: {q3(c['n_reviews'], 0)}. Số tip/quán: {q3(c['n_tips'], 0)}.",
        f"- Độ dài `review_doc` (ký tự, quán có văn bản): {q3(c['review_doc_chars'], 0)}. "
        f"`tip_doc`: {q3(c['tip_doc_chars'], 0)}.",
        f"- Sao trung bình theo quán: {q3(c['avg_review_stars'], 2)}.",
        "- Số snippet mỗi quán: " + ", ".join(f"{k}: {v:,}" for k, v in c["snippets_per_restaurant"].items()) + ".",
        f"- Đối chiếu với `interactions`: tổng `n_reviews` lệch {c['n_reviews_minus_interactions_before_cutoff']} so "
        f"với số review trước mốc ({c['restaurants_n_reviews_mismatch']} quán lệch)"
        + (". Phần lệch là review của user không có trong `user.json` (D11): vẫn được dùng làm văn bản nhưng "
           "không thành tương tác." if c["restaurants_n_reviews_mismatch"] else " → hai bảng nhất quán."),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rest = pd.read_parquet(TABLES["restaurants"])
    users = pd.read_parquet(TABLES["users"])
    inter = pd.read_parquet(TABLES["interactions"])
    ctx = pd.read_parquet(TABLES["item_context"])
    stats = {
        "restaurants": restaurant_stats(rest),
        "users": user_stats(users),
        "interactions": interaction_stats(inter, rest, users),
        "item_context": context_stats(ctx, inter),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (OUT / "EDA_PROCESSED.md").write_text(report(stats), encoding="utf-8")
    print(f"-> {OUT}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
