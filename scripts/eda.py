"""Phase 0 exploratory data analysis of the Yelp Open Dataset.

Stage 1 loads the raw NDJSON files once into ``data/interim/yelp.duckdb``
(review/tip text is replaced by its length to keep the database small).
Stage 2 answers the questions that decide the method: which metro area to use,
how sparse the data is, what the attributes/hours really look like, whether
review sequences can serve as sessions, and which fields leak future information.

Outputs: ``docs/eda/EDA_REPORT.md``, ``docs/eda/figures/*.png``, ``docs/eda/stats.json``.

Usage:
    .venv/Scripts/python scripts/eda.py            # build DB if missing, then analyse
    .venv/Scripts/python scripts/eda.py --rebuild  # force reload of the raw JSON
"""


from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recsys.config import RAW  # noqa: E402
from recsys.data.raw_db import assign_metros, connect, kcore, raw  # noqa: E402
from recsys.viz import GRID, INK2, SERIES, style  # noqa: E402
from recsys.viz import save as _save  # noqa: E402

OUT = ROOT / "docs" / "eda"
FIG = OUT / "figures"


def save(fig, name: str) -> str:
    return _save(fig, FIG, name)


def q(con, sql: str) -> pd.DataFrame:
    return con.sql(sql).df()


def md(df: pd.DataFrame, floatfmt: str = ",.4g", index: bool = False) -> str:
    return df.to_markdown(index=index, floatfmt=floatfmt, intfmt=",")


def density_row(df: pd.DataFrame, label: str) -> dict:
    nu, ni, n = df.user_id.nunique(), df.business_id.nunique(), len(df)
    return {"lọc": label, "users": nu, "items": ni, "interactions": n,
            "density_%": 100 * n / (nu * ni) if nu and ni else 0,
            "tb/user": n / nu if nu else 0, "tb/item": n / ni if ni else 0}


# --------------------------------------------------------------------------- stage 2: analyse


def analyse(con) -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    S: dict = {}
    R: list[str] = []
    w = R.append

    w("# Báo cáo EDA — Yelp Open Dataset (Pha 0)\n")
    w("> Sinh tự động bởi `scripts/eda.py`. Mọi con số dưới đây được tính trực tiếp từ dữ liệu thô "
      "trong `data/raw/`; không dùng số liệu giới thiệu của Yelp.\n")

    # ---- 1. overview
    w("## 1. Tổng quan các file\n")
    sizes = {p.name: p.stat().st_size / 1e9 for p in RAW.glob("*.json")}
    ov = q(con, """
        SELECT 'business' t, count(*) n, count(DISTINCT business_id) ids,
               NULL::TIMESTAMP dmin, NULL::TIMESTAMP dmax FROM business
        UNION ALL SELECT 'review', count(*), count(DISTINCT review_id), min(date), max(date) FROM review
        UNION ALL SELECT 'user', count(*), count(DISTINCT user_id), min(yelping_since), max(yelping_since) FROM users
        UNION ALL SELECT 'tip', count(*), NULL, min(date), max(date) FROM tip
        UNION ALL SELECT 'checkin (đã tách timestamp)', count(*), count(DISTINCT business_id), min(ts), max(ts)
                  FROM checkin
    """)
    ov.columns = ["bảng", "số dòng", "số ID khác nhau", "ngày nhỏ nhất", "ngày lớn nhất"]
    w(md(ov) + "\n")
    w("Kích thước file JSON (GB): " + ", ".join(f"`{k}` {v:.2f}" for k, v in sorted(sizes.items())) + "\n")
    integ = q(con, """
        SELECT
          (SELECT count(*) FROM review r ANTI JOIN business b USING (business_id)) AS review_no_business,
          (SELECT count(*) FROM review r ANTI JOIN users u USING (user_id))       AS review_no_user,
          (SELECT count(*) FROM tip t ANTI JOIN users u USING (user_id))          AS tip_no_user,
          (SELECT count(*) FROM review WHERE stars NOT BETWEEN 1 AND 5)           AS bad_stars
    """).iloc[0].to_dict()
    S["integrity"] = {k: int(v) for k, v in integ.items()}
    w(f"Toàn vẹn tham chiếu: review không có business = {integ['review_no_business']:,}; "
      f"review không có user = {integ['review_no_user']:,}; tip không có user = {integ['tip_no_user']:,}; "
      f"review có sao ngoài [1,5] = {integ['bad_stars']:,}.\n")

    # ---- 2. restaurants & metros
    w("## 2. Nhà hàng và vùng đô thị\n")
    metros = assign_metros(con)
    con.register("metros_df", metros)
    con.sql("CREATE OR REPLACE TEMP TABLE metro AS SELECT * FROM metros_df")
    con.sql("""
        CREATE OR REPLACE TEMP TABLE resto AS
        SELECT b.*, m.metro FROM business b JOIN metro m USING (business_id)
        WHERE list_contains(b.cat_list, 'Restaurants')
    """)
    n_biz, n_rest = con.sql("SELECT (SELECT count(*) FROM business), (SELECT count(*) FROM resto)").fetchone()
    S["n_business"], S["n_restaurants"] = n_biz, n_rest
    w(f"Doanh nghiệp có category `Restaurants`: **{n_rest:,} / {n_biz:,}** ({100 * n_rest / n_biz:.1f}%). "
      "Vùng đô thị được xác định bằng dữ liệu: gom các ô lưới 0,5° có ≥ 50 doanh nghiệp liền kề nhau, "
      "đặt tên theo (city, state) phổ biến nhất.\n")
    states = q(con, "SELECT metro, string_agg(DISTINCT state, ',' ORDER BY state) states, count(*) n "
                    "FROM resto GROUP BY metro ORDER BY n DESC")
    con.sql("""
        CREATE OR REPLACE TEMP TABLE rr AS
        SELECT r.user_id, r.business_id, r.stars, r.date, r.text_len, x.metro
        FROM review r JOIN resto x USING (business_id)
    """)
    per_metro = q(con, """
        SELECT x.metro, count(DISTINCT x.business_id) restaurants,
               sum(x.is_open) open_now,
               (SELECT count(*) FROM rr WHERE rr.metro = x.metro) reviews,
               (SELECT count(DISTINCT user_id) FROM rr WHERE rr.metro = x.metro) users
        FROM resto x GROUP BY x.metro ORDER BY reviews DESC
    """)
    rows = []
    for metro in per_metro.metro:
        if metro == "(rải rác)":
            continue
        pairs = q(con, f"""SELECT user_id, business_id FROM rr WHERE metro = '{metro.replace("'", "''")}'
                           GROUP BY ALL""")
        k = kcore(pairs, 5, 10)
        rows.append({"metro": metro, "kcore_users": k.user_id.nunique(), "kcore_items": k.business_id.nunique(),
                     "kcore_inter": len(k)})
    per_metro = per_metro.merge(pd.DataFrame(rows), on="metro", how="left").merge(states[["metro", "states"]])
    per_metro["density_%"] = 100 * per_metro.reviews / (per_metro.users * per_metro.restaurants)
    w(md(per_metro[["metro", "states", "restaurants", "open_now", "reviews", "users", "density_%",
                    "kcore_users", "kcore_items", "kcore_inter"]]) + "\n")
    w("*`kcore_*`: kích thước sau lọc lặp (user ≥ 5, nhà hàng ≥ 10 tương tác, mỗi cặp user–quán tính 1 lần).*\n")
    cand = per_metro.dropna(subset=["kcore_inter"]).sort_values("kcore_inter", ascending=False).iloc[0].metro
    S["candidate_metro"] = cand
    S["per_metro"] = per_metro.to_dict(orient="records")
    w(f"**Vùng ứng viên (k-core lớn nhất): {cand}.** Các mục 3–9 phân tích sâu vùng này.\n")
    cq = cand.replace("'", "''")

    # reviews per year, top metros
    top = per_metro.metro[per_metro.metro != "(rải rác)"].head(5).tolist()
    yr = q(con, "SELECT metro, year(date) y, count(*) n FROM rr GROUP BY ALL")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, m in enumerate(top):
        d = yr[yr.metro == m].sort_values("y")
        ax.plot(d.y, d.n / 1e3, color=SERIES[i], label=m, linewidth=2 if m == cand else 1.4)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Số review nhà hàng theo năm, 5 vùng lớn nhất (2022 chỉ có tháng 1)")
    ax.set_ylabel("nghìn review")
    ax.legend(fontsize=8, ncol=2)
    w(f"![reviews per year]({save(fig, 'reviews_per_year.png')})\n")

    # ---- 3. sparsity & distributions in candidate
    w(f"## 3. Độ thưa và phân bố tương tác — {cand}\n")
    inter = q(con, f"SELECT user_id, business_id, stars, date FROM rr WHERE metro = '{cq}'")
    dup = inter.groupby(["user_id", "business_id"]).size()
    S["dup_pairs"] = int((dup > 1).sum())
    w(f"Review: {len(inter):,}; cặp (user, quán) khác nhau: {len(dup):,}; "
      f"cặp có > 1 review: **{(dup > 1).sum():,}** ({100 * (dup > 1).mean():.2f}%) → khi xây interactions "
      "cần gộp (đề xuất giữ review mới nhất).\n")
    pairs = inter.sort_values("date").drop_duplicates(["user_id", "business_id"], keep="last")
    dens = [density_row(pairs, "không lọc")]
    for u, i in [(2, 2), (3, 5), (5, 5), (5, 10), (10, 10), (10, 20)]:
        dens.append(density_row(kcore(pairs, u, i), f"k-core user≥{u}, item≥{i}"))
    S["kcore_table"] = dens
    w(md(pd.DataFrame(dens), floatfmt=",.3f") + "\n")

    uq = pairs.groupby("user_id").size()
    iq = pairs.groupby("business_id").size()
    qs = [0.25, 0.5, 0.75, 0.9, 0.99]
    deg = pd.DataFrame({"phân vị": [f"p{int(x * 100)}" for x in qs] + ["max", "mean"],
                        "review/user": list(uq.quantile(qs)) + [uq.max(), uq.mean()],
                        "review/quán": list(iq.quantile(qs)) + [iq.max(), iq.mean()]})
    w(md(deg, floatfmt=",.1f") + "\n")
    share1 = (uq == 1).mean()
    S["share_users_1_review"] = float(share1)
    w(f"Tỷ lệ user chỉ có **1** review nhà hàng trong vùng: **{100 * share1:.1f}%**; "
      f"≥ 5 review: {100 * (uq >= 5).mean():.1f}%.\n")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (s, lab) in enumerate([(uq, "user"), (iq, "nhà hàng")]):
        v = np.sort(s.values)
        ccdf = 1 - np.arange(len(v)) / len(v)
        ax.loglog(v, ccdf, color=SERIES[i], label=lab)
    ax.set_title("Phân bố bậc (CCDF, log-log): P(số tương tác ≥ x)")
    ax.set_xlabel("số tương tác")
    ax.legend()
    w(f"![degree ccdf]({save(fig, 'degree_ccdf.png')})\n")

    sd = pairs.stars.value_counts(normalize=True).sort_index()
    S["star_dist"] = {int(k): float(v) for k, v in sd.items()}
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(sd.index, 100 * sd.values, color=SERIES[0], width=0.6)
    for x, y in zip(sd.index, sd.values, strict=True):
        ax.text(x, 100 * y + 0.8, f"{100 * y:.0f}%", ha="center", fontsize=8, color=INK2)
    ax.set_title("Phân bố số sao (cặp user–quán đã gộp)")
    ax.set_ylabel("% tương tác")
    w(f"![stars]({save(fig, 'stars.png')})\n")
    w(f"Tỷ lệ stars ≥ 4: **{100 * (pairs.stars >= 4).mean():.1f}%** → nhãn `liked = stars ≥ 4` "
      "rất lệch dương; phản hồi âm (1–2★) chỉ chiếm "
      f"{100 * (pairs.stars <= 2).mean():.1f}%.\n")

    # ---- 4. temporal split
    w("## 4. Thời gian và đề xuất chia tập\n")
    pk = kcore(pairs, 5, 10).copy()
    t1, t2 = pk.date.quantile(0.8), pk.date.quantile(0.9)
    pk["split"] = np.where(pk.date < t1, "train", np.where(pk.date < t2, "val", "test"))
    tr_users = set(pk[pk.split == "train"].user_id)
    tr_items = set(pk[pk.split == "train"].business_id)
    tr_cnt = pk[pk.split == "train"].groupby("user_id").size()
    sp = []
    for s in ["train", "val", "test"]:
        d = pk[pk.split == s]
        users = d.user_id.unique()
        sp.append({"tập": s, "từ": d.date.min().date(), "đến": d.date.max().date(), "interactions": len(d),
                   "users": len(users), "% user có trong train": 100 * np.isin(users, list(tr_users)).mean(),
                   "% user có ≥5 tương tác train": 100 * (tr_cnt.reindex(users).fillna(0) >= 5).mean(),
                   "% item có trong train": 100 * d.business_id.isin(tr_items).mean()})
    S["split_proposal"] = {"t1": str(t1), "t2": str(t2), "table": sp}
    w("Chia theo thời gian toàn cục trên k-core (5, 10) tại phân vị 80% / 90% của ngày review:\n")
    w(md(pd.DataFrame(sp), floatfmt=",.1f") + "\n")
    w("*Lưu ý: k-core ở đây tính trên toàn bộ thời gian chỉ để ước lượng; pipeline thật sẽ lọc trên train.*\n")

    # ---- 5. sessions
    w("## 5. Chuỗi review — có dùng làm “phiên” được không?\n")
    seq = pairs.sort_values(["user_id", "date"])
    gaps = seq.groupby("user_id").date.diff().dropna().dt.total_seconds() / 86400
    gq = gaps.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    S["gap_days_quantiles"] = {str(k): float(v) for k, v in gq.items()}
    w("Khoảng cách (ngày) giữa hai review nhà hàng liên tiếp của cùng user: " +
      ", ".join(f"p{int(k * 100)} = {v:.1f}" for k, v in gq.items()) + ".\n")
    sess = []
    for thr in [1 / 24 * 6, 1, 3, 7, 30, 90]:
        sid = (seq.groupby("user_id").date.diff().dt.total_seconds().fillna(np.inf) / 86400 > thr).cumsum()
        ln = seq.groupby(sid).size()
        sess.append({"ngưỡng (ngày)": round(thr, 2), "số phiên": len(ln), "phiên ≥ 2 item": int((ln >= 2).sum()),
                     "item trong phiên ≥2 (%)": 100 * ln[ln >= 2].sum() / len(seq),
                     "độ dài TB phiên ≥2": ln[ln >= 2].mean()})
    S["sessions"] = sess
    w(md(pd.DataFrame(sess), floatfmt=",.2f") + "\n")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    v = np.sort(gaps.clip(lower=1e-3).values)
    ax.semilogx(v, np.arange(1, len(v) + 1) / len(v), color=SERIES[0])
    for d, lab in [(1, "1 ngày"), (7, "1 tuần"), (30, "1 tháng"), (365, "1 năm")]:
        ax.axvline(d, color=GRID, linewidth=1)
        ax.text(d, 0.02, lab, fontsize=8, color=INK2, rotation=90, va="bottom", ha="right")
    ax.set_title("CDF khoảng cách giữa hai review liên tiếp của một user")
    ax.set_xlabel("ngày (log)")
    ax.set_ylabel("tỷ lệ tích luỹ")
    w(f"![gaps]({save(fig, 'review_gaps_cdf.png')})\n")

    # ---- 6. leakage
    w("## 6. Kiểm tra rò rỉ dữ liệu (snapshot fields)\n")
    lk = q(con, f"""
        SELECT x.business_id, x.stars AS biz_stars, x.review_count AS biz_rc,
               avg(r.stars) AS mean_stars, count(r.stars) AS n_rev
        FROM resto x LEFT JOIN review r USING (business_id)
        WHERE x.metro = '{cq}' GROUP BY ALL
    """)
    uk = q(con, """
        SELECT u.review_count AS user_rc, u.average_stars, c.n, c.mean_stars
        FROM users u JOIN (SELECT user_id, count(*) n, avg(stars) mean_stars FROM review GROUP BY 1) c
        USING (user_id)
    """)
    leak = {
        "corr(business.stars, mean review stars)": lk.biz_stars.corr(lk.mean_stars),
        "|business.stars − mean| trung bình": (lk.biz_stars - lk.mean_stars).abs().mean(),
        "business.review_count / số review thực có (trung vị)": (lk.biz_rc / lk.n_rev).median(),
        "user.review_count / số review thực có (trung vị)": (uk.user_rc / uk.n).median(),
        "corr(user.average_stars, mean review stars)": uk.average_stars.corr(uk.mean_stars),
    }
    S["leakage"] = {k: float(v) for k, v in leak.items()}
    w(md(pd.DataFrame({"chỉ số": leak.keys(), "giá trị": leak.values()}), floatfmt=",.3f") + "\n")
    w("Các trường này là ảnh chụp tại thời điểm cuối, chứa thông tin của cả giai đoạn test (và của "
      "review không có trong bộ dữ liệu) → **không được dùng làm đặc trưng** trong đánh giá theo thời gian; "
      "phải tính lại từ phần train.\n")

    # ---- 7. attributes, hours, categories
    w(f"## 7. Thuộc tính, giờ mở cửa, loại món — {cand}\n")
    rest = q(con, f"SELECT * FROM resto WHERE metro = '{cq}'")
    S["candidate_restaurants"] = len(rest)
    S["candidate_open_share"] = float(rest.is_open.mean())
    w(f"Nhà hàng: {len(rest):,}, trong đó `is_open = 1`: {100 * rest.is_open.mean():.1f}%.\n")
    attrs = pd.json_normalize(rest.attributes.apply(lambda a: a if isinstance(a, dict) else {}))
    cov = []
    for col in attrs.columns:
        s = attrs[col]
        present = s.notna() & (s != "None")
        top_vals = s[present].value_counts().head(4)
        cov.append({"thuộc tính": col, "% có giá trị": 100 * present.mean(),
                    "% chuỗi 'None'": 100 * (s == "None").mean(),
                    "giá trị phổ biến (thô)": "; ".join(f"`{str(k)[:60]}` ({v})" for k, v in top_vals.items())})
    cov = pd.DataFrame(cov).sort_values("% có giá trị", ascending=False)
    S["attribute_coverage"] = cov[["thuộc tính", "% có giá trị"]].to_dict(orient="records")
    w(md(cov, floatfmt=",.1f") + "\n")
    fmt_examples = Counter()
    for v in attrs.stack().dropna().astype(str):
        if v.startswith("u'"):
            fmt_examples["chuỗi unicode Python u'...'"] += 1
        elif v.startswith("'"):
            fmt_examples["chuỗi có dấu nháy '...'"] += 1
        elif v.startswith("{"):
            fmt_examples["dict Python {...}"] += 1
        elif v in ("True", "False"):
            fmt_examples["boolean dạng chuỗi"] += 1
        elif v == "None":
            fmt_examples["chuỗi 'None'"] += 1
        elif re.fullmatch(r"\d+", v):
            fmt_examples["số dạng chuỗi"] += 1
        else:
            fmt_examples["khác"] += 1
    S["attribute_formats"] = dict(fmt_examples)
    w("Định dạng giá trị attributes (đếm trên mọi ô khác null): " +
      ", ".join(f"{k}: {v:,}" for k, v in fmt_examples.most_common()) +
      " → cần parser riêng (`ast.literal_eval` + chuẩn hoá `u'..'`, `'none'`).\n")

    hours = pd.json_normalize(rest.hours.apply(lambda h: h if isinstance(h, dict) else {}))
    has_hours = rest.hours.notna().mean()
    pat = re.compile(r"^(\d{1,2}):(\d{1,2})-(\d{1,2}):(\d{1,2})$")
    flat = hours.stack().dropna().astype(str)
    parsed = flat.str.extract(pat).astype(float)
    start = parsed[0] * 60 + parsed[1]
    end = parsed[2] * 60 + parsed[3]
    hrs = {"% nhà hàng có hours": 100 * has_hours,
           "số ô ngày có giá trị": len(flat),
           "% ô đúng mẫu H:M-H:M": 100 * parsed[0].notna().mean(),
           "% ô '0:0-0:0'": 100 * (flat == "0:0-0:0").mean(),
           "% ô qua đêm (end < start, khác 0:0)": 100 * ((end < start) & (end != 0)).mean(),
           "% ô kết thúc lúc 0:0 (nửa đêm)": 100 * ((end == 0) & (start != 0)).mean()}
    S["hours"] = hrs
    w("Giờ mở cửa: " + "; ".join(f"{k} = {v:,.1f}" for k, v in hrs.items()) + ". Ví dụ: " +
      ", ".join(f"`{x}`" for x in flat.drop_duplicates().head(6)) + ".\n")

    cats = Counter(c for lst in rest.cat_list.dropna() for c in lst if c not in ("Restaurants", "Food"))
    ncat = rest.cat_list.dropna().apply(len)
    S["n_categories"] = len(cats)
    w(f"Số category khác nhau (trừ Restaurants/Food): {len(cats):,}; số category mỗi quán: trung vị "
      f"{ncat.median():.0f}, p90 {ncat.quantile(0.9):.0f}.\n")
    tc = pd.DataFrame(cats.most_common(25), columns=["category", "n"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(tc.category[::-1], tc.n[::-1], color=SERIES[0], height=0.7)
    ax.set_title(f"25 category phổ biến nhất — {cand}")
    ax.grid(axis="y", visible=False)
    w(f"![categories]({save(fig, 'top_categories.png')})\n")
    price = attrs.get("RestaurantsPriceRange2", pd.Series(dtype=str)).value_counts(dropna=False)
    S["price_dist"] = {str(k): int(v) for k, v in price.items()}
    w("`RestaurantsPriceRange2` (thô): " + ", ".join(f"`{k}`: {v:,}" for k, v in price.items()) + ".\n")

    # ---- 8. tips, checkins, friends, text
    w("## 8. Tip, check-in, bạn bè, văn bản\n")
    tips = q(con, f"""SELECT t.user_id, t.business_id FROM tip t JOIN resto x USING (business_id)
                      WHERE x.metro = '{cq}' GROUP BY ALL""")
    pk_pairs = set(zip(pairs.user_id, pairs.business_id, strict=True))
    new_pairs = sum((u, b) not in pk_pairs for u, b in zip(tips.user_id, tips.business_id, strict=True))
    both = pd.concat([pairs[["user_id", "business_id"]], tips]).drop_duplicates()
    k_rev, k_both = kcore(pairs[["user_id", "business_id"]], 5, 10), kcore(both, 5, 10)
    S["tips"] = {"pairs": len(tips), "new_pairs": new_pairs, "kcore_reviews": len(k_rev),
                 "kcore_reviews_tips": len(k_both), "kcore_users_reviews": k_rev.user_id.nunique(),
                 "kcore_users_reviews_tips": k_both.user_id.nunique()}
    w(f"Cặp (user, quán) có tip: {len(tips):,}, trong đó **{new_pairs:,}** cặp không có review. "
      f"Gộp tip làm tín hiệu ẩn: k-core (5, 10) tăng từ {len(k_rev):,} lên {len(k_both):,} tương tác "
      f"({k_rev.user_id.nunique():,} → {k_both.user_id.nunique():,} user).\n")

    ck = q(con, f"""
        SELECT hour(c.ts) h, dayofweek(c.ts) dow, count(*) n
        FROM checkin c JOIN resto x USING (business_id) WHERE x.metro = '{cq}' GROUP BY ALL
    """)
    S["checkins_total"] = int(ck.n.sum())
    hh = ck.groupby("h").n.sum().reindex(range(24), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(hh.index, hh.values / 1e3, color=SERIES[0], width=0.75)
    ax.set_title("Check-in theo giờ trong ngày (giờ như ghi trong dữ liệu)")
    ax.set_xlabel("giờ")
    ax.set_ylabel("nghìn check-in")
    ax.set_xticks(range(0, 24, 2))
    w(f"![checkin hours]({save(fig, 'checkin_hours.png')})\n")
    peak = int(hh.idxmax())
    S["checkin_peak_hour"] = peak
    w(f"Tổng check-in: {ck.n.sum():,}; giờ cao điểm trong dữ liệu: **{peak}h**. Nếu cao điểm rơi vào "
      "khoảng 22h–2h thì timestamp nhiều khả năng là UTC (bữa tối giờ địa phương), cần đổi múi giờ "
      "trước khi dùng làm ngữ cảnh thời gian.\n")

    users_c = pairs.user_id.unique()
    con.register("cu", pd.DataFrame({"user_id": users_c}))
    fr = q(con, f"""
        SELECT f.user_id, trim(f.fid) fid FROM (
            SELECT user_id, unnest(string_split(friends, ',')) fid
            FROM read_json('{raw("user")}', format='newline_delimited', maximum_object_size=100000000,
                           columns={{user_id:'VARCHAR', friends:'VARCHAR'}})
            WHERE friends <> 'None' AND user_id IN (SELECT user_id FROM cu)) f
    """)
    in_set = fr.fid.isin(set(users_c))
    deg_in = fr[in_set].groupby("user_id").size().reindex(users_c, fill_value=0)
    S["friends"] = {"users": len(users_c), "share_with_any_friend": float(fr.user_id.nunique() / len(users_c)),
                    "edges_within_metro": int(in_set.sum()), "share_with_friend_in_metro": float((deg_in > 0).mean())}
    w(f"Bạn bè: {100 * fr.user_id.nunique() / len(users_c):.1f}% user của vùng có ≥ 1 bạn; "
      f"chỉ {100 * (deg_in > 0).mean():.1f}% có ≥ 1 bạn cũng là user của vùng "
      f"({in_set.sum():,} cạnh có hướng).\n")

    tl = q(con, f"SELECT text_len FROM rr WHERE metro = '{cq}'").text_len
    S["review_text_len_median"] = float(tl.median())
    w(f"Độ dài review (ký tự): trung vị {tl.median():,.0f}, p90 {tl.quantile(0.9):,.0f}.\n")

    # ---- 9. summary
    w("## 9. Tóm tắt các phát hiện then chốt\n")
    kc = next(r for r in dens if r["lọc"] == "k-core user≥5, item≥10")
    w(f"- Vùng ứng viên **{cand}**: {len(rest):,} nhà hàng; k-core (5, 10) còn {kc['users']:,} user × "
      f"{kc['items']:,} quán, {kc['interactions']:,} tương tác (mật độ {kc['density_%']:.3f}%).\n"
      f"- {100 * share1:.0f}% user chỉ có 1 review → khởi đầu lạnh là chủ đạo; cần content/KB và switching.\n"
      f"- Sao lệch dương ({100 * (pairs.stars >= 4).mean():.0f}% ≥ 4★) → bài toán xếp hạng phản hồi ẩn "
      "phù hợp hơn dự đoán sao.\n"
      f"- Khoảng cách trung vị giữa hai review là {gq.loc[0.5]:.0f} ngày → “phiên” offline rất thưa.\n"
      "- Các trường snapshot (business.stars/review_count, user.review_count/average_stars) rò rỉ tương lai.\n")

    (OUT / "EDA_REPORT.md").write_text("\n".join(R), encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"report -> {OUT / 'EDA_REPORT.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    con = connect(rebuild=args.rebuild)
    t0 = time.time()
    analyse(con)
    print(f"analysis done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
