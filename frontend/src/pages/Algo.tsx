import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type AlgoKey, type Recommendation } from "../api";
import { ContextSentence, Empty, RestaurantList, Spinner } from "../components";
import { useApp } from "../state";

/** One of the history-based algorithms: CF basic (Item-kNN), CF advanced (ALS), content-based, ST-HFT, ST-ALS or ST-LightGCN. */
export default function Algo({ algo }: { algo: AlgoKey }) {
  const { meta, place, user } = useApp();
  const [res, setRes] = useState<Recommendation | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [maxKm, setMaxKm] = useState<number | null>(user?.profile.max_km ?? null);
  const info = meta?.algorithms[algo];

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr(null);
    api<Recommendation>(`/recommend/${algo}`, { body: { lat: place.lat, lon: place.lon, max_km: maxKm, k: 20 } })
      .then((r) => alive && setRes(r))
      .catch((e) => alive && setErr(e.message))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
    // user changes when a rating is added or removed: the history the algorithms score changes with it
  }, [algo, place, maxKm, user]);

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <p className="text-sm font-semibold uppercase tracking-wide text-azure">{info?.title}</p>
      <ContextSentence />
      {info && (
        <div className="mt-4 max-w-3xl rounded-xl border border-line bg-white p-4 text-sm">
          <p className="font-semibold">{info.method}</p>
          <p className="mt-1 text-muted">{info.description}</p>
        </div>
      )}

      <div className="mt-6 flex flex-wrap items-center gap-3 border-b-2 border-ink pb-2">
        <h1 className="text-xl font-bold tracking-tight">
          Gợi ý cho {user?.name}
        </h1>
        {res && (
          <span className="text-xs text-muted">
            dựa trên {res.n_history} quán trong lịch sử · {res.ms} ms
          </span>
        )}
        <label className="ml-auto flex items-center gap-2 text-sm">
          <span className="text-muted">Bán kính</span>
          <select className="input w-auto py-1" value={maxKm ?? ""} onChange={(e) => setMaxKm(e.target.value ? Number(e.target.value) : null)}>
            <option value="">Không giới hạn</option>
            {[2, 5, 10, 20].map((k) => <option key={k} value={k}>{k} km</option>)}
          </select>
        </label>
      </div>

      {res && user?.yelp_user_id && res.n_future_likes !== undefined && res.n_future_likes > 0 && (
        <p className="mt-3 text-sm">
          <span className="font-semibold text-hit">{res.hits}/{res.items.length}</span> quán gợi ý được user này thực sự
          đến và chấm ≥ 4★ sau mốc {meta?.cutoff} (tô xanh; mô hình chưa từng thấy các lượt này).
        </p>
      )}

      <div className="mt-4">
        {err && <Empty>{err}</Empty>}
        {loading && !res && <Spinner label="Đang tính gợi ý…" />}
        {res && res.n_history === 0 && (
          <Empty>
            Tài khoản chưa có quán nào được chấm. Chấm sao vài quán ở trang{" "}
            <Link to="/profile" className="font-semibold text-azure hover:underline">Hồ sơ</Link> hoặc ở tab{" "}
            <Link to="/knowledge" className="font-semibold text-azure hover:underline">Dựa trên tri thức</Link>.
          </Empty>
        )}
        {res && res.n_history > 0 && res.items.length === 0 && <Empty>Không có quán nào trong bán kính đã chọn.</Empty>}
        {res && res.items.length > 0 && (
          <div className={loading ? "opacity-60" : ""}>
            <RestaurantList items={res.items} />
          </div>
        )}
        {res && user && user.ratings.length > 0 && (
          <p className="mt-4 text-xs text-muted">
            Lịch sử gồm {user.ratings.length} quán bạn chấm trên website{user.yelp_user_id ? " và lịch sử Yelp" : ""}; chấm thêm sẽ cập nhật
            gợi ý ngay (fold-in, không cần huấn luyện lại).
          </p>
        )}
      </div>
    </div>
  );
}
