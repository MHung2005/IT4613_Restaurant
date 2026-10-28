import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, price, qs, type Restaurant, type User, type UserProfile } from "../api";
import { Empty, RestaurantList, Spinner } from "../components";
import { AMBIENCE, AMENITIES, MEALS, PrefsForm } from "../prefs";
import { useApp } from "../state";

type History = { n_history: number; history: Restaurant[] };

function Answer({ label, value }: { label: string; value: string }) {
  return (
    <div className="grid grid-cols-[150px_1fr] gap-2 border-b border-line py-1.5 text-sm">
      <dt className="font-semibold">{label}</dt>
      <dd className="text-muted">{value || "—"}</dd>
    </div>
  );
}

/** The account: signup answers (editable), ratings given on the website and the history the algorithms score. */
export default function Profile() {
  const { user, setUser, setPlace, place, rate } = useApp();
  const [editing, setEditing] = useState<UserProfile | null>(null);
  const [hist, setHist] = useState<History | null>(null);
  const [q, setQ] = useState("");
  const [found, setFound] = useState<Restaurant[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api<History>(`/me/history${qs({ lat: place.lat, lon: place.lon })}`).then(setHist).catch((e) => setErr(e.message));
  }, [place, user]);

  if (!user) return null;
  const p = user.profile;

  const save = async () => {
    if (!editing) return;
    if (!editing.categories.length) return setErr("Hãy chọn ít nhất một loại món");
    try {
      const u = await api<User>("/me/profile", { method: "PUT", body: editing });
      setUser(u);
      setPlace(u.profile.location);
      setEditing(null);
      setErr(null);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const search = async (e: React.FormEvent) => {
    e.preventDefault();
    if (q.trim().length < 2) return;
    try {
      setFound((await api<{ items: Restaurant[] }>(`/restaurants${qs({ q: q.trim(), lat: place.lat, lon: place.lon })}`)).items);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <h1 className="text-3xl font-extrabold tracking-tight">{user.name}</h1>
      <p className="mt-1 text-sm text-muted">
        {user.yelp_user_id ? `Tài khoản demo của người dùng Yelp (${user.n_yelp_history} quán trong lịch sử Yelp)` : user.email}
      </p>
      {err && <p className="mt-3 text-sm font-medium text-warn" role="alert">{err}</p>}

      <div className="mt-6 grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <section>
          <div className="mb-2 flex items-baseline justify-between gap-3 border-b-2 border-ink pb-1.5">
            <h2 className="text-xl font-bold">Thông tin sở thích</h2>
            {!editing && <button className="text-sm font-semibold text-azure hover:underline" onClick={() => setEditing(p)}>Sửa</button>}
          </div>
          {editing ? (
            <>
              <PrefsForm value={editing} onChange={setEditing} />
              <div className="mt-6 flex gap-2">
                <button className="btn-ghost" onClick={() => setEditing(null)}>Huỷ</button>
                <button className="btn-primary" onClick={save}>Lưu</button>
              </div>
            </>
          ) : (
            <dl>
              <Answer label="Khu vực" value={`${p.location.name} (tối đa ${p.max_km} km)`} />
              <Answer label="Loại món" value={p.categories.join(", ")} />
              <Answer label="Ngân sách" value={p.price_max ? `tối đa ${price(p.price_max)}` : "không giới hạn"} />
              <Answer label="Tiện ích" value={AMENITIES.filter((a) => p.attributes.includes(a.key)).map((a) => a.label).join(", ")} />
              <Answer label="Không khí" value={p.ambience.map((a) => AMBIENCE[a] ?? a).join(", ")} />
              <Answer label="Bữa ăn" value={p.meals.map((m) => MEALS[m] ?? m).join(", ")} />
            </dl>
          )}
          <p className="mt-3 text-xs text-muted">
            Dùng làm điều kiện mặc định của tab <Link to="/knowledge" className="font-semibold text-azure hover:underline">Dựa trên tri thức</Link> và vị trí mặc định khi tính khoảng cách.
          </p>
        </section>

        <section>
          <div className="mb-2 border-b-2 border-ink pb-1.5">
            <h2 className="text-xl font-bold">Quán bạn đã chấm trên website ({user.ratings.length})</h2>
          </div>
          {user.ratings.length === 0 ? (
            <p className="text-sm text-muted">Chưa có.</p>
          ) : (
            <ul className="flex flex-wrap gap-2">
              {user.ratings.map((r) => (
                <li key={r.business_id} className="chip border-line bg-white">
                  <Link to={`/r/${r.business_id}`} className="font-semibold hover:text-azure">{r.name}</Link>
                  <span className="text-gold">{r.stars}★</span>
                  <button aria-label={`Bỏ đánh giá ${r.name}`} className="text-muted hover:text-warn" onClick={() => rate(r.business_id, null)}>✕</button>
                </li>
              ))}
            </ul>
          )}
          <form onSubmit={search} className="mt-4 flex gap-2">
            <input className="input" placeholder="Tìm quán theo tên để chấm sao, ví dụ: Pat's, Zahav, Dim Sum" value={q} onChange={(e) => setQ(e.target.value)} />
            <button className="btn-primary shrink-0" type="submit">Tìm</button>
          </form>
          {found && (found.length ? <div className="mt-2"><RestaurantList items={found} map={false} /></div> : <p className="mt-2 text-sm text-muted">Không tìm thấy quán nào.</p>)}
        </section>
      </div>

      <section className="mt-10">
        <div className="mb-1 border-b-2 border-ink pb-1.5">
          <h2 className="text-xl font-bold">Lịch sử dùng để gợi ý {hist && `(${hist.n_history} quán)`}</h2>
        </div>
        {!hist ? <Spinner /> : hist.history.length ? <RestaurantList items={hist.history} showRating={false} map={false} /> : <Empty>Chưa có lịch sử.</Empty>}
      </section>
    </div>
  );
}
