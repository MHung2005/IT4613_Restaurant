import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, qs, type Restaurant } from "../api";
import { Empty, RestaurantItem, Spinner } from "../components";
import { useApp } from "../state";

type Mine = { app: { kind: string; value: number | null; created_at: string; restaurant: Restaurant }[]; yelp_history: { stars: number; restaurant: Restaurant }[] };
const KIND_VI: Record<string, string> = { like: "Đã thích", save: "Đã lưu", dismiss: "Không quan tâm", rate: "Đã chấm" };

export default function Me() {
  const { user, place } = useApp();
  const [data, setData] = useState<Mine | null>(null);

  useEffect(() => {
    if (user) api<Mine>(`/me/interactions${qs({ lat: place.lat, lon: place.lon })}`).then(setData);
  }, [user, place]);

  if (!user) return <div className="mx-auto max-w-3xl p-6"><Empty>Đăng nhập để xem hồ sơ. <Link to="/login" className="font-semibold text-azure">Đăng nhập</Link></Empty></div>;

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-8">
      <h1 className="text-3xl font-extrabold tracking-tight">{user.name}</h1>
      <p className="mt-2 text-[15px] text-muted">
        {user.n_interactions} phản hồi trên website{user.yelp_user_id ? `, ${user.n_yelp_history} quán trong lịch sử Yelp` : ""}.{" "}
        <Link to="/start" className="font-semibold text-azure hover:underline">Sửa sở thích</Link>
      </p>
      {user.prefs.categories?.length ? (
        <p className="mt-1 text-sm">Sở thích: {user.prefs.categories.join(", ")}{user.prefs.price_max ? `, tối đa ${"$".repeat(user.prefs.price_max)}` : ""}</p>
      ) : null}
      {!data && <Spinner />}
      {data && (
        <>
          <h2 className="mt-8 border-b-2 border-ink pb-1.5 text-xl font-bold">Phản hồi trên website</h2>
          {data.app.length === 0 && <div className="mt-3"><Empty>Chưa có phản hồi nào. Bấm “Thích” hoặc chấm sao một quán để bắt đầu.</Empty></div>}
          <ol>
            {data.app.map((x) => (
              <div key={x.kind + x.restaurant.business_id}>
                <p className="pt-3 text-xs font-semibold text-azure">{KIND_VI[x.kind]}{x.kind === "rate" ? ` ${x.value}★` : ""}</p>
                <RestaurantItem r={x.restaurant} showFeedback={false} />
              </div>
            ))}
          </ol>
          {data.yelp_history.length > 0 && (
            <>
              <h2 className="mt-10 border-b-2 border-ink pb-1.5 text-xl font-bold">Lịch sử Yelp (trước mốc dữ liệu)</h2>
              <ol>{data.yelp_history.map((x) => <RestaurantItem key={x.restaurant.business_id} r={{ ...x.restaurant, user_stars: x.stars }} showFeedback={false} />)}</ol>
            </>
          )}
        </>
      )}
    </div>
  );
}
