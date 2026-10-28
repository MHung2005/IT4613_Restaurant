import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api, price, qs, type Restaurant as R } from "../api";
import { Empty, MapPanel, OpenBadge, RateStars, RestaurantItem, Spinner, Stars } from "../components";
import { useApp } from "../state";

type Detail = R & {
  all_categories: string[];
  state: string;
  postal_code: string;
  hours: ([number, number] | [] | null)[] | null;
  attributes: Record<string, unknown>;
  context: { n_reviews: number; n_tips: number; avg_review_stars: number | null; snippets: { text: string; stars: number; date: string }[] };
  similar: R[];
  also_liked: R[];
  in_cf_universe: boolean;
};

const DAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"];
const ATTR_VI: Record<string, string> = {
  takeout: "Mang đi", delivery: "Giao hàng", reservations: "Đặt bàn", outdoor_seating: "Ngồi ngoài trời",
  good_for_kids: "Phù hợp trẻ em", good_for_groups: "Phù hợp nhóm", has_tv: "Có TV", wheelchair: "Lối xe lăn",
  happy_hour: "Happy hour", dogs_allowed: "Cho phép chó", caters: "Phục vụ tiệc", table_service: "Phục vụ tại bàn",
  bike_parking: "Chỗ để xe đạp", credit_cards: "Nhận thẻ",
};

function fmt(m: number) {
  const h = Math.floor(m / 60) % 24;
  return `${String(h).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
}

function Section({ title, method, items, hovered, onHover }: {
  title: string; method: string; items: R[]; hovered: string | null; onHover: (id: string | null) => void;
}) {
  if (!items.length) return null;
  return (
    <section className="mt-8">
      <div className="mb-1 flex items-baseline justify-between gap-3 border-b-2 border-ink pb-1.5">
        <h2 className="text-lg font-bold tracking-tight">{title}</h2>
        <span className="shrink-0 text-xs text-muted">{method}</span>
      </div>
      <ol>
        {items.map((r, i) => (
          <RestaurantItem key={r.business_id} r={r} rank={i + 1} active={hovered === r.business_id} onHover={onHover} showRating={false} />
        ))}
      </ol>
    </section>
  );
}

export default function Restaurant() {
  const { id = "" } = useParams();
  const { place } = useApp();
  const [d, setD] = useState<Detail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);

  useEffect(() => {
    setD(null);
    setErr(null);
    api<Detail>(`/restaurants/${id}${qs({ lat: place.lat, lon: place.lon })}`).then(setD).catch((e) => setErr(e.message));
    window.scrollTo(0, 0);
  }, [id, place]);

  if (err) return <div className="mx-auto max-w-5xl p-6"><Empty>{err}</Empty></div>;
  if (!d) return <div className="mx-auto max-w-5xl p-6"><Spinner /></div>;

  const yes = Object.entries(ATTR_VI).filter(([k]) => d.attributes[k] === true).map(([, v]) => v);
  const no = Object.entries(ATTR_VI).filter(([k]) => d.attributes[k] === false).map(([, v]) => v);
  const ambience = Object.entries(d.attributes).filter(([k, v]) => k.startsWith("ambience_") && v === true).map(([k]) => k.slice(9));
  const meals = Object.entries(d.attributes).filter(([k, v]) => k.startsWith("meal_") && v === true).map(([k]) => k.slice(5));

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <button onClick={() => history.back()} className="text-sm font-semibold text-azure hover:underline">Quay lại</button>
      <div className="mt-3 grid gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
        <div className="min-w-0">
          <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl">{d.name}</h1>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[15px] text-muted">
            <Stars value={d.stars} /> <span>{d.review_count} đánh giá trên Yelp</span>
            <span>{price(d.price)}</span> <span>{d.distance_km.toFixed(1)} km từ bạn</span> <OpenBadge open={d.open_now} />
            {!d.is_open_business && <span className="font-semibold text-warn">đã ngừng kinh doanh</span>}
          </div>
          <p className="mt-1 text-[15px]">{d.address}, {d.city}, {d.state} {d.postal_code}</p>
          <p className="mt-2 text-[15px] text-muted">{d.all_categories.join(", ")}</p>

          <div className="mt-5 rounded-xl border border-line bg-white p-4">
            <RateStars id={d.business_id} name={d.name} />
            <p className="mt-2 text-xs text-muted">Đánh giá của bạn được cộng vào lịch sử khi tính gợi ý ở các tab lọc cộng tác và nội dung.</p>
          </div>

          <div className="mt-6 grid gap-6 sm:grid-cols-2">
            <div>
              <h2 className="mb-2 border-b-2 border-ink pb-1 text-lg font-bold">Giờ mở cửa</h2>
              {d.hours ? (
                <table className="w-full text-sm">
                  <tbody>
                    {d.hours.map((h, i) => (
                      <tr key={DAYS[i]} className="border-b border-line">
                        <td className="py-1 font-medium">{DAYS[i]}</td>
                        <td className="py-1 text-right text-muted">
                          {h === null ? "chưa rõ" : h.length === 0 ? "nghỉ" : `${fmt(h[0])}–${fmt(h[1])}`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : <p className="text-sm text-muted">Yelp không có giờ mở cửa của quán này.</p>}
            </div>
            <div>
              <h2 className="mb-2 border-b-2 border-ink pb-1 text-lg font-bold">Tiện ích</h2>
              <p className="text-sm"><span className="font-semibold text-hit">Có:</span> {yes.join(", ") || "chưa rõ"}</p>
              <p className="mt-1 text-sm"><span className="font-semibold text-warn">Không:</span> {no.join(", ") || "chưa rõ"}</p>
              {ambience.length > 0 && <p className="mt-1 text-sm"><span className="font-semibold">Không khí:</span> {ambience.join(", ")}</p>}
              {meals.length > 0 && <p className="mt-1 text-sm"><span className="font-semibold">Phù hợp:</span> {meals.join(", ")}</p>}
              {d.attributes.alcohol ? <p className="mt-1 text-sm"><span className="font-semibold">Đồ uống có cồn:</span> {String(d.attributes.alcohol)}</p> : null}
              {d.attributes.noise ? <p className="mt-1 text-sm"><span className="font-semibold">Độ ồn:</span> {String(d.attributes.noise)}</p> : null}
            </div>
          </div>

          <div className="mt-6">
            <h2 className="mb-2 border-b-2 border-ink pb-1 text-lg font-bold">Ngữ cảnh từ review và tip</h2>
            <p className="text-sm text-muted">
              {d.context.n_reviews} review
              {d.context.avg_review_stars !== null && <> (trung bình {d.context.avg_review_stars.toFixed(2)}★)</>} và {d.context.n_tips} tip
              trước mốc dữ liệu — nguồn đặc trưng văn bản của gợi ý dựa trên nội dung.
            </p>
            {d.context.snippets.map((s, i) => (
              <blockquote key={i} className="border-b border-line py-3 text-[15px] leading-relaxed">
                <Stars value={s.stars} /> <span className="text-xs text-muted">{s.date}</span>
                <p className="mt-1 max-w-prose">{s.text}</p>
              </blockquote>
            ))}
          </div>

          {!d.in_cf_universe && (
            <div className="mt-8"><Empty>Quán này có ít hơn 10 người đánh giá trước mốc dữ liệu nên không nằm trong mô hình lọc cộng tác; chỉ có gợi ý tương tự theo nội dung.</Empty></div>
          )}
          <Section title="Người đánh giá quán này cũng đánh giá" method="lọc cộng tác cơ bản (Item-kNN)" items={d.also_liked} hovered={hovered} onHover={setHovered} />
          <Section title="Quán có nội dung tương tự" method="dựa trên nội dung" items={d.similar} hovered={hovered} onHover={setHovered} />
        </div>
        <aside className="hidden lg:block">
          <div className="sticky top-20 h-[70vh]">
            <MapPanel items={[d, ...d.similar.slice(0, 6)]} hovered={hovered ?? d.business_id} onHover={setHovered} />
          </div>
        </aside>
      </div>
    </div>
  );
}
