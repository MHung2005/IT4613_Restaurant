import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, price, type Restaurant } from "../api";
import { Empty, Spinner, Stars } from "../components";
import { useApp } from "../state";

const ATTRS = [
  { key: "good_for_kids", label: "Phù hợp trẻ em" },
  { key: "outdoor_seating", label: "Ngồi ngoài trời" },
  { key: "reservations", label: "Đặt bàn được" },
  { key: "delivery", label: "Có giao hàng" },
  { key: "good_for_groups", label: "Đi nhóm đông" },
  { key: "wifi_free", label: "Wi-Fi miễn phí" },
];

/** Cold-start onboarding: knowledge-based preferences, then rate a few diverse restaurants. */
export default function Start() {
  const { meta, user, place, refreshUser } = useApp();
  const nav = useNavigate();
  const [step, setStep] = useState<1 | 2>(1);
  const [cats, setCats] = useState<string[]>(user?.prefs.categories ?? []);
  const [priceMax, setPriceMax] = useState<number | null>(user?.prefs.price_max ?? null);
  const [attrs, setAttrs] = useState<string[]>(user?.prefs.attributes ?? []);
  const [seeds, setSeeds] = useState<Restaurant[] | null>(null);
  const [ratings, setRatings] = useState<Record<string, number>>({});
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!user) nav("/login?next=/start");
  }, [user, nav]);

  const toStep2 = async () => {
    setError(null);
    try {
      await api("/me/prefs", { method: "PUT", body: { categories: cats, price_max: priceMax, attributes: attrs } });
      setStep(2);
      setSeeds(null);
      const r = await api<{ items: Restaurant[] }>("/onboarding/seeds", { body: { categories: cats, price_max: priceMax, lat: place.lat, lon: place.lon } });
      setSeeds(r.items);
    } catch (e) {
      setError((e as Error).message);
      setSeeds([]);
    }
  };

  const rate = async (id: string, v: number) => {
    setRatings((x) => ({ ...x, [id]: v }));
    await api("/interactions", { body: { business_id: id, kind: "rate", value: v } });
  };

  const finish = async () => {
    await refreshUser();
    nav("/");
  };

  const n = Object.keys(ratings).length;
  return (
    <div className="mx-auto max-w-3xl px-4 pb-16 pt-10">
      <p className="text-sm font-semibold text-muted">Bước {step} / 2</p>
      {error && <p className="mt-2 text-sm font-medium text-warn">{error}</p>}
      {step === 1 ? (
        <>
          <h1 className="mt-1 text-3xl font-extrabold tracking-tight">Bạn thường thích ăn gì?</h1>
          <p className="mt-2 text-[15px] text-muted">Chọn bao nhiêu cũng được. Hệ thống dùng các lựa chọn này khi bạn chưa có lịch sử.</p>
          <div className="mt-5 flex flex-wrap gap-1.5">
            {meta?.categories.map((c) => (
              <button key={c} onClick={() => setCats((x) => (x.includes(c) ? x.filter((y) => y !== c) : [...x, c]))}
                className={`chip text-sm ${cats.includes(c) ? "border-azure bg-azure text-white" : "border-line bg-white hover:border-azure"}`}>{c}</button>
            ))}
          </div>
          <h2 className="mt-7 text-lg font-bold">Ngân sách mỗi bữa</h2>
          <div className="mt-2 flex gap-2">
            {[1, 2, 3, 4].map((p) => (
              <button key={p} onClick={() => setPriceMax(priceMax === p ? null : p)}
                className={`chip text-sm ${priceMax === p ? "border-azure bg-azure text-white" : "border-line bg-white"}`}>tối đa {"$".repeat(p)}</button>
            ))}
          </div>
          <h2 className="mt-7 text-lg font-bold">Điều bạn quan tâm</h2>
          <div className="mt-2 flex flex-wrap gap-2">
            {ATTRS.map((a) => (
              <button key={a.key} onClick={() => setAttrs((x) => (x.includes(a.key) ? x.filter((y) => y !== a.key) : [...x, a.key]))}
                className={`chip text-sm ${attrs.includes(a.key) ? "border-azure bg-azure-soft text-azure-deep" : "border-line bg-white"}`}>{a.label}</button>
            ))}
          </div>
          <button className="btn-primary mt-8" onClick={toStep2}>Tiếp tục</button>
        </>
      ) : (
        <>
          <h1 className="mt-1 text-3xl font-extrabold tracking-tight">Chấm vài quán bạn biết hoặc muốn thử</h1>
          <p className="mt-2 text-[15px] text-muted">
            Các quán dưới đây được chọn sao cho khác nhau về phong cách. Chấm càng nhiều, gợi ý càng sát. Đã chấm: {n}.
          </p>
          {!seeds && <Spinner />}
          {seeds && seeds.length === 0 && !error && <Empty>Không có quán nào khớp lựa chọn. Quay lại và bỏ bớt loại món.</Empty>}
          <ul className="mt-4">
            {seeds?.map((r) => (
              <li key={r.business_id} className="flex flex-wrap items-center gap-3 border-b border-line py-3">
                <div className="min-w-0 flex-1">
                  <div className="font-bold">{r.name} <Stars value={r.stars} /></div>
                  <div className="text-sm text-muted">{r.categories.join(", ")} | {price(r.price)} | {r.distance_km.toFixed(1)} km</div>
                </div>
                <div className="flex gap-1" role="radiogroup" aria-label={`Chấm ${r.name}`}>
                  {[1, 2, 3, 4, 5].map((v) => (
                    <button key={v} role="radio" aria-checked={ratings[r.business_id] === v} onClick={() => rate(r.business_id, v)}
                      className={`h-8 w-8 rounded-md border text-sm font-bold ${ratings[r.business_id] && v <= ratings[r.business_id] ? "border-gold bg-gold" : "border-line bg-white text-muted hover:border-gold"}`}>{v}</button>
                  ))}
                </div>
              </li>
            ))}
          </ul>
          <div className="mt-6 flex gap-2">
            <button className="btn-ghost" onClick={() => setStep(1)}>Quay lại</button>
            <button className="btn-primary" onClick={finish}>{n ? `Xem gợi ý từ ${n} quán đã chấm` : "Bỏ qua, xem gợi ý theo sở thích"}</button>
          </div>
        </>
      )}
    </div>
  );
}
