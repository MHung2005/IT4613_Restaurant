import { useEffect, useState } from "react";
import { api, type ConstraintIn, type Restaurant } from "../api";
import { ContextSentence, Empty, MapPanel, RestaurantItem, Spinner } from "../components";
import { useApp } from "../state";

type Relaxation = { remove: string[]; change: Record<string, unknown>; n_results: number; text: string };
type SearchResp = { total: number; items: Restaurant[]; relaxations: Relaxation[] };

const FLAGS: { key: string; label: string }[] = [
  { key: "takeout", label: "Mang đi" },
  { key: "delivery", label: "Giao hàng" },
  { key: "reservations", label: "Đặt bàn" },
  { key: "outdoor_seating", label: "Ngồi ngoài trời" },
  { key: "good_for_kids", label: "Phù hợp trẻ em" },
  { key: "good_for_groups", label: "Phù hợp nhóm" },
  { key: "wifi_free", label: "Wi-Fi miễn phí" },
  { key: "happy_hour", label: "Happy hour" },
];
const AMBIENCE = ["romantic", "intimate", "classy", "hipster", "casual", "trendy", "upscale", "divey"];
const MEALS: Record<string, string> = { breakfast: "Sáng", brunch: "Brunch", lunch: "Trưa", dinner: "Tối", latenight: "Khuya", dessert: "Tráng miệng" };

type Mode = "off" | "want" | "must";

/** Knowledge-based recommendation: constraint filtering, MAUT ranking, minimal relaxations and critiquing. */
export default function Knowledge() {
  const { meta, place, when, user } = useApp();
  // the form starts from the answers given at signup
  const [cats, setCats] = useState<string[]>(user?.profile.categories ?? []);
  const [radius, setRadius] = useState(Math.min(user?.profile.max_km ?? 3, 15));
  const [priceMax, setPriceMax] = useState<number | null>(user?.profile.price_max ?? null);
  const [openNow, setOpenNow] = useState(false);
  const [minRating, setMinRating] = useState<number | null>(null);
  const [flags, setFlags] = useState<Record<string, Mode>>(
    () => Object.fromEntries((user?.profile.attributes ?? []).map((k) => [k, "want" as Mode])),
  );
  const [ambience, setAmbience] = useState<string[]>(user?.profile.ambience ?? []);
  const [meal, setMeal] = useState<string | null>(user?.profile.meals[0] ?? null);
  const [weights, setWeights] = useState({ distance: 1, rating: 1, popularity: 0.5, price: 0.3 });
  const [res, setRes] = useState<SearchResp | null>(null);
  const [critiqued, setCritiqued] = useState<{ ref: string; label: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [hovered, setHovered] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const constraints = (): ConstraintIn[] => {
    const c: ConstraintIn[] = [{ key: "radius_km", value: radius, required: true }];
    if (cats.length) c.push({ key: "categories", value: cats, required: true });
    if (priceMax) c.push({ key: "price_max", value: priceMax, required: true });
    if (openNow) c.push({ key: "open_now", value: true, required: true });
    if (minRating) c.push({ key: "min_rating", value: minRating, required: true });
    for (const [k, m] of Object.entries(flags)) if (m !== "off") c.push({ key: k, value: true, required: m === "must" });
    if (ambience.length) c.push({ key: "ambience", value: ambience, required: false });
    if (meal) c.push({ key: "meal", value: meal, required: false });
    return c;
  };

  const run = async (override?: ConstraintIn[]) => {
    setLoading(true);
    setError(null);
    setCritiqued(null);
    try {
      setRes(await api<SearchResp>("/knowledge/search", {
        body: { constraints: override ?? constraints(), weights, lat: place.lat, lon: place.lon, when: when || null },
      }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    run(); // results for the signup answers right away
  }, []);

  const applyRelaxation = (r: Relaxation) => {
    if (r.remove.includes("categories")) setCats([]);
    if (r.remove.includes("price_max")) setPriceMax(null);
    if (r.remove.includes("open_now")) setOpenNow(false);
    if (r.remove.includes("min_rating")) setMinRating(null);
    setFlags((f) => Object.fromEntries(Object.entries(f).map(([k, v]) => [k, r.remove.includes(k) ? "off" : v])) as Record<string, Mode>);
    if (r.change.radius_km) setRadius(Number(r.change.radius_km));
    if (r.change.price_max) setPriceMax(Number(r.change.price_max));
    if (r.change.min_rating) setMinRating(Number(r.change.min_rating));
    const next = constraints()
      .filter((c) => !r.remove.includes(c.key))
      .map((c) => (c.key in r.change ? { ...c, value: r.change[c.key] } : c));
    run(next);
  };

  const critique = async (ref: Restaurant, direction: string) => {
    setLoading(true);
    setError(null);
    try {
      const out = await api<SearchResp & { critique: string }>("/knowledge/critique", {
        body: { reference: ref.business_id, direction, constraints: constraints().filter((c) => c.key !== "price_max" || direction !== "cheaper"), lat: place.lat, lon: place.lon, when: when || null },
      });
      setRes({ total: out.total, items: out.items, relaxations: [] });
      setCritiqued({ ref: ref.name, label: out.critique });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const cycle = (k: string) => setFlags((f) => ({ ...f, [k]: f[k] === "want" ? "must" : f[k] === "must" ? "off" : "want" }));
  const flagCls = (m: Mode | undefined) =>
    m === "must" ? "border-azure bg-azure text-white" : m === "want" ? "border-azure bg-azure-soft text-azure-deep" : "border-line bg-white text-muted hover:border-azure";

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <p className="text-sm font-semibold uppercase tracking-wide text-azure">Gợi ý dựa trên tri thức</p>
      <ContextSentence lead="Tìm quán quanh" />
      <div className="mt-4 max-w-3xl rounded-xl border border-line bg-white p-4 text-sm">
        <p className="font-semibold">Lọc theo ràng buộc + xếp hạng bằng hàm tiện ích đa thuộc tính (MAUT), nới lỏng tối thiểu và phản biện (critiquing)</p>
        <p className="mt-1 text-muted">Không cần lịch sử: bạn nêu yêu cầu, hệ thống dùng tri thức về quán (loại món, giá, giờ mở, tiện ích, vị trí) để lọc.
          Khi quá ít quán thoả mãn, hệ thống đề xuất bỏ ít ràng buộc nhất; bấm “rẻ hơn / gần hơn…” trên một kết quả để phản biện.</p>
      </div>
      <div className="mt-6 grid gap-8 lg:grid-cols-[340px_minmax(0,1fr)]">
        <form className="space-y-5 text-sm" onSubmit={(e) => { e.preventDefault(); run(); }}>
          <div>
            <div className="mb-1 font-semibold">Loại món</div>
            <div className="flex max-h-40 flex-wrap gap-1.5 overflow-y-auto">
              {meta?.categories.map((c) => (
                <button type="button" key={c} onClick={() => setCats((x) => (x.includes(c) ? x.filter((y) => y !== c) : [...x, c]))}
                  className={`chip ${cats.includes(c) ? "border-azure bg-azure text-white" : "border-line bg-white hover:border-azure"}`}>
                  {c}
                </button>
              ))}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="mb-1 block font-semibold">Bán kính: {radius} km</span>
              <input type="range" min={0.5} max={15} step={0.5} value={radius} onChange={(e) => setRadius(Number(e.target.value))} className="w-full accent-azure" />
            </label>
            <label className="block">
              <span className="mb-1 block font-semibold">Giá tối đa</span>
              <select className="input" value={priceMax ?? ""} onChange={(e) => setPriceMax(e.target.value ? Number(e.target.value) : null)}>
                <option value="">Không giới hạn</option>
                {[1, 2, 3, 4].map((p) => <option key={p} value={p}>{"$".repeat(p)}</option>)}
              </select>
            </label>
            <label className="block">
              <span className="mb-1 block font-semibold">Điểm tối thiểu</span>
              <select className="input" value={minRating ?? ""} onChange={(e) => setMinRating(e.target.value ? Number(e.target.value) : null)}>
                <option value="">Bất kỳ</option>
                {[3, 3.5, 4, 4.5].map((p) => <option key={p} value={p}>{p}★</option>)}
              </select>
            </label>
            <label className="mt-6 flex items-center gap-2 font-semibold">
              <input type="checkbox" checked={openNow} onChange={(e) => setOpenNow(e.target.checked)} className="h-4 w-4 accent-azure" />
              Đang mở cửa
            </label>
          </div>
          <div>
            <div className="mb-1 font-semibold">Tiện ích</div>
            <p className="mb-1.5 text-xs text-muted">Bấm một lần = ưu tiên, hai lần = bắt buộc, ba lần = bỏ.</p>
            <div className="flex flex-wrap gap-1.5">
              {FLAGS.map((f) => (
                <button type="button" key={f.key} className={`chip ${flagCls(flags[f.key])}`} onClick={() => cycle(f.key)}>
                  {f.label}{flags[f.key] === "must" ? " (bắt buộc)" : ""}
                </button>
              ))}
            </div>
          </div>
          <div>
            <div className="mb-1 font-semibold">Không khí (ưu tiên)</div>
            <div className="flex flex-wrap gap-1.5">
              {AMBIENCE.map((a) => (
                <button type="button" key={a} onClick={() => setAmbience((x) => (x.includes(a) ? x.filter((y) => y !== a) : [...x, a]))}
                  className={`chip ${ambience.includes(a) ? "border-azure bg-azure-soft text-azure-deep" : "border-line bg-white text-muted"}`}>{a}</button>
              ))}
            </div>
          </div>
          <div>
            <div className="mb-1 font-semibold">Bữa (ưu tiên)</div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(MEALS).map(([k, v]) => (
                <button type="button" key={k} onClick={() => setMeal(meal === k ? null : k)}
                  className={`chip ${meal === k ? "border-azure bg-azure-soft text-azure-deep" : "border-line bg-white text-muted"}`}>{v}</button>
              ))}
            </div>
          </div>
          <details className="rounded-lg border border-line bg-white p-3">
            <summary className="cursor-pointer font-semibold">Điều gì quan trọng với bạn? (trọng số utility)</summary>
            {(Object.keys(weights) as (keyof typeof weights)[]).map((k) => (
              <label key={k} className="mt-2 block">
                <span className="text-xs">{{ distance: "Gần", rating: "Điểm cao", popularity: "Nổi tiếng", price: "Hợp giá" }[k]}: {weights[k]}</span>
                <input type="range" min={0} max={2} step={0.1} value={weights[k]} className="w-full accent-azure"
                  onChange={(e) => setWeights((w) => ({ ...w, [k]: Number(e.target.value) }))} />
              </label>
            ))}
          </details>
          <button className="btn-primary w-full" type="submit">Tìm quán</button>
        </form>

        <div>
          {error && <Empty>{error}</Empty>}
          {loading && <Spinner label="Đang lọc theo yêu cầu…" />}
          {!res && !loading && <Empty>Chọn yêu cầu bên trái rồi bấm “Tìm quán”. Ràng buộc bắt buộc dùng để lọc, ràng buộc ưu tiên chỉ làm thay đổi thứ hạng.</Empty>}
          {res && !loading && (
            <>
              <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-ink pb-1.5">
                <h2 className="text-xl font-bold">
                  {critiqued ? `${critiqued.label[0].toUpperCase()}${critiqued.label.slice(1)} so với ${critiqued.ref}` : `${res.total} quán phù hợp`}
                </h2>
                <span className="text-xs text-muted">knowledge-based: lọc ràng buộc + xếp hạng MAUT</span>
              </div>
              {res.relaxations.length > 0 && (
                <div className="mb-4 rounded-xl border border-gold bg-gold-soft p-4 text-sm">
                  <p className="font-semibold">Quá ít quán thoả mọi yêu cầu. Bạn có thể nới lỏng:</p>
                  <ul className="mt-2 space-y-1.5">
                    {res.relaxations.map((r) => (
                      <li key={r.text}>
                        <button className="text-left font-medium text-azure-deep underline decoration-gold decoration-2 underline-offset-2 hover:text-azure" onClick={() => applyRelaxation(r)}>
                          {r.text}
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="mb-4 h-72"><MapPanel items={res.items.slice(0, 20)} hovered={hovered} onHover={setHovered} /></div>
              <ol>
                {res.items.map((r, i) => (
                  <div key={r.business_id}>
                    <RestaurantItem r={r} rank={i + 1} active={hovered === r.business_id} onHover={setHovered} />
                    {i < 8 && meta && (
                      <div className="-mt-1 mb-2 flex flex-wrap gap-1.5 pl-12 text-xs">
                        <span className="self-center text-muted">Muốn quán khác?</span>
                        {Object.entries(meta.critiques).filter(([k]) => k !== "similar").map(([k, v]) => (
                          <button key={k} className="chip border-line bg-white text-muted hover:border-gold hover:text-ink" onClick={() => critique(r, k)}>{v}</button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </ol>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
