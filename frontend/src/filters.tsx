import type { ReactNode } from "react";
import type { ConstraintIn, Relaxation, UserProfile } from "./api";
import { AMBIENCE, AMENITIES, MEALS } from "./prefs";
import { useApp } from "./state";

/** off = ignored, want = optional (small boost to the model's score), must = required (filter). */
export type Mode = "off" | "want" | "must";

/** Knowledge-based constraints of the hybrid history-based recommenders (shared by Hybrid Item-kNN, HFT and ST-HFT). */
export type HybridFilters = {
  maxKm: number | null; // required radius
  categories: string[];
  categoriesMode: Exclude<Mode, "off">;
  priceMax: number | null; // required
  minRating: number | null; // required
  openNow: boolean; // required
  amenities: Record<string, Mode>;
  ambience: string[]; // optional
  meals: string[]; // optional
};

export const noFilters = (maxKm: number | null = null): HybridFilters => ({
  maxKm, categories: [], categoriesMode: "must", priceMax: null, minRating: null, openNow: false, amenities: {},
  ambience: [], meals: [],
});

/** The answers of the signup form as filters: categories and budget required, the rest as preferences. */
export const profileFilters = (p: UserProfile): HybridFilters => ({
  ...noFilters(p.max_km),
  categories: p.categories, priceMax: p.price_max,
  amenities: Object.fromEntries(p.attributes.map((k) => [k, "want" as Mode])),
  ambience: p.ambience, meals: p.meals,
});

/** The constraints sent to /api/recommend (the radius goes as ``max_km``). */
export function toConstraints(f: HybridFilters): ConstraintIn[] {
  const c: ConstraintIn[] = [];
  if (f.categories.length) c.push({ key: "categories", value: f.categories, required: f.categoriesMode === "must" });
  if (f.priceMax) c.push({ key: "price_max", value: f.priceMax, required: true });
  if (f.minRating) c.push({ key: "min_rating", value: f.minRating, required: true });
  if (f.openNow) c.push({ key: "open_now", value: true, required: true });
  for (const [k, m] of Object.entries(f.amenities)) if (m !== "off") c.push({ key: k, value: true, required: m === "must" });
  if (f.ambience.length) c.push({ key: "ambience", value: f.ambience, required: false });
  for (const m of f.meals) c.push({ key: "meal", value: m, required: false });
  return c;
}

/** Apply a relaxation suggested by the knowledge base (drop constraints or loosen a threshold). */
export function relax(f: HybridFilters, r: Relaxation): HybridFilters {
  const drop = (k: string) => r.remove.includes(k);
  const ch = r.change;
  return {
    ...f,
    maxKm: drop("radius_km") ? null : ch.radius_km !== undefined ? Number(ch.radius_km) : f.maxKm,
    categories: drop("categories") ? [] : f.categories,
    priceMax: drop("price_max") ? null : ch.price_max !== undefined ? Number(ch.price_max) : f.priceMax,
    minRating: drop("min_rating") ? null : ch.min_rating !== undefined ? Number(ch.min_rating) : f.minRating,
    openNow: drop("open_now") ? false : f.openNow,
    amenities: Object.fromEntries(Object.entries(f.amenities).map(([k, m]) => [k, drop(k) ? "off" : m])),
  };
}

export const countActive = (f: HybridFilters) => toConstraints(f).length;

const toggle = (xs: string[], x: string) => (xs.includes(x) ? xs.filter((y) => y !== x) : [...xs, x]);
const next: Record<Mode, Mode> = { off: "want", want: "must", must: "off" };
const modeCls = (m: Mode | undefined) =>
  m === "must" ? "border-azure bg-azure text-white" : m === "want" ? "border-azure bg-azure-soft text-azure-deep" : "border-line bg-white text-muted hover:border-azure";

function Group({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1 font-semibold">{title} {hint && <span className="font-normal text-xs text-muted">{hint}</span>}</div>
      <div className="flex flex-wrap gap-1.5">{children}</div>
    </div>
  );
}

/** Filter panel of the hybrid recommenders: required constraints filter, optional ones only reorder. */
export function FilterPanel() {
  const { meta, user, filters: f, setFilters } = useApp();
  const set = (patch: Partial<HybridFilters>) => setFilters({ ...f, ...patch });
  const n = countActive(f);
  return (
    <details className="mt-4 rounded-xl border border-line bg-white p-4 text-sm" open={n > 0}>
      <summary className="cursor-pointer font-semibold">
        Lọc theo yêu cầu (lai: lọc bằng tri thức, xếp hạng bằng mô hình){n > 0 && <span className="ml-2 chip border-azure bg-azure-soft text-azure-deep">{n} điều kiện</span>}
      </summary>
      <p className="mt-1 text-xs text-muted">
        Điều kiện <b>bắt buộc</b> loại các quán không thoả (thiếu thông tin cũng bị loại); điều kiện <b>ưu tiên</b> chỉ cộng thêm
        một chút vào điểm của mô hình. Bộ lọc dùng chung cho cả ba thuật toán để so sánh.
      </p>
      <div className="mt-3 space-y-4">
        <div>
          <div className="mb-1 flex flex-wrap items-center gap-2 font-semibold">
            Loại món
            {f.categories.length > 0 && (
              <button type="button" className={`chip ${modeCls(f.categoriesMode)}`}
                onClick={() => set({ categoriesMode: f.categoriesMode === "must" ? "want" : "must" })}>
                {f.categoriesMode === "must" ? "bắt buộc" : "ưu tiên"} (bấm để đổi)
              </button>
            )}
          </div>
          <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
            {meta?.categories.map((c) => (
              <button type="button" key={c} onClick={() => set({ categories: toggle(f.categories, c) })}
                className={`chip ${f.categories.includes(c) ? "border-azure bg-azure text-white" : "border-line bg-white hover:border-azure"}`}>
                {c}
              </button>
            ))}
          </div>
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <label className="block">
            <span className="mb-1 block font-semibold">Giá tối đa</span>
            <select className="input w-auto py-1" value={f.priceMax ?? ""} onChange={(e) => set({ priceMax: e.target.value ? Number(e.target.value) : null })}>
              <option value="">Không giới hạn</option>
              {[1, 2, 3, 4].map((p) => <option key={p} value={p}>{"$".repeat(p)}</option>)}
            </select>
          </label>
          <label className="block">
            <span className="mb-1 block font-semibold">Điểm Yelp tối thiểu</span>
            <select className="input w-auto py-1" value={f.minRating ?? ""} onChange={(e) => set({ minRating: e.target.value ? Number(e.target.value) : null })}>
              <option value="">Bất kỳ</option>
              {[3, 3.5, 4, 4.5].map((p) => <option key={p} value={p}>{p}★</option>)}
            </select>
          </label>
          <label className="flex items-center gap-2 pb-1.5 font-semibold">
            <input type="checkbox" checked={f.openNow} onChange={(e) => set({ openNow: e.target.checked })} className="h-4 w-4 accent-azure" />
            Đang mở cửa
          </label>
        </div>
        <Group title="Tiện ích" hint="bấm 1 lần = ưu tiên, 2 lần = bắt buộc, 3 lần = bỏ">
          {AMENITIES.map((a) => {
            const m = f.amenities[a.key] ?? "off";
            return (
              <button type="button" key={a.key} className={`chip ${modeCls(m)}`}
                onClick={() => set({ amenities: { ...f.amenities, [a.key]: next[m] } })}>
                {a.label}{m === "must" ? " (bắt buộc)" : ""}
              </button>
            );
          })}
        </Group>
        <Group title="Không khí" hint="ưu tiên">
          {Object.entries(AMBIENCE).map(([k, v]) => (
            <button type="button" key={k} onClick={() => set({ ambience: toggle(f.ambience, k) })}
              className={`chip ${modeCls(f.ambience.includes(k) ? "want" : "off")}`}>{v}</button>
          ))}
        </Group>
        <Group title="Bữa" hint="ưu tiên">
          {Object.entries(MEALS).map(([k, v]) => (
            <button type="button" key={k} onClick={() => set({ meals: toggle(f.meals, k) })}
              className={`chip ${modeCls(f.meals.includes(k) ? "want" : "off")}`}>{v}</button>
          ))}
        </Group>
        <div className="flex flex-wrap gap-2 border-t border-line pt-3">
          {user && (
            <button type="button" className="btn-primary py-1.5" onClick={() => setFilters(profileFilters(user.profile))}>
              Dùng sở thích trong hồ sơ
            </button>
          )}
          <button type="button" className="chip border-line bg-white text-muted hover:border-azure" onClick={() => setFilters(noFilters(f.maxKm))}>
            Xoá bộ lọc (giữ bán kính)
          </button>
        </div>
      </div>
    </details>
  );
}
