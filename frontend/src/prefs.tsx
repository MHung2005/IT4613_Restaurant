import type { ReactNode } from "react";
import type { UserProfile } from "./api";
import { useApp } from "./state";

// keys are knowledge-based constraint keys (recsys/models/kb.py), so the answers can prefill a search
export const AMENITIES: { key: string; label: string }[] = [
  { key: "takeout", label: "Mang đi" },
  { key: "delivery", label: "Giao hàng" },
  { key: "reservations", label: "Đặt bàn" },
  { key: "outdoor_seating", label: "Ngồi ngoài trời" },
  { key: "good_for_kids", label: "Phù hợp trẻ em" },
  { key: "good_for_groups", label: "Đi nhóm đông" },
  { key: "wifi_free", label: "Wi-Fi miễn phí" },
  { key: "happy_hour", label: "Happy hour" },
];
export const AMBIENCE: Record<string, string> = {
  casual: "Bình dân", romantic: "Lãng mạn", intimate: "Ấm cúng", classy: "Sang trọng", trendy: "Hợp thời",
  hipster: "Hipster", upscale: "Cao cấp", divey: "Quán bình dân cũ",
};
export const MEALS: Record<string, string> = {
  breakfast: "Bữa sáng", brunch: "Brunch", lunch: "Bữa trưa", dinner: "Bữa tối", latenight: "Ăn khuya", dessert: "Tráng miệng",
};

export const EMPTY_PROFILE = (location: UserProfile["location"]): UserProfile => ({
  location, categories: [], price_max: null, attributes: [], ambience: [], meals: [], max_km: 10,
});

const toggle = (xs: string[], x: string) => (xs.includes(x) ? xs.filter((y) => y !== x) : [...xs, x]);

function Field({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <fieldset className="mt-6">
      <legend className="text-base font-bold">{title}</legend>
      {hint && <p className="mt-0.5 text-xs text-muted">{hint}</p>}
      <div className="mt-2 flex flex-wrap gap-1.5">{children}</div>
    </fieldset>
  );
}

function Chip({ on, onClick, children }: { on: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick}
      className={`chip text-sm ${on ? "border-azure bg-azure text-white" : "border-line bg-white hover:border-azure"}`}>
      {children}
    </button>
  );
}

/** The preference questions of the signup form. */
export function PrefsForm({ value, onChange }: { value: UserProfile; onChange: (p: UserProfile) => void }) {
  const { meta } = useApp();
  const set = (patch: Partial<UserProfile>) => onChange({ ...value, ...patch });
  return (
    <div>
      <Field title="Bạn thường ăn ở khu vực nào?" hint="Dùng làm vị trí mặc định khi tính khoảng cách.">
        {meta?.locations.map((l) => (
          <Chip key={l.name} on={value.location.name === l.name} onClick={() => set({ location: l })}>{l.name}</Chip>
        ))}
      </Field>
      <Field title="Đi xa tối đa" hint="Bán kính mặc định khi tìm quán.">
        {[2, 5, 10, 20].map((k) => (
          <Chip key={k} on={value.max_km === k} onClick={() => set({ max_km: k })}>{k} km</Chip>
        ))}
      </Field>
      <Field title="Loại món yêu thích (bắt buộc, chọn ít nhất 1)">
        {meta?.categories.map((c) => (
          <Chip key={c} on={value.categories.includes(c)} onClick={() => set({ categories: toggle(value.categories, c) })}>{c}</Chip>
        ))}
      </Field>
      <Field title="Ngân sách mỗi bữa">
        {[1, 2, 3, 4].map((p) => (
          <Chip key={p} on={value.price_max === p} onClick={() => set({ price_max: value.price_max === p ? null : p })}>
            tối đa {"$".repeat(p)}
          </Chip>
        ))}
      </Field>
      <Field title="Tiện ích bạn quan tâm">
        {AMENITIES.map((a) => (
          <Chip key={a.key} on={value.attributes.includes(a.key)} onClick={() => set({ attributes: toggle(value.attributes, a.key) })}>{a.label}</Chip>
        ))}
      </Field>
      <Field title="Không khí bạn thích">
        {Object.entries(AMBIENCE).map(([k, v]) => (
          <Chip key={k} on={value.ambience.includes(k)} onClick={() => set({ ambience: toggle(value.ambience, k) })}>{v}</Chip>
        ))}
      </Field>
      <Field title="Bạn hay đi ăn vào bữa nào?">
        {Object.entries(MEALS).map(([k, v]) => (
          <Chip key={k} on={value.meals.includes(k)} onClick={() => set({ meals: toggle(value.meals, k) })}>{v}</Chip>
        ))}
      </Field>
    </div>
  );
}
