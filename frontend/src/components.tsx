import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { CircleMarker, MapContainer, TileLayer, Tooltip, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { price, type Restaurant } from "./api";
import { useApp } from "./state";

const DAYS = ["Chủ nhật", "thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy"];

function phillyNow(): Date {
  // wall-clock time in Philadelphia rendered as a local Date (for display only)
  return new Date(new Date().toLocaleString("en-US", { timeZone: "America/New_York" }));
}

function partOfDay(h: number) {
  return h < 5 ? "đêm" : h < 11 ? "sáng" : h < 14 ? "trưa" : h < 18 ? "chiều" : "tối";
}

export function describeWhen(when: string): string {
  const d = when ? new Date(when) : phillyNow();
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${partOfDay(d.getHours())} ${DAYS[d.getDay()]} ${hh}:${mm}`;
}

/** The editable sentence at the top of the page: where and when the user is eating. */
export function ContextSentence({ lead = "Bạn đang ở" }: { lead?: string }) {
  const { meta, place, setPlace, when, setWhen } = useApp();
  const [editing, setEditing] = useState<"place" | "time" | null>(null);
  return (
    <div className="text-[1.65rem] font-bold leading-snug tracking-tight text-ink sm:text-4xl">
      {lead}{" "}
      <button className="ctx-pick" onClick={() => setEditing(editing === "place" ? null : "place")}>
        {place.name}
      </button>
      , vào{" "}
      <button className="ctx-pick" onClick={() => setEditing(editing === "time" ? null : "time")}>
        {when ? describeWhen(when) : `${describeWhen("")} (bây giờ)`}
      </button>
      .
      {editing === "place" && meta && (
        <div className="mt-3 flex flex-wrap gap-2 text-sm font-medium">
          {meta.locations.map((l) => (
            <button
              key={l.name}
              className={`chip ${l.name === place.name ? "border-azure bg-azure text-white" : "border-line bg-white hover:border-azure"}`}
              onClick={() => {
                setPlace(l);
                setEditing(null);
              }}
            >
              {l.name}
            </button>
          ))}
          <span className="self-center text-xs text-muted">hoặc bấm lên bản đồ để chọn vị trí</span>
        </div>
      )}
      {editing === "time" && (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-sm font-medium">
          <input
            type="datetime-local"
            className="input w-auto"
            value={when}
            onChange={(e) => setWhen(e.target.value)}
            aria-label="Thời điểm (giờ Philadelphia)"
          />
          <button className="btn-ghost" onClick={() => { setWhen(""); setEditing(null); }}>
            Dùng giờ hiện tại
          </button>
          <button className="btn-primary" onClick={() => setEditing(null)}>Xong</button>
        </div>
      )}
    </div>
  );
}

export function Stars({ value }: { value: number }) {
  return (
    <span className="inline-flex items-center gap-0.5 font-semibold text-ink" aria-label={`${value} sao`}>
      <svg width="13" height="13" viewBox="0 0 20 20" className="fill-gold" aria-hidden>
        <path d="M10 1.5l2.6 5.6 6.1.7-4.5 4.2 1.2 6L10 15l-5.4 3 1.2-6L1.3 7.8l6.1-.7z" />
      </svg>
      {value.toFixed(1)}
    </span>
  );
}

export function OpenBadge({ open }: { open: boolean | null }) {
  if (open === null) return <span className="text-xs text-muted">giờ mở chưa rõ</span>;
  return open ? (
    <span className="text-xs font-semibold text-hit">đang mở</span>
  ) : (
    <span className="text-xs font-semibold text-warn">đang đóng</span>
  );
}

const AREA_FIT_STYLE = {
  high: "bg-hit-soft text-hit",
  mid: "bg-gold-soft text-gold",
  low: "bg-line text-muted",
} as const;

export function RestaurantItem({
  r, rank, active, onHover, showRating = true,
}: {
  r: Restaurant; rank?: number; active?: boolean; onHover?: (id: string | null) => void; showRating?: boolean;
}) {
  const hitStyle = r.hit === "liked" ? "border-l-hit bg-hit-soft" : r.hit === "visited" ? "border-l-gold bg-gold-soft" : "border-l-transparent";
  return (
    <li
      className={`group flex gap-3 border-b border-l-4 border-b-line py-3 pl-3 pr-1 ${hitStyle} ${active ? "bg-azure-soft" : ""}`}
      onMouseEnter={() => onHover?.(r.business_id)}
      onMouseLeave={() => onHover?.(null)}
    >
      {rank !== undefined && <span className="w-6 shrink-0 pt-0.5 text-right text-sm font-bold text-muted">{rank}</span>}
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <Link to={`/r/${r.business_id}`} className="truncate text-base font-bold text-ink hover:text-azure">
            {r.name}
          </Link>
          <Stars value={r.stars} />
          <span className="text-xs text-muted">({r.review_count})</span>
          {r.hit === "liked" && <span className="text-xs font-bold text-hit">đã đến và thích (sau mốc huấn luyện)</span>}
          {r.hit === "visited" && <span className="text-xs font-bold text-gold">đã đến (sau mốc huấn luyện)</span>}
          {r.user_stars !== undefined && <span className="text-xs font-bold text-azure">user chấm {r.user_stars}★</span>}
        </div>
        <div className="mt-0.5 text-sm text-muted">
          {r.categories.join(", ")} <span className="text-line">|</span> {price(r.price)}{" "}
          <span className="text-line">|</span> {r.distance_km.toFixed(1)} km <span className="text-line">|</span>{" "}
          <OpenBadge open={r.open_now} />
        </div>
        {(r.topics?.length || r.area_fit) && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            {r.topics?.map((t) => (
              <span key={t} className="rounded-full bg-azure-soft px-2 py-0.5 text-xs font-semibold text-azure-deep">#{t}</span>
            ))}
            {r.area_fit && (
              <span
                title={`Mật độ KDE ${r.area_fit.value} (cao hơn ${Math.round(r.area_fit.percentile * 100)}% số quán trong toàn khu vực) · cách quán bạn thích gần nhất ${r.area_fit.km_to_usual} km`}
                className={`rounded-full px-2 py-0.5 text-xs font-bold ${
                  AREA_FIT_STYLE[r.area_fit.level]
                }`}
              >
                {r.area_fit.label}
              </span>
            )}
          </div>
        )}
        {r.reasons.length > 0 && (
          <ul className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 text-[13px] text-azure-deep">
            {r.reasons.map((x) => (
              <li key={x} className="before:mr-1 before:text-gold before:content-['◆']">{x}</li>
            ))}
          </ul>
        )}
        {showRating && (
          <div className="mt-2 opacity-90 group-hover:opacity-100">
            <RateStars id={r.business_id} name={r.name} />
          </div>
        )}
      </div>
    </li>
  );
}

/** List of restaurants with an optional map beside it. */
export function RestaurantList({ items, showRating = true, map = true }: {
  items: Restaurant[]; showRating?: boolean; map?: boolean;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const list = (
    <ol>
      {items.map((r, i) => (
        <RestaurantItem key={r.business_id} r={r} rank={i + 1} active={hovered === r.business_id}
          onHover={setHovered} showRating={showRating} />
      ))}
    </ol>
  );
  if (!map) return list;
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
      {list}
      <aside className="hidden lg:block">
        <div className="sticky top-20 h-[70vh]"><MapPanel items={items} hovered={hovered} onHover={setHovered} /></div>
      </aside>
    </div>
  );
}

function FitBounds({ points }: { points: [number, number][] }) {
  const map = useMap();
  useEffect(() => {
    if (points.length) map.fitBounds(points, { padding: [30, 30], maxZoom: 15 });
  }, [map, points]);
  return null;
}

function ClickToPick() {
  const map = useMap();
  const { setPlace } = useApp();
  useEffect(() => {
    const h = (e: { latlng: { lat: number; lng: number } }) =>
      setPlace({ name: `vị trí đã chọn (${e.latlng.lat.toFixed(3)}, ${e.latlng.lng.toFixed(3)})`, lat: e.latlng.lat, lon: e.latlng.lng });
    map.on("click", h);
    return () => {
      map.off("click", h);
    };
  }, [map, setPlace]);
  return null;
}

export function MapPanel({ items, hovered, onHover, height = "100%" }: {
  items: Restaurant[]; hovered: string | null; onHover?: (id: string | null) => void; height?: string;
}) {
  const { place } = useApp();
  const points = useMemo<[number, number][]>(
    () => [[place.lat, place.lon], ...items.map((r) => [r.latitude, r.longitude] as [number, number])],
    [items, place],
  );
  return (
    <div style={{ height }} className="overflow-hidden rounded-xl border border-line">
      <MapContainer center={[place.lat, place.lon]} zoom={13} style={{ height: "100%", width: "100%" }} scrollWheelZoom>
        <TileLayer attribution='&copy; OpenStreetMap' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        <FitBounds points={points} />
        <ClickToPick />
        <CircleMarker center={[place.lat, place.lon]} radius={9} pathOptions={{ color: "#1B2333", fillColor: "#E3A612", fillOpacity: 1, weight: 3 }}>
          <Tooltip>Vị trí của bạn</Tooltip>
        </CircleMarker>
        {items.map((r) => {
          const on = hovered === r.business_id;
          return (
            <CircleMarker
              key={r.business_id}
              center={[r.latitude, r.longitude]}
              radius={on ? 10 : 6}
              pathOptions={{ color: "#fff", weight: 2, fillColor: r.hit === "liked" ? "#1E8A5A" : on ? "#E3A612" : "#1F4E9C", fillOpacity: 0.95 }}
              eventHandlers={{ mouseover: () => onHover?.(r.business_id), mouseout: () => onHover?.(null) }}
            >
              <Tooltip direction="top">{r.name}</Tooltip>
            </CircleMarker>
          );
        })}
      </MapContainer>
    </div>
  );
}

/** 1-5 star rating saved on the account; it is added to the history the algorithms score. */
export function RateStars({ id, name }: { id: string; name: string }) {
  const { user, rate } = useApp();
  const current = user?.ratings.find((r) => r.business_id === id)?.stars ?? null;
  if (!user) return null;
  return (
    <div className="flex items-center gap-1 text-xs" role="radiogroup" aria-label={`Chấm sao ${name}`}>
      <span className="mr-1 text-muted">Bạn chấm:</span>
      {[1, 2, 3, 4, 5].map((v) => (
        <button key={v} role="radio" aria-checked={current === v} onClick={() => rate(id, current === v ? null : v)}
          className={`h-6 w-6 rounded border font-bold ${current && v <= current ? "border-gold bg-gold text-ink" : "border-line bg-white text-muted hover:border-gold"}`}>
          {v}
        </button>
      ))}
    </div>
  );
}

export const NAV: { to: string; label: string; short: string }[] = [
  { to: "/cf-basic", label: "Lọc cộng tác cơ bản", short: "CF cơ bản" },
  { to: "/cf-advanced", label: "Lọc cộng tác nâng cao", short: "CF nâng cao" },
  { to: "/content", label: "Dựa trên nội dung", short: "Nội dung" },
  { to: "/st-hft", label: "HFT Không-Thời Gian (Đề xuất)", short: "ST-HFT" },
  { to: "/st-als", label: "ALS Không-Thời Gian (Đề xuất)", short: "ST-ALS" },
  { to: "/st-lightgcn", label: "LightGCN Không-Thời Gian (Đề xuất)", short: "ST-LightGCN" },
  { to: "/knowledge", label: "Dựa trên tri thức", short: "Tri thức" },
];

export function Header() {
  const { user, logout } = useApp();
  const nav = useNavigate();
  const link = ({ isActive }: { isActive: boolean }) =>
    `shrink-0 rounded-md px-3 py-1.5 text-sm font-semibold ${isActive ? "bg-azure text-white" : "text-muted hover:bg-azure-soft hover:text-ink"}`;
  return (
    <header className="sticky top-0 z-[1000] border-b border-line bg-paper/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-3 gap-y-2 px-4 py-2.5">
        <Link to="/" className="flex shrink-0 items-center gap-2 text-lg font-extrabold tracking-tight" aria-label="Ăn gì ở Philly">
          <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden><circle cx="16" cy="16" r="14" fill="#1F4E9C" /><circle cx="16" cy="16" r="6" fill="#E3A612" /></svg>
          <span>Ăn gì ở Philly</span>
        </Link>
        <div className="order-2 ml-auto flex shrink-0 items-center gap-2 md:order-3">
          {user ? (
            <>
              <NavLink to="/profile" className="max-w-[12rem] truncate rounded-lg border border-line bg-white px-3 py-1.5 text-sm font-semibold hover:border-azure">
                {user.name}
              </NavLink>
              <button className="btn-ghost py-1.5" onClick={() => { logout(); nav("/login"); }}>Đăng xuất</button>
            </>
          ) : (
            <>
              <Link to="/login" className="btn-ghost py-1.5">Đăng nhập</Link>
              <Link to="/register" className="btn-primary py-1.5">Đăng ký</Link>
            </>
          )}
        </div>
        <nav aria-label="Thuật toán gợi ý" className="order-3 -mx-1 flex w-full gap-1 overflow-x-auto px-1 md:order-2 md:w-auto md:flex-1">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={link} title={n.label}>
              <span className="hidden xl:inline">{n.label}</span>
              <span className="xl:hidden">{n.short}</span>
            </NavLink>
          ))}
        </nav>
      </div>
    </header>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-dashed border-line bg-white p-6 text-sm text-muted">{children}</div>;
}

export function Spinner({ label = "Đang tải…" }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-8 text-sm text-muted" role="status">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-azure border-t-transparent" />
      {label}
    </div>
  );
}
