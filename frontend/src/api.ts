export type Restaurant = {
  business_id: string;
  name: string;
  categories: string[];
  stars: number;
  review_count: number;
  price: number | null;
  address: string;
  city: string;
  latitude: number;
  longitude: number;
  distance_km: number;
  open_now: boolean | null;
  is_open_business: boolean;
  score: number | null;
  reasons: string[];
  hit?: "liked" | "visited" | null;
  user_stars?: number;
};

export type Row = { key: string; title: string; method: string; items: Restaurant[] };

export type User = {
  id: number;
  name: string;
  email: string | null;
  yelp_user_id: string | null;
  prefs: { categories?: string[]; price_max?: number | null; attributes?: string[] };
  n_interactions: number;
  n_yelp_history: number;
};

export type Meta = {
  city_center: [number, number];
  locations: { name: string; lat: number; lon: number }[];
  categories: string[];
  cutoff: string;
  n_restaurants: number;
  n_cf_items: number;
  constraint_labels: Record<string, string>;
  critiques: Record<string, string>;
};

export type ConstraintIn = { key: string; value: unknown; required: boolean };

const TOKEN_KEY = "philly-token";

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(t: string | null) {
  try {
    if (t) localStorage.setItem(TOKEN_KEY, t);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable: stay logged in for this tab only */
  }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function api<T>(path: string, opts: { method?: string; body?: unknown } = {}): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`/api${path}`, {
    method: opts.method ?? (opts.body ? "POST" : "GET"),
    headers,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    let msg = `Lỗi ${res.status}`;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : msg;
    } catch {
      /* keep default message */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
}

export const price = (p: number | null) => (p ? "$".repeat(p) : "giá chưa rõ");
