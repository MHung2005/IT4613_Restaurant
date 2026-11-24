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
  /** HFT and ST-HFT: keywords of the restaurant's dominant topic (from theta_i) */
  topics?: string[];
  /** ST-HFT only: fit with the user's usual dining areas (2D KDE density in 0..1) */
  // level/label come from km_to_usual vs the KDE bandwidth (<= h high, <= 2h mid); value/percentile are the KDE density
  // and its rank among all restaurants of the user's universe (tooltip only)
  area_fit?: { value: number; percentile: number; level: "high" | "mid" | "low"; label: string; km_to_usual: number };
};

/** The hybrids of the evolution: knowledge-based filter + Item-kNN (method 2), HFT (3) or ST-HFT (4) ranking. */
export type AlgoKey = "item_knn" | "hft" | "st_hft";

export type AlgoInfo = { title: string; method: string; description: string };

/** A minimal relaxation of the required constraints (knowledge base), with its Vietnamese description. */
export type Relaxation = { remove: string[]; change: Record<string, unknown>; n_results: number; text: string };

export type Recommendation = AlgoInfo & {
  algorithm: AlgoKey;
  n_history: number;
  items: Restaurant[];
  /** hybrid: restaurants of the model's universe (minus the history) that pass every required constraint */
  n_candidates: number;
  constraints: { key: string; label: string; required: boolean }[];
  relaxations: Relaxation[];
  hits?: number;
  n_future_likes?: number;
  ms: number;
};

export type Persona = { yelp_user_id: string; name: string; group: string; n_history: number; n_test_likes: number };

export type Meta = {
  city_center: [number, number];
  locations: { name: string; lat: number; lon: number }[];
  categories: string[];
  cutoff: string;
  n_restaurants: number;
  n_cf_items: number;
  algorithms: Record<AlgoKey, AlgoInfo>;
  constraint_labels: Record<string, string>;
  critiques: Record<string, string>;
};

export type ConstraintIn = { key: string; value: unknown; required: boolean };

export type Place = { name: string; lat: number; lon: number };

/** Answers of the signup form (editable later on the profile page). */
export type UserProfile = {
  location: Place;
  categories: string[];
  price_max: number | null;
  attributes: string[];
  ambience: string[];
  meals: string[];
  max_km: number;
};

export type User = {
  id: number;
  email: string;
  name: string;
  yelp_user_id: string | null;
  profile: UserProfile;
  ratings: { business_id: string; name: string; stars: number }[];
  n_yelp_history: number;
};

export type AuthResp = { token: string; user: User };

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
