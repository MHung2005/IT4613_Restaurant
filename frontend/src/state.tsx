import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, getToken, setToken, type Meta, type Place, type User } from "./api";
import { noFilters, type HybridFilters } from "./filters";

type AppState = {
  meta: Meta | null;
  user: User | null;
  ready: boolean; // false while the stored token is being checked
  place: Place;
  setPlace: (p: Place) => void;
  when: string; // "" = now (Philadelphia time), else "YYYY-MM-DDTHH:MM"
  setWhen: (w: string) => void;
  /** constraints of the hybrid history-based recommenders, shared by the three algorithm pages */
  filters: HybridFilters;
  setFilters: (f: HybridFilters) => void;
  login: (token: string, user: User) => void;
  logout: () => void;
  setUser: (u: User) => void;
  /** Rate a restaurant (1-5) or remove the rating (null); saved on the account. */
  rate: (businessId: string, stars: number | null) => Promise<void>;
};

const Ctx = createContext<AppState | null>(null);
const DEFAULT_PLACE: Place = { name: "Center City (City Hall)", lat: 39.9526, lon: -75.1652 };

export function AppProvider({ children }: { children: ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  const [place, setPlace] = useState<Place>(DEFAULT_PLACE);
  const [when, setWhen] = useState("");
  const [filters, setFilters] = useState<HybridFilters>(noFilters());

  useEffect(() => {
    api<Meta>("/meta").then(setMeta).catch(() => setMeta(null));
  }, []);

  const login = useCallback((token: string, u: User) => {
    setToken(token);
    setUser(u);
    setPlace(u.profile.location); // the area given in the signup form
    setFilters(noFilters(u.profile.max_km ?? null));
  }, []);

  const logout = useCallback(() => {
    setToken(null);
    setUser(null);
    setPlace(DEFAULT_PLACE);
    setFilters(noFilters());
  }, []);

  useEffect(() => {
    if (!getToken()) {
      setReady(true);
      return;
    }
    api<User>("/me")
      .then((u) => {
        setUser(u);
        setPlace(u.profile.location);
        setFilters(noFilters(u.profile.max_km ?? null));
      })
      .catch(() => setToken(null))
      .finally(() => setReady(true));
  }, []);

  const rate = useCallback(async (businessId: string, stars: number | null) => {
    setUser(await api<User>(`/me/ratings/${businessId}`, { method: "PUT", body: { stars } }));
  }, []);

  const value = useMemo<AppState>(
    () => ({ meta, user, ready, place, setPlace, when, setWhen, filters, setFilters, login, logout, setUser, rate }),
    [meta, user, ready, place, when, filters, login, logout, rate],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside provider");
  return v;
}
