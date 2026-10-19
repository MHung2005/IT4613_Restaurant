import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, getToken, setToken, type Meta, type User } from "./api";

type Place = { name: string; lat: number; lon: number };

type AppState = {
  meta: Meta | null;
  user: User | null;
  place: Place;
  setPlace: (p: Place) => void;
  when: string; // "" = now (Philadelphia time), else "YYYY-MM-DDTHH:MM"
  setWhen: (w: string) => void;
  sessionId: string;
  login: (token: string, user: User) => void;
  logout: () => void;
  refreshUser: () => Promise<void>;
  logView: (businessId: string) => void;
};

const Ctx = createContext<AppState | null>(null);
const DEFAULT_PLACE: Place = { name: "Center City (City Hall)", lat: 39.9526, lon: -75.1652 };
const IDLE_MS = 30 * 60 * 1000;

function newSessionId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

function readSession(): string {
  try {
    const raw = sessionStorage.getItem("philly-session");
    if (raw) {
      const { id, t } = JSON.parse(raw);
      if (Date.now() - t < IDLE_MS) return id;
    }
  } catch {
    /* ignore */
  }
  return newSessionId();
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [place, setPlaceState] = useState<Place>(() => {
    try {
      const p = localStorage.getItem("philly-place");
      return p ? JSON.parse(p) : DEFAULT_PLACE;
    } catch {
      return DEFAULT_PLACE;
    }
  });
  const [when, setWhen] = useState("");
  const [sessionId, setSessionId] = useState(readSession);

  useEffect(() => {
    api<Meta>("/meta").then(setMeta).catch(() => setMeta(null));
  }, []);

  const refreshUser = useCallback(async () => {
    if (!getToken()) return setUser(null);
    try {
      setUser(await api<User>("/me"));
    } catch {
      setToken(null);
      setUser(null);
    }
  }, []);

  useEffect(() => {
    refreshUser();
  }, [refreshUser]);

  const setPlace = (p: Place) => {
    setPlaceState(p);
    try {
      localStorage.setItem("philly-place", JSON.stringify(p));
    } catch {
      /* ignore */
    }
  };

  const touchSession = useCallback(() => {
    let id = sessionId;
    try {
      const raw = sessionStorage.getItem("philly-session");
      const last = raw ? JSON.parse(raw).t : 0;
      if (Date.now() - last > IDLE_MS && raw) {
        id = newSessionId();
        setSessionId(id);
      }
      sessionStorage.setItem("philly-session", JSON.stringify({ id, t: Date.now() }));
    } catch {
      /* ignore */
    }
    return id;
  }, [sessionId]);

  const logView = useCallback(
    (businessId: string) => {
      const id = touchSession();
      api("/events", { body: { session_id: id, kind: "view", business_id: businessId } }).catch(() => {});
    },
    [touchSession],
  );

  const value = useMemo<AppState>(
    () => ({
      meta,
      user,
      place,
      setPlace,
      when,
      setWhen,
      sessionId,
      login: (token, u) => {
        setToken(token);
        setUser(u);
      },
      logout: () => {
        setToken(null);
        setUser(null);
      },
      refreshUser,
      logView,
    }),
    [meta, user, place, when, sessionId, refreshUser, logView],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside provider");
  return v;
}
