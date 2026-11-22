import { StrictMode, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import "./index.css";
import { Header, Spinner } from "./components";
import Algo from "./pages/Algo";
import Knowledge from "./pages/Knowledge";
import Login from "./pages/Login";
import Profile from "./pages/Profile";
import Register from "./pages/Register";
import Restaurant from "./pages/Restaurant";
import { AppProvider, useApp } from "./state";

/** Recommendations are only shown to logged-in customers. */
function RequireAuth({ children }: { children: ReactNode }) {
  const { user, ready } = useApp();
  const loc = useLocation();
  if (!ready) return <div className="mx-auto max-w-5xl p-6"><Spinner /></div>;
  if (!user) return <Navigate to={`/login?next=${encodeURIComponent(loc.pathname)}`} replace />;
  return <>{children}</>;
}

const guarded = (el: ReactNode) => <RequireAuth>{el}</RequireAuth>;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AppProvider>
      <BrowserRouter>
        <Header />
        <main>
          <Routes>
            <Route path="/login" element={<Login />} />
            <Route path="/register" element={<Register />} />
            <Route path="/cf-basic" element={guarded(<Algo key="cf_basic" algo="cf_basic" />)} />
            <Route path="/cf-advanced" element={guarded(<Algo key="cf_advanced" algo="cf_advanced" />)} />
            <Route path="/content" element={guarded(<Algo key="content" algo="content" />)} />
            <Route path="/st-hft" element={guarded(<Algo key="st_hft" algo="st_hft" />)} />
            <Route path="/st-als" element={guarded(<Algo key="st_als" algo="st_als" />)} />
            <Route path="/st-lightgcn" element={guarded(<Algo key="st_lightgcn" algo="st_lightgcn" />)} />
            <Route path="/knowledge" element={guarded(<Knowledge />)} />
            <Route path="/profile" element={guarded(<Profile />)} />
            <Route path="/r/:id" element={guarded(<Restaurant />)} />
            <Route path="*" element={<Navigate to="/cf-basic" replace />} />
          </Routes>
        </main>
        <footer className="border-t border-line py-6 text-center text-xs text-muted">
          Đồ án IT4613 Hệ gợi ý, SOICT HUST. Dữ liệu: Yelp Open Dataset (chỉ dùng cho mục đích học thuật). Bản đồ: OpenStreetMap.
        </footer>
      </BrowserRouter>
    </AppProvider>
  </StrictMode>,
);
