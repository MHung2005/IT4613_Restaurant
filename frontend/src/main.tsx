import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import { Header } from "./components";
import Auth from "./pages/Auth";
import Home from "./pages/Home";
import Lab from "./pages/Lab";
import Me from "./pages/Me";
import Restaurant from "./pages/Restaurant";
import Search from "./pages/Search";
import Start from "./pages/Start";
import { AppProvider } from "./state";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AppProvider>
      <BrowserRouter>
        <Header />
        <main>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/search" element={<Search />} />
            <Route path="/r/:id" element={<Restaurant />} />
            <Route path="/login" element={<Auth />} />
            <Route path="/start" element={<Start />} />
            <Route path="/me" element={<Me />} />
            <Route path="/lab" element={<Lab />} />
            <Route path="*" element={<Home />} />
          </Routes>
        </main>
        <footer className="border-t border-line py-6 text-center text-xs text-muted">
          Đồ án IT4613 Hệ gợi ý, SOICT HUST. Dữ liệu: Yelp Open Dataset (chỉ dùng cho mục đích học thuật). Bản đồ: OpenStreetMap.
        </footer>
      </BrowserRouter>
    </AppProvider>
  </StrictMode>,
);
