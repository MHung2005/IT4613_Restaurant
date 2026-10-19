import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, qs, type Row } from "../api";
import { ContextSentence, Empty, MapPanel, RecRow, Spinner } from "../components";
import { useApp } from "../state";

type HomeResp = { rows: Row[]; n_history: number; meal: string; ms: number };

const MEAL_VI: Record<string, string> = {
  breakfast: "bữa sáng", lunch: "bữa trưa", dinner: "bữa tối", latenight: "ăn khuya", dessert: "ăn vặt",
};

export default function Home() {
  const { user, place, when, sessionId } = useApp();
  const [data, setData] = useState<HomeResp | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [openNow, setOpenNow] = useState(false);
  const [version, setVersion] = useState(0);

  const load = useCallback(() => {
    setError(null);
    api<HomeResp>(`/recommendations/home${qs({ lat: place.lat, lon: place.lon, when, session_id: sessionId, open_now: openNow })}`)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [place, when, sessionId, openNow]);

  useEffect(() => {
    load();
  }, [load, user, version]);

  const mapItems = data ? data.rows.slice(0, 2).flatMap((r) => r.items.slice(0, 6)) : [];
  const personal = (data?.n_history ?? 0) > 0;

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <ContextSentence />
      <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-muted">
        {personal
          ? `Danh sách dưới đây được cá nhân hoá từ ${data?.n_history} quán trong lịch sử của bạn, theo vị trí và giờ ${MEAL_VI[data?.meal ?? ""] ?? ""}. Bấm “Thích” hoặc “Không quan tâm” để danh sách thay đổi ngay.`
          : "Bạn chưa có lịch sử, nên gợi ý đang dựa trên độ phổ biến quanh vị trí của bạn."}
      </p>
      {!personal && (
        <div className="mt-4 flex flex-wrap gap-2">
          <Link to={user ? "/start" : "/login?next=/start"} className="btn-primary">Chọn sở thích và vài quán yêu thích</Link>
          <Link to="/lab" className="btn-ghost">Xem gợi ý cho một user Yelp có sẵn</Link>
        </div>
      )}
      <div className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1fr)_420px]">
        <div>
          <label className="mb-5 inline-flex cursor-pointer items-center gap-2 text-sm font-medium">
            <input type="checkbox" checked={openNow} onChange={(e) => setOpenNow(e.target.checked)} className="h-4 w-4 accent-azure" />
            Chỉ quán đang mở vào thời điểm đã chọn
          </label>
          {error && <Empty>Không tải được gợi ý: {error}. Kiểm tra backend đã chạy chưa.</Empty>}
          {!data && !error && <Spinner label="Đang tính gợi ý…" />}
          {data?.rows.map((row) => (
            <RecRow key={row.key} row={row} hovered={hovered} onHover={setHovered} onFeedback={() => setVersion((v) => v + 1)} />
          ))}
          {data && <p className="text-xs text-muted">Thời gian tính: {data.ms} ms.</p>}
        </div>
        <aside className="hidden lg:block">
          <div className="sticky top-20 h-[calc(100vh-7rem)]">
            <MapPanel items={mapItems} hovered={hovered} onHover={setHovered} />
          </div>
        </aside>
      </div>
    </div>
  );
}
