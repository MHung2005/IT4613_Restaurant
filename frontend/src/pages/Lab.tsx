import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Restaurant, type User } from "../api";
import { Empty, MapPanel, RestaurantItem, Spinner } from "../components";
import { useApp } from "../state";

type Persona = { yelp_user_id: string; name: string; group: string; n_history: number; n_test_likes: number };
type ModelOut = { items: Restaurant[]; hits: number; precision: number; recall: number };
type Compare = {
  user: { yelp_user_id: string; name: string; n_history: number; center: [number, number] };
  history: Restaurant[];
  future: Restaurant[];
  models: Record<string, ModelOut>;
  cutoff: string;
};
type ResultRow = Record<string, number | string>;

const MODEL_VI: Record<string, string> = {
  Pop: "Phổ biến", BayesRating: "Điểm Bayes", GeoPop: "Phổ biến gần", ItemKNN: "Item-kNN", UserKNN: "User-kNN",
  EASE: "EASE", ALS: "ALS (implicit MF)", BPR: "BPR", FunkSVD: "Funk SVD", "SVD++": "SVD++", Content: "Nội dung",
  "Hybrid-Weighted": "Hybrid trọng số", "Hybrid-Switching": "Hybrid chuyển mạch", "LTR-LambdaMART": "Hybrid LambdaMART",
  "Hybrid-LTR": "Hybrid LambdaMART",
};

function Bars({ rows, metric }: { rows: ResultRow[]; metric: string }) {
  const max = Math.max(...rows.map((r) => Number(r[metric]) || 0), 1e-9);
  const sorted = [...rows].sort((a, b) => Number(b[metric]) - Number(a[metric]));
  return (
    <div className="space-y-1">
      {sorted.map((r) => (
        <div key={String(r.model)} className="grid grid-cols-[150px_1fr_64px] items-center gap-2 text-sm" title={`${r.model}: ${Number(r[metric]).toFixed(4)}`}>
          <span className="truncate text-right font-medium">{MODEL_VI[String(r.model)] ?? r.model}</span>
          <div className="h-3.5 rounded-r bg-azure-soft">
            <div className="h-3.5 rounded-r bg-azure" style={{ width: `${(100 * Number(r[metric])) / max}%` }} />
          </div>
          <span className="tabular-nums text-muted">{Number(r[metric]).toFixed(4)}</span>
        </div>
      ))}
    </div>
  );
}

export default function Lab() {
  const { login } = useApp();
  const nav = useNavigate();
  const [personas, setPersonas] = useState<Persona[] | null>(null);
  const [cutoff, setCutoff] = useState("");
  const [sel, setSel] = useState<string | null>(null);
  const [cmp, setCmp] = useState<Compare | null>(null);
  const [results, setResults] = useState<Record<string, ResultRow[]> | null>(null);
  const [metric, setMetric] = useState("ndcg@10");
  const [hovered, setHovered] = useState<string | null>(null);
  const [customId, setCustomId] = useState("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const fail = (e: Error) => setErr(e.message);
    api<{ personas: Persona[]; cutoff: string }>("/lab/personas")
      .then((r) => { setPersonas(r.personas); setCutoff(r.cutoff); })
      .catch((e) => { setPersonas([]); fail(e); });
    api<{ results: Record<string, ResultRow[]> }>("/lab/results")
      .then((r) => setResults(r.results))
      .catch((e) => { setResults({}); fail(e); });
  }, []);

  const open = (id: string) => {
    setSel(id);
    setCmp(null);
    setErr(null);
    api<Compare>(`/lab/compare/${id}`).then(setCmp).catch((e) => setErr(e.message));
  };

  const loginAs = async (id: string) => {
    try {
      const r = await api<{ token: string; user: User }>("/auth/demo", { body: { yelp_user_id: id } });
      login(r.token, r.user);
      nav("/");
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const groups = personas ? [...new Set(personas.map((p) => p.group))] : [];
  const main = results?.test_main ?? [];

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-8">
      <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl">Lab đánh giá</h1>
      <p className="mt-2 max-w-3xl text-[15px] leading-relaxed text-muted">
        Mô hình trên web chỉ học từ dữ liệu trước ngày {cutoff || "…"}. Chọn một user Yelp thật để xem mỗi thuật toán gợi ý gì,
        và quán nào user đó <span className="font-semibold text-hit">thực sự đã đến và chấm ≥ 4★</span> hoặc{" "}
        <span className="font-semibold text-gold">đã đến</span> sau mốc này (6 tháng tiếp theo, mô hình chưa từng thấy).
      </p>

      <section className="mt-8">
        <h2 className="border-b-2 border-ink pb-1.5 text-xl font-bold">Chọn user Yelp</h2>
        {!personas && <Spinner />}
        <div className="mt-3 grid gap-6 md:grid-cols-3">
          {groups.map((g) => (
            <div key={g}>
              <h3 className="mb-1.5 text-sm font-bold">{g}</h3>
              <ul className="space-y-1">
                {personas!.filter((p) => p.group === g).map((p) => (
                  <li key={p.yelp_user_id}>
                    <button onClick={() => open(p.yelp_user_id)}
                      className={`w-full rounded-lg border px-3 py-2 text-left text-sm ${sel === p.yelp_user_id ? "border-azure bg-azure-soft" : "border-line bg-white hover:border-azure"}`}>
                      <span className="font-semibold">{p.name}</span>
                      <span className="block text-xs text-muted">{p.n_history} quán trong lịch sử, {p.n_test_likes} quán thích về sau</span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <form className="mt-4 flex max-w-lg gap-2" onSubmit={(e) => { e.preventDefault(); if (customId) open(customId.trim()); }}>
          <input className="input" placeholder="hoặc nhập yelp user_id bất kỳ" value={customId} onChange={(e) => setCustomId(e.target.value)} />
          <button className="btn-ghost">Xem</button>
        </form>
      </section>

      {err && <div className="mt-6"><Empty>{err}</Empty></div>}
      {sel && !cmp && !err && <Spinner label="Đang chạy các thuật toán…" />}
      {cmp && (
        <section className="mt-10">
          <div className="flex flex-wrap items-baseline justify-between gap-3 border-b-2 border-ink pb-1.5">
            <h2 className="text-xl font-bold">{cmp.user.name}: {cmp.user.n_history} quán trước mốc, {cmp.future.length} quán sau mốc</h2>
            <button className="btn-primary" onClick={() => loginAs(cmp.user.yelp_user_id)}>Dùng website với tư cách user này</button>
          </div>
          <div className="mt-4 grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
            <div className="grid gap-6 md:grid-cols-2">
              {Object.entries(cmp.models).map(([name, m]) => (
                <div key={name}>
                  <div className="flex items-baseline justify-between border-b border-ink pb-1">
                    <h3 className="font-bold">{MODEL_VI[name] ?? name}</h3>
                    <span className={`text-sm font-bold ${m.hits ? "text-hit" : "text-muted"}`}>{m.hits} trúng / 10</span>
                  </div>
                  <ol>
                    {m.items.map((r, i) => (
                      <RestaurantItem key={r.business_id} r={r} rank={i + 1} showFeedback={false} active={hovered === r.business_id} onHover={setHovered} />
                    ))}
                  </ol>
                </div>
              ))}
            </div>
            <aside className="space-y-6">
              <div className="h-80"><MapPanel items={[...cmp.history.slice(0, 15), ...cmp.future]} hovered={hovered} onHover={setHovered} /></div>
              <div>
                <h3 className="border-b border-ink pb-1 font-bold">Sau mốc (đáp án, mô hình không thấy)</h3>
                <ol>{cmp.future.map((r) => <RestaurantItem key={r.business_id} r={{ ...r, hit: (r.user_stars ?? 0) >= 4 ? "liked" : "visited" }} showFeedback={false} />)}</ol>
              </div>
              <div>
                <h3 className="border-b border-ink pb-1 font-bold">Lịch sử trước mốc (đầu vào)</h3>
                <ol>{cmp.history.map((r) => <RestaurantItem key={r.business_id} r={r} showFeedback={false} />)}</ol>
              </div>
            </aside>
          </div>
        </section>
      )}

      <section className="mt-14">
        <h2 className="border-b-2 border-ink pb-1.5 text-xl font-bold">Kết quả thực nghiệm offline (tập test 07–12/2019)</h2>
        {!results && <Spinner />}
        {results && !main.length && <Empty>Chưa có kết quả. Chạy <code>python -m recsys.experiments.run</code>.</Empty>}
        {main.length > 0 && (
          <div className="mt-4 grid gap-8 lg:grid-cols-2">
            <div>
              <div className="mb-3 flex flex-wrap gap-1.5">
                {["ndcg@10", "recall@20", "hr@10", "ndcg@10_cold", "ndcg@10_warm", "coverage@10", "novelty@10"].map((m) => (
                  <button key={m} onClick={() => setMetric(m)} className={`chip ${metric === m ? "border-azure bg-azure text-white" : "border-line bg-white"}`}>{m}</button>
                ))}
              </div>
              <Bars rows={main} metric={metric} />
              <p className="mt-3 text-xs text-muted">
                Xếp hạng trên toàn bộ {main[0] && "~12 nghìn"} quán (không lấy mẫu). “cold” = user có ≤ 4 tương tác trước mốc.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm tabular-nums">
                <thead>
                  <tr className="border-b-2 border-ink text-left">
                    <th className="py-1">Mô hình</th><th>NDCG@10</th><th>Recall@20</th><th>HR@10</th><th>Coverage</th><th>RMSE</th>
                  </tr>
                </thead>
                <tbody>
                  {main.map((r) => (
                    <tr key={String(r.model)} className="border-b border-line">
                      <td className="py-1 font-medium">{MODEL_VI[String(r.model)] ?? r.model}</td>
                      <td>{Number(r["ndcg@10"]).toFixed(4)}</td>
                      <td>{Number(r["recall@20"]).toFixed(4)}</td>
                      <td>{Number(r["hr@10"]).toFixed(3)}</td>
                      <td>{Number(r["coverage@10"]).toFixed(3)}</td>
                      <td>{r.rmse ? Number(r.rmse).toFixed(3) : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
