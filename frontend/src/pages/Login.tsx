import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, type AuthResp, type Persona } from "../api";
import { useApp } from "../state";

export default function Login() {
  const { user, login } = useApp();
  const nav = useNavigate();
  const [params] = useSearchParams();
  const next = params.get("next") ?? "/cf-basic";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [personas, setPersonas] = useState<Persona[]>([]);

  useEffect(() => {
    if (user) nav(next, { replace: true });
  }, [user, nav, next]);

  useEffect(() => {
    api<{ users: Persona[] }>("/users").then((r) => setPersonas(r.users)).catch(() => setPersonas([]));
  }, []);

  const finish = (r: AuthResp) => login(r.token, r.user);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      finish(await api<AuthResp>("/auth/login", { body: { email, password } }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const demo = async (id: string) => {
    setError(null);
    try {
      finish(await api<AuthResp>("/auth/demo", { body: { yelp_user_id: id } }));
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="mx-auto grid max-w-5xl gap-10 px-4 pb-16 pt-12 md:grid-cols-2">
      <div>
        <h1 className="text-3xl font-extrabold tracking-tight">Đăng nhập</h1>
        <p className="mt-2 text-sm text-muted">Bạn cần đăng nhập để xem gợi ý nhà hàng.</p>
        <form className="mt-6 space-y-4" onSubmit={submit}>
          <label className="block text-sm font-semibold">Email
            <input className="input mt-1" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
          </label>
          <label className="block text-sm font-semibold">Mật khẩu
            <input className="input mt-1" type="password" required value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" />
          </label>
          {error && <p className="text-sm font-medium text-warn" role="alert">{error}</p>}
          <button className="btn-primary w-full" disabled={busy}>Đăng nhập</button>
        </form>
        <p className="mt-4 text-sm">
          Chưa có tài khoản? <Link to="/register" className="font-semibold text-azure hover:underline">Đăng ký</Link>
        </p>
      </div>
      <div>
        <h2 className="text-lg font-bold">Hoặc dùng thử với một người dùng Yelp thật</h2>
        <p className="mt-1 text-sm text-muted">
          Tài khoản demo lấy lịch sử Yelp của người đó (trước mốc dữ liệu). Quán họ thật sự đến sau mốc sẽ được tô xanh trong danh sách gợi ý.
        </p>
        <ul className="mt-3 max-h-[26rem] space-y-1.5 overflow-y-auto">
          {personas.map((p) => (
            <li key={p.yelp_user_id}>
              <button onClick={() => demo(p.yelp_user_id)}
                className="flex w-full items-baseline justify-between gap-2 rounded-lg border border-line bg-white px-3 py-2 text-left text-sm hover:border-azure">
                <span className="font-medium">{p.name}</span>
                <span className="text-xs text-muted">{p.group} · {p.n_history} quán</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
