import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, type User } from "../api";
import { useApp } from "../state";

type AuthResp = { token: string; user: User };

export default function Auth() {
  const { login } = useApp();
  const nav = useNavigate();
  const [params] = useSearchParams();
  const next = params.get("next") ?? "/";
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const r = await api<AuthResp>(`/auth/${mode}`, { body: mode === "login" ? { email, password } : { email, name, password } });
      login(r.token, r.user);
      nav(mode === "register" ? "/start" : next);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-md px-4 pb-16 pt-12">
      <h1 className="text-3xl font-extrabold tracking-tight">{mode === "login" ? "Đăng nhập" : "Tạo tài khoản"}</h1>
      <p className="mt-2 text-sm text-muted">
        Tài khoản lưu các lượt thích, chấm sao và lịch sử xem, để gợi ý thay đổi theo bạn.
      </p>
      <form className="mt-6 space-y-4" onSubmit={submit}>
        <label className="block text-sm font-semibold">
          Email
          <input className="input mt-1" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
        </label>
        {mode === "register" && (
          <label className="block text-sm font-semibold">
            Tên hiển thị
            <input className="input mt-1" required value={name} onChange={(e) => setName(e.target.value)} />
          </label>
        )}
        <label className="block text-sm font-semibold">
          Mật khẩu {mode === "register" && <span className="font-normal text-muted">(ít nhất 6 ký tự)</span>}
          <input className="input mt-1" type="password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete={mode === "login" ? "current-password" : "new-password"} />
        </label>
        {error && <p className="text-sm font-medium text-warn">{error}</p>}
        <button className="btn-primary w-full" disabled={busy}>{mode === "login" ? "Đăng nhập" : "Tạo tài khoản"}</button>
      </form>
      <p className="mt-4 text-sm">
        {mode === "login" ? "Chưa có tài khoản? " : "Đã có tài khoản? "}
        <button className="font-semibold text-azure hover:underline" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "Tạo tài khoản" : "Đăng nhập"}
        </button>
      </p>
      <p className="mt-6 rounded-xl border border-line bg-white p-4 text-sm text-muted">
        Muốn thử ngay với lịch sử thật? Vào <Link to="/lab" className="font-semibold text-azure hover:underline">Lab đánh giá</Link> và đăng nhập bằng một user Yelp mẫu.
      </p>
    </div>
  );
}
