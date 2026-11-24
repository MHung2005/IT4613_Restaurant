import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, price, type AuthResp, type Restaurant, type UserProfile } from "../api";
import { Empty, Spinner, Stars } from "../components";
import { EMPTY_PROFILE, PrefsForm } from "../prefs";
import { useApp } from "../state";

const MIN_RATINGS = 3;
const STEPS = ["Tài khoản", "Sở thích", "Chấm điểm quán"];

/** Signup form: account, preference questions, then rate a few restaurants. Everything is sent in one request. */
export default function Register() {
  const { user, login, place } = useApp();
  const nav = useNavigate();
  const [step, setStep] = useState(0);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [password2, setPassword2] = useState("");
  const [profile, setProfile] = useState<UserProfile>(() => EMPTY_PROFILE(place));
  const [seeds, setSeeds] = useState<Restaurant[] | null>(null);
  const [ratings, setRatings] = useState<Record<string, number>>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (user) nav("/st-hft", { replace: true });
  }, [user, nav]);

  const next = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (step === 0) {
      if (password !== password2) return setError("Mật khẩu nhập lại không khớp");
      return setStep(1);
    }
    if (step === 1) {
      if (!profile.categories.length) return setError("Hãy chọn ít nhất một loại món");
      setStep(2);
      setSeeds(null);
      try {
        setSeeds((await api<{ items: Restaurant[] }>("/signup/seeds", { body: profile })).items);
      } catch (err) {
        setError((err as Error).message);
        setSeeds([]);
      }
      return;
    }
    const rated = Object.entries(ratings).map(([business_id, stars]) => ({ business_id, stars }));
    if (rated.length < MIN_RATINGS) return setError(`Hãy chấm ít nhất ${MIN_RATINGS} quán`);
    setBusy(true);
    try {
      const r = await api<AuthResp>("/auth/register", { body: { name, email, password, profile, ratings: rated } });
      login(r.token, r.user);
      nav("/st-hft");
    } catch (err) {
      setError((err as Error).message);
      if ((err as Error).message.includes("Email")) setStep(0);
    } finally {
      setBusy(false);
    }
  };

  const n = Object.keys(ratings).length;
  return (
    <div className="mx-auto max-w-3xl px-4 pb-16 pt-10">
      <h1 className="text-3xl font-extrabold tracking-tight">Đăng ký tài khoản</h1>
      <p className="mt-2 text-[15px] text-muted">
        Các câu trả lời dưới đây là dữ liệu đầu vào để gợi ý cho bạn ngay từ lần đầu: sở thích dùng cho gợi ý dựa trên tri thức,
        các quán bạn chấm là lịch sử cho ba mô hình không-thời gian (ST_HFT, ST_ALS, ST_LightGCN).
      </p>
      <ol className="mt-5 flex gap-2 text-sm" aria-label="Các bước">
        {STEPS.map((s, i) => (
          <li key={s} aria-current={i === step ? "step" : undefined}
            className={`flex-1 rounded-lg border px-3 py-2 ${i === step ? "border-azure bg-azure-soft font-semibold text-azure-deep" : i < step ? "border-line bg-white text-ink" : "border-line text-muted"}`}>
            {i + 1}. {s}
          </li>
        ))}
      </ol>

      <form className="mt-6" onSubmit={next}>
        {step === 0 && (
          <div className="max-w-md space-y-4">
            <label className="block text-sm font-semibold">Họ tên
              <input className="input mt-1" required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
            </label>
            <label className="block text-sm font-semibold">Email
              <input className="input mt-1" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
            </label>
            <label className="block text-sm font-semibold">Mật khẩu <span className="font-normal text-muted">(ít nhất 6 ký tự)</span>
              <input className="input mt-1" type="password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password" />
            </label>
            <label className="block text-sm font-semibold">Nhập lại mật khẩu
              <input className="input mt-1" type="password" required minLength={6} value={password2} onChange={(e) => setPassword2(e.target.value)} autoComplete="new-password" />
            </label>
          </div>
        )}

        {step === 1 && <PrefsForm value={profile} onChange={setProfile} />}

        {step === 2 && (
          <div>
            <h2 className="text-lg font-bold">Chấm ít nhất {MIN_RATINGS} quán bạn đã biết hoặc muốn thử</h2>
            <p className="text-sm text-muted">Chọn theo khu vực và loại món bạn vừa khai báo. Đã chấm: {n}.</p>
            {!seeds && <Spinner />}
            {seeds && seeds.length === 0 && <Empty>Không có quán nào khớp lựa chọn. Quay lại và chọn thêm loại món hoặc tăng ngân sách.</Empty>}
            <ul className="mt-2">
              {seeds?.map((r) => (
                <li key={r.business_id} className="flex flex-wrap items-center gap-3 border-b border-line py-3">
                  <div className="min-w-0 flex-1">
                    <div className="font-bold">{r.name} <Stars value={r.stars} /></div>
                    <div className="text-sm text-muted">{r.categories.join(", ")} | {price(r.price)} | {r.distance_km.toFixed(1)} km</div>
                  </div>
                  <div className="flex gap-1" role="radiogroup" aria-label={`Chấm ${r.name}`}>
                    {[1, 2, 3, 4, 5].map((v) => (
                      <button type="button" key={v} role="radio" aria-checked={ratings[r.business_id] === v}
                        onClick={() => setRatings((x) => {
                          const y = { ...x };
                          if (y[r.business_id] === v) delete y[r.business_id];
                          else y[r.business_id] = v;
                          return y;
                        })}
                        className={`h-8 w-8 rounded-md border text-sm font-bold ${ratings[r.business_id] && v <= ratings[r.business_id] ? "border-gold bg-gold" : "border-line bg-white text-muted hover:border-gold"}`}>{v}</button>
                    ))}
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}

        {error && <p className="mt-4 text-sm font-medium text-warn" role="alert">{error}</p>}
        <div className="mt-8 flex gap-2">
          {step > 0 && <button type="button" className="btn-ghost" onClick={() => { setError(null); setStep(step - 1); }}>Quay lại</button>}
          <button className="btn-primary" disabled={busy}>
            {step < 2 ? "Tiếp tục" : `Hoàn tất đăng ký (${n}/${MIN_RATINGS} quán)`}
          </button>
        </div>
      </form>
      <p className="mt-6 text-sm">Đã có tài khoản? <Link to="/login" className="font-semibold text-azure hover:underline">Đăng nhập</Link></p>
    </div>
  );
}
