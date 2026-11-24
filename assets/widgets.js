/* Reusable lesson widgets. Include with <script src="../assets/widgets.js" defer></script>.
 *
 * 1. Multiple choice:  <div class="quiz" data-answer="2"> <p class="q">..</p> <button class="opt">..</button>x4
 *                      <p class="explain">..</p> </div>      (data-answer is the 0-based index of the right option)
 * 2. Numeric answer:   <div class="numcheck" data-answer="0.25" data-tol="0.01"> <p>..</p> <p class="fb"
 *                      data-ok="..." data-no="..."></p> </div>   (input + button are added automatically)
 * 3. Scoreboard:       <p class="scoreboard"></p>  (counts first attempts across quizzes and numchecks)
 * 4. Interactive models: <div class="widget" data-widget="decay|fusion|split|kb"></div>, see the WIDGETS table.
 */
(function () {
  const state = { total: 0, right: 0 };
  const board = () => document.querySelectorAll(".scoreboard").forEach((b) => {
    b.textContent = `Đúng ngay lần đầu: ${state.right}/${state.total} câu`;
  });

  function initQuiz(el) {
    state.total++;
    const answer = Number(el.dataset.answer);
    let first = true;
    el.querySelectorAll("button.opt").forEach((btn, i) => {
      btn.addEventListener("click", () => {
        if (el.classList.contains("done")) return;
        if (i === answer) {
          btn.classList.add("right");
          el.classList.add("done");
          if (first) state.right++;
          board();
        } else {
          btn.classList.add("wrong");
        }
        first = false;
      });
    });
  }

  function initNum(el) {
    state.total++;
    const answer = Number(el.dataset.answer), tol = Number(el.dataset.tol || 0.01);
    const fb = el.querySelector(".fb");
    const row = document.createElement("p");
    row.innerHTML = '<input type="text" inputmode="decimal" placeholder="đáp số"><button type="button">Kiểm tra</button>';
    el.insertBefore(row, fb);
    const input = row.querySelector("input");
    let first = true, solved = false;
    const check = () => {
      if (solved) return;
      const v = Number(String(input.value).replace(",", "."));
      const ok = Number.isFinite(v) && Math.abs(v - answer) <= tol;
      fb.className = "fb show " + (ok ? "ok" : "no");
      fb.textContent = ok ? (fb.dataset.ok || "Đúng.") : (fb.dataset.no || "Chưa đúng, thử lại.");
      if (ok) { solved = true; if (first) state.right++; board(); }
      first = false;
    };
    row.querySelector("button").addEventListener("click", check);
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") check(); });
  }

  // ---------------------------------------------------------------- math helpers mirroring spatiotemporal.py
  const decay = (dt, H) => Math.exp(-Math.LN2 / H * Math.max(dt, 0));
  const zscore = (xs) => {
    const m = xs.reduce((a, b) => a + b, 0) / xs.length;
    const v = xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length;
    return xs.map((x) => (x - m) / Math.sqrt(v + 1e-9));
  };
  const fmt = (x, d = 2) => (Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(1) : x.toFixed(d));

  function slider(parent, label, min, max, step, value, unit) {
    const l = document.createElement("label");
    l.innerHTML = `<span style="min-width:9rem">${label}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output></output>`;
    parent.appendChild(l);
    const input = l.querySelector("input"), out = l.querySelector("output");
    const get = () => Number(input.value);
    const show = () => { out.textContent = get() + (unit || ""); };
    show();
    return { input, get, show };
  }

  const WIDGETS = {
    // decay_weight(dt, H) = exp(-ln2/H * dt)
    decay(el) {
      const dt = slider(el, "Tuổi review Δt", 0, 2000, 10, 365, " ngày");
      const H = slider(el, "Chu kỳ bán rã H", 30, 1000, 5, 365, " ngày");
      const res = document.createElement("p");
      el.appendChild(res);
      const draw = () => {
        dt.show(); H.show();
        const w = decay(dt.get(), H.get());
        res.innerHTML = `w<sub>time</sub> = exp(−ln2 / ${H.get()} × ${dt.get()}) = <b>${w.toFixed(3)}</b>` +
          ` &nbsp;·&nbsp; tương đương ${(dt.get() / H.get()).toFixed(2)} chu kỳ bán rã`;
      };
      [dt, H].forEach((s) => s.input.addEventListener("input", draw));
      draw();
    },

    // fuse(): (1-b) z(pref) + b z(log(p_KDE + eps)), here with a one-point KDE around the user's usual area
    fusion(el) {
      const items = JSON.parse(el.dataset.items);
      const beta = slider(el, "β (beta_geo)", 0, 1, 0.05, Number(el.dataset.beta || 0.25));
      const h = slider(el, "Băng thông h", 0.3, 5, 0.1, Number(el.dataset.h || 1.5), " km");
      const table = document.createElement("table");
      el.appendChild(table);
      const draw = () => {
        beta.show(); h.show();
        const b = beta.get(), hh = h.get();
        const dens = items.map((it) => Math.exp(-(it.d * it.d) / (2 * hh * hh)));
        const logk = dens.map((p) => Math.log(p + 1e-8));
        const zp = zscore(items.map((it) => it.pref)), zk = zscore(logk);
        const score = zp.map((z, i) => (1 - b) * z + b * zk[i]);
        const order = score.map((s, i) => i).sort((a, c) => score[c] - score[a]);
        const rank = []; order.forEach((i, r) => { rank[i] = r + 1; });
        table.innerHTML = "<tr><th>Quán</th><th class=num>pref</th><th class=num>d (km)</th><th class=num>p_KDE</th>" +
          "<th class=num>log p</th><th class=num>z(pref)</th><th class=num>z(log p)</th><th class=num>score</th><th class=num>hạng</th></tr>" +
          order.map((i) => `<tr class="${rank[i] === 1 ? "top" : ""}"><td>${items[i].name}</td><td class=num>${items[i].pref.toFixed(1)}</td>` +
            `<td class=num>${items[i].d}</td><td class=num>${fmt(dens[i], 3)}</td><td class=num>${logk[i].toFixed(2)}</td>` +
            `<td class=num>${zp[i].toFixed(2)}</td><td class=num>${zk[i].toFixed(2)}</td><td class=num><b>${score[i].toFixed(2)}</b></td>` +
            `<td class=num>${rank[i]}</td></tr>`).join("");
      };
      [beta, h].forEach((s) => s.input.addEventListener("input", draw));
      draw();
    },

    // make_split() on a toy table: data-rows='[{"u","i","stars","date"}]', data-minusers, data-end, data-cutoff.
    // fit = date < cutoff, latest per pair; universe = items with >= minusers fit users; target = first per pair in
    // [cutoff, end); relevant = known user, universe item, unseen before cutoff, stars >= 4 (Split.heldout).
    split(el) {
      const rows = JSON.parse(el.dataset.rows).map((r, k) => ({ ...r, k: k + 1 }));
      const minUsers = Number(el.dataset.minusers || 10), end = el.dataset.end;
      const months = [];
      for (let y = 2016; y <= 2020; y++) for (let m = 1; m <= 12; m++) months.push(`${y}-${String(m).padStart(2, "0")}-01`);
      const startIdx = months.indexOf(el.dataset.cutoff);
      const l = document.createElement("label");
      l.innerHTML = `<span style="min-width:9rem">Mốc cắt (cutoff)</span><input type="range" min="0" max="${months.length - 1}" value="${startIdx}"><output></output>`;
      el.appendChild(l);
      const input = l.querySelector("input"), out = l.querySelector("output");
      const t1 = document.createElement("table"), cap = document.createElement("p"), t2 = document.createElement("table");
      el.append(t1, cap, t2);
      const draw = () => {
        const cut = months[Number(input.value)];
        out.textContent = cut;
        const note = {};
        const fit = rows.filter((r) => r.date < cut).sort((a, b) => (a.date < b.date ? -1 : 1));
        const latest = new Map();
        fit.forEach((r) => { const key = r.u + "|" + r.i; if (latest.has(key)) note[latest.get(key).k] = "bị ghi đè bởi đánh giá mới hơn"; latest.set(key, r); });
        const users = {};
        latest.forEach((r) => { (users[r.i] = users[r.i] || new Set()).add(r.u); });
        const items = Object.keys(users).filter((i) => users[i].size >= minUsers).sort();
        const X = [...latest.values()].filter((r) => items.includes(r.i));
        latest.forEach((r) => { if (!items.includes(r.i)) note[r.k] = `quán ${r.i} chỉ có ${users[r.i].size} người (&lt; ${minUsers}): bị loại`; });
        const us = [...new Set(X.map((r) => r.u))].sort();
        const seen = new Set(X.map((r) => r.u + "|" + r.i));
        const firstT = new Map();
        rows.filter((r) => r.date >= cut && r.date < end).sort((a, b) => (a.date < b.date ? -1 : 1))
          .forEach((r) => { const key = r.u + "|" + r.i; if (firstT.has(key)) note[r.k] = "không phải lần đầu trong test: bỏ"; else firstT.set(key, r); });
        firstT.forEach((r) => {
          const why = !us.includes(r.u) ? "người dùng chưa có trong X" : !items.includes(r.i) ? "quán ngoài vũ trụ" :
            seen.has(r.u + "|" + r.i) ? "đã đánh giá trước cutoff" : r.stars < 4 ? "&lt; 4★" : "";
          note[r.k] = why ? `target, không relevant (${why})` : "<b>relevant</b> (heldout)";
        });
        const phase = (r) => (r.date < cut ? "huấn luyện" : r.date < end ? "test" : "ngoài dữ liệu");
        rows.forEach((r) => { if (r.date >= end) note[r.k] = "sau TEST_END: ETL không giữ"; });
        t1.innerHTML = "<tr><th>#</th><th>Người</th><th>Quán</th><th class=num>Sao</th><th>Ngày</th><th>Giai đoạn</th><th>Xử lý</th></tr>" +
          rows.map((r) => `<tr><td>${r.k}</td><td>${r.u}</td><td>${r.i}</td><td class=num>${r.stars}</td><td class=mono>${r.date}</td>` +
            `<td>${phase(r)}</td><td>${note[r.k] || (phase(r) === "huấn luyện" ? "vào X" : "")}</td></tr>`).join("");
        cap.innerHTML = `Ma trận <code>X</code> (số sao) kèm <code>T</code> (ngày, chữ nhỏ): ${us.length} người × ${items.length} quán`;
        t2.innerHTML = `<tr><th></th>${items.map((i) => `<th class=num>${i}</th>`).join("")}</tr>` +
          us.map((u) => `<tr><td>${u}</td>${items.map((i) => { const r = X.find((x) => x.u === u && x.i === i);
            return `<td class=num>${r ? `<b>${r.stars}</b><br><span class=mono style="color:var(--muted)">${r.date}</span>` : "·"}</td>`; }).join("")}</tr>`).join("");
      };
      input.addEventListener("input", draw);
      draw();
    },

    // KnowledgeBase on a toy catalogue, mirroring kb.py: data-items='[{name,d,price|null,stars,pop,cats,<bool keys>}]',
    // data-constraints='[{key,v,label,mode:"req"|"opt"|"off"}]', data-min (MIN_RESULTS). Shows the three-valued
    // matrix S, the required filter, the minimal relaxations (when too few pass) and the MAUT utility.
    kb(el) {
      const items = JSON.parse(el.dataset.items), cons = JSON.parse(el.dataset.constraints);
      const minRes = Number(el.dataset.min || 5);
      const PRIO = { outdoor_seating: 3, min_rating: 4, price_max: 6, radius_km: 6, categories: 7, takeout: 3 };
      const W = { distance: 1, rating: 1, popularity: 0.5, price: 0.3, soft: 1 };
      const evalC = (c, it, v = c.v) => {
        if (c.key === "radius_km") return it.d <= v ? 1 : 0;
        if (c.key === "price_max") return it.price == null ? NaN : it.price <= v ? 1 : 0;
        if (c.key === "min_rating") return it.stars >= v ? 1 : 0;
        if (c.key === "categories") return it.cats.some((x) => v.includes(x)) ? 1 : 0;
        return it[c.key] == null ? NaN : it[c.key] ? 1 : 0;
      };
      const passes = (row, cols) => cols.every((j) => row[j] === 1);
      const combos = (arr, k) => (k === 0 ? [[]] : arr.flatMap((x, i) => combos(arr.slice(i + 1), k - 1).map((r) => [x, ...r])));
      const loosen = (c) => (c.key === "radius_km" ? [1.5, 2, 3, 5].map((f) => Math.round(c.v * f * 10) / 10)
        : c.key === "price_max" && c.v < 4 ? [c.v + 1, c.v + 2, c.v + 3].filter((p) => p <= 4)
        : c.key === "min_rating" && c.v > 3 ? [c.v - 0.5, c.v - 1] : []);
      const ctl = document.createElement("div");
      ctl.innerHTML = cons.map((c, j) => `<label><span style="min-width:12rem">${c.label}</span><select data-j="${j}">` +
        ["req", "opt", "off"].map((m) => `<option value="${m}" ${c.mode === m ? "selected" : ""}>${{ req: "bắt buộc", opt: "ưu tiên", off: "tắt" }[m]}</option>`).join("") +
        "</select></label>").join("");
      const out = document.createElement("div");
      el.append(ctl, out);
      const mark = (s) => (Number.isNaN(s) ? '<span style="color:#8a6d00">?</span>' : s === 1 ? '<span style="color:var(--ok)">✓</span>' : '<span style="color:var(--bad)">✗</span>');
      const draw = () => {
        ctl.querySelectorAll("select").forEach((s) => { cons[Number(s.dataset.j)].mode = s.value; });
        const act = cons.filter((c) => c.mode !== "off");
        const req = act.map((c, j) => (c.mode === "req" ? j : -1)).filter((j) => j >= 0);
        const soft = act.map((c, j) => (c.mode === "opt" ? j : -1)).filter((j) => j >= 0);
        const S = items.map((it) => act.map((c) => evalC(c, it)));
        const count = (cols) => S.filter((row) => passes(row, cols)).length;
        const radius = (act.find((c) => c.key === "radius_km") || { v: 10 }).v;
        const pref = (act.find((c) => c.key === "price_max") || { v: 2 }).v;
        const U = items.map((it, i) => {
          const uD = Math.min(Math.max(1 - it.d / Math.max(radius * 1.5, 0.5), 0), 1), uR = (it.stars - 1) / 4;
          const uP = it.price == null ? 0.5 : 1 - Math.abs(it.price - pref) / 3;
          const uS = soft.length ? soft.reduce((a, j) => a + (Number.isNaN(S[i][j]) ? 0.5 : S[i][j]), 0) / soft.length : 0;
          const tot = W.distance + W.rating + W.popularity + W.price + W.soft;
          return { uD, uR, uP, uS, u: (W.distance * uD + W.rating * uR + W.popularity * it.pop + W.price * uP + W.soft * uS) / tot };
        });
        const ok = items.map((it, i) => passes(S[i], req));
        const order = items.map((_, i) => i).sort((a, b) => (ok[b] - ok[a]) || (U[b].u - U[a].u));
        let rank = 0;
        let html = `<table><tr><th>Quán</th>${act.map((c) => `<th class=num title="${c.label}">${c.label}<br><span style="font-weight:400;color:var(--muted)">${c.mode === "req" ? "bắt buộc" : "ưu tiên"}</span></th>`).join("")}` +
          "<th>Lọc</th><th class=num>u_dist</th><th class=num>u_rating</th><th class=num>u_pop</th><th class=num>u_price</th><th class=num>u_soft</th><th class=num>U</th><th class=num>hạng</th></tr>" +
          order.map((i) => `<tr class="${ok[i] && rank === 0 ? "top" : ""}" style="${ok[i] ? "" : "color:var(--muted)"}"><td>${items[i].name}</td>` +
            S[i].map((s) => `<td class=num>${mark(s)}</td>`).join("") + `<td>${ok[i] ? "qua" : "loại"}</td>` +
            [U[i].uD, U[i].uR, items[i].pop, U[i].uP, U[i].uS].map((x) => `<td class=num>${x.toFixed(2)}</td>`).join("") +
            `<td class=num><b>${U[i].u.toFixed(3)}</b></td><td class=num>${ok[i] ? ++rank : "–"}</td></tr>`).join("") + "</table>";
        const n = ok.filter(Boolean).length;
        html += `<p>${n} quán qua bộ lọc bắt buộc (ngưỡng MIN_RESULTS = ${minRes}).</p>`;
        if (n < minRes && req.length) {
          const found = [], minimal = [];
          for (let size = 1; size <= Math.min(3, req.length); size++) {
            for (const drop of combos(req, size)) {
              if (minimal.some((m) => m.every((x) => drop.includes(x)))) continue;
              const k = count(req.filter((j) => !drop.includes(j)));
              if (k >= minRes) { minimal.push(drop); found.push({ rm: drop, ch: null, n: k }); }
            }
          }
          for (const j of req) {
            for (const nv of loosen(act[j])) {
              const k = S.filter((row, i) => req.every((r) => (r === j ? evalC(act[j], items[i], nv) === 1 : row[r] === 1))).length;
              if (k >= minRes) { found.push({ rm: [], ch: [j, nv], n: k }); break; }
            }
          }
          const pr = (r) => r.rm.reduce((a, j) => a + (PRIO[act[j].key] || 3), 0);
          found.sort((a, b) => (a.rm.length + !!a.ch) - (b.rm.length + !!b.ch) || pr(a) - pr(b) || b.n - a.n);
          html += found.length ? "<p><b>Nới lỏng tối thiểu</b> (đã sắp: ít thay đổi nhất, bỏ ràng buộc kém quan trọng trước):</p><ol>" +
            found.slice(0, 6).map((r) => `<li>${r.rm.map((j) => `bỏ “${act[j].label}”`).join(" và ")}${r.ch ? `nới “${act[r.ch[0]].label}” thành ${r.ch[1]}` : ""} → ${r.n} kết quả</li>`).join("") + "</ol>"
            : "<p>Không tìm được nới lỏng nào bỏ ≤ 3 ràng buộc.</p>";
        }
        out.innerHTML = html;
      };
      ctl.addEventListener("change", draw);
      draw();
    },
  };

  function init() {
    document.querySelectorAll(".quiz").forEach(initQuiz);
    document.querySelectorAll(".numcheck").forEach(initNum);
    document.querySelectorAll(".widget[data-widget]").forEach((el) => WIDGETS[el.dataset.widget]?.(el));
    board();
    if (window.renderMathInElement) {
      renderMathInElement(document.body, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }] });
    }
  }
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", init) : init();
})();
