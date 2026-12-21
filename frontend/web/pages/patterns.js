// P3
// "số sao: 1 + nhà hàng có: tới 50 review" đọc thành "1 sao, quán tới 50 review"
const PHRASE = {
  "số sao": v => v + " sao", "so với TB nhà hàng": v => v === "chưa có để so" ? "quán chưa có review khác" : v + " so với TB quán", "user có": v => "user có " + v, "tuổi user": v => "user " + v,
  "user viết trong ngày": v => v + " cùng ngày", "review khác của user": v => v === "chưa có" ? "user chưa có review khác" : "review khác " + v, "nhà hàng có": v => "quán " + v,
  "tuổi nhà hàng": v => "quán mở " + v, "độ dài": v => "dài " + v, "chấm than": v => (v === "không" ? "không" : v.replace(" dấu", "")) + " chấm than", "ngày viết": v => "viết " + v,
};
const phrase = c => { const [a, v] = c.split(": "); return PHRASE[a](v.replace(/(\d)-(\d)/g, "$1–$2")); };
// Thứ tự ô: "tới 50" trước "51-250", "trên 1000" sau cùng
const place = v => { const n = parseFloat((v.match(/\d+(,\d+)?/) || ["0"])[0].replace(",", ".")); return /^(không|ngày đầu)/.test(v) ? -1 : v.startsWith("tới") ? 0 : v.startsWith("trên") ? 1e6 : n; };
const readable = rule => rule.split(" + ").map(phrase).join(", ");
// Mã hóa mỗi review Train thành một số nguyên (scripts/make_ui_data.py). Đếm mọi tổ hợp bằng một lượt quét
const MAX_CONDITIONS = 5, TOO_FEW = 100;
function trainCounter(items) {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer, codes = new Uint32Array(bytes(items.codes)), perUser = new Uint16Array(bytes(items.perUser));
  const bit = c => { const [a, v] = c.split(": "), t = items.attrs.find(t => t.name === a); return [t.mask << t.shift, t.values.indexOf(v) << t.shift]; };
  return conds => {
    let mask = 0, want = 0, n = 0, k = 0, i = 0;
    for (const [m, w] of conds.map(bit)) { mask |= m; want |= w; }
    const users = new Map();                                   // số user theo từng cặp (số review khớp, số bị ẩn)
    for (const size of perUser) {
      let a = 0, b = 0;
      for (const end = i + size; i < end; i++) if ((codes[i] & mask) === want) { a++; b += codes[i] & 1; }
      if (a) { n += a; k += b; const key = a * 1024 + b; users.set(key, (users.get(key) || 0) + 1); }
    }
    return { n, k, users: [...users].map(([key, count]) => [Math.floor(key / 1024), key % 1024, count]) };
  };
}
// Khoảng tin cậy 95% của tỷ lệ, lấy mẫu lại theo user: mỗi user được rút số lần theo phân phối Poisson(1), 1.000 lượt
function userInterval(users, rounds = 1000) {
  let s = 42; const rnd = () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const poisson = m => { if (m > 50) return Math.max(0, Math.round(m + Math.sqrt(m) * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()))); let k = 0, p = rnd(); for (const stop = Math.exp(-m); p > stop; p *= rnd()) k++; return k; };
  const rates = Array.from({ length: rounds }, () => { let n = 0, k = 0; for (const [a, b, count] of users) { const w = poisson(count); n += a * w; k += b * w; } return n ? k / n : 0; }).sort((a, b) => a - b);
  return [rates[Math.floor(.025 * rounds)], rates[Math.ceil(.975 * rounds) - 1]];
}
function ruleBuilder() {
  const key = list => [...list].sort().join("|"), attr = c => c.split(": ")[0], value = c => c.split(": ")[1];
  const rules = D.rules.map(r => ({ ...r, conds: r.rule.split(" + ") })), exact = new Map(rules.map(r => [key(r.conds), r]));
  let all = [...new Set(rules.flatMap(r => r.conds))], order = ["số sao", "so với TB nhà hàng", "user có", "tuổi user", "user viết trong ngày", "review khác của user", "nhà hàng có", "tuổi nhà hàng", "độ dài", "chấm than", "ngày viết"];
  let count = null;                                            // có gói dữ liệu thì ghép được cả tổ hợp ngoài các luật
  const attrs = order.filter(a => all.some(c => attr(c) === a));
  if (attrs.length !== new Set(all.map(attr)).size) throw new Error("Có thuộc tính luật chưa xếp thứ tự");
  let chosen = ["số sao: 1", "user có: 1 review"];
  const swap = c => chosen.includes(c) ? chosen.filter(x => x !== c) : [...chosen.filter(x => attr(x) !== attr(c)), c];
  const inside = list => rules.some(r => list.every(c => r.conds.includes(c)));
  const chips = h("div", { class: "facets" }), out = h("div", { class: "result", "aria-live": "polite" });
  function draw(focus) {
    chips.replaceChildren(...attrs.map(a => h("div", { class: "facet" }, h("span", {}, a[0].toUpperCase() + a.slice(1)), h("div", {}, all.filter(c => attr(c) === a).sort((x, y) => place(value(x)) - place(value(y))).map(c => h("button", { type: "button", "aria-pressed": chosen.includes(c), disabled: !chosen.includes(c) && (count ? swap(c).length > MAX_CONDITIONS : !inside(swap(c))), "data-c": c, onclick: () => { chosen = swap(c); draw(c); } }, value(c)))))));
    const r = exact.get(key(chosen)), free = !r && chosen.length && count ? count(chosen) : null, enough = free && free.n >= TOO_FEW, ci = enough && userInterval(free.users), wide = enough && ci[1] > .5, line = (label, v, base, n, ci) => ({ label, sub: num(n) + " review khớp", marks: [{ t: "bar", v, c: "hidden" }, ci ? { t: "ci", lo: ci[0], hi: ci[1], c: "ink" } : { t: "ci", lo: v, hi: v, c: "none" }, { t: "tick", v: base, c: "ink", tip: `Mọi review: ${pct(base)} bị ẩn` }, { t: "text", v: Math.max(v, ci ? ci[1] : 0, base), s: pct(v) }] });
    const more = rules.filter(x => x.conds.length === chosen.length + 1 && chosen.every(c => x.conds.includes(c))).sort((x, y) => y.val_confidence - x.val_confidence);
    out.replaceChildren(...[h("h3", {}, chosen.length ? "Review " + chosen.map(phrase).join(", ") : "Chưa chọn điều kiện nào"),
      r ? rowChart({ rows: [line("Train", r.train_confidence, overall.Train, r.train_n), line("Validation", r.val_confidence, overall[VAL], r.val_n, [r.val_conf_lo, r.val_conf_hi])], domain: [0, .5], ticks: [0, .1, .2, .3, .4, .5], fmt: p0, label: 150, pad: 60 })
        : enough ? rowChart({ rows: [line("Train", free.k / free.n, overall.Train, free.n, ci)], domain: [0, wide ? 1 : .5], ticks: wide ? [0, .25, .5, .75, 1] : [0, .1, .2, .3, .4, .5], fmt: p0, label: 150, pad: 60 })
        : h("p", { class: "empty" }, free ? `Chỉ có ${num(free.n)} review Train khớp, quá ít để kết luận.` : chosen.length ? "Tổ hợp này chưa đủ thành một luật: quá ít review khớp, hoặc không nổi bật hơn mức chung. Thử thêm một điều kiện bên dưới." : "Chọn một ô ở trên để bắt đầu."),
      r && h("p", { class: "hint" }, `Vạch đứng là mức chung của mọi review: ${pct(overall.Train)} và ${pct(overall[VAL])}. Khớp luật thì trên Validation bị ẩn gấp ${dec(r.val_confidence / overall[VAL], 1)} lần mức chung.`),
      enough && h("p", { class: "hint" }, `Vạch đứng là mức chung ${pct(overall.Train)}, vạch ngang là khoảng tin cậy 95% (${pct(ci[0])}–${pct(ci[1])}). Tổ hợp này không nằm trong ${num(rules.length)} luật nên không có số Validation.`),
      count && h("p", { class: "hint" }, h("b", {}, "Để khám phá, không dùng để chọn luật hay tham số.")),
      more.length ? h("div", { class: "more" }, h("h4", {}, chosen.length ? "Thêm một điều kiện nữa" : "Hoặc bắt đầu từ một luật ngắn"), more.slice(0, 5).map(x => { const c = x.conds.find(c => !chosen.includes(c)); return h("button", { type: "button", onclick: () => { chosen = swap(c); draw(c); } }, h("span", {}, phrase(c)), h("i", {}, h("u", { style: { width: x.val_confidence / .5 * 100 + "%" } })), h("b", {}, pct(x.val_confidence)), h("small", {}, num(x.val_n) + " review")); })) : null].filter(Boolean));
    if (focus) chips.querySelector(`[data-c="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  }
  draw();
  const note = h("p", {}, "Chọn một số đặc điểm để xem tỷ lệ review bị ẩn trong nhóm đó. Ô mờ là điều kiện không thuộc luật nào trong dữ liệu.");
  Promise.all([manifest(), load("items")]).then(([, items]) => {
    count = trainCounter(items); all = items.attrs.flatMap(t => t.values.map(v => t.name + ": " + v)); attrs.splice(0, attrs.length, ...order);
    note.textContent = `Chọn tối đa ${MAX_CONDITIONS} đặc điểm để xem tỷ lệ review bị ẩn trong nhóm đó. Tổ hợp nằm ngoài các luật chỉ được tính trên Train.`; draw();
  }, () => note.append(" Muốn ghép tổ hợp bất kỳ thì tạo gói dữ liệu: ", h("code", {}, COMMAND)));
  return [note, h("div", { class: "builder" }, chips, out)];
}
function patterns() {
  const bestRules = D.rules.slice().sort((a, b) => b.train_confidence - a.train_confidence), r0 = bestRules[0], held = D.rules.filter(r => r.val_confidence > overall[VAL]).length;
  const every = "mọi review", yr = [2009, 2010, 2011, 2012, 2013, 2014], star = "số sao: 1 + user có: 1 review";
  const series = name => [[name, "hidden", "khớp luật"], [every, "mute", every]].map(([rule, c, s]) => { const d = pick(D.rulesByYear, { rule }); return { name: s, c, vals: yr.map(y => d["rate_" + y]), tips: yr.map(y => `${y}: ${pct(d["rate_" + y])} trong ${num(d["n_" + y])} review`) }; });
  const yearChart = lines({ xs: yr.map(String), y: { domain: [0, .6], ticks: [0, .2, .4, .6], fmt: p0, title: "Bị ẩn" }, series: series(star), height: 280, pad: 110 });
  const select = h("select", { onchange: e => yearChart.update(series(e.target.value)) }, D.rulesByYear.filter(d => d.rule !== every).map(d => h("option", { selected: d.rule === star, value: d.rule }, readable(d.rule))));
  const G = D.groupRate[0], labels = Object.fromEntries(D.groupLabels.map(d => [d.labels_in_group, d.groups])), nG = D.groupLabels.reduce((a, d) => a + d.groups, 0), m = pick(D.patternsModel, { model: "P1+P3" }), m1 = pick(D.patternsModel, { model: "P1" });
  return [
    opening("Gần một nửa review 1 sao của tài khoản mới ở quán ít review bị ẩn", `Từ các thuộc tính đơn giản, luật kết hợp tìm ra ${num(D.rules.length)} tổ hợp thường đi cùng trạng thái bị ẩn. Luật mạnh nhất đạt <b>${pct(r0.train_confidence)}</b> trên Train và ${pct(r0.val_confidence)} trên Validation.`),
    h("section", { class: "wide" }, h("h2", {}, "Ghép điều kiện"), ruleBuilder()),
    claim("Hướng của luật giữ được, độ mạnh thì giảm", [`Luật tìm trên Train rồi kiểm lại trên dữ liệu viết sau đó. ${held === D.rules.length ? "Mọi" : `${num(held)}/${num(D.rules.length)}`} luật vẫn cao hơn mức chung trên Validation, nhưng 10 luật mạnh nhất đều yếu đi.`],
      legend([["d-hidden", "Validation"], ["d-mute", "Train"]]), figure("Tỷ lệ bị ẩn của 10 luật mạnh nhất", rowChart({ rows: bestRules.slice(0, 10).map(r => ({ label: readable(r.rule), marks: [{ t: "link", a: r.train_confidence, b: r.val_confidence }, { t: "dot", v: r.train_confidence, c: "mute", tip: `Train: ${pct(r.train_confidence)} trong ${num(r.train_n)} review` }, { t: "dot", v: r.val_confidence, c: "hidden", tip: `Validation: ${pct(r.val_confidence)} trong ${num(r.val_n)} review` }] })), domain: [0, .5], ticks: [0, .1, .2, .3, .4, .5], fmt: p0, label: 330, pad: 20 }),
        [["rule", "Luật"], ["train_n", "Train: review", num], ["train_confidence", "Train: bị ẩn", pct], ["val_n", "Val.: review", num], ["val_confidence", "Val.: bị ẩn", pct]], bestRules.slice(0, 40))),
    claim("Tỷ lệ bị ẩn của luật 1 sao đã giảm qua các năm", [`Mức giảm xuất hiện ngay trong Train, không chỉ ở Validation.`, `Luật "ngày đầu + tới 25 từ + quán trên 1.000 review" không giảm theo thời gian. Tuy nhiên, chỉ nhận ra tổ hợp này sau khi xem Validation, nên cần kiểm tra thêm.`],
      h("div", { class: "control" }, h("label", {}, h("span", {}, "Luật"), select)), figure("Tỷ lệ bị ẩn theo năm. Năm 2014 chỉ tới 20/07", yearChart)),
    claim("Review trong cùng nhóm bị ẩn nhiều hơn", [`So với tài khoản <b>có mức hoạt động tương đương</b>, review trong nhóm bị ẩn ${pct(G.rate_in)} (${pct(G.rate_in_lo)}–${pct(G.rate_in_hi)}); review ngoài nhóm bị ẩn ${pct(G.rate_out_same_activity)}.`, `Các nhóm này chỉ chiếm ${pct(G.coverage)} số review. Trong ${num(nG)} nhóm, ${num(labels["hiển thị hết"])} nhóm chỉ có review được hiển thị.`],
      legend([["d-hidden", "trong nhóm"], ["d-mute", "ngoài nhóm"]]), figure("Tỷ lệ bị ẩn, theo tổng số review của user", rowChart({ rows: D.groupActivity.map(d => ({ label: d.user_total.replace("50-inf", "từ 50").replace("-", "–") + " review", sub: num(d.n_in) + " review trong nhóm", marks: [{ t: "link", a: d.rate_in, b: d.rate_out }, { t: "dot", v: d.rate_out, c: "mute", tip: `Ngoài nhóm: ${pct(d.rate_out)}` }, { t: "dot", v: d.rate_in, c: "hidden", tip: `Trong nhóm: ${pct(d.rate_in)} (${pct(d.rate_in_lo)}–${pct(d.rate_in_hi)})` }, { t: "text", v: d.rate_in, s: pct(d.rate_in) }] })), domain: [0, .14], ticks: [0, .05, .1], fmt: p0, label: 190, pad: 70 }),
        [["user_total", "User có"], ["n_in", "Review trong nhóm", num], ["users_in", "User trong nhóm", num], ["rate_in", "Trong nhóm", pct], ["rate_in_lo", "Từ", pct], ["rate_in_hi", "Đến", pct], ["rate_out", "Ngoài nhóm", pct]], D.groupActivity)),
    limits(`<b>Không giúp mô hình.</b> Ghép P3 vào P1, AP trên Validation từ ${dec(m1.ap)} lên ${dec(m.ap)}, chênh ${sgn(m.dap, 4)} (${sgn(m.dap_lo, 4)} đến ${sgn(m.dap_hi, 4)}), khoảng này chứa 0. LightGBM đã tự ghép được các thuộc tính với nhau.`, "Luật cho biết review nào hay bị ẩn, không cho biết vì sao.", "Các luật mạnh nhất chồng lên nhau nhiều, nên đọc như vài kiểu lặp lại, không phải hàng trăm phát hiện riêng.", "Mốc chia khoảng của thuộc tính do người chọn. Chia khác đi thì con số từng luật sẽ khác."),
  ];
}
