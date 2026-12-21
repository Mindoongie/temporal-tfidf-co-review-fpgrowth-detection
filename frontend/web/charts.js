// Định dạng số kiểu Việt và các biểu đồ dùng chung. Vẽ bằng HTML, vị trí tính theo phần trăm nên tự co giãn.
const num = x => x == null ? "" : Math.round(x).toLocaleString("vi-VN");
const dec = (x, d = 3) => x == null ? "" : x.toFixed(d).replace(".", ",").replace("-", "−");
const pct = (x, d = 1) => x == null ? "" : dec(100 * x, d) + "%";
const sgn = (x, d = 3) => x == null ? "" : Math.abs(x) < .5 / 10 ** d ? dec(0, d) : (x > 0 ? "+" : "") + dec(x, d);
const day = s => s.split("-").reverse().join("/");
const say = s => s.replace("bị lọc", "bị ẩn");

function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("aria-") && typeof v === "boolean") { e.setAttribute(k, String(v)); continue; }  // aria cần "true"/"false", không phải thuộc tính rỗng
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else if (k === "style" && typeof v === "object") for (const [p, q] of Object.entries(v)) e.style.setProperty(p, q);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter(x => x != null && x !== false));
  return e;
}

// Đúng một dòng khớp; không thì báo lỗi thay vì hiện số sai
function pick(rows, where) {
  const r = rows.filter(d => Object.entries(where).every(([k, v]) => d[k] === v));
  if (r.length !== 1) throw new Error(`${JSON.stringify(where)}: cần đúng một dòng, có ${r.length}`);
  return r[0];
}

// Chia n chấm theo các tỷ trọng sao cho tổng đúng bằng n
function allot(weights, n) {
  const sum = weights.reduce((a, b) => a + b, 0), raw = weights.map(w => w / sum * n), out = raw.map(Math.floor);
  const rest = raw.map((r, i) => [r - out[i], i]).sort((a, b) => b[0] - a[0]);
  for (let i = 0, left = n - out.reduce((a, b) => a + b, 0); i < left; i++) out[rest[i][1]]++;
  return out;
}

const at = (v, [a, b]) => Math.max(0, Math.min(100, (v - a) / (b - a) * 100));

/* Biểu đồ theo dòng. row = {label, sub, marks: [...]}
   mark: bar {v, from}, ci {lo, hi}, dot {v}, link {a, b}, tick {v}, text {v, s}; chung: c (màu), tip, hollow */
function rowChart({ rows, domain, ticks, fmt, ref, title, label = 200, pad = 110, dense }) {
  const body = h("div", { class: "rows" });
  const bg = h("div", { class: "bg" }, ticks.map(t => h("i", { style: { left: at(t, domain) + "%" } }, h("b", {}, fmt(t)))),
    ref && h("i", { class: "ref", style: { left: at(ref.v, domain) + "%" } }, ref.label && h("span", {}, ref.label)));
  const node = h("div", { class: "chart rowchart" + (dense ? " dense" : "") + (ref?.label ? " has-ref" : ""), style: { "--label": label + "px", "--pad": pad + "px" } },
    bg, body, title && h("div", { class: "axis-title" }, title));
  function place(e, m) {
    const p = v => at(v, domain);
    e.className = `m ${m.t} c-${m.c || "mute"}` + (m.hollow ? " hollow" : "");
    if (m.t === "bar") { const a = p(m.from || 0); e.style.left = a + "%"; e.style.width = p(m.v) - a + "%"; }
    else if (m.t === "ci" || m.t === "link") { const a = p(m.lo ?? Math.min(m.a, m.b)), b = p(m.hi ?? Math.max(m.a, m.b)); e.style.left = a + "%"; e.style.width = b - a + "%"; }
    else e.style.left = p(m.v) + "%";
    if (m.t === "text") { const [value, count] = m.s.split("  "); e.replaceChildren(value, count ? h("small", {}, "  " + count) : ""); }
    if (m.tip) { e.dataset.tip = m.tip; e.tabIndex = 0; e.setAttribute("aria-label", m.tip); }
  }
  node.update = next => {
    const same = body.children.length === next.length && next.every((r, i) => body.children[i].querySelectorAll(".m").length === r.marks.length);
    if (!same) body.replaceChildren(...next.map(r => h("div", { class: "row" }, h("div", { class: "lab" }), h("div", { class: "plot" }, r.marks.map(() => h("span"))))));
    next.forEach((r, i) => {
      const [lab, plot] = body.children[i].children;
      lab.replaceChildren(r.label, r.sub ? h("small", {}, r.sub) : "");
      r.marks.forEach((m, j) => place(plot.children[j], m));
    });
  };
  node.update(rows);
  return node;
}

/* Mặt phẳng hai trục. pt = {id, x, y, c, label, side, tip, on} */
function plane({ pts, x, y, refs = [], height = 420, note }) {
  const area = h("div", { class: "area", style: { height: height + "px" } },
    x.ticks.map(t => h("i", { class: "gx", style: { left: at(t, x.domain) + "%" } }, h("b", {}, x.fmt(t)))),
    y.ticks.map(t => h("i", { class: "gy", style: { bottom: at(t, y.domain) + "%" } }, h("b", {}, y.fmt(t)))),
    refs.map(r => h("i", { class: "gy ref", style: { bottom: at(r.y, y.domain) + "%" } }, h("span", {}, r.label))),
    note && h("div", { class: "corner" }, note));
  const node = h("div", { class: "chart plane" }, h("div", { class: "ytitle" }, y.title), area, h("div", { class: "axis-title" }, x.title));
  const nodes = {};
  node.update = next => next.forEach(p => {
    let e = nodes[p.id];
    if (!e) {
      e = nodes[p.id] = h(p.on ? "button" : "div", { class: "pt", type: p.on && "button", tabindex: 0 }, h("span"));
      if (p.on) e.addEventListener("click", () => { Object.values(nodes).forEach(n => n.classList.toggle("on", n === e)); p.on(p); });
      area.append(e);
    }
    e.classList.remove("c-hidden", "c-model", "c-mute", "left");
    e.classList.add("c-" + p.c); if (p.side === "left") e.classList.add("left");
    e.style.left = at(p.x, x.domain) + "%"; e.style.bottom = at(p.y, y.domain) + "%";
    e.dataset.tip = p.tip; e.setAttribute("aria-label", p.tip); e.firstChild.textContent = p.label || "";
  });
  node.select = id => nodes[id].click();
  node.update(pts);
  return node;
}

/* Đường theo thời gian. series = {name, c, vals, tips, dash}; tên đường in ở cuối đường */
function lines({ xs, series, y, height = 300, pad = 150 }) {
  const area = h("div", { class: "area", style: { height: height + "px" } });
  const node = h("div", { class: "chart plane lines", style: { "--pad": pad + "px" } }, h("div", { class: "ytitle" }, y.title), area);
  const X = i => (i + .5) / xs.length * 100;
  node.update = list => {
    const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 100 100"); svg.setAttribute("preserveAspectRatio", "none"); svg.setAttribute("aria-hidden", "true");
    const dots = [], ends = [];
    for (const s of list) {
      const ok = s.vals.map((v, i) => [i, v]).filter(p => p[1] != null), l = document.createElementNS(NS, "polyline");
      l.setAttribute("points", ok.map(([i, v]) => `${X(i)},${100 - at(v, y.domain)}`).join(" "));
      l.setAttribute("class", `c-${s.c}` + (s.dash ? " dash" : "")); svg.append(l);
      ok.forEach(([i, v]) => dots.push(h("div", { class: `pt small c-${s.c}`, tabindex: 0, "data-tip": s.tips[i], "aria-label": s.tips[i], style: { left: X(i) + "%", bottom: at(v, y.domain) + "%" } })));
      const [i, v] = ok.at(-1); ends.push({ name: s.name, c: s.c, x: X(i), y: at(v, y.domain) });
    }
    ends.sort((a, b) => a.y - b.y).forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 1700 / height); });
    area.replaceChildren(...y.ticks.map(t => h("i", { class: "gy", style: { bottom: at(t, y.domain) + "%" } }, h("b", {}, y.fmt(t)))),
      ...xs.map((t, i) => h("i", { class: "gx none" + (i && i < xs.length - 1 ? " mid" : ""), style: { left: X(i) + "%" } }, h("b", {}, t))), svg, ...dots,
      ...ends.map(e => h("div", { class: `end c-${e.c}`, style: { left: e.x + "%", bottom: e.y + "%" } }, e.name)));
  };
  node.update(series);
  return node;
}

// 100 chấm; parts = [[số phần, lớp màu, tên]]
function hundred(parts) {
  const node = h("div", { class: "hundred", role: "img" });
  node.update = p => {
    const n = allot(p.map(x => x[0]), 100), cls = p.flatMap((x, i) => Array(n[i]).fill(x[1]));
    if (!node.children.length) node.append(...cls.map((_, i) => h("i", { style: { "--i": i } })));
    cls.forEach((c, i) => node.children[i].className = c);
    node.setAttribute("aria-label", "Trong 100 chấm: " + p.map((x, i) => `${n[i]} ${x[2]}`).join(", "));
    return n;
  };
  node.update(parts);
  return node;
}

const legend = items => h("div", { class: "legend" }, items.map(([c, s]) => h("span", {}, h("i", { class: c }), s)));

function toggle(label, options, value, onchange) {
  const box = h("div", { class: "toggle", role: "group", "aria-label": label }, options.map(([v, s]) => h("button", { type: "button", "aria-pressed": v === value, onclick: e => {
    box.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === e.currentTarget)); onchange(v);
  } }, s)));
  return h("div", { class: "control" }, h("span", {}, label), box);
}

function table(cols, rows) {
  return h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, cols.map(c => h("th", { class: c[2] ? "n" : null, scope: "col" }, c[1])))),
    h("tbody", {}, rows.map(r => h("tr", {}, cols.map(([k, , f]) => h("td", { class: f ? "n" : null }, f ? f(r[k]) : String(r[k] ?? ""))))))));
}

// Khung hình: tiêu đề mô tả đang đo gì, nút điều khiển, hình, và bảng số mở khi cần
function figure(title, body, cols, rows) {
  const f = h("figure", {}, title && h("figcaption", {}, title), body);
  if (cols) f.append(h("details", {}, h("summary", {}, "Xem số liệu"), table(cols, rows)));
  return f;
}

const tip = document.getElementById("tip");
function showTip(e) {
  const t = e.target.closest?.("[data-tip]");
  if (!t) { tip.classList.remove("on"); return; }
  tip.textContent = t.dataset.tip; tip.classList.add("on");
  const r = t.getBoundingClientRect(), x = e.clientX || r.left + r.width / 2, w = tip.offsetWidth;
  tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, x - w / 2)) + "px";
  tip.style.top = (r.top - tip.offsetHeight - 8 > 60 ? r.top - tip.offsetHeight - 8 : r.bottom + 8) + "px";
}
addEventListener("pointermove", showTip); addEventListener("focusin", showTip);
// Focus bằng bàn phím làm trang cuộn: khi đó giữ chú thích, chỉ dời theo phần tử
addEventListener("scroll", () => { const a = document.activeElement; a?.matches("[data-tip]:focus-visible") ? showTip({ target: a }) : tip.classList.remove("on"); }, { passive: true });
