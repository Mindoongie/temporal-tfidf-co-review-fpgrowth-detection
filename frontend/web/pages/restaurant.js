// Tra cứu nhà hàng: số review và điểm đột biến theo tuần trên cùng trục thời gian, kéo chọn khoảng để lọc danh sách review
const niceTicks = (max, n = 4) => { const raw = max / n, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].map(k => k * p).find(k => k >= raw), step = Math.max(s, 1); return Array.from({ length: Math.ceil(max / step) + 1 }, (_, i) => i * step); };
// Mốc thời gian: theo năm nếu xem trên 3 năm, ngắn hơn thì theo tháng
function timeTicks(a, b) {
  const span = (b - a) / 365, step = span > 3 ? 12 : span > 1.5 ? 6 : span > .7 ? 2 : 1, out = [], d = new Date(a * 864e5);
  for (let y = d.getUTCFullYear(), m = 0; ; m += step) { const t = Date.UTC(y, m, 1) / 864e5; if (t > b) return out; if (t >= a) out.push([t, step === 12 ? String(y + m / 12) : `${m % 12 + 1}/${y + Math.floor(m / 12)}`]); }
}
const svg = (tag, attrs, ...kids) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); e.append(...kids); return e; };

/* W = {day, n, hidden, z7, z30, burst}, mỗi tuần một dòng, day là Chủ nhật. view, range = [ngày đầu, ngày cuối] */
function timeline(W, view, range, onrange) {
  const [a, b] = view, span = b - a, X = d => (d - a) / span * 100, seen = W.day.map((d, i) => i).filter(i => W.day[i] >= a && W.day[i] - 6 <= b);
  const nMax = Math.max(...seen.map(i => W.n[i]), 3), zs = seen.flatMap(i => [W.z7[i], W.z30[i]]).filter(z => z != null), top = niceTicks(nMax), zt = niceTicks(Math.max(3, ...zs)), low = Math.min(0, ...zs);
  const panel = (cls, title, ticks, lo, hi, marks, ref) => {
    const y = v => (hi - v) / (hi - lo) * 100, s = svg("svg", { viewBox: "0 0 100 100", preserveAspectRatio: "none", "aria-hidden": "true" });
    seen.filter(i => W.burst[i]).forEach(i => s.append(svg("rect", { class: "burst", x: X(W.day[i] - 6.5), width: 7 / span * 100, y: 0, height: 100 })));
    s.append(...marks(y));
    return h("div", { class: "area " + cls }, ticks.map(t => h("i", { class: "gy", style: { bottom: 100 - y(t) + "%" } }, h("b", {}, num(t)))), ref && h("i", { class: "gy ref", style: { bottom: 100 - y(ref) + "%" } }, h("span", {}, "ngưỡng " + dec(ref, 1))), timeTicks(a, b).map(([d, t]) => h("i", { class: "gx", style: { left: X(d) + "%" } }, h("b", {}, t))), s, h("div", { class: "panel-title" }, title));
  };
  const bars = y => seen.flatMap(i => { const x = X(W.day[i] - 6), width = 6 / span * 100, shown = W.n[i] - W.hidden[i]; return [svg("rect", { class: "b-shown", x, width, y: y(W.n[i]), height: y(0) - y(shown) }), svg("rect", { class: "b-hidden", x, width, y: y(W.hidden[i]), height: y(0) - y(W.hidden[i]) })]; });
  const line = k => y => { const runs = [[]]; seen.forEach(i => W[k][i] == null ? runs.push([]) : runs.at(-1).push(`${X(W.day[i] - 3)},${y(W[k][i])}`)); return runs.filter(r => r.length).map(r => svg("polyline", { class: k, points: r.length > 1 ? r.join(" ") : r[0] + " " + r[0] })); };
  const upper = panel("weeks", "Số review mỗi tuần", top, 0, top.at(-1), bars), lower = panel("zscore", "Điểm z đột biến", zt, low, zt.at(-1), y => [...line("z30")(y), ...line("z7")(y)], 2.5);
  const brush = h("div", { class: "brush" }), glass = h("div", { class: "glass" }, brush), node = h("div", { class: "chart plane timeline" }, upper, lower, glass);
  const mark = ([p, q]) => { brush.style.left = Math.max(0, X(p)) + "%"; brush.style.width = Math.min(100, X(q + 1)) - Math.max(0, X(p)) + "%"; };
  brush.hidden = !range; if (range) mark(range);
  const dayAt = e => { const r = glass.getBoundingClientRect(); return Math.max(a, Math.min(b, a + (e.clientX - r.left) / r.width * span)); };
  let from = null;
  glass.addEventListener("pointerdown", e => { from = dayAt(e); glass.setPointerCapture(e.pointerId); e.preventDefault(); });
  glass.addEventListener("pointermove", e => {
    const d = dayAt(e), i = seen.find(i => W.day[i] >= d && W.day[i] - 7 < d);
    glass.dataset.tip = i == null ? `Tuần tới ${dmy(sundayOf(Math.floor(d)))}: không có review` : `Tuần tới ${dmy(W.day[i])}: ${num(W.n[i])} review, ${num(W.hidden[i])} bị ẩn, trung bình ${dec(W.stars[i], 1)} sao. z 7 ngày ${W.z7[i] == null ? "chưa đủ lịch sử" : dec(W.z7[i], 1)}, z 30 ngày ${W.z30[i] == null ? "chưa đủ lịch sử" : dec(W.z30[i], 1)}${W.burst[i] ? ". Có đột biến" : ""}`;
    if (from != null) { brush.hidden = false; mark([Math.min(from, d), Math.max(from, d) - 1]); }
  });
  // Khoảng chọn luôn tròn tuần, từ thứ Hai tới Chủ nhật
  glass.addEventListener("pointerup", e => { if (from == null) return; const d = dayAt(e), [p, q] = [Math.min(from, d), Math.max(from, d)].map(Math.floor); from = null; onrange([sundayOf(p) - 6, sundayOf(q)]); });
  glass.addEventListener("pointercancel", () => { from = null; if (range) mark(range); else brush.hidden = true; });
  return node;
}

function placeView(M, r, texts, start) {
  const W = r.weeks, whole = [W.day[0] - 6, W.day.at(-1)], box = h("div", { class: "timebox" }), list = h("div", { class: "reviews" }), stat = h("p", { class: "stat", "aria-live": "polite" });
  // Khoảng cho sẵn chỉ dài vài tuần: mở cận cảnh, chừa nửa năm hai bên
  let range = start, view = start ? around(start) : whole, page = 0, only = "all";
  function around([p, q]) { const lo = Math.max(whole[0], p - 182), hi = Math.min(whole[1], q + 182); return hi - lo < 28 ? whole : [lo, hi]; }
  const input = (label, k) => h("label", { class: "pick" }, h("span", {}, label), h("input", { type: "date", min: iso(whole[0]), max: iso(whole[1]), value: iso((range || whole)[k]), onchange: e => { if (!e.target.value) return; const next = [...(range || whole)]; next[k] = dayOf(e.target.value); if (next[0] <= next[1]) set(next); } }));
  const same = (p, q) => p[0] === q[0] && p[1] === q[1];
  function set(next) { range = next; page = 0; draw(); }
  function draw() {
    const zoom = range && around(range), weeks = W.day.map((_, i) => i).filter(i => W.day[i] >= view[0] && W.day[i] - 6 <= view[1]).reverse().map(i => ({ day: W.day[i], n: W.n[i], hidden: W.hidden[i], z7: W.z7[i], z30: W.z30[i], burst: W.burst[i] }));
    box.replaceChildren(h("div", { class: "filters" }, input("Từ ngày", 0), input("Đến ngày", 1),
      zoom && !same(zoom, view) && h("button", { type: "button", class: "action", onclick: () => { view = zoom; draw(); } }, "Phóng to khoảng này"), !same(view, whole) && h("button", { type: "button", class: "action", onclick: () => { view = whole; draw(); } }, "Xem toàn bộ thời gian"), range && h("button", { type: "button", class: "action", onclick: () => { view = whole; set(null); } }, "Bỏ chọn")),
      legend([["d-hidden", "bị ẩn"], ["d-shown", "được hiển thị"], ["d-ink", "z 7 ngày"], ["d-mute", "z 30 ngày"], ["d-burst", "tuần có đột biến"]]),
      figure("Kéo ngang trên hình để chọn khoảng thời gian. Mỗi cột là một tuần", timeline(W, view, range, set), [["day", "Tuần tới", dmy], ["n", "Số review", num], ["hidden", "Bị ẩn", num], ["z7", "z 7 ngày", d1], ["z30", "z 30 ngày", d1], ["burst", "Đột biến", b => b ? "có" : ""]], weeks));
    drawList();
  }
  function drawList() {
    const inside = r.id.map((_, i) => i).filter(i => !range || r.day[i] >= range[0] && r.day[i] <= range[1]), k = inside.filter(i => r.hidden[i]).length, hits = inside.filter(i => only === "all" || (only === "hidden") === !!r.hidden[i]).reverse(), name = namer();
    stat.replaceChildren(h("b", {}, num(inside.length)), range ? ` review từ ${dmy(range[0])} đến ${dmy(range[1])}, ` : " review trong Train và Validation, ", h("b", {}, num(k)), " bị ẩn", inside.length ? ` (${pct(k / inside.length)}).` : ".", ` Mức chung của mọi nhà hàng: ${pct(overall.Train)} trên Train, ${pct(overall[VAL])} trên Validation.`);
    list.replaceChildren(pager(hits.length, page, p => { page = p; drawList(); list.scrollIntoView({ block: "start" }); }), h("ol", { class: "history" }, hits.slice(page * PAGE, (page + 1) * PAGE).map(i => h("li", {}, h("div", { class: "meta" }, stars(r.stars[i]), dmy(r.day[i]), h("b", {}, `${name(r.user[i])}, có ${num(r.n[i])} review`), badge(r.hidden[i]), r.val[i] ? [h("small", {}, r.rank[i] <= M.nFlagged ? "mô hình gắn cờ" : "mô hình không gắn cờ"), linkReview(r.id[i], "xem lý do")] : h("small", {}, "Train")), quote(texts[i], "clip")))));
  }
  draw();
  return [box, stat, toggle("Xem", [["all", "Tất cả"], ["hidden", "Bị ẩn"], ["shown", "Được hiển thị"]], "all", v => { only = v; page = 0; drawList(); }), list];
}

function restaurantPage(id, from, to) {
  const range = from && to ? [dayOf(from), dayOf(to)] : null;
  // Đợt trong results/ ghi tuần bằng Chủ nhật cuối tuần
  const episodes = D.episodes.map(d => [d.product_id, dayOf(d.start_week) - 6, dayOf(d.end_week), `${num(d.n_reviews)} review, ${p0(d.filter_rate)} bị ẩn`]);
  const groups = D.alerts.flatMap(d => d.product_id.split(", ").map(p => [p, dayOf(d.snapshot_id) - 29, dayOf(d.snapshot_id), `nhóm ${d.size} user, tuần ${day(d.snapshot_id)}`]));
  const body = fromBundle("tra cứu nhà hàng", [], M => {
    const known = p => M.places.some(q => q[0] === p), now = [id, "3962"].find(known) ?? M.places[0][0], span = now === id ? range : null;
    const start = span || (now === id ? null : episodes.find(e => e[0] === now)?.slice(1, 3)) || null, row = M.places.find(p => p[0] === now), out = h("div", { class: "show" }, h("p", { class: "hint" }, "Đang mở dữ liệu…"));
    Promise.all([load("r/" + now), load("t/" + now)]).then(([r, t]) => out.replaceChildren(...placeView(M, r, t, start)));
    const quick = (title, items) => h("details", { open: items === episodes }, h("summary", {}, title), h("ul", { class: "quick" }, items.map(([p, a, b, s]) => h("li", {}, h("a", { href: `#${PLACE}/${p}/${iso(a)}/${iso(b)}`, "aria-current": p === now && start?.[0] === a && start?.[1] === b ? "true" : null }, h("b", {}, p), s)))));
    return [h("section", { class: "claim lookup-place" }, h("div", { class: "say" }, h("h2", {}, "Nhà hàng " + now), h("p", {}, `${num(row[1])} review trong Train và Validation, ${num(row[2])} bị ẩn (${pct(row[2] / row[1])}).`),
      choose("Chọn nhà hàng khác", M.places.map(p => [p[0], `${p[0]} (${num(p[1])} review)`]), now, v => { location.hash = `${PLACE}/${v}`; }), quick(`${num(episodes.length)} đợt đột biến lớn nhất (P4)`, episodes), quick("Nhà hàng trong nhóm P5 nêu ra", groups)), out),
      limits("Bộ dữ liệu chỉ có mã, không có tên nhà hàng.", "Đột biến là tuần có nhiều review hơn hẳn các tuần trước. Khai trương, lên báo hay khuyến mãi cũng tạo ra đột biến, nên <b>đây không phải bằng chứng</b>.", "Tuần không có review thì không có điểm z. Nhà hàng mới chưa đủ lịch sử nên cũng chưa có.", "Hai biểu đồ dừng ở cuối Validation. Review thuộc Test không nằm trong gói dữ liệu.")];
  });
  body.classList.add("full");
  return [h("header", { class: "head small" }, h("h1", {}, "Một nhà hàng theo thời gian"), h("p", {}, "Xem đợt tăng đột ngột rơi vào tuần nào, và trong đợt đó có bao nhiêu review bị ẩn.")), body];
}
