// Tra cứu review: danh sách Validation bên trái, một review và lý do của mô hình bên phải
const OUTCOMES = { all: "Tất cả", hit: "Bắt đúng", wrong: "Báo nhầm", miss: "Bỏ sót", pass: "Đúng, để yên" };
const OUTCOME_TEXT = { hit: "Mô hình gắn cờ, Yelp cũng ẩn.", wrong: "Mô hình gắn cờ, nhưng Yelp vẫn hiển thị.", miss: "Yelp ẩn, nhưng mô hình không gắn cờ.", pass: "Yelp hiển thị, mô hình cũng không gắn cờ." };
const outcome = (hidden, flagged) => flagged ? (hidden ? "hit" : "wrong") : hidden ? "miss" : "pass";
const USER_BANDS = [["", "Bất kỳ"], ["1-1", "1 review"], ["2-2", "2 review"], ["3-9", "3–9 review"], ["10-1e9", "từ 10 review"]];
// Giữ bộ lọc khi sang trang khác rồi quay lại
const reviewFilter = { place: "", stars: "", user: "", outcome: "all", page: 0 };

const WEEKDAYS = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"];
const factorValue = (v, kind) => kind === "content" ? "" : v == null ? "chưa có" : kind === "flag" ? (v ? "có" : "không") : kind === "weekday" ? WEEKDAYS[v] : kind === "percent" ? pct(v, v > 0 && v < .1 ? 1 : 0) : Number.isInteger(v) ? num(v) : dec(v, 2);

function reviewDetail(M, id, r, text, history, P) {
  const i = r.id.indexOf(id), key = r.user[i], name = namer(), me = name(key), end = sundayOf(r.day[i]), hidden = r.hidden[i], rank = r.rank[i], flagged = rank <= M.nFlagged, kind = outcome(hidden, flagged);
  const [rest, top] = r.why[i], bars = [...top.map(([f, c, v]) => ({ label: M.factors[f][0], sub: factorValue(v, M.factors[f][1]), c })), { label: "Các yếu tố còn lại, cộng gộp", c: rest }];
  const reach = Math.max(.5, ...bars.map(b => Math.abs(b.c))) * 1.05;
  const why = rowChart({ rows: bars.map(b => ({ label: b.label, sub: b.sub, marks: [{ t: "bar", from: Math.min(0, b.c), v: Math.max(0, b.c), c: b.c > 0 ? "model" : "mute", tip: `${b.label}${b.sub ? ": " + b.sub : ""}. ${b.c > 0 ? "Đẩy lên" : "Kéo xuống"} ${dec(Math.abs(b.c), 2)}` }, { t: "text", v: Math.max(0, b.c), s: sgn(b.c, 2) }] })), domain: [-reach, reach], ticks: [0], fmt: () => "0", label: 250, pad: 60, dense: true });

  // Cặp gần trùng: review đăng sau tuần này thì mô hình không thấy
  const later = d => d > end, after = h("small", { class: "after" }, "đăng sau, mô hình không thấy");
  const twins = P.pairs.filter(p => p[0] === id || p[1] === id).map(p => ({ o: P.reviews[p[0] === id ? p[1] : p[0]], id: p[0] === id ? p[1] : p[0], sim: p[2], same: p[3] })).sort((a, b) => later(a.o.day) - later(b.o.day) || b.sim - a.sim);
  const words = P.reviews[id]?.words, twin = t => h("div", { class: "twin" + (later(t.o.day) ? " faded" : "") }, h("div", { class: "meta" }, h("b", {}, `Giống ${p0(t.sim)}`), h("span", {}, t.same ? "cùng user" : "user khác"), h("span", {}, dmy(t.o.day)), linkPlace(t.o.place), badge(t.o.hidden), later(t.o.day) && after.cloneNode(true)),
    h("div", { class: "pairtext" }, h("div", {}, h("small", {}, `Review này, ${num(words)} từ`), quote(text)), h("div", {}, h("small", {}, `Review kia, ${num(t.o.words)} từ`), quote(t.o.text))));

  const row = e => h("li", { class: e[0] === id ? "me" : later(e[2]) ? "faded" : null }, h("div", { class: "meta" }, stars(e[3]), dmy(e[2]), linkPlace(e[1]), badge(e[4]), e[0] === id ? h("small", {}, "đang xem") : e[5] ? linkReview(e[0], "xem") : null), quote(e[6]));
  const before = (history || []).filter(e => !later(e[2])), since = (history || []).filter(e => later(e[2]));
  return [
    h("div", { class: "meta lead" }, stars(r.stars[i]), dmy(r.day[i]), linkPlace(r.place), h("b", {}, `${me}, có ${num(r.n[i])} review`)),
    quote(text, "main"),
    h("div", { class: "verdicts" }, h("div", {}, h("span", {}, "Bộ lọc Yelp"), h("strong", { class: hidden ? "hidden" : "" }, hidden ? "Bị ẩn" : "Được hiển thị")),
      h("div", {}, h("span", {}, "Mô hình"), h("strong", { class: flagged ? "model" : "" }, flagged ? "Gắn cờ" : "Không gắn cờ"), h("small", {}, `Hạng ${num(rank)}, bị nghi hơn ${pct(Math.floor(1000 * (M.nVal - rank) / M.nVal) / 1000)} review Validation`)),
      h("div", {}, h("span", {}, "So hai bên"), h("strong", {}, OUTCOMES[kind]), h("small", {}, OUTCOME_TEXT[kind]))),
    h("section", {}, h("h3", {}, "Vì sao mô hình xếp như vậy"), h("p", { class: "hint" }, "Đây là lý do của mô hình, không phải lý do của Yelp. Thanh sang phải đẩy review về phía bị nghi, sang trái kéo ra xa."), why),
    h("section", {}, h("h3", {}, "Review gần trùng"), twins.length ? [...twins.slice(0, 3).map(twin), twins.length > 3 && h("p", { class: "hint" }, `Còn ${num(twins.length - 3)} review gần trùng nữa.`)] : h("p", { class: "hint" }, `Không có review nào giống từ ${p0(M.minSimilarity)} trong Train và Validation.`)),
    h("section", {}, h("h3", {}, `Lịch sử của ${me}`), history ? h("ol", { class: "history" }, before.map(row), since.length ? h("li", { class: "cutoff" }, `Hết tuần ${dmy(end)}. Các review dưới đây đăng sau, mô hình không thấy`) : null, since.map(row)) : h("p", { class: "hint" }, "Đây là review duy nhất của user này trong Train và Validation.")),
  ];
}

function reviewPage(wanted) {
  const body = fromBundle("tra cứu review", ["index", "pairs"], (M, X, P) => {
    const F = reviewFilter, all = X.id.map((_, i) => i), list = h("div", { class: "found" }), panel = h("article", { class: "detail-review", "aria-live": "polite" });
    let hits = [], current = wanted && X.id.includes(wanted) ? wanted : null, turn = 0;
    const kindOf = i => outcome(X.hidden[i], X.rank[i] <= M.nFlagged);
    async function open(id) {
      const i = X.id.indexOf(id), place = M.places[X.place[i]][0], mine = ++turn;
      current = id; history.replaceState(null, "", `#${REVIEW}/${id}`); drawList();
      const [r, texts] = await Promise.all([load("r/" + place), load("t/" + place)]), at = r.id.indexOf(id), user = r.user[at], past = (await load("u/" + user % 128))[user];
      if (mine !== turn) return;
      r.place = place; panel.replaceChildren(...reviewDetail(M, id, r, texts[at], past, P)); panel.scrollTop = 0;
    }
    function drawList(focus) {
      list.replaceChildren(pager(hits.length, F.page, p => { F.page = p; drawList(true); }), h("div", { class: "items" }, hits.slice(F.page * PAGE, (F.page + 1) * PAGE).map(i => h("button", { type: "button", "aria-current": X.id[i] === current, onclick: () => open(X.id[i]) },
        h("div", { class: "meta" }, h("b", {}, "#" + num(X.rank[i])), stars(X.stars[i]), dmy(X.day[i]), badge(X.hidden[i])), quote(X.excerpt[i])))));
      if (focus) list.querySelector(".items button")?.focus({ preventScroll: true });
    }
    function filter(first) {
      const [lo, hi] = F.user ? F.user.split("-").map(Number) : [0, 1e9], place = M.places.findIndex(p => p[0] === F.place);
      hits = all.filter(i => (!F.place || X.place[i] === place) && (!F.stars || X.stars[i] === +F.stars) && X.n[i] >= lo && X.n[i] <= hi && (F.outcome === "all" || kindOf(i) === F.outcome));
      if (!first) F.page = 0;
      if (first && current) { const k = hits.findIndex(i => X.id[i] === current); if (k >= 0) F.page = Math.floor(k / PAGE); }
      if (first && current) open(current); else if (hits.length) open(X.id[hits[F.page * PAGE] ?? hits[0]]); else { turn++; current = null; drawList(); panel.replaceChildren(h("p", { class: "hint" }, "Không có review nào khớp. Bỏ bớt một điều kiện lọc.")); }
    }
    const set = k => v => { F[k] = v; filter(); }, counts = Object.fromEntries(Object.keys(OUTCOMES).map(k => [k, k === "all" ? all.length : 0])); all.forEach(i => counts[kindOf(i)]++);
    // Mở từ liên kết: bỏ bộ lọc cũ nếu nó che mất review được chỉ tới
    if (current) Object.assign(F, { place: "", stars: "", user: "", outcome: "all" });
    const bar = h("div", { class: "filters" }, choose("Nhà hàng", [["", "Tất cả"], ...M.places.filter(p => p[3]).map(p => [p[0], `${p[0]} (${num(p[3])} review)`])], F.place, set("place")), choose("Số sao", [["", "Bất kỳ"], ...[1, 2, 3, 4, 5].map(s => [s, s + " sao"])], F.stars, set("stars")), choose("User có", USER_BANDS, F.user, set("user")),
      toggle("Kết quả", Object.entries(OUTCOMES), F.outcome, set("outcome")), h("button", { type: "button", class: "action", onclick: () => { if (!hits.length) return; const k = Math.floor(Math.random() * hits.length); F.page = Math.floor(k / PAGE); open(X.id[hits[k]]); } }, "Lấy ngẫu nhiên"));
    filter(true);
    return [bar, h("div", { class: "lookup" }, list, panel),
      limits(`Mô hình gắn cờ <b>${num(M.nFlagged)}</b> trong ${num(M.nVal)} review Validation: ${num(counts.hit)} bắt đúng, ${num(counts.wrong)} báo nhầm. Còn ${num(counts.miss)} review bị ẩn mà mô hình bỏ sót.`, "Mô hình chỉ xếp thứ hạng. Điểm của nó không phải xác suất bị ẩn, nên trang này chỉ so hạng.", "Bảng bốn kiểu ở trang P2 chia theo số review điểm cao nhất, còn trang này chia theo ngưỡng đã chốt, nên số review mỗi kiểu khác nhau.", "Chỉ có Train và Validation. Review thuộc Test không nằm trong gói dữ liệu, kể cả ở phần lịch sử user.")];
  });
  body.classList.add("full");
  return [h("header", { class: "head small" }, h("h1", {}, "Xem từng review và lý do của mô hình"), h("p", {}, "Danh sách chỉ gồm Validation, vì mô hình đã học từ Train nên điểm trên Train không trung thực. Review bị nghi nhất đứng đầu.")), body];
}
