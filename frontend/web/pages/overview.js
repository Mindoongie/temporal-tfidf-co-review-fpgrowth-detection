// Tổng quan
function overview() {
  const steps = [
    ["Review nào bị bộ lọc Yelp ẩn?", `Yelp tự ẩn một phần review mà không nói lý do. Mỗi chấm là khoảng ${num(D.splits[0].n / 1000)} review nhà hàng ở New York, viết từ 2004 đến 2013.`, n => `Cứ 1.000 review thì <b>${n} bị ẩn</b>. Nhìn chung thì chúng lẫn vào nhau.`],
    ["Tỷ lệ bị ẩn giảm khi tài khoản có nhiều review", "Bốn cột cho biết người viết đã có bao nhiêu review vào thời điểm đó.", () => "Review của tài khoản chỉ có 1 review bị ẩn nhiều nhất. Tài khoản càng có nhiều review, tỷ lệ bị ẩn càng thấp."],
    ["Trong nhóm tài khoản mới, 1 sao dễ bị ẩn nhất", "Chỉ giữ lại tài khoản mới có 1 review, rồi tách theo số sao.", () => `Review 1 sao của họ bị ẩn <b>${pct(pick(D.filterRate, { user: USERS[0], sao: 1 }).mean)}</b>. Phía 5 sao cũng nhích lên.`],
    ["Review 1 sao của tài khoản lâu năm", "Giữ nguyên cách chia, chỉ xem tài khoản có từ 10 review.", () => `Tỷ lệ bị ẩn còn <b>${pct(pick(D.filterRate, { user: USERS[3], sao: 1 }).mean)}</b>. Lịch sử tài khoản liên quan đến việc review có bị ẩn hay không nhiều hơn số sao.`],
  ];
  const canvas = h("canvas", { role: "img", "aria-label": "1.000 chấm, chấm đỏ là review bị ẩn" }), labels = h("div", { class: "flabels" });
  const pinned = h("div", { class: "pinned" }, h("div", { class: "canvas" }, canvas, labels), h("div", { class: "legend" }, h("span", {}, h("i", { class: "d-hidden" }), "bị ẩn"), h("span", {}, h("i", { class: "d-shown" }), "được hiển thị")));
  const f = field(canvas, labels);
  const text = steps.map(([t, a, b], i) => h("div", { class: "step" }, h("div", {}, h(i ? "h2" : "h1", {}, t), h("p", {}, a), h("p", { html: b(f.hidden) }))));
  const story = h("section", { class: "story" }, h("div", { class: "steps" }, text), pinned);
  let now = 0;
  const watch = new IntersectionObserver(es => es.forEach(e => { const k = text.indexOf(e.target); e.target.classList.toggle("on", e.isIntersecting); if (e.isIntersecting && k !== now) f.go(now = k); }), { rootMargin: matchMedia("(max-width: 1000px)").matches ? "-72% 0px -28% 0px" : "-50% 0px -50% 0px" });
  text.forEach(t => watch.observe(t));
  window.stopPage = () => watch.disconnect();

  const cell = (user, sao) => pick(D.filterRate, { user, sao }).mean, rule = D.rules.reduce((a, b) => b.train_confidence > a.train_confidence ? b : a);
  const dup = kind => pick(D.duplicateLength, { length: "trên 50 từ", kind }), burst = group => pick(D.burst, { split: "val", group }).filter_rate;
  const rec = k => pick(D.recovery[k], { method: "directional_dense" }), five = rec("five");
  const pair = (rows, c = "hidden") => rowChart({ rows: rows.map(([label, v, s, cc]) => ({ label, marks: [{ t: "bar", v, c: cc || c }, { t: "text", v, s }] })), domain: [0, 1], ticks: [], fmt: p0, label: 170, pad: 64, dense: true });
  const angles = [
    ["hanh-vi", "Tài khoản càng mới càng dễ bị ẩn", "Tín hiệu mạnh nhất trong cả năm góc.", pair([["1 sao, user mới", cell(USERS[0], 1), pct(cell(USERS[0], 1))], ["1 sao, từ 10 review", cell(USERS[3], 1), pct(cell(USERS[3], 1)), "mute"]]), "Mốc so sánh", ""],
    ["van-ban", "Review dài mà gần trùng người khác thì hay bị ẩn", `Nhưng rất hiếm, chỉ ${num(dup("giống review của user khác").size)} review. Review bị ẩn cũng ngắn hơn.`, pair([["Trên 50 từ, gần trùng", dup("giống review của user khác").mean, pct(dup("giống review của user khác").mean)], ["Trên 50 từ, còn lại", dup("còn lại").mean, pct(dup("còn lại").mean), "mute"]]), "Có, ở cả ba tập", "yes"],
    ["luat", "1 sao + user mới + quán ít review", `Tổ hợp mạnh nhất trong ${num(D.rules.length)} luật, nhưng yếu đi trên dữ liệu sau đó.`, pair([["Train", rule.train_confidence, pct(rule.train_confidence)], ["Validation", rule.val_confidence, pct(rule.val_confidence)]]), "Không", "no"],
    ["dot-bien", "Đợt tăng đột ngột bị ẩn nhiều hơn một chút", "Đột biến không phải bằng chứng: khai trương hay lên báo cũng tạo ra đợt tăng.", pair([["Trong đợt", burst("trong đợt đột biến"), pct(burst("trong đợt đột biến"), 2)], ["Ngoài đợt", burst("bình thường"), pct(burst("bình thường"), 2), "mute"]]), "Một chút, chỉ với Logistic Regression", "no"],
    ["quan-he", "Tìm lại được nhóm giả lập, nhưng cũng báo nhầm nhiều", "Nhóm khách thật cùng chấm 5 sao có thể trông giống nhóm được tạo để thử nghiệm.", pair([["Nhóm giả lập tìm lại", five.n_matched / five.n_gt, `${five.n_matched}/${five.n_gt}`], ["Khách thật bị báo nhầm", five.control_matched / five.control_n, `${five.control_matched}/${five.control_n}`, "mute"]], "model"), "Không", "no"],
  ];
  const ledger = h("section", { class: "ledger" }, h("div", { class: "lhead" }, h("h2", {}, "Năm góc nhìn, mỗi góc một phát hiện"), h("span", {}, "Ghép vào mô hình có giúp không?")),
    angles.map(([id, t, s, viz, v, c]) => { const p = PAGES.find(p => p.id === id); return h("a", { class: "angle", href: "#" + id }, h("div", { class: "who" }, h("b", {}, p.tag), p.name), h("div", { class: "what" }, h("h3", {}, t), h("p", {}, s)), viz, h("div", { class: "verdict " + c }, v)); }));

  const op = pick(D.operating, { set: TEST, algorithm: "LightGBM" }), m = main2(TEST), m1 = pick(D.comparison, { set: TEST, algorithm: "LightGBM", model: "M1" });
  const dots = (share, cap) => h("div", { class: "big" }, h("strong", {}, pct(share)), h("p", {}, cap), hundred([[share, "hidden", "bị ẩn"], [1 - share, "shown", "được hiển thị"]]));
  const result = claim("Kết hợp thông tin giúp mô hình xếp hạng tốt hơn", [
    `Trong 500 review bị mô hình nghi ngờ nhất trên Test NYC, gần một nửa bị Yelp ẩn. Nếu chọn ngẫu nhiên, tỷ lệ này chỉ khoảng một phần mười.`,
    `Trên toàn bộ tập, AP đạt <b>${dec(m.ap)}</b> khi dùng hành vi và văn bản, ${dec(m1.ap)} khi chỉ dùng hành vi, so với ${dec(m.filter_rate)} nếu đoán ngẫu nhiên. AP đo khả năng xếp review bị ẩn lên đầu danh sách.`,
    `Như vậy vẫn <b>chưa đủ để thay bộ lọc</b>. <a href="#mo-hinh">Xem mô hình sai ở đâu</a>`],
    h("div", { class: "two" }, dots(op["precision@500"], "trong 500 review có điểm nghi ngờ cao nhất"), dots(m.filter_rate, "khi chọn ngẫu nhiên")), legend([["d-hidden", "bị ẩn"], ["d-shown", "được hiển thị"]]));

  const own = D.splits.slice(0, 3), sum = own.reduce((a, s) => a + s.n, 0), split = s => h("div", { class: "split", style: { flex: s.n / sum } }, h("b", {}, s.set), h("span", {}, s.use), h("small", {}, `${num(s.n)} review, ${pct(s.rate)} bị ẩn`), h("small", {}, s.time));
  const time = h("section", { class: "splits" }, h("h2", {}, "Huấn luyện trên dữ liệu cũ, đánh giá trên dữ liệu mới"), h("p", {}, `${num(D.reviews)} review của ${num(D.restaurants)} nhà hàng ở New York được chia theo thời gian để mô hình không dùng trước dữ liệu tương lai. Hai tập đánh giá cuối chỉ được mở một lần.`),
    h("div", { class: "line" }, own.map(split)), h("div", { class: "line outside" }, split(D.splits[3])));
  result.classList.add("band");
  return [story, ledger, result, time];
}
