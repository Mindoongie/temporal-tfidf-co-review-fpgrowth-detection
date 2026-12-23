// Thử viết review: gửi review tới server trên máy này (scripts/run_demo.py), hiện vị trí so với Validation và lý do của mô hình
const TRY = "thu-review";
const SAMPLES = [
  ["Khen chung chung", 5, "Amazing food!! Best restaurant in the city. The staff is so friendly and everything was delicious. Highly recommend!!!"],
  ["Kể chi tiết", 4, "Came here on a Tuesday night with two friends after work. We waited about fifteen minutes for a table, which was fine since the bar pours a decent happy hour beer. We shared the grilled octopus and the mushroom risotto, then I had the short rib. The octopus was tender with a nice char, but the risotto was a little salty for me. Our waiter was patient while we figured out how to split the check. It gets loud after eight, so go early if you want to talk. About $45 each with a drink, and I would come back for the short rib."],
  ["Chê gay gắt", 1, "Worst place ever. Rude staff and terrible food. Do not waste your money here!"],
];
const HABIT_NAMES = [["mixed", "Lúc cao lúc thấp"], ["five", "Toàn 5 sao"], ["one", "Toàn 1 sao"]];
// Giữ nội dung đang nhập khi sang trang khác rồi quay lại
const draft = { text: "", stars: 5, place: "", person: "new", profile: null };

async function api(path, body) {
  let r;
  try { r = await fetch("/api/" + path, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  catch { throw new Error("Không kết nối được server. Kiểm tra cửa sổ đang chạy python scripts/run_demo.py."); }
  const answer = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(answer.error || "Server gặp lỗi, xem cửa sổ đang chạy lệnh.");
  return answer;
}
const noServer = () => h("div", { class: "missing" }, h("h3", {}, "Trang này cần chạy mô hình trên máy"), h("p", {}, "Mở cửa sổ lệnh ở thư mục gốc của dự án rồi chạy lệnh dưới đây. Trình duyệt sẽ tự mở lại trang này:"),
  h("code", {}, "python scripts/run_demo.py"), h("p", { class: "hint" }, "Lần đầu cần chạy python scripts/make_demo.py để chuẩn bị. Các trang khác không cần lệnh này."));

// Làm tròn xuống để không bao giờ ghi "hơn 100%"
const aboveText = v => pct(Math.floor(v * 1000) / 1000);
function verdict(a) {
  const share = main2(VAL).filter_rate, wrong = 1 - pick(D.operating, { set: TEST, algorithm: "LightGBM", model: "M2" }).precision;
  return [h("div", { class: "answer " + (a.flagged ? "flagged" : "") }, h("h2", {}, a.flagged ? "Mô hình nghi review này sẽ bị ẩn" : "Mô hình không nghi review này"),
      h("p", {}, "Bị nghi hơn ", h("b", {}, aboveText(a.above)), " review Validation.")),
    h("p", {}, `Trong ${num(a.near.n)} review Validation có điểm gần nhất, `, h("b", {}, `${pct(a.near.hidden)} bị Yelp ẩn`), ` (mức chung ${pct(share)}).`),
    a.flagged && h("p", { class: "hint" }, `Gắn cờ chưa chắc là bị ẩn: trên Test NYC, ${pct(wrong)} review bị mô hình gắn cờ vẫn được Yelp hiển thị.`),
    a.notEnglish && h("p", { class: "note" }, "Nhiều từ trong review này mô hình chưa từng gặp. Mô hình chỉ học từ review tiếng Anh, nên kết quả này không đáng tin.")];
}
// Năm nhánh của đề tài. Chỉ P1 và P2 tạo ra điểm của M2; P3, P4, P5 cho thấy nhánh đó nhìn thấy gì, không cộng vào điểm
const branchBox = (tag, name, result, on, ...body) => h("section", { class: "branch" }, h("header", {}, h("b", {}, tag), h("h4", {}, name), h("strong", { class: on ? "on" : "" }, result)), body.flat(Infinity));
const fact = (label, value, note) => h("div", {}, h("span", {}, label), h("strong", {}, value), note && h("small", {}, note));
const zText = z => z == null ? "chưa đủ lịch sử để so" : `z = ${dec(z, 1)}`;

function scored(tag, name, b, reach, ...more) {
  const bars = [...b.factors.map(f => ({ label: f.label, sub: factorValue(f.value, f.kind), c: f.c })), { label: "Yếu tố khác của nhánh này", sub: "", c: b.rest }];
  return branchBox(tag, name, `${b.sum > 0 ? "Đẩy lên phía bị nghi" : "Kéo ra xa"} ${sgn(b.sum, 2)}`, b.sum > 0,
    rowChart({ rows: bars.map(b => ({ label: b.label, sub: b.sub, marks: [{ t: "bar", from: Math.min(0, b.c), v: Math.max(0, b.c), c: b.c > 0 ? "model" : "mute", tip: `${b.label}${b.sub ? ": " + b.sub : ""}. ${b.c > 0 ? "Đẩy lên" : "Kéo xuống"} ${dec(Math.abs(b.c), 2)}` }, { t: "text", v: Math.max(0, b.c), s: sgn(b.c, 2) }] })), domain: [-reach, reach], ticks: [0], fmt: () => "0", label: 250, pad: 60, dense: true }), more);
}
function ruleBranch(b) {
  const rate = main2(VAL).filter_rate, top = Math.max(.3, ...b.rules.map(r => r.hi ?? r.rate ?? 0)) * 1.05;
  return branchBox("P3", "Luật kết hợp", b.matched ? `Khớp ${num(b.matched)}/${num(b.total)} luật` : "Không khớp luật nào", b.matched > 0,
    b.matched ? [h("p", { class: "hint" }, `${b.rules.length > 1 ? `${b.rules.length} luật mạnh nhất trên Train` : "Luật"} mà review này khớp. Thanh là tỷ lệ bị ẩn của các review Validation cùng khớp luật.`),
      rowChart({ rows: b.rules.map(r => ({ label: r.rule.replaceAll(" + ", ", "), sub: `Train: ${pct(r.trainRate)}`, marks: r.rate == null ? [{ t: "text", v: 0, s: "không có review" }] : [{ t: "bar", v: r.rate, c: "hidden", tip: `${pct(r.rate)} trong ${num(r.n)} review Validation bị ẩn` }, r.lo != null && { t: "ci", lo: r.lo, hi: r.hi }, { t: "text", v: Math.max(r.rate, r.hi ?? 0), s: `${pct(r.rate)}  ${num(r.n)} review` }].filter(Boolean) })), domain: [0, top], ticks: [0], fmt: p0, ref: { v: rate, label: `chung ${pct(rate)}` }, label: 250, pad: 130, dense: true })]
      : h("p", { class: "hint" }, `Không có tổ hợp đặc điểm nào của review này nằm trong ${num(b.total)} luật dẫn tới bị ẩn.`));
}
function burstBranch(b) {
  const on = b.burst7 || b.burst30, r = g => pick(D.burst, { split: "val", group: g }).filter_rate;
  return branchBox("P4", "Đột biến theo thời gian", on ? "Nhà hàng đang có đợt đột biến" : "Không có đợt đột biến", on,
    h("div", { class: "verdicts" }, fact("Nhà hàng, tuần này", `${num(b.week)} review`, zText(b.z7)), fact("Nhà hàng, 30 ngày", `${num(b.month)} review`, zText(b.z30)), fact("Người viết, 30 ngày", `${num(b.writer)} review`, "kể cả bài này")),
    h("p", { class: "hint" }, `Điểm z cho biết số review cao hơn mức thường ngày của nhà hàng bao nhiêu, từ 2,5 mới xét là đột biến. Trên Validation, review trong đợt 7 ngày bị ẩn ${pct(r("trong đợt đột biến"))}, ngoài đợt ${pct(r("bình thường"))}.`));
}
function graphBranch(b) {
  const weeks = b.alerts.map(day), on = weeks.length > 0;
  return branchBox("P5", "Quan hệ user và nhà hàng", on ? "Nhà hàng từng có cảnh báo nhóm" : "Không có cảnh báo nhóm", on,
    h("div", { class: "verdicts" }, fact("Người viết khác, 30 ngày", num(b.reviewers)), fact("Có review đầu tiên trong 30 ngày này", b.reviewers ? `${num(b.fresh)} người` : "chưa có ai", b.reviewers > 0 && pct(b.fresh / b.reviewers, 0)), fact("Chung nhiều nhất với một nơi khác", `${num(b.shared)} người`)),
    h("p", { class: "hint" }, `${on ? `Tuần có cảnh báo: ${weeks.join(", ")}. Cảnh báo chỉ là trường hợp nên xem, không phải bằng chứng. ` : ""}Một người viết một bài chưa tạo thành nhóm, nên nhánh này chỉ nhìn được nhà hàng, không đổi theo nội dung bạn viết.`));
}
function reasons(a) {
  const { P1, P2, P3, P4, P5 } = a.branches, reach = Math.max(.5, ...[P1, P2].flatMap(b => [b.rest, ...b.factors.map(f => f.c)]).map(Math.abs)) * 1.05;
  const twins = a.nDuplicates > 0 && h("div", { class: "twins" }, h("p", { class: "hint" }, `${num(a.nDuplicates)} review trong Train và Validation giống bài này từ 50% trở lên. Giống nhất:`), h("ul", {}, a.duplicates.map(d => h("li", {}, `Giống ${p0(d.sim)}, nhà hàng ${d.place}, ngày ${day(d.day)}`))));
  return h("section", { class: "reasons" }, h("h3", {}, "Vì sao, nhìn từ năm nhánh phân tích"),
    h("h4", { class: "part" }, "Tính vào điểm của mô hình"), h("p", { class: "hint" }, "Đây là lý do của mô hình, không phải lý do của Yelp. Thanh sang phải đẩy review về phía bị nghi, sang trái kéo ra xa. Hai nhánh dùng chung một thang."),
    scored("P1", "Hành vi: người viết, số sao, nhà hàng", P1, reach), scored("P2", "Văn bản", P2, reach, twins),
    h("h4", { class: "part" }, "Không tính vào điểm, chỉ để đối chiếu"), h("p", { class: "hint" }, "Thêm ba nhánh này không giúp mô hình chính đoán tốt hơn một cách ổn định (", h("a", { href: "#mo-hinh" }, "xem trang Mô hình"), "), nên chúng không làm đổi kết quả ở trên."),
    ruleBranch(P3), burstBranch(P4), graphBranch(P5));
}
const samePost = a => h("section", {}, h("h3", {}, "Cùng review này, nếu người viết khác đi"), h("p", { class: "hint" }, "Giữ nguyên bài viết, số sao và nhà hàng. Thanh là phần review Validation ít bị nghi hơn."),
  rowChart({ rows: a.people.map(p => ({ label: p.name, sub: p.flagged ? "gắn cờ" : "không gắn cờ", marks: [{ t: "bar", v: p.above, c: p.flagged ? "model" : "mute", tip: `${p.name}: bị nghi hơn ${aboveText(p.above)} review Validation, ${p.flagged ? "gắn cờ" : "không gắn cờ"}` }, { t: "text", v: p.above, s: aboveText(p.above) }] })), domain: [0, 1], ticks: [0, .5, 1], fmt: p0, label: 170, pad: 70, dense: true }));

function tryForm(O) {
  draft.place ||= O.places.reduce((a, b) => Math.abs(b[1] - 300) < Math.abs(a[1] - 300) ? b : a)[0];
  draft.profile ||= { ...O.presets[0].profile };
  const panel = h("article", { class: "detail-review", "aria-live": "polite" }, h("p", { class: "hint" }, "Viết một review rồi bấm “Kiểm tra”, hoặc bắt đầu từ một mẫu có sẵn. Kết quả hiện ở đây."));
  const error = h("p", { class: "note", role: "alert", hidden: true }), send = h("button", { type: "submit", class: "send" }, "Kiểm tra"), left = h("small", {});
  const text = h("textarea", { id: "try-text", rows: 9, maxlength: O.maxChars, lang: "en", placeholder: "Write your review in English…", oninput: () => { draft.text = text.value; count(); } });
  const count = () => { left.textContent = `${num(text.value.length)}/${num(O.maxChars)} ký tự`; };
  const starBox = h("div", { class: "star-pick", role: "radiogroup", "aria-label": "Số sao" }), person = h("div"), numbers = h("div", { class: "numbers" });
  function drawStars() {
    starBox.replaceChildren(...[1, 2, 3, 4, 5].map(s => h("label", { class: s <= draft.stars ? "on" : "" }, h("input", { type: "radio", name: "stars", value: s, checked: s === draft.stars, "aria-label": s + " sao", onchange: () => { draft.stars = s; drawStars(); starBox.querySelector("input:checked").focus(); } }), "★")));
  }
  const field = (label, key, max) => h("label", { class: "pick" }, h("span", {}, label), h("input", { type: "number", min: 0, max, value: draft.profile[key], disabled: key !== "n" && !draft.profile.n, onchange: e => {
    draft.profile[key] = Math.max(0, Math.min(max, Math.round(+e.target.value || 0)));
    // Một review thì đầu tiên cũng là gần nhất; nhiều review thì đầu tiên không thể sau gần nhất
    const p = draft.profile; if (!p.n) p.first = p.last = 0; else if (p.n === 1) p.first = p.last = key === "last" ? p.last : p.first; else if (p.first < p.last) { if (key === "last") p.first = p.last; else p.last = p.first; }
    custom();
  } }));
  function custom() { draft.person = "custom"; drawPerson(); }
  function drawPerson() {
    person.replaceChildren(toggle("Người viết là", [...O.presets.map(p => [p.id, p.name]), ["custom", "Tự chỉnh"]], draft.person, v => { draft.person = v; const p = O.presets.find(p => p.id === v); if (p) draft.profile = { ...p.profile }; drawNumbers(); }));
    drawNumbers();
  }
  function drawNumbers() {
    numbers.replaceChildren(field("Đã viết trước đó (review)", "n", 500), field("Review đầu tiên cách đây (ngày)", "first", 3650), field("Review gần nhất cách đây (ngày)", "last", 3650), choose("Trước đây thường cho", HABIT_NAMES, draft.profile.habit, v => { draft.profile.habit = v; custom(); }));
    numbers.querySelector("select").disabled = !draft.profile.n;
  }
  async function submit(e) {
    e.preventDefault(); error.hidden = true; send.disabled = true; send.textContent = "Đang chấm…";
    try {
      const a = await api("score", { text: draft.text, stars: draft.stars, place: draft.place, profile: draft.profile });
      panel.replaceChildren(...[verdict(a), samePost(a), reasons(a)].flat().filter(Boolean));
      if (panel.getBoundingClientRect().top > innerHeight * .7) panel.scrollIntoView({ block: "start" });
    } catch (err) { error.textContent = err.message; error.hidden = false; }
    send.disabled = false; send.textContent = "Kiểm tra";
  }
  text.value = draft.text; count(); drawStars(); drawPerson();
  const samples = h("div", { class: "samples" }, h("span", {}, "Mẫu:"), SAMPLES.map(([name, s, t]) => h("button", { type: "button", class: "action", onclick: () => { text.value = draft.text = t; draft.stars = s; count(); drawStars(); } }, name)));
  const form = h("form", { class: "try-form", novalidate: true, onsubmit: submit },
    choose("Nhà hàng", O.places.map(([p, n, s]) => [p, `${p} (${num(n)} review, ${dec(s, 1)} sao)`]), draft.place, v => { draft.place = v; }),
    starBox, h("label", { class: "pick", for: "try-text" }, h("span", {}, "Review của bạn, viết bằng tiếng Anh")), text, left, samples, person, numbers, error, send);
  return [h("div", { class: "lookup try" }, form, panel),
    limits("Mô hình đoán <b>quyết định của bộ lọc Yelp</b>, không đoán review có trung thực hay không.", "Lịch sử người viết là giả định. Nhà hàng chỉ có mã vì dữ liệu không có tên.",
      `Ngày viết được đặt là ${day(O.today)}, ngày cuối của Validation. Review sau ngày này không được dùng.`, "Mô hình chỉ xếp thứ hạng, điểm của nó không phải xác suất bị ẩn. Hồ sơ mẫu lấy theo trung vị của user Validation có 3–9 review và từ 10 review.",
      "Mô hình và ngưỡng đã chốt từ trước, trang này không chỉnh gì thêm. Review bạn nhập không được lưu lại." + (O.public ? " Trang này mở qua Cloudflare, nên nội dung bạn gửi đi qua dịch vụ đó." : ""))];
}
function tryPage() {
  const body = h("div", { class: "bundle full" }, h("p", { class: "hint" }, "Đang kết nối mô hình…"));
  if (location.protocol === "file:") body.replaceChildren(noServer());
  else api("options").then(O => body.replaceChildren(...tryForm(O)), () => body.replaceChildren(noServer()));
  return [h("header", { class: "head small" }, h("h1", {}, "Thử viết một review"), h("p", {}, "Chọn nhà hàng, chọn người viết, rồi xem mô hình có nghi review của bạn bị bộ lọc Yelp ẩn hay không, và vì sao.")), body];
}
