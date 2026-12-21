// P2
function textPage() {
  const T = Object.fromEntries(D.textModels.map(d => [d.model, d])), S = pick(D.textSegments, { group: USERS[0] });
  const names = [["P1", "Chỉ hành vi", "ap_P1"], ["P2", "Chỉ văn bản", "ap_P2"], ["P1+P2", "Hành vi + văn bản", "ap_both"]];
  const apRows = who => names.map(([k, label, col]) => {
    const all = who === "all", v = all ? T[k].ap : S[col], c = k === "P1+P2" ? "model" : "mute";
    return { label, marks: [{ t: "ci", lo: all ? T[k].ap_lo : v, hi: all ? T[k].ap_hi : v, c }, { t: "dot", v, c, tip: `${label}: AP ${dec(v)}` }, { t: "text", v: all ? T[k].ap_hi : v, s: dec(v) }] };
  });
  const box = h("div"), ap = who => { const rate = who === "all" ? T.P1.filter_rate : S.filter_rate; box.replaceChildren(rowChart({ rows: apRows(who), domain: [0, .28], ticks: [0, .1, .2], fmt: d1, ref: { v: rate, label: "đoán ngẫu nhiên " + dec(rate) }, label: 170, pad: 70 })); };
  ap("all");
  const lens = ["tới 10 từ", "11-25 từ", "26-50 từ", "trên 50 từ"], sims = ["dưới 0,5", "0,5-0,7", "0,7-0,9", "0,9-1", "trùng hẳn", "quá ngắn để so"];
  const bar = (label, d, c, tip) => ({ label, marks: [{ t: "bar", v: d.mean, c, tip }, { t: "text", v: d.mean, s: `${pct(d.mean)}  của ${num(d.size)} review` }] });
  const dupBox = h("div"), axis = { domain: [0, 1], ticks: [0, .25, .5, .75, 1], fmt: p0, pad: 190 };
  const dup = by => dupBox.replaceChildren(by === "length"
    ? rowChart({ rows: lens.flatMap(l => [bar("Dài " + l + ", gần trùng", pick(D.duplicateLength, { length: l, kind: "giống review của user khác" }), "hidden"), bar("còn lại", pick(D.duplicateLength, { length: l, kind: "còn lại" }), "mute")]), ...axis, label: 220, dense: true })
    : rowChart({ rows: sims.map(s => bar(s, pick(D.duplicateRate, { split: by, max_sim: s }), s === "dưới 0,5" || s === "quá ngắn để so" ? "mute" : "hidden")), ...axis, label: 150 }));
  dup("length");
  const side = (k, c) => { const g = D.terms.filter(t => t.side === k).sort((a, b) => Math.abs(b.coef) - Math.abs(a.coef)).slice(0, 12), m = 1.65; return g.map(t => h("div", { class: "term " + c }, h("i", { style: { width: Math.abs(t.coef) / m * 100 + "%" } }), h("b", {}, t.term === "s" ? "'s" : t.term))); };
  const E = k => pick(D.errors, { kind: k }), err = [["bị lọc, mô hình bắt được", "Bắt đúng", "hidden"], ["hiển thị, mô hình báo nhầm", "Báo nhầm", "model"], ["bị lọc, mô hình bỏ sót hẳn", "Bỏ sót hẳn", "ring"], ["hiển thị, mô hình đúng", "Cho qua đúng", "shown"]];
  const box4 = h("div", { class: "quad" }, h("span"), h("span", { class: "qh" }, "Yelp ẩn"), h("span", { class: "qh" }, "Yelp hiển thị"), ...[["Mô hình nghi", 0], ["Mô hình bỏ qua", 2]].flatMap(([s, i]) => [h("span", { class: "qv" }, s), ...err.slice(i, i + 2).map(([k, name, c]) => { const e = E(k); return h("div", { class: "q" }, h("h3", {}, h("i", { class: "d-" + c }), name), h("strong", {}, num(e.n_reviews)), h("p", { html: `<b>${p0(e.single_review_user)}</b> là của user chỉ có 1 review.<br>Trung bình ${num(e.txt_n_words)} từ.` })); })]));
  const wrong = E(err[1][0]), flagged = wrong.n_reviews + E(err[0][0]).n_reviews;
  return [
    opening("Nội dung review giúp bổ sung tín hiệu hành vi", `Khi thêm nội dung review, AP trên Validation tăng từ ${dec(T.P1.ap)} lên <b>${dec(T["P1+P2"].ap)}</b>. Đây là nhánh duy nhất giúp mô hình cải thiện ổn định trên cả ba tập.`),
    claim("Nội dung review giúp ích nhiều nhất với tài khoản mới", [`Tài khoản chỉ có 1 review chưa có lịch sử, nhưng vẫn có nội dung để phân tích. Ở nhóm này, AP tăng từ ${dec(S.ap_P1)} lên <b>${dec(S.ap_both)}</b>.`, `Mức đoán ngẫu nhiên khác nhau giữa hai nhóm vì review của tài khoản mới thường bị ẩn hơn.`],
      toggle("Chấm trên", [["all", "Mọi user"], ["new", "User chỉ có 1 review"]], "all", ap), figure("AP trên Validation, LightGBM", box, [["model", "Đặc trưng"], ["n_features", "Số cột", num], ["ap", "AP", dec], ["ap_lo", "Từ", dec], ["ap_hi", "Đến", dec], ["auc", "AUC", dec]], D.textModels)),
    claim("Review dài gần giống review của người khác thường bị ẩn hơn", [`Hai câu ngắn giống nhau là chuyện thường ("Great food!"). Với review trên 50 từ, tỷ lệ bị ẩn là <b>${pct(pick(D.duplicateLength, { length: "trên 50 từ", kind: "giống review của user khác" }).mean)}</b> nếu nội dung gần giống review của tài khoản khác.`, `Đây là tín hiệu mạnh nhưng hiếm, nên ít ảnh hưởng đến kết quả chung.`],
      toggle("Xem theo", [["length", "Độ dài"], ["train", "Độ giống, Train"], ["val", "Độ giống, Validation"]], "length", dup), figure("Tỷ lệ bị ẩn", dupBox, [["split", "Tập"], ["max_sim", "Độ giống cao nhất"], ["size", "Số review", num], ["mean", "Bị ẩn", pct]], D.duplicateRate)),
    claim("Review bị ẩn thường dùng từ chung chung; review hiển thị thường nhắc đến món ăn", [`Bên trái là những từ gắn với review bị ẩn, thường chung chung hoặc gay gắt. Bên phải là những từ gắn với review được hiển thị, thường là tên món ăn hoặc cách diễn đạt dè dặt.`, `Thanh càng dài, từ đó càng có trọng số trong mô hình.`],
      figure("12 từ mạnh nhất mỗi phía, theo hệ số Logistic Regression", h("div", { class: "terms" }, h("div", { class: "l" }, h("h3", {}, "Nghiêng về bị ẩn"), side("bị lọc", "hidden")), h("div", { class: "r" }, h("h3", {}, "Nghiêng về hiển thị"), side("hiển thị", "shown"))), [["side", "Phía", say], ["term", "Từ"], ["coef", "Hệ số", x => dec(x, 2)]], D.terms)),
    claim("Review bị ẩn ngắn hơn; cách viết hoa gần như không phân biệt hai nhóm", [`Review bị ẩn ngắn hơn khoảng một phần ba. Viết hoa và dùng đại từ "tôi" gần như không giúp phân biệt hai nhóm: <b>đây là kết quả âm tính</b>, trái với dự đoán ban đầu.`],
      figure("Trung bình mỗi review. AUC càng xa 0,5 thì càng phân biệt được", table([["meaning", "Đặc trưng"], ["mean_filtered", "Bị ẩn", x => dec(x, 2)], ["mean_shown", "Hiển thị", x => dec(x, 2)], ["auc_val", "AUC", dec]], D.style))),
    claim("Mô hình thường báo nhầm review của tài khoản mới", [`Mô hình thường gắn cờ review ngắn của tài khoản mới. <b>${p0(wrong.single_review_user)}</b> số review bị báo nhầm là của tài khoản chỉ có 1 review.`, `Ngược lại, review bị ẩn nhưng mô hình bỏ sót thường do tài khoản lâu năm viết và có nội dung dài hơn.`],
      figure(`Xét ${num(flagged)} review có điểm nghi ngờ cao nhất trên Validation. Hàng dưới chỉ tính các review có điểm thấp hơn`, box4)),
    limits("Trùng văn bản cũng có thể do một người đăng lại bằng tài khoản khác.", "Nội dung được nén thành 100 chiều, không đọc được ý nghĩa từng chiều. Bảng từ ngữ lấy từ một mô hình riêng.", "Cách tìm gần trùng có thể sót khoảng 13% số cặp giống sát 0,5. Từ 0,7 trở lên gần như không sót."),
  ];
}
