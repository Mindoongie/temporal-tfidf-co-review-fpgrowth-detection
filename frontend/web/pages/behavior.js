// P1
function behavior() {
  const cells = D.filterRate, most = Math.max(...cells.map(d => d.mean)), total = cells.reduce((a, d) => a + d.size * d.mean, 0);
  const heat = h("div", { class: "heat" });
  const draw = mode => {
    const val = d => mode === "rate" ? d.mean : d.size * d.mean / total, peak = Math.max(...cells.map(val));
    heat.replaceChildren(h("span"), ...[1, 2, 3, 4, 5].map(s => h("span", { class: "hx" }, s + " sao")), ...USERS.flatMap((u, k) => [h("span", { class: "hy" }, USER_NAMES[k]), ...[1, 2, 3, 4, 5].map(s => {
      const d = pick(cells, { user: u, sao: s }), t = val(d) / peak;
      return h("div", { class: "cell" + (t > .6 ? " dark" : ""), tabindex: 0, style: { "--t": Math.round(100 * Math.sqrt(t) * .96 + 4) + "%" }, "data-tip": `User có ${USER_NAMES[k]}, chấm ${s} sao: ${pct(d.mean)} bị ẩn trong ${num(d.size)} review` }, pct(val(d)));
    })]));
  };
  draw("rate");
  const L = k => pick(D.userLabels, { labels_of_user: k }), users = D.userLabels.reduce((a, d) => a + d.users, 0);
  const parts = [["mọi review hiển thị", "shown", "mọi review đều hiển thị"], ["mọi review bị lọc", "hidden", "mọi review đều bị ẩn"], ["lẫn lộn", "ink", "lẫn lộn"]];
  const imp = D.importance.slice().sort((a, b) => b.ap_drop - a.ap_drop), seg = D.behaviorSegments, one = seg[0], best = pick(D.behaviorModel, { model: "LightGBM đủ P1" }), simple = pick(D.behaviorModel, { model: "luật: user ít review hơn" });
  const xs = [...new Set(D.drift.map(d => d.quarter))].sort(), years = [["2014-01-01", "học tới hết 2013", "model"], ["2013-01-01", "học tới hết 2012", "mute"], ["2012-01-01", "học tới hết 2011", "pale"]];
  return [
    opening("Review của tài khoản mới dễ bị ẩn hơn", `Chỉ dùng hành vi và số sao, chưa đọc nội dung review, mô hình đạt AP <b>${dec(best.ap)}</b>, gấp đôi mức đoán ngẫu nhiên (${dec(best.filter_rate)}). Chỉ dùng quy tắc "tài khoản có ít review thì gắn cờ" đạt ${dec(simple.ap)}.`),
    claim("Ở mọi mức sao, tài khoản có nhiều review ít bị ẩn hơn", [`Từ trên xuống dưới, tỷ lệ bị ẩn giảm ở cả năm cột. Theo số sao, review 1 sao và 5 sao bị ẩn nhiều hơn review ở các mức giữa.`, `Chọn <b>"Chiếm bao nhiêu trong số bị ẩn"</b> để xem phân bố: review 1 sao có tỷ lệ bị ẩn cao nhất, nhưng phần lớn review bị ẩn là <b>review 4–5 sao của tài khoản mới</b>, vì nhóm này đông hơn.`],
      toggle("Mỗi ô là", [["rate", "Tỷ lệ bị ẩn"], ["share", "Chiếm bao nhiêu trong số bị ẩn"]], "rate", draw),
      figure("Số review user đã viết × số sao, trên Train", heat, [["user", "User đã viết"], ["sao", "Số sao", num], ["size", "Số review", num], ["mean", "Bị ẩn", pct]], cells)),
    claim("Trạng thái review thường giống nhau trong cùng tài khoản", [`Trong ${num(users)} tài khoản có từ 2 review trở lên, chỉ <b>${pct(L("lẫn lộn").share_users)}</b> vừa có review bị ẩn vừa có review được hiển thị. Các tài khoản còn lại chỉ có review bị ẩn hoặc chỉ có review được hiển thị.`],
      figure("Tỷ lệ user, Train và Validation", h("div", { class: "stack" }, parts.map(([k, c, s]) => h("div", { class: "seg " + c, style: { flex: L(k).share_users } }, h("b", {}, pct(L(k).share_users)), h("span", {}, s)))))),
    claim("Độ mới của tài khoản quan trọng gấp đôi đặc trưng kế tiếp", [`Xáo trộn giá trị của từng đặc trưng rồi đo mức giảm AP. Các đặc trưng về lịch sử tài khoản liên quan chặt với nhau, nên cách đo này có thể đánh giá thấp mức đóng góp riêng của từng đặc trưng.`],
      figure("AP giảm khi xáo trộn cột", rowChart({ rows: imp.slice(0, 8).map(d => ({ label: d.meaning, marks: [{ t: "bar", v: d.ap_drop, c: "model" }, { t: "text", v: d.ap_drop, s: dec(d.ap_drop) }] })), domain: [0, .024], ticks: [0, .01, .02], fmt: d2, label: 330, pad: 60 }),
        [["meaning", "Đặc trưng"], ["ap_drop", "AP giảm", x => dec(x, 4)], ["gain", "Gain LightGBM", pct], ["lr_coef", "Hệ số LR", dec]], imp)),
    claim("Hành vi khó phân biệt giữa các tài khoản mới", [`Tài khoản chỉ có 1 review chiếm <b>${p0(one.share_of_filtered)}</b> số review bị ẩn. Trong nhóm này, AUC chỉ ${dec(one.auc)}, gần mức đoán ngẫu nhiên: chưa có lịch sử để so sánh.`, `Vì vậy cần xem thêm <a href="#van-ban">nội dung review</a>.`],
      figure("AUC trên Validation, kèm khoảng tin cậy 95%", rowChart({ rows: seg.map((d, k) => ({ label: USER_NAMES[k], sub: p0(d.share_of_filtered) + " số bị ẩn", marks: [{ t: "ci", lo: d.auc_lo, hi: d.auc_hi, c: "model" }, { t: "dot", v: d.auc, c: "model", tip: `AUC ${dec(d.auc)} (${dec(d.auc_lo)}–${dec(d.auc_hi)}), ${num(d.n_reviews)} review` }, { t: "text", v: d.auc_hi, s: dec(d.auc) }] })), domain: [.45, 1], ticks: [.5, .6, .7, .8, .9, 1], fmt: d1, ref: { v: .5, label: "tung đồng xu" }, label: 170, pad: 60 }),
        [["user", "User có"], ["n_reviews", "Số review", num], ["filter_rate", "Bị ẩn", pct], ["share_of_filtered", "Chiếm trong số bị ẩn", pct], ["filtered_users", "User có review bị ẩn", num], ["ap", "AP", dec], ["auc", "AUC", dec]], seg)),
    claim("Độ chính xác của mô hình giảm theo thời gian", [`Nếu không cập nhật, khả năng dự đoán giảm dần qua từng quý. Huấn luyện thêm bằng dữ liệu mới cải thiện được một phần.`],
      figure("AUC theo quý. Trục bắt đầu từ 0,64; quý 3/2014 chỉ tới 20/07", lines({ xs: xs.map(q => q.replace(/20(..)Q(.)/, "Q$2/$1")), y: { domain: [.64, .8], ticks: [.65, .7, .75, .8], fmt: d2, title: "AUC" }, series: years.map(([k, name, c]) => { const g = Object.fromEntries(D.drift.filter(d => d.train_before === k).map(d => [d.quarter, d.auc])); return { name, c, vals: xs.map(q => g[q] ?? null), tips: xs.map(q => `${q}, ${name}: AUC ${dec(g[q])}`) }; }) }),
        [["train_before", "Học trước ngày", day], ["quarter", "Quý"], ["n_reviews", "Số review", num], ["filter_rate", "Bị ẩn", pct], ["ap", "AP", dec], ["auc", "AUC", dec]], D.drift)),
    limits("Nhãn là trạng thái lúc thu thập (đầu 2015), còn đặc trưng chỉ nhìn tới tuần viết review.", `Nhóm user từ 10 review chỉ có ${num(seg[3].filtered_users)} tài khoản có review bị ẩn, nên số của nhóm này dao động mạnh.`),
  ];
}
