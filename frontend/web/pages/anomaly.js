// P4
function anomaly() {
  const IN = "trong đợt đột biến", OUT = "bình thường", a = pick(D.burst, { split: "val", group: IN }), b = pick(D.burst, { split: "val", group: OUT });
  const byUser = USERS.flatMap((u, k) => [IN, OUT].map(g => { const d = pick(D.burstByUser, { user: u, burst: g }), c = g === IN ? "hidden" : "mute"; return { label: g === IN ? "User có " + USER_NAMES[k] : "", marks: [{ t: "bar", v: d.filter_rate, c }, { t: "ci", lo: d.rate_lo, hi: d.rate_hi, c: "ink" }, { t: "text", v: d.rate_hi, s: `${pct(d.filter_rate)}  của ${num(d.n_reviews)} review` }] }; }));
  const zs = [2, 2.5, 3, 4], zBox = h("div", { class: "two" }), zDraw = w => {
    const row = split => zs.map(z => pick(D.burstThresholds, { split, window: w, z_threshold: z })), tops = D.burstThresholds.map(d => d.filter_rate), max = Math.ceil(Math.max(...tops) * 20) / 20;
    zBox.replaceChildren(...[["train", "Train", overall.Train], ["val", "Validation", overall[VAL]]].map(([s, name, base]) => { const r = row(s); return figure(name, lines({ xs: zs.map(z => "z ≥ " + dec(z, z % 1 ? 1 : 0)), height: 250, pad: 96, y: { domain: [.05, max], ticks: [.05, .1, .15, .2, .25].filter(t => t <= max), fmt: p0, title: "Bị ẩn" }, series: [
      { name: "mọi đợt", c: "hidden", vals: r.map(d => d.filter_rate), tips: r.map(d => `${pct(d.filter_rate, 2)} bị ẩn trong ${num(d.n_reviews)} review ở ${num(d.n_restaurants)} nhà hàng`) },
      { name: "bỏ 1 quán", c: "ink", dash: true, vals: r.map(d => d.filter_rate_without_top), tips: r.map(d => `Bỏ nhà hàng ${d.top_restaurant} (${num(d.top_n_filtered)} review bị ẩn): còn ${pct(d.filter_rate_without_top, 2)}`) },
      { name: "mức chung", c: "mute", vals: zs.map(() => base), tips: zs.map(() => `Mức chung: ${pct(base, 2)}`) }] })); }));
  };
  zDraw("7");
  const detail = h("div", { class: "detail", "aria-live": "polite" }), month = d => d.start_week.slice(5, 7) + "/" + d.start_week.slice(0, 4), named = { "3962val": "", "4083train": "", "3237train": "left", "2440val": "" };
  const ep = plane({ x: { domain: [30, 200], ticks: [50, 100, 150, 200], fmt: num, title: "Số review trong đợt" }, y: { domain: [0, .7], ticks: [0, .2, .4, .6], fmt: p0, title: "Bị ẩn" }, height: 340, refs: [{ y: overall[VAL], label: "mức chung trên Validation" }],
    pts: D.episodes.map((d, i) => ({ id: i, x: d.n_reviews, y: d.filter_rate, c: "hidden", side: named[d.product_id + d.split], label: d.product_id + d.split in named ? "Quán " + d.product_id : "", tip: `Nhà hàng ${d.product_id}, ${month(d)}: ${pct(d.filter_rate)} bị ẩn trong ${num(d.n_reviews)} review`,
      on: () => detail.replaceChildren(h("h3", {}, "Nhà hàng " + d.product_id), h("p", { html: `Từ tuần ${day(d.start_week)} đến ${day(d.end_week)} có <b>${num(d.n_reviews)}</b> review, <b>${num(d.n_filtered)}</b> bị ẩn (${pct(d.filter_rate)}). ${pct(d.single_review_user_share)} là của user chỉ có 1 review.` }), h("p", {}, linkPlace(d.product_id, "Xem nhà hàng này theo thời gian", [iso(dayOf(d.start_week) - 6), d.end_week]))) })) });
  ep.select(D.episodes.findIndex(d => d.product_id === "3962" && d.split === "val"));
  const hot = pick(D.episodes, { product_id: "3962" }), calm = pick(D.episodes, { product_id: "4083" }), U = D.unsupervised;
  return [
    opening("Đợt tăng đột ngột có nhiều review bị ẩn hơn, nhưng chỉ một chút", `Khi một nhà hàng bỗng nhận nhiều review trong 7 ngày, <b>${pct(a.filter_rate, 2)}</b> review trong đợt bị ẩn, ngoài đợt là ${pct(b.filter_rate, 2)} (Validation, ${num(a.n_reviews)} review trong đợt).`),
    claim("Mức tăng chủ yếu đến từ tài khoản mới", [`Khi chia theo người viết, chỉ nhóm tài khoản có 1 review có khác biệt rõ. Ở ba nhóm còn lại, tỷ lệ trong và ngoài đợt tương tự nhau.`, `Vạch đen biểu thị khoảng tin cậy 95%.`],
      legend([["d-hidden", "trong đợt đột biến"], ["d-mute", "bình thường"]]), figure("Tỷ lệ bị ẩn, Train và Validation", rowChart({ rows: byUser, domain: [0, .22], ticks: [0, .05, .1, .15, .2], fmt: p0, label: 190, pad: 190, dense: true }),
        [["user", "User có"], ["burst", "Nhóm"], ["n_reviews", "Số review", num], ["filter_rate", "Bị ẩn", pct], ["rate_lo", "Từ", pct], ["rate_hi", "Đến", pct]], D.burstByUser)),
    claim("Một nhà hàng làm tỷ lệ của các đợt tăng cao hơn", [`Khi tăng ngưỡng z (chỉ giữ các đợt đột ngột hơn), tỷ lệ bị ẩn trên Validation tăng. Nhưng nếu bỏ <b>nhà hàng đóng góp nhiều review bị ẩn nhất</b>, mức tăng giảm rõ rệt.`],
      toggle("Cửa sổ", [["7", "7 ngày"], ["30", "30 ngày"]], "7", zDraw), zBox),
    claim("Đợt lớn chưa chắc nhiều review bị ẩn", [`Nhà hàng 3962 có ${num(hot.n_reviews)} review trong đợt, ${pct(hot.filter_rate)} bị ẩn. Nhà hàng 4083 có đợt lớn hơn hẳn (${num(calm.n_reviews)} review) mà chỉ ${pct(calm.filter_rate)}.`, `Khai trương, lên báo hay khuyến mãi cũng tạo ra đợt tăng, nên <b>đột biến không phải bằng chứng</b>.`, `Bấm vào một chấm để xem.`],
      figure("20 đợt lớn nhất", h("div", {}, ep, detail), [["product_id", "Nhà hàng"], ["start_week", "Từ tuần", day], ["end_week", "Đến tuần", day], ["n_reviews", "Số review", num], ["n_filtered", "Bị ẩn", num], ["filter_rate", "Tỷ lệ", pct], ["single_review_user_share", "Của user 1 review", pct], ["max_burst_z_7d", "z cao nhất", d1]], D.episodes)),
    claim("Các phương pháp không dùng nhãn khó phát hiện nhóm bị ẩn nhiều nhất", [`Các phương pháp này tìm kiếm trường hợp <b>hiếm gặp</b>. Tuy nhiên, nhóm có tỷ lệ bị ẩn cao nhất là tài khoản mới, một nhóm <b>phổ biến</b> trên Yelp.`, `Kết quả cho thấy các phương pháp này không dự đoán tốt trạng thái bị ẩn.`],
      figure("AP trên Validation, kèm khoảng tin cậy 95%", rowChart({ rows: U.map((d, i) => { const c = i ? "mute" : "model"; return { label: d.name, marks: [{ t: "ci", lo: d.ap_lo, hi: d.ap_hi, c }, { t: "dot", v: d.ap, c, tip: `AP ${dec(d.ap)}, AUC ${dec(d.auc)}` }, { t: "text", v: d.ap_hi, s: dec(d.ap) }] }; }), domain: [0, .2], ticks: [0, .05, .1, .15, .2], fmt: d2, ref: { v: U[0].filter_rate, label: "đoán ngẫu nhiên " + dec(U[0].filter_rate) }, label: 250, pad: 60 }),
        [["name", "Cách đoán"], ["ap", "AP", dec], ["ap_lo", "Từ", dec], ["ap_hi", "Đến", dec], ["auc", "AUC", dec]], U)),
    limits("Dữ liệu chỉ có ngày, không có giờ, nên không thấy được các đợt dồn trong vài phút hay vài giờ.", "Khoảng tin cậy lấy mẫu theo user, chưa tính việc review dồn vào ít nhà hàng.", "Nhà hàng mới chưa đủ lịch sử để tính đột biến lại có tỷ lệ bị ẩn cao, nên phải đọc riêng."),
  ];
}
