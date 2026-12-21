// Nội dung bảy trang. Mọi con số lấy từ DATA (data.js), không gõ tay.
const D = DATA, VAL = "Validation NYC", TEST = "Test NYC", OTHER = "Ngoài NYC", SETS = [VAL, TEST, OTHER];
const overall = Object.fromEntries(D.splits.map(s => [s.set, s.rate]));
const p0 = t => pct(t, 0), d2 = t => dec(t, 2), d1 = t => dec(t, 1);
const main2 = set => pick(D.comparison, { set, algorithm: "LightGBM", model: "M2" });

const opening = (title, lead) => h("header", { class: "head" }, h("h1", {}, title), h("p", { html: lead }));
const claim = (title, body, ...fig) => h("section", { class: "claim" }, h("div", { class: "say" }, h("h2", {}, title), h("div", { html: body.map(b => `<p>${b}</p>`).join("") })), h("div", { class: "show" }, fig));
const limits = (...items) => h("section", { class: "limits" }, h("h2", {}, "Đọc kết quả này thế nào cho đúng"), h("ul", {}, items.map(i => h("li", { html: i }))));
