// Gói dữ liệu outputs/ui/ do scripts/make_ui_data.py dựng: mỗi file gán một ô của UI, nạp bằng thẻ <script> khi cần.
window.UI = {};
const FORMAT = 1, COMMAND = "python scripts/make_ui_data.py", opened = {};
const load = file => opened[file] ??= new Promise((ok, no) => document.head.append(h("script", { src: `../../outputs/ui/${file}.js`, onload: () => ok(UI[file]), onerror: () => no(new Error(file)) })));
const manifest = () => load("manifest").then(m => m.format === FORMAT ? m : Promise.reject(new Error("gói cũ")));

const missing = what => h("div", { class: "missing" }, h("h3", {}, "Chưa có dữ liệu để " + what), h("p", {}, "Phần này đọc gói dữ liệu trên máy, không đi kèm repo vì có nguyên văn review. Tạo gói bằng lệnh dưới đây rồi tải lại trang:"),
  h("code", {}, COMMAND), h("p", { class: "hint" }, "Lệnh cần dữ liệu và đặc trưng đã tính sẵn, xem mục 3 của docs/ui.md. Các trang khác không cần gói này."));
// Khung chờ: nạp xong thì vẽ, thiếu gói thì hiện lệnh cần chạy
function fromBundle(what, files, draw) {
  const box = h("div", { class: "bundle" }, h("p", { class: "hint" }, "Đang mở dữ liệu…"));
  Promise.all([manifest(), ...files.map(load)]).then(all => box.replaceChildren(...[draw(...all)].flat()), () => box.replaceChildren(missing(what)));
  return box;
}

// Chế độ chụp ảnh: mọi đoạn review rút còn 12 từ. Bản đầy đủ không nằm trong trang khi đang bật
const EXCERPT = 12, full = new WeakMap();
let photo = new URLSearchParams(location.search).has("chup-anh");
try { photo ||= sessionStorage.photo === "1"; } catch { /* trình duyệt chặn bộ nhớ với file:// */ }
const cut = t => { const w = t.replace(/…$/, "").split(/\s+/); return w.length > EXCERPT ? w.slice(0, EXCERPT).join(" ").replace(/[.,;:!?]+$/, "") + "…" : t; };
const paint = e => { e.textContent = photo ? cut(full.get(e)) : full.get(e); };
const quote = (text, cls = "") => { const e = h("p", { class: "quote " + cls, lang: "en" }); full.set(e, text || "(không có chữ)"); paint(e); return e; };
function photoButton() {
  const b = h("button", { type: "button", class: "photo", "aria-pressed": photo, title: "Mọi review chỉ còn trích đoạn 12 từ. Bật trước khi chụp cho slide và báo cáo", onclick: () => {
    photo = !photo; try { sessionStorage.photo = photo ? "1" : ""; } catch { /* như trên */ }
    b.setAttribute("aria-pressed", photo); document.querySelectorAll(".quote").forEach(paint);
  } }, "Chế độ chụp ảnh");
  return b;
}

// Không hiện mã user: mỗi màn hình đặt tên User A, User B... theo thứ tự xuất hiện
function namer() {
  const seen = new Map(), letters = i => (i > 25 ? letters(Math.floor(i / 26) - 1) : "") + String.fromCharCode(65 + i % 26);
  return key => { if (!seen.has(key)) seen.set(key, "User " + letters(seen.size)); return seen.get(key); };
}
// Ngày lưu bằng số ngày từ 1/1/1970, tuần kết thúc Chủ nhật
const iso = d => new Date(d * 864e5).toISOString().slice(0, 10), dmy = d => day(iso(d)), dayOf = s => Math.round(Date.parse(s) / 864e5), sundayOf = d => d + 6 - (d + 3) % 7;
const stars = n => h("span", { class: "stars", role: "img", "aria-label": n + " sao" }, "★".repeat(n), h("i", {}, "★".repeat(5 - n)));
const badge = hidden => h("span", { class: "status " + (hidden ? "hidden" : "shown") }, hidden ? "bị ẩn" : "được hiển thị");
const REVIEW = "tra-cuu-review", PLACE = "tra-cuu-nha-hang";
const linkReview = (id, ...kids) => h("a", { href: `#${REVIEW}/${id}` }, kids), linkPlace = (id, text, range = []) => h("a", { href: "#" + [PLACE, id, ...range].join("/") }, text || "nhà hàng " + id);

// Danh sách chia trang
const PAGE = 20;
function pager(total, page, go) {
  const last = Math.max(0, Math.ceil(total / PAGE) - 1), b = (s, to, label) => h("button", { type: "button", disabled: to < 0 || to > last || to === page, "aria-label": label, onclick: () => go(to) }, s);
  return h("div", { class: "pager" }, h("span", {}, total ? `${num(page * PAGE + 1)}–${num(Math.min(total, (page + 1) * PAGE))} trong ${num(total)}` : "Không có review nào khớp"), b("Trước", page - 1, "Trang danh sách trước"), b("Sau", page + 1, "Trang danh sách sau"));
}
const choose = (label, options, value, onchange) => h("label", { class: "pick" }, h("span", {}, label), h("select", { onchange: e => onchange(e.target.value) }, options.map(([v, s]) => h("option", { value: v, selected: String(v) === String(value) }, s))));
