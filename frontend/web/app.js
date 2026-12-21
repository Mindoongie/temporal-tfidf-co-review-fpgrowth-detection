// Chuyển trang theo #địa-chỉ, phím mũi tên trái/phải và nút cuối trang.
const main = document.getElementById("main"), menu = document.querySelector(".bar nav"), next = document.querySelector("footer .next");
menu.append(...PAGES.map(p => h("a", { href: "#" + p.id }, p.tag && h("b", {}, p.tag), p.name)));

function show() {
  const i = Math.max(0, PAGES.findIndex(p => "#" + p.id === location.hash)), page = PAGES[i];
  window.stopPage?.(); window.stopPage = null;
  main.replaceChildren(...page.render()); main.className = "page-" + page.id;
  document.title = page.name + " · Review bị bộ lọc Yelp ẩn";
  [...menu.children].forEach((a, k) => k === i ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  menu.children[i].scrollIntoView({ block: "nearest", inline: "center" });
  const [a, b] = [PAGES[i - 1], PAGES[i + 1]], name = p => (p.tag ? p.tag + " " : "") + p.name;
  next.replaceChildren(...[a && h("a", { href: "#" + a.id }, h("span", {}, "Trang trước"), name(a)), b && h("a", { class: "to", href: "#" + b.id }, h("span", {}, "Trang sau"), name(b))].filter(Boolean));
  scrollTo(0, 0);
}
addEventListener("hashchange", () => { if (location.hash !== "#main") { show(); main.focus({ preventScroll: true }); } });
addEventListener("keydown", e => {
  if (e.altKey || e.ctrlKey || e.metaKey || !["ArrowLeft", "ArrowRight"].includes(e.key) || e.target.closest("input, select, .toggle")) return;
  const i = Math.max(0, PAGES.findIndex(p => "#" + p.id === location.hash)) + (e.key === "ArrowRight" ? 1 : -1);
  if (PAGES[i]) location.hash = PAGES[i].id;
});
show();
