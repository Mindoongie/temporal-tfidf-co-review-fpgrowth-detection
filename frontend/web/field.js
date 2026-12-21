// 1.000 chấm ở trang đầu: cùng một bộ chấm tự xếp lại theo từng bước kể chuyện.
const USERS = ["1 review", "2 review", "3-9 review", "từ 10 review"];
const USER_NAMES = ["1 review", "2 review", "3–9 review", "từ 10 review"];

function field(canvas, labels) {
  const cells = DATA.filterRate.flatMap(d => [[d.size * d.mean, d, 1], [d.size * (1 - d.mean), d, 0]]);
  const counts = allot(cells.map(c => c[0]), 1000);
  const dots = cells.flatMap(([, d, hidden], i) => Array.from({ length: counts[i] }, () => ({ user: USERS.indexOf(d.user), star: d.sao, hidden, x: 0, y: 0, a: 0 })));
  let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const mixed = dots.map((d, i) => [rnd(), i]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
  const ctx = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)");
  let W = 0, H = 0, R = 4, step = 0, raf = 0;

  // Xếp mỗi nhóm thành một cột chấm, chấm cam nằm dưới đáy
  function columns(groups, names) {
    const top = 64, foot = 40, col = W / groups.length, most = Math.max(...groups.map(g => g.length));
    let per = 4, s = 0;
    for (let p = 4; p < 30; p++) { const q = Math.min(col * .82 / p, (H - top - foot) / Math.ceil(most / p)); if (q > s) { s = q; per = p; } }
    s = Math.min(s, 17);
    dots.forEach(d => { d.ta = 0; });
    labels.replaceChildren(...groups.map((g, k) => {
      const x0 = col * (k + .5) - per * s / 2;
      g.sort((a, b) => b.hidden - a.hidden).forEach((d, i) => { d.tx = x0 + (i % per + .5) * s; d.ty = H - foot - (Math.floor(i / per) + .5) * s; d.ta = 1; });
      const y = H - foot - Math.ceil(g.length / per) * s;
      return h("div", { class: "flab", style: { left: col * (k + .5) + "px", top: y - 10 + "px" } }, h("b", {}, names[k][1]), h("span", { style: { top: H - foot + 10 - (y - 10) + "px" } }, names[k][0]));
    }));
    return s * .39;
  }
  const rate = rows => rows.reduce((a, d) => a + d.size * d.mean, 0) / rows.reduce((a, d) => a + d.size, 0);

  const layouts = [
    () => {
      const per = Math.ceil(Math.sqrt(1000 * W / H)), s = Math.min(W / per, H / Math.ceil(1000 / per));
      const x0 = (W - per * s) / 2, y0 = (H - Math.ceil(1000 / per) * s) / 2;
      mixed.forEach((id, i) => Object.assign(dots[id], { tx: x0 + (i % per + .5) * s, ty: y0 + (Math.floor(i / per) + .5) * s, ta: 1 }));
      labels.replaceChildren();
      return s * .34;
    },
    () => columns(USERS.map((_, k) => dots.filter(d => d.user === k)), USERS.map((u, k) => [USER_NAMES[k], pct(rate(DATA.filterRate.filter(d => d.user === u)))])),
    () => columns([1, 2, 3, 4, 5].map(s => dots.filter(d => d.user === 0 && d.star === s)), [1, 2, 3, 4, 5].map(s => [s + " sao", pct(pick(DATA.filterRate, { user: USERS[0], sao: s }).mean)])),
    () => columns([1, 2, 3, 4, 5].map(s => dots.filter(d => d.user === 3 && d.star === s)), [1, 2, 3, 4, 5].map(s => [s + " sao", pct(pick(DATA.filterRate, { user: USERS[3], sao: s }).mean)])),
  ];

  function paint() {
    ctx.clearRect(0, 0, W, H);
    for (const pass of [0, 1]) {
      ctx.fillStyle = pass ? "#ff6b66" : "#4b7f90";
      for (const d of dots) if (d.hidden === pass && d.a > .01) { ctx.globalAlpha = d.a; ctx.beginPath(); ctx.arc(d.x, d.y, R, 0, 7); ctx.fill(); }
    }
    ctx.globalAlpha = 1;
  }
  function go(k, instant) {
    step = k;
    if (!W) return;
    const r0 = R, r1 = layouts[k]();
    dots.forEach(d => { d.sx = d.x; d.sy = d.y; d.sa = d.a; });
    labels.classList.remove("on"); cancelAnimationFrame(raf);
    const t0 = performance.now(), T = 1100;
    const frame = now => {
      const t = instant || still.matches ? 1 : Math.min(1, (now - t0) / T);
      dots.forEach((d, i) => {
        const u = Math.max(0, Math.min(1, t * 1.35 - i % 100 / 100 * .35)), e = u < .5 ? 4 * u ** 3 : 1 - (-2 * u + 2) ** 3 / 2;
        d.x = d.sx + (d.tx - d.sx) * e; d.y = d.sy + (d.ty - d.sy) * e; d.a = d.sa + (d.ta - d.sa) * e;
      });
      R = r0 + (r1 - r0) * t; paint();
      if (t < 1) raf = requestAnimationFrame(frame); else labels.classList.add("on");
    };
    raf = requestAnimationFrame(frame);
  }
  new ResizeObserver(([e]) => {
    const w = e.contentRect.width, hgt = e.contentRect.height, k = devicePixelRatio || 1;
    if (!w || (w === W && hgt === H)) return;
    const first = !W; W = w; H = hgt; canvas.width = W * k; canvas.height = H * k; ctx.setTransform(k, 0, 0, k, 0, 0);
    if (first) { layouts[0](); dots.forEach(d => { d.x = d.tx; d.y = d.ty; }); }
    go(step, !first);
  }).observe(canvas.parentElement);
  return { go, hidden: dots.filter(d => d.hidden).length };
}
