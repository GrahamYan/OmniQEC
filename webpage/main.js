"use strict";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const SVGNS = "http://www.w3.org/2000/svg";

/* ------------------------------------------------------------------
   helpers
------------------------------------------------------------------ */
function nkdHTML(n, k, d) {
  return (
    '<span class="nkd" aria-label="[[' + n + "," + k + "," + d + ']]">' +
    '<span class="br">[</span><span class="br br-2">[</span>' +
    `${n}, ${k}, ${d}` +
    '<span class="br br-3">]</span><span class="br">]</span></span>'
  );
}
function sciHTML(p) {
  let e = Math.floor(Math.log10(p));
  let m = p / Math.pow(10, e);
  if (Number(m.toFixed(2)) >= 10) {
    m /= 10;
    e += 1;
  }
  return `${m.toFixed(2)}<span class="x">×</span>10<sup>−${-e}</sup>`;
}
function svg(tag, attrs = {}, parent) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}
/* 1rem in px over 16: how far the page has been scaled up, like a slide */
const rootScale = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 16 || 1;
function whenVisible(el, onChange, threshold = 0.25) {
  const io = new IntersectionObserver((entries) => onChange(entries[0].isIntersecting), { threshold });
  io.observe(el);
  return io;
}

/* [[n,k,d]] in the running font: "72,4,8" -> [[72, 4, 8]] */
document.querySelectorAll(".nkd").forEach((el) => {
  const [n, k, d] = el.textContent.split(",").map((s) => s.trim());
  el.outerHTML = nkdHTML(n, k, d);
});

/* ------------------------------------------------------------------
   toast (placeholders)
------------------------------------------------------------------ */
let toastTimer;
function toast(message) {
  let el = document.querySelector(".toast");
  if (!el) {
    el = document.createElement("div");
    el.className = "toast";
    el.setAttribute("role", "status");
    document.body.appendChild(el);
  }
  el.textContent = message;
  el.classList.add("is-on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("is-on"), 2600);
}
document.querySelectorAll("[data-todo]").forEach((a) =>
  a.addEventListener("click", (e) => {
    e.preventDefault();
    toast(a.dataset.todo);
  })
);

/* ------------------------------------------------------------------
   nav theme + scroll progress
------------------------------------------------------------------ */
const nav = document.querySelector("[data-nav]");
const progressBar = document.querySelector(".scroll-progress");
const themed = [...document.querySelectorAll("[data-theme]")];
let navTicking = false;

function updateNav() {
  navTicking = false;
  const y = window.scrollY;
  nav.classList.toggle("is-scrolled", y > 12);
  const probe = 28;
  const under = themed.find((s) => {
    const r = s.getBoundingClientRect();
    return r.top <= probe && r.bottom > probe;
  });
  nav.classList.toggle("on-light", under?.dataset.theme === "light");
  const max = document.documentElement.scrollHeight - window.innerHeight;
  progressBar.style.setProperty("--progress", max > 0 ? (y / max).toFixed(4) : 0);
}
window.addEventListener(
  "scroll",
  () => {
    if (!navTicking) {
      navTicking = true;
      requestAnimationFrame(updateNav);
    }
  },
  { passive: true }
);
window.addEventListener("resize", updateNav);
updateNav();

/* ------------------------------------------------------------------
   reveal on scroll (staggered within each batch)
------------------------------------------------------------------ */
const revealIO = new IntersectionObserver(
  (entries) => {
    let i = 0;
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.style.setProperty("--reveal-delay", `${Math.min(i, 5) * 0.08}s`);
      entry.target.classList.add("is-in");
      revealIO.unobserve(entry.target);
      i += 1;
    });
  },
  { rootMargin: "0px 0px -8% 0px", threshold: 0.12 }
);
document.querySelectorAll("[data-reveal]").forEach((el) => revealIO.observe(el));

/* ------------------------------------------------------------------
   count-up numbers
------------------------------------------------------------------ */
function formatCount(value, format) {
  const v = Math.round(value);
  return format === "comma" ? v.toLocaleString("en-US") : String(v);
}
const countIO = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      const el = entry.target;
      countIO.unobserve(el);
      const target = Number(el.dataset.count);
      if (reduceMotion) return;
      const duration = 1500;
      const t0 = performance.now();
      const tick = (now) => {
        const p = Math.min(1, (now - t0) / duration);
        const eased = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
        el.textContent = formatCount(target * eased, el.dataset.format);
        if (p < 1) requestAnimationFrame(tick);
      };
      el.textContent = formatCount(0, el.dataset.format);
      requestAnimationFrame(tick);
    });
  },
  { threshold: 0.6 }
);
document.querySelectorAll("[data-count]").forEach((el) => countIO.observe(el));

/* ------------------------------------------------------------------
   segmented controls (sliding thumb)
------------------------------------------------------------------ */
function placeThumb(group) {
  const active = group.querySelector(".seg.is-active");
  if (!active) return;
  group.style.setProperty("--thumb-x", `${active.offsetLeft}px`);
  group.style.setProperty("--thumb-w", `${active.offsetWidth}px`);
}
function activateSeg(group, button) {
  group.querySelectorAll(".seg").forEach((b) => {
    const on = b === button;
    b.classList.toggle("is-active", on);
    b.setAttribute("aria-pressed", String(on));
  });
  placeThumb(group);
}
const segGroups = [...document.querySelectorAll(".segmented")];
const placeAll = () => segGroups.forEach(placeThumb);
placeAll();
window.addEventListener("resize", placeAll);
document.fonts?.ready.then(placeAll);
// thumbs inside revealed blocks need a second measure once visible
setTimeout(placeAll, 600);

/* ------------------------------------------------------------------
   sheets (detail panels) and figure lightbox
------------------------------------------------------------------ */
const sheet = (() => {
  const root = document.querySelector("[data-sheet-root]");
  const body = root.querySelector("[data-sheet-body]");
  const panel = root.querySelector(".sheet-panel");
  let lastFocus = null;

  function open(content, { zoom = false } = {}) {
    lastFocus = document.activeElement;
    body.innerHTML = "";
    body.appendChild(content);
    body.querySelectorAll(".nkd").forEach((el) => {
      const [n, k, d] = el.textContent.split(",").map((s) => s.trim());
      el.outerHTML = nkdHTML(n, k, d);
    });
    root.classList.toggle("is-zoom", zoom);
    root.hidden = false;
    document.body.classList.add("sheet-open");
    panel.scrollTop = 0;
    requestAnimationFrame(() => {
      root.classList.add("is-open");
      panel.focus({ preventScroll: true });
    });
  }
  function close() {
    if (root.hidden) return;
    root.classList.remove("is-open");
    document.body.classList.remove("sheet-open");
    setTimeout(() => {
      root.hidden = true;
      body.innerHTML = "";
    }, reduceMotion ? 0 : 450);
    lastFocus?.focus?.({ preventScroll: true });
  }
  root.querySelectorAll("[data-sheet-close]").forEach((b) => b.addEventListener("click", close));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
  return { open, close };
})();

// hovering a co-design panel speeds up its stream into OmniQEC
(() => {
  const merge = document.querySelector("[data-merge]");
  if (!merge) return;
  const map = { task: "hot-task", hw: "hot-hw" };
  document.querySelectorAll(".co-panel[data-flow]").forEach((panel) => {
    const cls = map[panel.dataset.flow];
    panel.addEventListener("pointerenter", () => merge.classList.add(cls));
    panel.addEventListener("pointerleave", () => merge.classList.remove(cls));
  });
})();

/* ------------------------------------------------------------------
   co-design panels: QEC tasks (four tasks from Fig. 1a) and hardware
   platforms (three photos), one at a time
------------------------------------------------------------------ */
(() => {
  const MS = 3600;
  document.documentElement.style.setProperty("--qec-ms", `${MS}ms`);
  // the same carousel drives both cards: QEC tasks and hardware platforms
  document.querySelectorAll("[data-qec]").forEach((stage) => {
  const items = [...stage.querySelectorAll("[data-q]")];
  const panel = stage.closest(".co-panel");
  const dots = [...panel.querySelectorAll("[data-q-go]")];
  let current = 0;
  let timer = null;
  let visible = false;
  let hovered = false;

  function show(i) {
    const prev = current;
    current = (i + items.length) % items.length;
    items.forEach((it, k) => {
      it.classList.toggle("is-on", k === current);
      it.classList.toggle("is-out", k === prev && k !== current);
    });
    dots.forEach((d, k) => {
      const on = k === current;
      d.classList.toggle("is-on", on);
      d.setAttribute("aria-pressed", String(on));
      // restart the progress fill
      const bar = d.querySelector("i");
      bar.style.animation = "none";
      bar.getBoundingClientRect();
      bar.style.animation = "";
    });
  }
  function schedule() {
    clearTimeout(timer);
    if (reduceMotion || !visible || hovered) return;
    timer = setTimeout(() => {
      show(current + 1);
      schedule();
    }, MS);
  }
  dots.forEach((d) =>
    d.addEventListener("click", () => {
      show(Number(d.dataset.qGo));
      schedule();
    })
  );
  panel.addEventListener("pointerenter", () => {
    hovered = true;
    clearTimeout(timer);
  });
  panel.addEventListener("pointerleave", () => {
    hovered = false;
    show(current); // restart the fill for the current item
    schedule();
  });
  whenVisible(stage, (on) => {
    visible = on;
    if (on) {
      show(current);
      schedule();
    } else {
      clearTimeout(timer);
    }
  });
  });
})();

/* ------------------------------------------------------------------
   AI workbench: OmniQEC in the middle. On the right it picks a
   hardware platform (the three icons of Fig. 1a); on the left it
   screens codes, narrowing hundreds of candidates to tens, to a few,
   to one. Each pass uses one LLM backend and one platform.
------------------------------------------------------------------ */
(() => {
  const wrap = document.querySelector("[data-bench-wrap]");
  const host = document.querySelector("[data-bench]");
  if (!wrap || !host) return;

  // ---- code glyphs: H_X = [A | B], H_Z = [B^T | A^T], A and B circulant
  const L = 6;
  const circ = (pos) =>
    Array.from({ length: L }, (_, r) => {
      const row = new Array(L).fill(0);
      pos.forEach((p) => (row[(p + r) % L] = 1));
      return row;
    });
  const pick = (w) => {
    const s = new Set();
    while (s.size < w) s.add(Math.floor(Math.random() * L));
    return [...s];
  };
  const T = (M) => M[0].map((_, j) => M.map((r) => r[j]));
  function matrix() {
    const A = circ(pick(3));
    const B = circ(pick(Math.random() < 0.5 ? 2 : 3));
    return { hx: A.map((r, i) => [...r, ...B[i]]), hz: T(B).map((r, i) => [...r, ...T(A)[i]]) };
  }
  const G0 = 14.4; // glyph box in its own units
  function glyph(parent, m) {
    const g = svg("g", { class: "code" }, parent);
    svg("rect", { class: "code-bg", x: -0.9, y: -0.9, width: 14.2, height: 14.4, rx: 1.6 }, g);
    [[0, 0], [L + 0.4, 0], [0, L + 0.6], [L + 0.4, L + 0.6]].forEach(([x, y]) =>
      svg("rect", { class: "code-blk", x, y, width: L, height: L, rx: 0.4 }, g)
    );
    const put = (rows, y0, cls) =>
      rows.forEach((row, i) =>
        row.forEach((v, j) => {
          if (v) svg("rect", { class: cls, x: j + (j >= L ? 0.4 : 0) + 0.08, y: y0 + i + 0.08, width: 0.84, height: 0.84, rx: 0.16 }, g);
        })
      );
    put(m.hx, 0, "mx");
    put(m.hz, L + 0.6, "mz");
    return g;
  }
  function place(g, c) {
    const s = c.t / G0;
    g.setAttribute("transform", `translate(${(c.x + 0.9 * s).toFixed(2)} ${(c.y + 0.9 * s).toFixed(2)}) scale(${s.toFixed(4)})`);
  }
  // best square grid for n items in a box
  function fit(A, n, fill = 0.78) {
    let best = null;
    for (let cols = 1; cols <= n; cols++) {
      const rows = Math.ceil(n / cols);
      const p = Math.min(A.w / cols, A.h / rows);
      if (!best || p > best.p) best = { cols, rows, p };
    }
    const { cols, rows, p } = best;
    const t = p * fill;
    const ox = A.x + (A.w - p * cols) / 2 + (p - t) / 2;
    const oy = A.y + (A.h - p * rows) / 2 + (p - t) / 2;
    return Array.from({ length: n }, (_, i) => ({ x: ox + (i % cols) * p, y: oy + Math.floor(i / cols) * p, t }));
  }
  const sample = (n, k) => {
    const a = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return new Set(a.slice(0, k));
  };

  // ---- hardware icons after Fig. 1a, drawn in a 100 x 100 box
  const HW = [
    (g) => {
      svg("rect", { class: "hw-line", x: 9, y: 9, width: 82, height: 82, rx: 20, "stroke-width": 7 }, g);
      svg("rect", { class: "hw-line", x: 28, y: 28, width: 44, height: 44, "stroke-width": 4.5 }, g);
      [28 + 44 / 3, 28 + 88 / 3].forEach((v) => {
        svg("line", { class: "hw-line", x1: v, y1: 28, x2: v, y2: 72, "stroke-width": 3.6 }, g);
        svg("line", { class: "hw-line", x1: 28, y1: v, x2: 72, y2: v, "stroke-width": 3.6 }, g);
      });
    },
    (g) => {
      svg("rect", { class: "hw-dot", x: 4, y: 32, width: 92, height: 4.5 }, g);
      svg("rect", { class: "hw-dot", x: 4, y: 63.5, width: 92, height: 4.5 }, g);
      [20.5, 40.5, 60.5, 80.5].forEach((x) => svg("circle", { class: "hw-dot", cx: x, cy: 50, r: 8.6 }, g));
    },
    (g) => {
      for (let r = 0; r < 4; r++)
        for (let c = 0; c < 4; c++) {
          const x = 36 + c * 19.4 - r * 10.7;
          const y = 28 + r * 20;
          svg("path", { class: "hw-beam", d: `M${x - 6.4} ${y - 21} H${x + 6.4} L${x + 4.8} ${y} H${x - 4.8} Z` }, g);
          svg("circle", { class: "hw-dot hw-atom", cx: x, cy: y, r: 4.8 }, g);
        }
    },
  ];
  const BACKENDS = ["gpt", "deepseek", "claude"]; // left to right: GPT, DeepSeek, Claude

  let A; // code area
  let cards = [];
  let logos = [];
  let layer;

  function build() {
    const W = wrap.clientWidth;
    const H = wrap.clientHeight;
    const u = rootScale();
    host.setAttribute("viewBox", `0 0 ${W} ${H}`);
    host.innerHTML = "";
    const defs = svg("defs", {}, host);
    const grad = svg("linearGradient", { id: "bench-name-grad", x1: "0", y1: "0", x2: "1", y2: "0" }, defs);
    [["0", "#059669"], ["0.45", "#0f766e"], ["1", "#0891b2"]].forEach(([o, c]) => svg("stop", { offset: o, "stop-color": c }, grad));
    const beam = svg("linearGradient", { id: "atom-beam", x1: "0", y1: "0", x2: "0", y2: "1" }, defs);
    svg("stop", { offset: "0", "stop-color": "#14b8a6", "stop-opacity": "0" }, beam);
    svg("stop", { offset: "1", "stop-color": "#14b8a6", "stop-opacity": "0.32" }, beam);

    const narrow = W < 700;
    const cx = W / 2;
    let B;
    let nameY;
    if (!narrow) {
      const cw = Math.max(210 * u, Math.min(250 * u, W * 0.21));
      A = { x: 0, y: 6, w: cx - cw / 2 - 26 * u, h: H - 12 };
      B = { x: cx + cw / 2 + 26 * u, y: 6, w: W - (cx + cw / 2 + 26 * u), h: H - 12 };
      nameY = H * 0.47;
    } else {
      B = { x: 0, y: 0, w: W, h: 96 };
      nameY = 150;
      A = { x: 0, y: 218, w: W, h: H - 222 };
    }

    // centre: name + the three LLM backends
    svg("text", { class: "b-name", x: cx, y: nameY, "text-anchor": "middle" }, host).textContent = "OmniQEC";
    const ls = narrow ? 26 : Math.max(24 * u, Math.min(32 * u, H * 0.13));
    const gap = ls * 0.55;
    const lx = cx - (3 * ls + 2 * gap) / 2;
    logos = BACKENDS.map((b, i) =>
      svg("image", { class: "be", href: `assets/art/logo-${b}.png`, x: lx + i * (ls + gap), y: nameY + ls * 0.55, width: ls, height: ls }, host)
    );

    // right: hardware platforms
    const g3 = narrow ? 12 : 14 * u;
    const s = Math.min((B.w - 2 * g3) / 3, B.h * (narrow ? 0.94 : 0.62));
    const x0 = B.x + (B.w - (3 * s + 2 * g3)) / 2;
    const y0 = B.y + (B.h - s) / 2;
    cards = HW.map((draw, i) => {
      const g = svg("g", { class: "hw" }, host);
      const x = x0 + i * (s + g3);
      svg("rect", { class: "hw-card", x, y: y0, width: s, height: s, rx: Math.min(16, s * 0.16) }, g);
      const ig = svg("g", { transform: `translate(${x + s * 0.2} ${y0 + s * 0.2}) scale(${(s * 0.6) / 100})` }, g);
      draw(ig);
      return g;
    });
    layer = svg("g", {}, host);
  }

  let token = 0;
  const wait = (ms, my) =>
    new Promise((res, rej) => setTimeout(() => (my === token ? res() : rej(new Error("stop"))), ms));
  function tween(ms, step, my, linear = false) {
    return new Promise((res, rej) => {
      const t0 = performance.now();
      const tick = (now) => {
        if (my !== token) return rej(new Error("stop"));
        const p = Math.min(1, (now - t0) / ms);
        step(linear ? p : p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
        if (p < 1) requestAnimationFrame(tick);
        else res();
      };
      requestAnimationFrame(tick);
    });
  }
  const setOn = (list, i) => list.forEach((el, j) => el.classList.toggle("on", j === i));

  // a sweep passes over the items from left to right; keep marks survivors
  async function scan(items, keep, ms, my) {
    const xs = items.map((it) => it.at.x);
    const lo = Math.min(...xs);
    const span = Math.max(...xs) - lo + 1;
    items.forEach((it) => (it.state = 0));
    await tween(ms, (p) => {
      const front = lo + p * span * 1.25;
      items.forEach((it, k) => {
        if (it.state === 0 && it.at.x <= front) {
          it.state = 1;
          it.node.classList.add("hot");
        } else if (it.state === 1 && it.at.x <= front - span * 0.18) {
          it.state = 2;
          it.node.classList.remove("hot");
          it.node.classList.add(keep.has(k) ? "keep" : "gone");
        }
      });
    }, my, true);
    items.forEach((it, k) => {
      it.node.classList.remove("hot");
      it.node.classList.add(keep.has(k) ? "keep" : "gone");
    });
  }
  async function morph(items, ms, my) {
    await tween(ms, (e) => {
      items.forEach((it) => {
        const f = it.from;
        const t = it.to;
        place(it.node, { x: f.x + (t.x - f.x) * e, y: f.y + (t.y - f.y) * e, t: f.t + (t.t - f.t) * e });
      });
    }, my);
    items.forEach((it) => (it.at = it.to));
  }
  // survivors become code glyphs (or move on) and zoom into the next, smaller set
  async function narrow(prev, keep, n, my, fill) {
    const kept = [...keep].sort((a, b) => prev[a].at.y - prev[b].at.y || prev[a].at.x - prev[b].at.x).map((k) => prev[k]);
    prev.forEach((it, k) => !keep.has(k) && it.node.classList.add("out"));
    const cells = n === 1 ? [single()] : fit(A, n, fill);
    const items = kept.map((it, j) => {
      let node = it.node;
      if (node.tagName === "rect") {
        node.classList.add("out");
        node = glyph(layer, matrix());
        node.classList.add("keep");
        place(node, it.at);
      }
      return { node, from: it.at, to: cells[j], at: it.at };
    });
    await morph(items, 760, my);
    prev.forEach((it, k) => !keep.has(k) && it.node.remove());
    items.forEach((it) => it.node.classList.remove("keep"));
    return items;
  }
  const single = () => {
    const t = Math.min(A.h * 0.9, A.w * 0.46);
    return { x: A.x + (A.w - t) / 2, y: A.y + (A.h - t) / 2, t };
  };

  async function pass(k, my) {
    const h = k % 3;
    setOn(logos, k % 3);
    // pick a platform
    for (let i = 0; i < 7 + h; i++) {
      setOn(cards, i % 3);
      await wait(150, my);
    }
    cards[h].classList.add("pick");
    await wait(500, my);

    // hundreds of candidates
    const N = 240;
    const tiles = fit(A, N, 0.7).map((c, i) => {
      const node = svg("rect", { class: `t1 c${i % 3}`, x: c.x, y: c.y, width: c.t, height: c.t, rx: c.t * 0.2 }, layer);
      node.style.transitionDelay = `${Math.round(Math.random() * 420)}ms`;
      return { node, at: c };
    });
    requestAnimationFrame(() => requestAnimationFrame(() => tiles.forEach((t) => t.node.classList.add("in"))));
    await wait(760, my);
    tiles.forEach((t) => (t.node.style.transitionDelay = "0ms"));
    let keep = sample(N, 24);
    await scan(tiles, keep, 1500, my);
    await wait(250, my);
    // tens
    let items = await narrow(tiles, keep, 24, my, 0.8);
    await wait(250, my);
    keep = sample(24, 4);
    await scan(items, keep, 1100, my);
    await wait(250, my);
    // a few
    items = await narrow(items, keep, 4, my, 0.8);
    await wait(300, my);
    keep = sample(4, 1);
    await scan(items, keep, 1000, my);
    await wait(250, my);
    // one
    items = await narrow(items, keep, 1, my);
    items[0].node.classList.add("win");
    await wait(2200, my);
    items[0].node.classList.add("out");
    cards[h].classList.remove("pick");
    setOn(cards, -1);
    await wait(600, my);
    layer.innerHTML = "";
  }
  async function loop(my) {
    try {
      for (let k = 0; my === token; k++) await pass(k, my);
    } catch (e) {
      /* stopped */
    }
  }
  function still() {
    setOn(logos, 0);
    setOn(cards, 0);
    cards[0].classList.add("pick");
    const g = glyph(layer, matrix());
    place(g, single());
    g.classList.add("win");
  }

  const start = () => {
    token += 1;
    build();
    if (reduceMotion) return still();
    loop(token);
  };
  let visible = false;
  whenVisible(wrap, (on) => {
    visible = on;
    if (on) start();
    else token += 1;
  }, 0.2);
  let t;
  let lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(t);
    t = setTimeout(() => visible && start(), 200);
  });
})();

/* ------------------------------------------------------------------
   co-design panel 2: hardware (qubit budget, check weight, noise)
------------------------------------------------------------------ */
(() => {
  const host = document.getElementById("hw-anim");
  const label = document.getElementById("hw-anim-label");
  const code = window.HERO_CODE;
  if (!host || !code) return;
  const COLS = 12;
  const cell = 15.5;
  const gx = 4;
  const gy = 50;
  const n = code.n;
  const mx = code.hx.length;
  const mz = code.hz.length;
  const N = n + mx + mz; // 144

  const slots = [];
  const gGrid = svg("g", {}, host);
  for (let i = 0; i < N; i++) {
    const cx = gx + (i % COLS) * cell + cell / 2;
    const cy = gy + Math.floor(i / COLS) * cell + cell / 2;
    svg("circle", { class: "slot", cx, cy, r: 4.8 }, gGrid);
    const q = svg("circle", { cx, cy, r: 0 }, gGrid);
    q.setAttribute("class", i < n ? "q-data" : i < n + mx ? "q-x" : "q-z");
    slots.push({ el: q, cx, cy });
  }
  const gLinks = svg("g", {}, host);

  // right-hand readout
  const rx = 214;
  const rEnd = 456;
  const big = svg("text", { class: "big", x: rx, y: 86 }, host);
  big.textContent = "144";
  svg("text", { x: rx + 72, y: 86 }, host).textContent = "qubits";
  const lines = [
    { y: 128, cls: "q-data", text: "data" },
    { y: 154, cls: "q-x", text: "X checks" },
    { y: 180, cls: "q-z", text: "Z checks" },
  ];
  const counters = lines.map((l) => {
    svg("circle", { class: l.cls, cx: rx + 6, cy: l.y - 5, r: 5 }, host);
    svg("text", { class: "mid", x: rx + 20, y: l.y }, host).textContent = l.text;
    const v = svg("text", { class: "mid", x: rEnd, y: l.y, "text-anchor": "end" }, host);
    v.textContent = "0";
    return v;
  });
  const MW = rEnd - rx;
  svg("rect", { class: "meter-track", x: rx, y: 200, width: MW, height: 10, rx: 5 }, host);
  const segs = ["q-data", "q-x", "q-z"].map((c) => svg("rect", { class: c, x: rx, y: 200, width: 0, height: 10, rx: 5 }, host));
  const foot = svg("text", { x: rx, y: 240 }, host);

  let timers = [];
  const later = (fn, ms) => timers.push(setTimeout(fn, ms));
  function clearAll() {
    timers.forEach(clearTimeout);
    timers = [];
  }
  function reset() {
    slots.forEach((s) => s.el.setAttribute("r", 0));
    gLinks.innerHTML = "";
    counters.forEach((c) => (c.textContent = "0"));
    segs.forEach((s) => s.setAttribute("width", 0));
    foot.textContent = "";
  }
  function fillPhase(t0) {
    label.textContent = "Qubit budget · data + ancilla";
    const counts = [0, 0, 0];
    const w = MW / N;
    slots.forEach((s, i) => {
      later(() => {
        s.el.setAttribute("r", 4.8);
        const k = i < n ? 0 : i < n + mx ? 1 : 2;
        counts[k] += 1;
        counters[k].textContent = String(counts[k]);
        segs[0].setAttribute("width", counts[0] * w);
        segs[1].setAttribute("x", rx + n * w);
        segs[1].setAttribute("width", counts[1] * w);
        segs[2].setAttribute("x", rx + (n + mx) * w);
        segs[2].setAttribute("width", counts[2] * w);
      }, t0 + i * 14);
    });
    later(() => (foot.textContent = `${n} + ${mx} + ${mz} = ${N}`), t0 + N * 14 + 100);
    return t0 + N * 14 + 1000;
  }
  function weightPhase(t0) {
    const j = 7;
    const anc = slots[n + j];
    const targets = code.hx[j];
    later(() => {
      label.textContent = "Check weight ≤ 8";
      foot.textContent = `one check, ${targets.length} qubits`;
      svg("circle", { class: "ring", cx: anc.cx, cy: anc.cy, r: 9 }, gLinks);
    }, t0);
    targets.forEach((q, i) => {
      later(() => {
        const p = slots[q];
        const midx = (anc.cx + p.cx) / 2 + 36;
        const midy = (anc.cy + p.cy) / 2;
        const path = svg("path", { class: "link", d: `M${anc.cx} ${anc.cy} Q${midx} ${midy} ${p.cx} ${p.cy}` }, gLinks);
        const len = path.getTotalLength();
        path.style.strokeDasharray = len;
        path.style.strokeDashoffset = len;
        path.getBoundingClientRect();
        path.style.transition = "stroke-dashoffset 0.6s cubic-bezier(0.22,1,0.36,1)";
        path.style.strokeDashoffset = 0;
        svg("circle", { class: "ring", cx: p.cx, cy: p.cy, r: 8 }, gLinks);
      }, t0 + 300 + i * 220);
    });
    return t0 + 300 + targets.length * 220 + 1600;
  }
  function noisePhase(t0) {
    later(() => {
      label.textContent = "Circuit noise · p = 0.005";
      gLinks.innerHTML = "";
      foot.textContent = "faults on every operation";
    }, t0);
    for (let f = 0; f < 18; f++) {
      later(() => {
        const s = slots[Math.floor(Math.random() * N)];
        const flash = svg("circle", { class: "ring", cx: s.cx, cy: s.cy, r: 4, opacity: 1 }, gLinks);
        flash.style.transition = "r 0.7s ease-out, opacity 0.7s ease-out";
        flash.getBoundingClientRect();
        flash.setAttribute("r", 12);
        flash.setAttribute("opacity", 0);
        setTimeout(() => flash.remove(), 800);
      }, t0 + 200 + f * 150);
    }
    return t0 + 200 + 18 * 150 + 900;
  }
  function run() {
    clearAll();
    reset();
    let t = fillPhase(200);
    t = weightPhase(t);
    t = noisePhase(t);
    later(run, t + 400);
  }
  if (reduceMotion) {
    slots.forEach((s) => s.el.setAttribute("r", 4.8));
    counters[0].textContent = n;
    counters[1].textContent = mx;
    counters[2].textContent = mz;
    return;
  }
  let started = false;
  whenVisible(host, (on) => {
    if (on && !started) {
      started = true;
      run();
    } else if (!on && started) {
      started = false;
      clearAll();
    }
  });
})();

/* ------------------------------------------------------------------
   method: pinned figure; scroll moves the spotlight, the camera and a
   frosted narration panel that sits beside the highlighted region
------------------------------------------------------------------ */
(() => {
  const section = document.querySelector("[data-method]");
  const spot = document.querySelector("[data-spotlight]");
  const glass = document.querySelector("[data-glass]");
  if (!section || !spot || !glass) return;
  const caps = [...glass.querySelectorAll("[data-cap]")];
  const ticksHost = section.querySelector("[data-ticks]");
  const hint = section.querySelector("[data-scroll-hint]");
  const inner = spot.parentElement;
  const KEYS = caps.map((c) => c.dataset.cap); // intro + 7 steps
  const narrow = () => window.innerWidth < 980;

  // percentages of the panel-a image (x, y, w, h) and outline colour
  const regions = {
    // measured on the new Fig. 1b (Omni_no_icon.pdf, panel b), % of the image
    intro: [0, 0, 100, 100, "transparent"],
    query: [0.3, 3.0, 23.7, 30.3, "#202124"],
    orchestrator: [0.3, 37.5, 23.7, 23.8, "#202124"],
    fast: [29.4, 0.3, 30.4, 89.9, "#202124"],
    promote: [63.0, 26.0, 4.1, 36.6, "#202124"],
    slow: [69.9, 0.3, 29.4, 89.9, "#202124"],
    feedback: [19.3, 89.3, 65.9, 10.4, "#202124"],
    output: [0.3, 66.8, 17.2, 33.0, "#202124"],
  };
  const MAX_ZOOM = 1.6;
  const GLASS_W = 0.38; // share of the frame covered by a side panel
  const GLASS_H = 0.4; // share covered by a top panel

  const ticks = KEYS.slice(1).map(() => {
    const t = document.createElement("i");
    ticksHost.appendChild(t);
    return t;
  });

  let current = -1;
  function show(i) {
    if (i === current) return;
    current = i;
    const key = KEYS[i];
    const [x, y, w, h, c] = regions[key];
    const intro = key === "intro";
    spot.style.setProperty("--sx", `${x}%`);
    spot.style.setProperty("--sy", `${y}%`);
    spot.style.setProperty("--sw", `${w}%`);
    spot.style.setProperty("--sh", `${h}%`);
    spot.style.setProperty("--spot-color", c);
    spot.style.setProperty("--dim", intro ? 0 : 0.55);

    // where the glass goes: beside the region, or above a wide bottom strip
    const cx = (x + w / 2) / 100;
    const side = narrow() ? "none" : w > 50 ? "top" : cx < 0.5 ? "right" : "left";
    glass.classList.toggle("on-left", side === "left");
    glass.classList.toggle("on-top", side === "top");
    glass.classList.toggle("is-on", !intro);

    // camera: zoom in and place the region in the uncovered part of the frame
    let s = 1;
    let tx = 0;
    let ty = 0;
    if (!intro) {
      const clearW = side === "left" || side === "right" ? 1 - GLASS_W : 1;
      const clearH = side === "top" ? 1 - GLASS_H : 1;
      s = Math.max(1, Math.min(MAX_ZOOM, (0.86 * clearW) / (w / 100), (0.86 * clearH) / (h / 100)));
      const targetX = side === "right" ? (1 - GLASS_W) / 2 : side === "left" ? GLASS_W + (1 - GLASS_W) / 2 : 0.5;
      const targetY = side === "top" ? GLASS_H + (1 - GLASS_H) / 2 : 0.5;
      const lim = (s - 1) / 2;
      const clamp = (v) => Math.max(-lim, Math.min(lim, v));
      tx = clamp(targetX - 0.5 - s * (cx - 0.5)) * 100;
      ty = clamp(targetY - 0.5 - s * ((y + h / 2) / 100 - 0.5)) * 100;
    }
    inner.style.transform = `translate(${tx.toFixed(2)}%, ${ty.toFixed(2)}%) scale(${s.toFixed(3)})`;
    caps.forEach((cap, j) => cap.classList.toggle("is-on", j === i));
    ticks.forEach((t, j) => t.classList.toggle("is-on", j < i));
    if (hint) hint.style.opacity = intro ? 1 : 0;
  }

  let ticking = false;
  function update() {
    ticking = false;
    const r = section.getBoundingClientRect();
    const span = section.offsetHeight - window.innerHeight;
    const p = Math.min(1, Math.max(0, -r.top / (span || 1)));
    show(Math.min(KEYS.length - 1, Math.floor(p * KEYS.length * 0.999)));
  }
  window.addEventListener(
    "scroll",
    () => {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    },
    { passive: true }
  );
  window.addEventListener("resize", () => {
    current = -1;
    update();
  });
  update();
})();

/* ------------------------------------------------------------------
   co-design art: a faint constellation behind the panels, a wireframe
   torus for OmniQEC and a wireframe crystal for the code it finds
------------------------------------------------------------------ */
(() => {
  const css = getComputedStyle(document.documentElement);
  const TEAL = css.getPropertyValue("--teal-deep").trim();
  const CYAN = css.getPropertyValue("--cyan-deep").trim();
  const GREEN = css.getPropertyValue("--green-deep").trim();
  const rgba = (hex, a) => {
    const v = parseInt(hex.slice(1), 16);
    return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${a})`;
  };

  // constellation: random points joined to near neighbours
  const svgEl = document.querySelector("[data-constellation]");
  if (svgEl) {
    const build = () => {
      svgEl.innerHTML = "";
      const W = svgEl.clientWidth;
      const H = svgEl.clientHeight;
      svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
      let seed = 7;
      const rnd = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
      const pts = Array.from({ length: Math.round((W * H) / 26000) }, () => [rnd() * W, rnd() * H]);
      pts.forEach((p, i) => {
        const near = pts
          .map((q, j) => [j, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2])
          .filter(([j]) => j > i)
          .sort((a, b) => a[1] - b[1])
          .slice(0, 2);
        near.forEach(([j, d2]) => {
          if (d2 < 170 * 170) svg("line", { x1: p[0], y1: p[1], x2: pts[j][0], y2: pts[j][1] }, svgEl);
        });
      });
      pts.forEach((p, i) => {
        const c = svg("circle", { cx: p[0], cy: p[1], r: 1.6 }, svgEl);
        if (i % 4 === 0 && !reduceMotion) {
          c.classList.add("twinkle");
          c.style.setProperty("--d", `${2.5 + rnd() * 3}s`);
          c.style.setProperty("--delay", `${rnd() * 3}s`);
        }
      });
    };
    build();
    let t;
    window.addEventListener("resize", () => {
      clearTimeout(t);
      t = setTimeout(build, 200);
    });
  }

  function setupCanvas(cv) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = cv.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr);
    cv.height = Math.round(r.height * dpr);
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, W: r.width, H: r.height };
  }
  const project = (p, W, H, scale, tilt) => {
    // rotate about x by tilt, then perspective
    const [x, y, z] = p;
    const y2 = y * Math.cos(tilt) - z * Math.sin(tilt);
    const z2 = y * Math.sin(tilt) + z * Math.cos(tilt);
    const f = 3.2 / (3.2 + z2);
    return [W / 2 + x * scale * f, H / 2 + y2 * scale * f, z2];
  };

  // wireframe torus
  const torusCv = document.querySelector("[data-torus]");
  // wireframe octahedron ("the code worth finding")
  const crystalCv = document.querySelector("[data-crystal]");
  if (!torusCv && !crystalCv) return;

  const R = 1;
  const rr = 0.42;
  function torusPoint(u, v, a) {
    const x = (R + rr * Math.cos(v)) * Math.cos(u + a);
    const y = rr * Math.sin(v);
    const z = (R + rr * Math.cos(v)) * Math.sin(u + a);
    return [x, y, z];
  }
  const OCTA = [
    [0, -1.25, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, 1.25, 0],
  ];
  const OCTA_E = [[0, 1], [0, 2], [0, 3], [0, 4], [5, 1], [5, 2], [5, 3], [5, 4], [1, 2], [2, 3], [3, 4], [4, 1]];

  let T = null;
  let C = null;
  const resize = () => {
    if (torusCv) T = setupCanvas(torusCv);
    if (crystalCv) C = setupCanvas(crystalCv);
  };
  resize();
  window.addEventListener("resize", resize);

  function drawTorus(a) {
    const { ctx, W, H } = T;
    ctx.clearRect(0, 0, W, H);
    const scale = Math.min(W, H * 1.4) * 0.34;
    const tilt = 1.05;
    const NU = 28;
    const NV = 12;
    const seg = (p, q) => {
      const A = project(p, W, H, scale, tilt);
      const B = project(q, W, H, scale, tilt);
      const depth = (A[2] + B[2]) / 2; // -1.4 (front) .. 1.4 (back)
      const alpha = 0.18 + 0.62 * (1 - (depth + 1.4) / 2.8);
      ctx.strokeStyle = rgba(depth < 0 ? CYAN : TEAL, alpha.toFixed(3));
      ctx.beginPath();
      ctx.moveTo(A[0], A[1]);
      ctx.lineTo(B[0], B[1]);
      ctx.stroke();
    };
    ctx.lineWidth = 0.9;
    for (let i = 0; i < NU; i++) {
      const u = (i / NU) * Math.PI * 2;
      for (let j = 0; j < NV; j++) {
        const v0 = (j / NV) * Math.PI * 2;
        const v1 = ((j + 1) / NV) * Math.PI * 2;
        seg(torusPoint(u, v0, a), torusPoint(u, v1, a));
      }
    }
    for (let j = 0; j < NV; j += 2) {
      const v = (j / NV) * Math.PI * 2;
      for (let i = 0; i < NU; i++) {
        const u0 = (i / NU) * Math.PI * 2;
        const u1 = ((i + 1) / NU) * Math.PI * 2;
        seg(torusPoint(u0, v, a), torusPoint(u1, v, a));
      }
    }
  }

  function drawCrystal(a, pulse) {
    const { ctx, W, H } = C;
    ctx.clearRect(0, 0, W, H);
    const scale = Math.min(W, H) * 0.36;
    const rot = (p) => {
      const [x, y, z] = p;
      return [x * Math.cos(a) - z * Math.sin(a), y, x * Math.sin(a) + z * Math.cos(a)];
    };
    const P = OCTA.map((p) => project(rot(p), W, H, scale, 0.25));
    // glow
    const g = ctx.createRadialGradient(W / 2, H / 2, 2, W / 2, H / 2, W * 0.55);
    g.addColorStop(0, rgba(GREEN, 0.18 + 0.12 * pulse));
    g.addColorStop(1, rgba(GREEN, 0));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    ctx.lineWidth = 1;
    OCTA_E.forEach(([i, j]) => {
      const depth = (P[i][2] + P[j][2]) / 2;
      ctx.strokeStyle = rgba(depth < 0 ? GREEN : TEAL, depth < 0 ? 0.95 : 0.35);
      ctx.beginPath();
      ctx.moveTo(P[i][0], P[i][1]);
      ctx.lineTo(P[j][0], P[j][1]);
      ctx.stroke();
    });
    P.forEach((p) => {
      ctx.fillStyle = rgba(p[2] < 0 ? GREEN : TEAL, p[2] < 0 ? 0.95 : 0.4);
      ctx.beginPath();
      ctx.arc(p[0], p[1], 1.8, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  if (reduceMotion) {
    if (T) drawTorus(0.4);
    if (C) drawCrystal(0.5, 0.5);
    return;
  }
  let running = false;
  const t0 = performance.now();
  function frame(now) {
    if (!running) return;
    const t = (now - t0) / 1000;
    if (T) drawTorus(t * 0.35);
    if (C) drawCrystal(t * 0.8, 0.5 + 0.5 * Math.sin(t * 2));
    requestAnimationFrame(frame);
  }
  const host = document.getElementById("codesign");
  whenVisible(host, (on) => {
    if (on && !running) {
      running = true;
      resize();
      requestAnimationFrame(frame);
    } else if (!on) {
      running = false;
    }
  }, 0);
})();

/* ------------------------------------------------------------------
   numbers: per-search cost bars grow in
   (estimated API cost per search, Fig. 5 source data:
    Claude 160.21, GPT 30.89, DeepSeek 18.54 USD; mean 69.88 USD)
------------------------------------------------------------------ */
(() => {
  const host = document.querySelector("[data-cost]");
  if (!host) return;
  const items = [...host.querySelectorAll("li")];
  let done = false;
  whenVisible(host, (on) => {
    if (!on || done) return;
    done = true;
    items.forEach((li, i) =>
      setTimeout(() => li.style.setProperty("--fill", li.style.getPropertyValue("--w")), reduceMotion ? 0 : 200 + i * 160)
    );
  }, 0.5);
})();


/* ------------------------------------------------------------------
   results: Fig. 2 / Fig. 3 toggle + lightbox
------------------------------------------------------------------ */
(() => {
  const mod = document.querySelector("[data-results]");
  if (!mod) return;
  const group = document.querySelector('[aria-label="Results task"]');
  group.querySelectorAll("[data-result]").forEach((b) =>
    b.addEventListener("click", () => {
      mod.dataset.mode = b.dataset.result;
      activateSeg(group, b);
    })
  );
  mod.querySelector("[data-zoom]").addEventListener("click", () => {
    const img = mod.querySelector(`.r-img.r-${mod.dataset.mode}`);
    const big = img.cloneNode();
    big.removeAttribute("class");
    if (img.dataset.full) big.src = img.dataset.full; // the labelled paper version
    const frag = document.createDocumentFragment();
    frag.appendChild(big);
    sheet.open(frag, { zoom: true });
  });
})();

/* ------------------------------------------------------------------
   rankings: Fig. 4a reciprocal evaluation as an animated leaderboard
------------------------------------------------------------------ */
(() => {
  const data = window.RANKINGS;
  const board = document.querySelector("[data-board]");
  if (!data || !board) return;
  const picker = document.querySelector("[data-budgets]");
  const rankGroup = document.querySelector("[data-rankby]");
  const insight = document.querySelector("[data-insight]");
  const apBtn = document.querySelector("[data-autoplay]");
  const COLORS = { Claude: "var(--claude)", DeepSeek: "var(--deepseek)", GPT: "var(--gpt)" };
  const FAMILY = { BB: "BB", "LP Abelian": "Abelian LP", "LP Non-Abelian": "Non-Abelian LP", HGP: "HGP" };
  const METRICS = ["proxy", "mem", "cnot"];
  const AUTO_BUDGETS = [144, 180, 220, 260, 288, 320, 360];

  let N = 144;
  let metric = "proxy";
  let rows = new Map();
  let prevRank = new Map();
  let autoplay = !reduceMotion;
  let apTimer = null;
  let inView = false;

  const phi = (e) => (e.k * e.d * e.d) / e.n;
  const entriesFor = (b) => {
    const list = data.codes[b].map((e) => ({ ...e }));
    if (data.refs[b]) list.push({ ...data.refs[b] });
    return list;
  };
  function sorted(list, m) {
    const s = [...list];
    if (m === "proxy") s.sort((a, b) => phi(b) - phi(a) || a.mem - b.mem);
    else {
      // as in the paper: the task champion is the best code of that task's own
      // search (Fig. 2 for memory, Fig. 3 for CNOT); the rest follow by value
      const champ = data.champ?.[N]?.[m];
      s.sort((a, b) => (b.id === champ) - (a.id === champ) || a[m] - b[m]);
    }
    return s;
  }

  function marker(e) {
    const c = svg("svg", { viewBox: "0 0 26 26", "aria-hidden": "true" });
    if (e.ref) {
      svg("rect", { x: 6.5, y: 6.5, width: 13, height: 13, rx: 2, transform: "rotate(45 13 13)", fill: "var(--ref)" }, c);
      return c;
    }
    const f = e.found;
    if (f.length === 1) {
      const [bk, obj] = f[0];
      if (obj === "Memory") svg("circle", { cx: 13, cy: 13, r: 10, fill: COLORS[bk] }, c);
      else svg("circle", { cx: 13, cy: 13, r: 8.6, fill: "#fff", stroke: COLORS[bk], "stroke-width": 3 }, c);
      return c;
    }
    // several finders: equal pie segments
    f.forEach(([bk, obj], i) => {
      const a0 = (i / f.length) * Math.PI * 2 - Math.PI / 2;
      const a1 = ((i + 1) / f.length) * Math.PI * 2 - Math.PI / 2;
      const p = (a, r) => `${13 + r * Math.cos(a)} ${13 + r * Math.sin(a)}`;
      svg("path", {
        d: `M13 13 L${p(a0, 10)} A10 10 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${p(a1, 10)} Z`,
        fill: obj === "Memory" ? COLORS[bk] : "#fff",
        stroke: COLORS[bk],
        "stroke-width": obj === "Memory" ? 0 : 2,
      }, c);
    });
    return c;
  }

  function who(e) {
    if (e.ref) return "Reference";
    return e.found.map(([bk]) => bk).join(" · ");
  }

  function buildRows() {
    const list = entriesFor(N);
    // fade out the previous budget's rows
    rows.forEach((el) => {
      el.style.opacity = 0;
      setTimeout(() => el.remove(), 450);
    });
    rows = new Map();
    list.forEach((e) => {
      const el = document.createElement("div");
      el.className = "row" + (e.ref ? " is-ref" : "");
      el.setAttribute("role", "listitem");
      el.innerHTML = `
        <div class="row-rank"><span class="rank-n"></span><span class="row-delta"></span></div>
        <div class="row-marker"></div>
        <div class="row-code" title="${FAMILY[e.family] || e.family} · ${e.G || ""}">${nkdHTML(e.n, e.k, e.d)}</div>
        <div class="row-by">${who(e)}</div>
        <div class="row-w">w ${e.w}</div>
        <div class="row-metric"><div class="bar"><i></i></div><div class="row-value"></div></div>`;
      el.querySelector(".row-marker").appendChild(marker(e));
      el._entry = e;
      el.style.opacity = 0;
      board.appendChild(el);
      rows.set(e.id + "@" + N, el);
    });
    prevRank = new Map();
  }

  function layout(animateDelta) {
    const list = [...rows.values()].map((el) => el._entry);
    const order = sorted(list, metric);
    const logs = list.map((e) => -Math.log10(e[metric === "proxy" ? "mem" : metric]));
    const lo = Math.min(...logs);
    const hi = Math.max(...logs);
    const phiMax = Math.max(...list.map(phi));
    const rowH = rows.values().next().value?.offsetHeight || 72;
    board.style.height = `${order.length * rowH}px`;

    order.forEach((e, i) => {
      const el = rows.get(e.id + "@" + N);
      el.style.setProperty("--pos", i);
      el.classList.toggle("is-first", i === 0);
      el.style.opacity = 1;
      el.querySelector(".rank-n").textContent = String(i + 1);
      let fill;
      let value;
      if (metric === "proxy") {
        fill = phi(e) / phiMax;
        value = phi(e).toFixed(2);
      } else {
        const s = -Math.log10(e[metric]);
        fill = 0.16 + 0.84 * ((s - lo) / (hi - lo || 1));
        value = sciHTML(e[metric]);
      }
      el.querySelector(".bar i").style.setProperty("--fill", fill.toFixed(3));
      el.querySelector(".row-value").innerHTML = value;
      const delta = el.querySelector(".row-delta");
      const before = prevRank.get(e.id);
      delta.className = "row-delta";
      if (animateDelta && before !== undefined && before !== i) {
        const up = before > i;
        delta.textContent = `${up ? "↑" : "↓"}${Math.abs(before - i)}`;
        delta.classList.add(up ? "up" : "down");
        requestAnimationFrame(() => delta.classList.add("show"));
        setTimeout(() => delta.classList.remove("show"), 2400);
      } else {
        delta.textContent = "";
      }
      prevRank.set(e.id, i);
    });
    writeInsight(list);
  }

  function writeInsight(list) {
    const top = { proxy: sorted(list, "proxy")[0], mem: sorted(list, "mem")[0], cnot: sorted(list, "cnot")[0] };
    const ref = list.find((e) => e.ref);
    let text;
    if (metric === "proxy" && ref && top.proxy === ref) {
      const rm = sorted(list, "mem").indexOf(ref) + 1;
      const rc = sorted(list, "cnot").indexOf(ref) + 1;
      const where = rm === rc ? `#${rm} in both tasks` : `#${rm} in memory, #${rc} in CNOT`;
      text = `<strong>The reference wins on paper.</strong> On real circuits it falls to ${where}.`;
    } else if (metric === "proxy") {
      text = `<strong>${nkdHTML(top.proxy.n, top.proxy.k, top.proxy.d)} wins on paper.</strong>`;
    } else {
      const other = metric === "mem" ? "cnot" : "mem";
      text = `<strong>${nkdHTML(top[metric].n, top[metric].k, top[metric].d)} wins ${metric === "mem" ? "quantum memory" : "logical CNOT"}.</strong>`;
      if (top[metric] !== top[other]) text += " A different code wins the other task.";
    }
    insight.innerHTML = text;
  }

  function setMetric(m, animate = true) {
    metric = m;
    activateSeg(rankGroup, rankGroup.querySelector(`[data-metric="${m}"]`));
    layout(animate);
  }
  function setBudget(b) {
    N = b;
    picker.querySelectorAll(".bp").forEach((x) => x.classList.toggle("is-active", Number(x.dataset.n) === b));
    buildRows();
    requestAnimationFrame(() => layout(false));
  }

  // controls
  const lbl = document.createElement("span");
  lbl.className = "bp-label";
  lbl.textContent = "Qubits";
  picker.appendChild(lbl);
  data.budgets.forEach((b) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "bp";
    btn.dataset.n = b;
    btn.textContent = b;
    btn.addEventListener("click", () => {
      stopAuto();
      setBudget(b);
    });
    picker.appendChild(btn);
  });
  rankGroup.querySelectorAll("[data-metric]").forEach((b) =>
    b.addEventListener("click", () => {
      stopAuto();
      setMetric(b.dataset.metric);
    })
  );

  function stopAuto() {
    autoplay = false;
    apBtn.setAttribute("aria-pressed", "false");
    clearInterval(apTimer);
  }
  function startAuto() {
    autoplay = true;
    apBtn.setAttribute("aria-pressed", "true");
    clearInterval(apTimer);
    apTimer = setInterval(() => {
      if (!inView) return;
      const i = METRICS.indexOf(metric);
      if (i < METRICS.length - 1) {
        setMetric(METRICS[i + 1]);
      } else {
        const j = AUTO_BUDGETS.indexOf(N);
        setBudget(AUTO_BUDGETS[(j + 1) % AUTO_BUDGETS.length]);
        setMetric("proxy", false);
      }
    }, 3200);
  }
  apBtn.addEventListener("click", () => (autoplay ? stopAuto() : startAuto()));
  if (reduceMotion) apBtn.setAttribute("aria-pressed", "false");

  setBudget(N);
  setMetric("proxy", false);
  whenVisible(board, (on) => {
    inView = on;
    if (on && autoplay && !apTimer) startAuto();
  }, 0.4);
  window.addEventListener("resize", () => layout(false));
})();

/* ------------------------------------------------------------------
   check weight (Fig. 4c): fixed-weight CNOT searches
------------------------------------------------------------------ */
(() => {
  const data = window.RANKINGS?.fixedWeight;
  const bars = document.querySelector("[data-weight-bars]");
  const picker = document.querySelector("[data-weight-budgets]");
  const ratio = document.querySelector("[data-weight-ratio]");
  if (!data || !bars) return;
  const budgets = Object.keys(data).map(Number);
  const SHADES = { 4: "#0f766e", 5: "#14b8a6", 6: "#5fd0c4", 7: "#a9cfca" };
  let N = 144;
  let shown = false;

  const rowsEl = [4, 5, 6, 7].map((w) => {
    const r = document.createElement("div");
    r.className = "wrow";
    r.innerHTML = `<span class="wrow-label">w<sub>max</sub> = ${w}</span><span class="wbar"><i style="--wc:${SHADES[w]}"></i></span><span class="wrow-value"></span>`;
    bars.appendChild(r);
    return { w, r };
  });

  function render() {
    const vals = data[N];
    const max = Math.max(...Object.values(vals));
    rowsEl.forEach(({ w, r }) => {
      const v = vals[w];
      r.querySelector(".wbar i").style.setProperty("--fill", shown ? (v / max).toFixed(3) : 0);
      r.querySelector(".wrow-value").innerHTML = sciHTML(v);
    });
    ratio.textContent = `${(vals[7] / vals[4]).toFixed(1)}×`;
    picker.querySelectorAll(".bp").forEach((b) => b.classList.toggle("is-active", Number(b.dataset.n) === N));
  }
  budgets.forEach((b) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "bp";
    btn.dataset.n = b;
    btn.textContent = `${b} qubits`;
    btn.addEventListener("click", () => {
      N = b;
      render();
    });
    picker.appendChild(btn);
  });
  render();
  whenVisible(bars, (on) => {
    if (on && !shown) {
      shown = true;
      render();
    }
  }, 0.5);
})();

/* ------------------------------------------------------------------
   hero: Tanner graph of a discovered code, with live syndromes.
   The graph is drawn once onto a static canvas and a second canvas
   carries only the syndrome events. Both sit in one layer that the
   compositor rotates (CSS), so a frame costs only the events.
------------------------------------------------------------------ */
(() => {
  const live = document.getElementById("tanner");
  const code = window.HERO_CODE;
  if (!live || !code) return;
  const hero = live.parentElement;
  const orbit = document.createElement("div");
  orbit.className = "hero-orbit";
  orbit.setAttribute("aria-hidden", "true");
  const stat = document.createElement("canvas");
  stat.className = "hero-canvas";
  hero.insertBefore(orbit, live);
  orbit.append(stat, live);
  const sctx = stat.getContext("2d");
  const ctx = live.getContext("2d");

  const n = code.n;
  const mx = code.hx.length;
  const mz = code.hz.length;
  const half = n / 2;
  const qToX = Array.from({ length: n }, () => []);
  const qToZ = Array.from({ length: n }, () => []);
  code.hx.forEach((row, j) => row.forEach((q) => qToX[q].push(j)));
  code.hz.forEach((row, j) => row.forEach((q) => qToZ[q].push(j)));

  const css = getComputedStyle(hero); // hero sets its own qubit colours
  const C = {
    data: css.getPropertyValue("--q-data").trim(),
    x: css.getPropertyValue("--q-x").trim(),
    z: css.getPropertyValue("--q-z").trim(),
    hl: css.getPropertyValue("--q-hl").trim(),
  };
  const rgba = (hex, a) => {
    const v = parseInt(hex.slice(1), 16);
    return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${a})`;
  };

  const edges = [];
  code.hx.forEach((row, j) => row.forEach((q) => edges.push(["x", q, j, 0])));
  code.hz.forEach((row, j) => row.forEach((q) => edges.push(["z", q, j, 0])));

  // ring order: group elements placed along their cyclic order (C4 x C9 = C36)
  const ring = code.ring || Array.from({ length: half }, (_, i) => i);
  function angleData(q) {
    const g = ring[q < half ? q : q - half];
    const off = q < half ? -0.22 : 0.22;
    return ((g + off) / half) * Math.PI * 2;
  }
  const angleCheck = (j, m) => (ring[j] / m) * Math.PI * 2;
  const ROT0 = -Math.PI / 2;

  let side = 0; // the rotating layer is a square around the ring
  let c = 0; // its centre, in layer coordinates
  let R = 0;
  let u = 1; // slide scale
  const nodes = { data: [], x: [], z: [] };

  function positions() {
    const rM = R * 0.8;
    const rI = R * 0.6;
    for (let q = 0; q < n; q++) {
      const a = angleData(q) + ROT0;
      nodes.data[q] = [c + rM * Math.cos(a), c + rM * Math.sin(a)];
    }
    for (let j = 0; j < mx; j++) {
      const a = angleCheck(j, mx) + ROT0;
      nodes.x[j] = [c + R * Math.cos(a), c + R * Math.sin(a)];
    }
    for (let j = 0; j < mz; j++) {
      const a = angleCheck(j, mz) + ROT0;
      nodes.z[j] = [c + rI * Math.cos(a), c + rI * Math.sin(a)];
    }
  }

  function layout() {
    const W = hero.clientWidth;
    const H = hero.clientHeight;
    u = rootScale();
    let cx;
    let cy;
    if (W >= 980) {
      cx = W * 0.72;
      cy = H * 0.5;
      R = Math.min(H * 0.42, W * 0.29);
    } else {
      cx = W * 0.62;
      cy = H * 0.74;
      R = Math.min(W * 0.62, H * 0.34);
    }
    const h = R * 1.25 + 24 * u;
    side = 2 * h;
    c = h;
    Object.assign(orbit.style, {
      left: `${cx - h}px`,
      top: `${cy - h}px`,
      width: `${side}px`,
      height: `${side}px`,
    });
    const dpr = window.devicePixelRatio || 1;
    const ks = dpr >= 2 ? 2 : Math.max(dpr, 1) * 1.25; // light supersampling keeps rotated lines crisp
    const kl = Math.min(dpr, 2);
    stat.width = stat.height = Math.round(side * ks);
    live.width = live.height = Math.round(side * kl);
    sctx.setTransform(ks, 0, 0, ks, 0, 0);
    ctx.setTransform(kl, 0, 0, kl, 0, 0);
    positions();
  }

  function control(p, q) {
    const mxp = (p[0] + q[0]) / 2;
    const myp = (p[1] + q[1]) / 2;
    return [mxp + (c - mxp) * 0.38, myp + (c - myp) * 0.38];
  }
  function pointOn(p, k, q, t) {
    const v = 1 - t;
    return [v * v * p[0] + 2 * v * t * k[0] + t * t * q[0], v * v * p[1] + 2 * v * t * k[1] + t * t * q[1]];
  }
  function strokeCurve(g, p, k, q, upto = 1) {
    g.beginPath();
    g.moveTo(p[0], p[1]);
    if (upto >= 1) {
      g.quadraticCurveTo(k[0], k[1], q[0], q[1]);
    } else {
      const steps = 18;
      for (let s = 1; s <= steps * upto; s++) {
        const pt = pointOn(p, k, q, s / steps);
        g.lineTo(pt[0], pt[1]);
      }
    }
    g.stroke();
  }
  const dot = (g, p, r, fill) => {
    g.fillStyle = fill;
    g.beginPath();
    g.arc(p[0], p[1], r, 0, Math.PI * 2);
    g.fill();
  };

  edges.forEach((e) => {
    const a = (angleData(e[1]) + Math.PI * 2) % (Math.PI * 2);
    e[3] = 300 + (a / (Math.PI * 2)) * 1500 + Math.random() * 300;
  });
  const INTRO_MS = 3000;

  // the graph itself: drawn while it grows in, then left alone
  function drawGraph(t) {
    const g = sctx;
    g.clearRect(0, 0, side, side);
    const glow = g.createRadialGradient(c, c, R * 0.1, c, c, R * 1.25);
    glow.addColorStop(0, "rgba(45,212,191,0.12)");
    glow.addColorStop(1, "rgba(45,212,191,0)");
    g.fillStyle = glow;
    g.fillRect(0, 0, side, side);

    g.lineWidth = 0.8 * u;
    for (const e of edges) {
      const [kind, q, j, delay] = e;
      const grow = Math.min(1, Math.max(0, (t - delay) / 900));
      if (grow <= 0) continue;
      const p = nodes.data[q];
      const c2 = kind === "x" ? nodes.x[j] : nodes.z[j];
      g.strokeStyle = rgba(kind === "x" ? C.x : C.z, 0.16);
      strokeCurve(g, p, control(p, c2), c2, grow);
    }
    const nodeIn = (i, count) => Math.min(1, Math.max(0, (t - (i / count) * 900) / 500));
    for (let j = 0; j < mx; j++) dot(g, nodes.x[j], 2.6 * u, rgba(C.x, 0.55 * nodeIn(j, mx)));
    for (let j = 0; j < mz; j++) dot(g, nodes.z[j], 2.6 * u, rgba(C.z, 0.55 * nodeIn(j, mz)));
    for (let q = 0; q < n; q++) dot(g, nodes.data[q], 3 * u, rgba(C.data, 0.85 * nodeIn(q, n)));
  }

  const events = [];
  const EVENT_MS = 2600;
  let hoverQ = -1;
  let lastAuto = 0;
  let start = performance.now();
  let introDone = reduceMotion;
  let running = false;

  function inject(q, now) {
    events.push({ q, kind: Math.random() < 0.5 ? "X" : "Z", t0: now });
    if (events.length > 6) events.shift();
  }

  // the syndromes: an error lights up the checks that see it
  function drawLive(now) {
    ctx.clearRect(0, 0, side, side);
    const lit = { x: new Map(), z: new Map() };
    const litQ = new Map();
    for (const ev of events) {
      const age = now - ev.t0;
      if (age > EVENT_MS) continue;
      const fade = age < EVENT_MS * 0.6 ? 1 : 1 - (age - EVENT_MS * 0.6) / (EVENT_MS * 0.4);
      litQ.set(ev.q, Math.max(litQ.get(ev.q) || 0, fade));
      // an X error is caught by Z checks; a Z error by X checks
      const kind = ev.kind === "X" ? "z" : "x";
      const checks = kind === "z" ? qToZ[ev.q] : qToX[ev.q];
      const col = kind === "z" ? C.z : C.x;
      const travel = reduceMotion ? 1 : Math.min(1, age / 650);
      const p = nodes.data[ev.q];
      for (const j of checks) {
        const c2 = nodes[kind][j];
        const k = control(p, c2);
        ctx.lineWidth = 1.6 * u;
        ctx.strokeStyle = rgba(col, 0.75 * fade);
        strokeCurve(ctx, p, k, c2, travel);
        if (travel < 1) {
          dot(ctx, pointOn(p, k, c2, travel), 2.2 * u, rgba(C.hl, 0.9 * fade));
        } else {
          lit[kind].set(j, Math.max(lit[kind].get(j) || 0, fade));
        }
      }
    }
    for (const kind of ["x", "z"]) {
      for (const [j, L] of lit[kind]) {
        dot(ctx, nodes[kind][j], (10 + 6 * (1 - L)) * u, rgba(C[kind], 0.18 * L));
        dot(ctx, nodes[kind][j], (2.6 + 1.6 * L) * u, rgba(C[kind], 0.55 + 0.45 * L));
      }
    }
    for (const [q, L] of litQ) {
      dot(ctx, nodes.data[q], 14 * u, rgba(C.hl, 0.08 * L));
      dot(ctx, nodes.data[q], 7 * u, rgba(C.data, 0.35 * L));
      dot(ctx, nodes.data[q], (3 + 1.4 * L) * u, rgba(C.hl, 0.85 + 0.15 * L));
    }
    if (hoverQ >= 0) {
      ctx.strokeStyle = rgba(C.hl, 0.7);
      ctx.lineWidth = 1.2 * u;
      ctx.beginPath();
      ctx.arc(nodes.data[hoverQ][0], nodes.data[hoverQ][1], 9 * u, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function frame(now) {
    if (!running) return;
    const t = now - start;
    if (!introDone) {
      introDone = t >= INTRO_MS;
      drawGraph(introDone ? Infinity : t);
    }
    if (t > 2600 && now - lastAuto > 1700 && hoverQ < 0) {
      lastAuto = now;
      inject(Math.floor(Math.random() * n), now);
    }
    drawLive(now);
    requestAnimationFrame(frame);
  }

  // pointer -> layer coordinates (undo the current rotation)
  function toLayer(e) {
    const r = orbit.getBoundingClientRect();
    const px = e.clientX - (r.left + r.width / 2);
    const py = e.clientY - (r.top + r.height / 2);
    let a = 0;
    try {
      const m = new DOMMatrixReadOnly(getComputedStyle(orbit).transform);
      a = Math.atan2(m.b, m.a);
    } catch (err) {
      a = 0;
    }
    const cs = Math.cos(-a);
    const sn = Math.sin(-a);
    return [c + px * cs - py * sn, c + px * sn + py * cs];
  }
  function nearestQubit([x, y]) {
    let best = -1;
    let bestD = (18 * u) ** 2;
    for (let q = 0; q < n; q++) {
      const p = nodes.data[q];
      const d = (p[0] - x) ** 2 + (p[1] - y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = q;
      }
    }
    return best;
  }

  hero.addEventListener("pointermove", (e) => {
    const q = nearestQubit(toLayer(e));
    if (q !== hoverQ) {
      hoverQ = q;
      if (q >= 0) inject(q, performance.now());
      if (reduceMotion) drawLive(performance.now());
    }
  });
  hero.addEventListener("pointerleave", () => {
    hoverQ = -1;
    if (reduceMotion) drawLive(performance.now());
  });

  layout();
  drawGraph(introDone ? Infinity : 0);
  let rt;
  window.addEventListener("resize", () => {
    clearTimeout(rt);
    rt = setTimeout(() => {
      layout();
      drawGraph(introDone ? Infinity : performance.now() - start);
      drawLive(performance.now());
    }, 120);
  });

  if (reduceMotion) {
    drawLive(performance.now());
    return;
  }

  whenVisible(hero, (visible) => {
    orbit.classList.toggle("is-paused", !visible);
    if (visible && !running) {
      running = true;
      requestAnimationFrame(frame);
    } else if (!visible) {
      running = false;
    }
  }, 0);

  requestAnimationFrame((now) => {
    start = now;
  });
})();

/* ------------------------------------------------------------------
   paper assistant: the grounded assistant of the July page
   (paper-assistant-worker), in a side panel. Local pages talk to the
   mock Worker on :8787; the public page uses data-production-endpoint
   and shows "coming soon" until that endpoint is set.
------------------------------------------------------------------ */
(() => {
  const root = document.querySelector("[data-assistant]");
  if (!root) return;
  const log = root.querySelector("[data-assistant-log]");
  const status = root.querySelector("[data-assistant-status]");
  const form = root.querySelector("[data-assistant-form]");
  const input = root.querySelector("#assistant-input");
  const send = root.querySelector("[data-assistant-send]");
  const count = root.querySelector("[data-assistant-count]");
  const closeBtn = root.querySelector("[data-assistant-close]");
  const MAX = 900;
  const LOCAL = new Set(["localhost", "127.0.0.1", "::1"]);
  const endpoint = LOCAL.has(location.hostname)
    ? "http://127.0.0.1:8787/chat"
    : root.dataset.productionEndpoint || "";
  const SUGGEST = [
    ["What is OmniQEC?", "What is OmniQEC?"],
    ["Fast and slow loops", "How do the fast loop and the slow loop work together?"],
    ["Main results", "What are the main results?"],
  ];
  const history = [];
  let ready = false;
  let busy = false;
  let started = false;
  let opener = null;

  const setStatus = (text, state = "") => {
    status.textContent = text;
    status.dataset.state = state;
  };
  const setEnabled = (on) => {
    ready = on;
    input.disabled = !on;
    send.disabled = !on;
  };
  const updateCount = () => (count.textContent = `${input.value.length} / ${MAX}`);

  function add(text, role, sources = []) {
    const msg = document.createElement("article");
    msg.className = `assistant-msg ${role === "user" ? "is-user" : "is-bot"}`;
    const p = document.createElement("p");
    p.textContent = text;
    msg.appendChild(p);
    if (sources.length) {
      const list = document.createElement("div");
      list.className = "assistant-sources";
      list.setAttribute("aria-label", "Paper sections used");
      sources.forEach((s) => {
        const chip = document.createElement("span");
        chip.className = "assistant-source mono";
        chip.textContent = s;
        list.appendChild(chip);
      });
      msg.appendChild(list);
    }
    log.appendChild(msg);
    log.scrollTop = log.scrollHeight;
    return msg;
  }
  function welcome(text) {
    log.replaceChildren();
    const msg = add(text, "bot");
    const row = document.createElement("div");
    row.className = "assistant-suggest";
    SUGGEST.forEach(([label, q]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.addEventListener("click", () => ask(q));
      row.appendChild(b);
    });
    msg.appendChild(row);
  }

  async function health() {
    try {
      const r = await fetch(endpoint.replace(/\/chat\/?$/, "/health"), { headers: { Accept: "application/json" } });
      if (!r.ok) throw new Error("health");
      const d = await r.json();
      setEnabled(true);
      setStatus(`${d.mode === "mock" ? "Local mock" : "Ready"} · answers come from the paper only`, "ready");
    } catch {
      setEnabled(false);
      setStatus(
        LOCAL.has(location.hostname)
          ? "Local assistant is offline. Start the mock Worker on port 8787."
          : "The assistant is offline. Please try again later.",
        "error"
      );
    }
  }

  async function ask(question) {
    const message = String(question || "").trim();
    if (!message || !ready || busy) return;
    if (message.length > MAX) return setStatus(`Questions are limited to ${MAX} characters.`, "error");
    busy = true;
    setEnabled(false);
    add(message, "user");
    const pending = add("Reading the paper…", "bot");
    pending.classList.add("is-pending");
    setStatus("Looking up the paper…", "busy");
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 30000);
    try {
      const r = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history: history.slice(-6) }),
        signal: ctl.signal,
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || `Request failed (${r.status})`);
      const answer = d.answer || "No answer was returned.";
      const sources = Array.isArray(d.sources) ? d.sources : [];
      pending.remove();
      add(answer, "bot", sources);
      history.push({ role: "user", content: message }, { role: "assistant", content: answer });
      setStatus(
        sources.length ? `${sources.length} paper section${sources.length === 1 ? "" : "s"} used` : "No matching section in the paper",
        "ready"
      );
    } catch (e) {
      pending.remove();
      const timedOut = e instanceof DOMException && e.name === "AbortError";
      add(timedOut ? "The request timed out. Please try a shorter question." : "I could not reach the assistant. Please try again.", "bot");
      setStatus(timedOut ? "Request timed out." : "Connection failed.", "error");
    } finally {
      clearTimeout(timer);
      busy = false;
      setEnabled(true);
      input.focus();
    }
  }

  function open(btn) {
    opener = btn || null;
    root.classList.add("is-open");
    root.inert = false;
    root.setAttribute("aria-hidden", "false");
    if (!started) {
      started = true;
      setEnabled(false);
      setStatus("Connecting…", "busy");
      welcome("Ask about the OmniQEC paper: how the search works, the code families, the results or the cost.");
      health();
    }
    setTimeout(() => (input.disabled ? closeBtn : input).focus(), 120);
  }
  function close() {
    root.classList.remove("is-open");
    root.setAttribute("aria-hidden", "true");
    root.inert = true;
    opener?.focus();
  }
  root.inert = true;

  document.querySelectorAll("[data-ask]").forEach((b) =>
    b.addEventListener("click", () => {
      if (!endpoint) return toast("Ask OmniQEC is coming soon.");
      if (root.classList.contains("is-open")) close();
      else open(b);
    })
  );
  closeBtn.addEventListener("click", close);
  root.querySelector("[data-assistant-clear]").addEventListener("click", () => {
    history.length = 0;
    welcome("Conversation cleared. Ask another question about the paper.");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && root.classList.contains("is-open")) close();
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || !ready) return;
    input.value = "";
    updateCount();
    ask(q);
  });
  input.addEventListener("input", updateCount);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
})();

/* ---------------- cite: copy the BibTeX entry ---------------- */
(() => {
  const btn = document.querySelector("[data-copy-cite]");
  const bib = document.querySelector("[data-cite]");
  if (!btn || !bib) return;
  const label = btn.textContent;
  let timer;
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bib.textContent.trim());
      btn.textContent = "Copied";
    } catch (e) {
      const range = document.createRange();
      range.selectNodeContents(bib);
      const sel = getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      btn.textContent = "Selected: press Ctrl/⌘ C";
    }
    clearTimeout(timer);
    timer = setTimeout(() => (btn.textContent = label), 1800);
  });
})();

/* ---------------- beyond OmniQEC: dots and arrows page the cards ---------------- */
(() => {
  const track = document.querySelector("[data-more-track]");
  const nav = document.querySelector("[data-more-nav]");
  const dotsBox = document.querySelector("[data-more-dots]");
  const prev = document.querySelector("[data-more-prev]");
  const next = document.querySelector("[data-more-next]");
  if (!track || !nav || !dotsBox || !prev || !next) return;
  const cards = [...track.querySelectorAll(".paper-card")];
  let dots = [];
  // one stop per card, until the last card is fully in view
  const stops = () => {
    const max = track.scrollWidth - track.clientWidth;
    const list = [];
    for (const c of cards) {
      const x = Math.min(c.offsetLeft - cards[0].offsetLeft, max);
      if (!list.length || x - list[list.length - 1] > 2) list.push(x);
      if (x >= max) break;
    }
    return list;
  };
  const current = (list) => {
    let best = 0;
    list.forEach((x, i) => {
      if (Math.abs(x - track.scrollLeft) < Math.abs(list[best] - track.scrollLeft)) best = i;
    });
    return best;
  };
  const go = (i) => {
    const list = stops();
    const k = Math.max(0, Math.min(list.length - 1, i));
    track.scrollTo({ left: list[k], behavior: reduceMotion ? "auto" : "smooth" });
  };
  const build = () => {
    const list = stops();
    nav.hidden = list.length < 2;
    dotsBox.innerHTML = "";
    dots = list.map((_, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "more-dot";
      b.setAttribute("aria-label", `Show paper ${i + 1}`);
      b.addEventListener("click", () => go(i));
      dotsBox.appendChild(b);
      return b;
    });
    sync();
  };
  const sync = () => {
    const list = stops();
    const k = current(list);
    dots.forEach((d, i) => d.setAttribute("aria-current", i === k ? "true" : "false"));
    prev.disabled = k === 0;
    next.disabled = k === list.length - 1;
  };
  prev.addEventListener("click", () => go(current(stops()) - 1));
  next.addEventListener("click", () => go(current(stops()) + 1));
  track.addEventListener("scroll", sync, { passive: true });
  window.addEventListener("resize", build);
  build();
})();
