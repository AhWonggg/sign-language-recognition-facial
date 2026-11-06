/* Motion helpers shared by every tab (window.DashMotion). Timings come from
   the CSS variables in css/motion.css. Everything here animates transform /
   opacity with the Web Animations API, and turns itself off (or becomes a
   plain fade) under prefers-reduced-motion. */
(function () {
  "use strict";

  const root = document.documentElement;
  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  const reduced = () => mq.matches;

  /** CSS time variable -> milliseconds ("340ms", ".8s"). */
  function ms(name, fallback) {
    const v = getComputedStyle(root).getPropertyValue(name).trim();
    if (!v) return fallback;
    const n = parseFloat(v);
    return v.endsWith("ms") ? n : v.endsWith("s") ? n * 1000 : n;
  }
  const cssVar = (name, fallback) => getComputedStyle(root).getPropertyValue(name).trim() || fallback;
  const ease = () => cssVar("--ease-motion", "cubic-bezier(.2,.8,.2,1)");
  const done = (anim) => (anim ? anim.finished.catch(() => {}) : Promise.resolve());
  const cancelAll = (el) => el.getAnimations().forEach((a) => a.cancel());

  // ------------------------------------------------------------- small pieces
  /** Scale bounce 1 -> s -> 1. composite "add" so it layers on a running FLIP. */
  function pop(el, s = 1.12) {
    if (!el || reduced()) return Promise.resolve();
    return done(el.animate(
      [{ transform: "scale(1)" }, { transform: `scale(${s})`, offset: 0.45 }, { transform: "scale(1)" }],
      { duration: ms("--t-pop", 320), easing: ease(), composite: "add" }
    ));
  }

  function shake(el) {
    if (!el || reduced()) return Promise.resolve();
    return done(el.animate(
      ["0", "-9px", "8px", "-6px", "5px", "-2px", "0"].map((x) => ({ transform: `translateX(${x})` })),
      { duration: ms("--t-shake", 420), easing: "ease-in-out" }
    ));
  }

  /** Fade + rise, one after another. fill "backwards" keeps them hidden until their turn. */
  function fadeUp(els, { stagger = ms("--t-content-stagger", 60), duration = ms("--t-content-in", 360), delay = 0, distance = 14 } = {}) {
    if (reduced()) return Promise.resolve();
    return Promise.all(Array.from(els).map((el, i) => done(el.animate(
      [{ opacity: 0, transform: `translateY(${distance}px)` }, { opacity: 1, transform: "none" }],
      { duration, delay: delay + i * stagger, easing: ease(), fill: "backwards" }
    ))));
  }

  // --------------------------------------------------- 1. splash page change
  // Body with wavy left/right edges plus a few droplets, in a 140 x 100 box that
  // is stretched over 140% of the card (preserveAspectRatio none).
  const SPLASH_PATH =
    "M12 0H128C137 8 121 18 131 28C140 39 122 49 132 60C141 71 122 81 131 91C134 96 129 100 128 100" +
    "H12C3 93 18 83 9 72C0 62 17 52 8 41C0 30 16 20 7 9C5 4 12 0 12 0Z";
  const SPLASH_DROPS = '<circle cx="137" cy="22" r="2.6"/><circle cx="139" cy="64" r="1.8"/><circle cx="135" cy="84" r="3.4"/>' +
    '<circle cx="3" cy="36" r="2.2"/><circle cx="5" cy="78" r="1.6"/>';
  const SPLASH_COLOURS = ["--almond-silk", "--pink-mist", "--baby-pink", "--burnt-rose"];
  let splash = null;
  let transition = Promise.resolve();

  function buildSplash(card) {
    splash = document.createElement("div");
    splash.className = "splash";
    splash.setAttribute("aria-hidden", "true");
    splash.innerHTML = SPLASH_COLOURS.map((c) =>
      `<svg class="splash__layer" viewBox="0 0 140 100" preserveAspectRatio="none" style="fill:var(${c})"><path d="${SPLASH_PATH}"/>${SPLASH_DROPS}</svg>`
    ).join("");
    card.appendChild(splash);
  }
  // every other layer is flipped vertically so the edges do not line up
  const layerTf = (pct, i) => `translateX(${pct}%)${i % 2 ? " scaleY(-1)" : ""}`;

  /** Paint layers sweep over the card (left -> right), swap() runs while it is
      fully covered, then the layers carry on off the right edge in reverse
      order. swap() returns the new panel, whose content then fades up. */
  function pageTransition(card, swap) {
    if (reduced()) {
      const panel = swap();
      if (panel) panel.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200 });
      return Promise.resolve();
    }
    if (!splash) buildSplash(card);
    transition = (async () => {
      const layers = Array.from(splash.children);
      const n = layers.length;
      const d = ms("--t-page-layer", 340), st = ms("--t-page-stagger", 60);
      const easing = cssVar("--ease-splash", "cubic-bezier(.65,0,.35,1)");
      splash.classList.add("is-active");
      const cover = layers.map((l, i) => l.animate([{ transform: layerTf(-100, i) }, { transform: layerTf(0, i) }],
        { duration: d, delay: i * st, easing, fill: "forwards" }));
      await Promise.all(cover.map(done));
      const panel = swap();
      const reveal = layers.map((l, i) => l.animate([{ transform: layerTf(0, i) }, { transform: layerTf(100, i) }],
        { duration: d, delay: (n - 1 - i) * st, easing, fill: "forwards" }));
      if (panel) enterPage(panel, st); // fades up as the top layers clear
      await Promise.all(reveal.map(done));
      cover.concat(reveal).forEach((a) => a.cancel());
      splash.classList.remove("is-active");
    })();
    return transition;
  }
  /** Resolves when no page transition is running. */
  const idle = () => transition;

  const ENTER_SELECTOR = [
    ".page-title", ".page-intro", ".page-subtitle:not([hidden])", ".findings-note",
    ".learn > .word-grid", ".learn > .window:not([hidden])", ".test__col > *", ".findings > .window", ".timeline__item",
  ].join(",");
  /** Title first, then each section, ~60ms apart. */
  function enterPage(panel, delay = 0) {
    if (reduced()) { panel.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200 }); return Promise.resolve(); }
    return fadeUp(panel.querySelectorAll(ENTER_SELECTOR), { delay });
  }

  // ------------------------------------------------- 2. Learn zoom in / out
  /** The window grows (0.2 -> overshoot -> 1) out of the point `from` occupies. */
  function zoomFrom(win, from) {
    if (reduced()) return done(win.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200 }));
    const w = win.getBoundingClientRect(), b = from.getBoundingClientRect();
    win.style.transformOrigin = `${b.left + b.width / 2 - w.left}px ${b.top + b.height / 2 - w.top}px`;
    const a = win.animate([
      { transform: "scale(.2)", opacity: 0 },
      { transform: "scale(1.025)", opacity: 1, offset: 0.72 },
      { transform: "scale(1)", opacity: 1 },
    ], { duration: ms("--t-zoom", 520), easing: ease() });
    return done(a).then(() => { win.style.transformOrigin = ""; });
  }

  /** Reverse of zoomFrom: shrinks into `into`. Leaves the window invisible
      (fill forwards); call cancelAll(win) after hiding it. */
  function zoomInto(win, into) {
    if (reduced()) return done(win.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 150, fill: "forwards" }));
    const w = win.getBoundingClientRect(), b = into.getBoundingClientRect();
    win.style.transformOrigin = `${b.left + b.width / 2 - w.left}px ${b.top + b.height / 2 - w.top}px`;
    return done(win.animate([{ transform: "scale(1)", opacity: 1 }, { transform: "scale(.2)", opacity: 0 }],
      { duration: ms("--t-zoom-out", 320), easing: "cubic-bezier(.5,0,.75,0)", fill: "forwards" }))
      .then(() => { win.style.transformOrigin = ""; });
  }

  /** 1 -> 0.92 -> 1 with swap() at the bottom of the dip. */
  async function bounceSwap(el, swap) {
    if (reduced()) { swap(); return; }
    const half = ms("--t-swap", 300) / 2;
    const out = el.animate([{ transform: "scale(1)", opacity: 1 }, { transform: "scale(.92)", opacity: 0.35 }],
      { duration: half, easing: "ease-in", fill: "forwards" });
    await done(out);
    swap();
    const back = el.animate([{ transform: "scale(.92)", opacity: 0.35 }, { transform: "scale(1)", opacity: 1 }],
      { duration: half, easing: ease() });
    out.cancel();
    await done(back);
  }

  /** Word buttons pop in one by one. */
  function wave(els) {
    if (reduced()) return Promise.resolve();
    const st = ms("--t-wave-stagger", 45);
    return Promise.all(Array.from(els).map((el, i) => done(el.animate([
      { opacity: 0, transform: "scale(.5)" },
      { opacity: 1, transform: "scale(1.08)", offset: 0.7 },
      { opacity: 1, transform: "scale(1)" },
    ], { duration: ms("--t-pop", 320) * 1.4, delay: 120 + i * st, easing: ease(), fill: "backwards" }))));
  }

  // ------------------------------------------- 4. charts / tables / flowchart
  /** Calls cb once `el` is on screen and no page transition is running. */
  function whenVisible(el, cb) {
    if (reduced() || !("IntersectionObserver" in window)) { cb(); return; }
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); idle().then(cb); }
    }, { threshold: 0.2 });
    io.observe(el);
  }

  /** Adds the grow-in-once animation to a Chart.js config, then freezes it:
      no re-animation on hover or resize. config.dashPop = {datasetIndex, index}
      marks the bar that pops at the end. */
  function chartMotion(config) {
    const o = (config.options = config.options || {});
    const popTarget = config.dashPop;
    delete config.dashPop;
    o.transitions = Object.assign({}, o.transitions, {
      active: { animation: { duration: 0 } },
      resize: { animation: { duration: 0 } },
    });
    if (reduced()) { o.animation = false; return config; }

    const dur = ms("--t-chart", 900), st = ms("--t-chart-stagger", 90);
    const onComplete = (ctx) => {
      const chart = ctx.chart;
      if (chart.$frozen) return;
      chart.$frozen = true;
      chart.options.animation = false; // freeze
      if (popTarget) popBar(chart, popTarget);
    };
    const scales = o.scales || {};
    const stacked = Object.values(scales).some((s) => s && s.stacked);

    if (config.type === "line") {
      // draw each line from left to right, point by point
      const n = Math.max(...config.data.datasets.map((d) => d.data.length));
      const step = dur / n;
      const prevY = (ctx) => (ctx.index === 0
        ? ctx.chart.scales.y.getPixelForValue(ctx.chart.scales.y.min)
        : ctx.chart.getDatasetMeta(ctx.datasetIndex).data[ctx.index - 1].getProps(["y"], true).y);
      o.animation = {
        onComplete,
        x: { type: "number", easing: "linear", duration: step, from: NaN,
          delay: (ctx) => { if (ctx.type !== "data" || ctx.xStarted) return 0; ctx.xStarted = true; return ctx.index * step; } },
        y: { type: "number", easing: "linear", duration: step, from: prevY,
          delay: (ctx) => { if (ctx.type !== "data" || ctx.yStarted) return 0; ctx.yStarted = true; return ctx.index * step; } },
      };
    } else {
      // bars grow from zero one after another; stacked bars build segment by segment
      o.animation = {
        duration: dur,
        easing: "easeOutQuart",
        onComplete,
        delay: (ctx) => {
          if (ctx.type !== "data" || ctx.mode !== "default") return 0;
          return stacked ? ctx.datasetIndex * st * 3 + ctx.dataIndex * st : ctx.dataIndex * st + ctx.datasetIndex * st * 0.5;
        },
      };
    }
    return config;
  }

  /** Scale bounce of one bar, drawn over the frozen chart for a moment. */
  function popBar(chart, target) {
    const duration = ms("--t-pop", 320) * 1.3;
    const t0 = performance.now();
    chart.$pop = Object.assign({ t: 0 }, target);
    const frame = (now) => {
      chart.$pop.t = Math.min(1, (now - t0) / duration);
      chart.draw();
      if (chart.$pop && chart.$pop.t < 1) requestAnimationFrame(frame);
      else { chart.$pop = null; chart.draw(); }
    };
    requestAnimationFrame(frame);
  }
  if (window.Chart) {
    Chart.register({
      id: "dashPop",
      afterDatasetsDraw(chart) {
        const p = chart.$pop;
        if (!p) return;
        const el = chart.getDatasetMeta(p.datasetIndex).data[p.index];
        if (!el) return;
        const { x, y, base } = el.getProps(["x", "y", "base"], true);
        const horizontal = chart.options.indexAxis === "y";
        const cx = horizontal ? (x + base) / 2 : x, cy = horizontal ? y : (y + base) / 2;
        const s = 1 + 0.1 * Math.sin(Math.PI * p.t);
        const ctx = chart.ctx;
        ctx.save();
        ctx.translate(cx, cy); ctx.scale(s, s); ctx.translate(-cx, -cy);
        el.draw(ctx, chart.chartArea);
        ctx.restore();
      },
    });
  }

  /** Table rows fade in one by one (table carries .is-pending until then). */
  function rowsIn(table) {
    table.classList.add("is-pending");
    whenVisible(table, () => {
      table.classList.remove("is-pending");
      if (reduced()) return;
      fadeUp(table.querySelectorAll("tbody tr"), { stagger: ms("--t-row-stagger", 70), duration: 320, distance: 8 });
    });
  }

  /** Flowchart: boxes pop in flow order, arrows draw between them (data-seq). */
  function flowIn(container) {
    container.classList.add("is-pending");
    whenVisible(container, () => {
      container.classList.remove("is-pending");
      if (reduced()) return;
      const step = ms("--t-flow-step", 140);
      container.querySelectorAll("[data-seq]").forEach((el) => {
        const delay = Number(el.dataset.seq) * step;
        if (el.classList.contains("edge")) {
          el.animate([{ strokeDashoffset: 1, opacity: 1 }, { strokeDashoffset: 0, opacity: 1 }],
            { duration: step * 2, delay, easing: "ease-out", fill: "backwards" });
          el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 1, delay, fill: "backwards" }); // arrowhead appears with its line
        } else if (el.classList.contains("box")) {
          el.animate([
            { opacity: 0, transform: "scale(.6)" },
            { opacity: 1, transform: "scale(1.06)", offset: 0.7 },
            { opacity: 1, transform: "scale(1)" },
          ], { duration: ms("--t-pop", 320) * 1.2, delay, easing: ease(), fill: "backwards" });
        } else {
          el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, delay: delay + step, fill: "backwards" });
        }
      });
    });
  }

  /** DOM bars (Top 5): each fill grows from 0 to its value, staggered; the
      top row pops at the end. fills[i] is scaled to values[i] (0..1). */
  function growBars(fills, values, topRow) {
    fills.forEach((f, i) => { f.style.transform = `scaleX(${values[i]})`; });
    if (reduced()) return;
    const dur = ms("--t-chart", 900), st = ms("--t-chart-stagger", 90);
    const anims = fills.map((f, i) => f.animate([{ transform: "scaleX(0)" }, { transform: `scaleX(${values[i]})` }],
      { duration: dur, delay: i * st, easing: "cubic-bezier(.25,1,.5,1)", fill: "backwards" }));
    if (topRow && anims.length) done(anims[anims.length - 1]).then(() => pop(topRow, 1.04));
  }

  // ------------------------------------------------- 3. timeline traveller
  const timeline = (() => {
    let raf = 0, t0 = 0, cycle = -1, el = null, dot = null, bar = null, items = [], top = 0, len = 1, ro = null;

    function setup() {
      el = document.querySelector(".timeline");
      if (!el) return false;
      if (!dot) {
        bar = document.createElement("span"); bar.className = "timeline__progress"; bar.setAttribute("aria-hidden", "true");
        dot = document.createElement("span"); dot.className = "timeline__dot"; dot.setAttribute("aria-hidden", "true");
        el.prepend(bar, dot);
        ro = new ResizeObserver(measure);
        ro.observe(el);
      }
      measure();
      return true;
    }
    function measure() {
      const cs = getComputedStyle(bar);
      top = parseFloat(cs.top) || 14;
      len = Math.max(1, bar.offsetHeight);
      items = Array.from(el.querySelectorAll(".timeline__item")).map((item) => {
        const node = item.querySelector(".timeline__node");
        return { item, node, y: item.offsetTop + node.offsetTop + node.offsetHeight / 2 };
      });
    }
    function reset() { items.forEach((it) => { it.reached = false; it.item.classList.remove("is-reached"); }); }
    function frame(now) {
      const period = ms("--t-timeline-loop", 7000);
      const elapsed = now - t0;
      const c = Math.floor(elapsed / period);
      if (c !== cycle) { cycle = c; reset(); }
      const p = (elapsed % period) / period;
      const travel = Math.min(1, p / 0.9);          // last 10%: rest at the bottom, then restart
      const y = top + travel * len;
      dot.style.transform = `translateY(${travel * len}px)`;
      dot.style.opacity = p < 0.03 ? p / 0.03 : p > 0.95 ? (1 - p) / 0.05 : 1;
      bar.style.transform = `scaleY(${travel})`;
      items.forEach((it) => {
        if (!it.reached && y >= it.y - 2) { it.reached = true; it.item.classList.add("is-reached"); pop(it.node, 1.15); }
      });
      raf = requestAnimationFrame(frame);
    }
    return {
      start() {
        if (reduced() || raf || !setup()) return;
        t0 = performance.now(); cycle = -1;
        raf = requestAnimationFrame(frame);
      },
      stop() {
        cancelAnimationFrame(raf); raf = 0;
        if (el) reset();
      },
    };
  })();

  window.DashMotion = {
    reduced, ms, ease, done, cancelAll,
    pop, shake, fadeUp, wave,
    pageTransition, enterPage, idle,
    zoomFrom, zoomInto, bounceSwap,
    whenVisible, chartMotion, rowsIn, flowIn, growBars,
    timeline,
  };
})();
