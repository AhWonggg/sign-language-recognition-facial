/* Shared Chart.js theme + the fixed meaning of each palette colour, so a
   series keeps its colour in every chart:
     GPU, Transformer          -> maroon
     CPU, CNN                  -> mauve
     best / highlighted bar    -> hot pink (with maroon outline)
     other / muted bars        -> dusty pink
   Pipeline stages: decoding = dusty pink, landmarks/features = mauve,
   model = maroon, facial expression = hot pink. */
(function () {
  "use strict";

  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  // All chart colours come from the CSS palette variables (css/dashboard.css).
  const C = {
    maroon: v("--burnt-rose"),
    dusty: v("--almond-silk"),
    hot: v("--baby-pink"),
    mauve: v("--pink-mist"),
    outline: v("--black"),
    white: v("--white"),
  };
  /** "#RRGGBB" + alpha -> "rgba(...)" (tints of palette colours for grid lines). */
  function alpha(hex, a) {
    const n = parseInt(hex.replace("#", ""), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }
  const ROLE = {
    gpu: C.maroon, transformer: C.maroon,
    cpu: C.mauve, cnn: C.mauve,
    best: C.hot, muted: C.dusty,
    stageDecode: C.dusty, stageFeatures: C.mauve, stageModel: C.maroon, stageFacial: C.hot,
  };

  if (window.Chart) {
    Chart.defaults.font.family = '"Fira Mono", "Fira Code", ui-monospace, monospace';
    Chart.defaults.font.size = 12;
    Chart.defaults.color = C.maroon;
    Chart.defaults.borderColor = alpha(C.maroon, 0.15);
    Chart.defaults.plugins.legend.labels.boxWidth = 14;
    Chart.defaults.plugins.legend.labels.boxHeight = 14;
    Chart.defaults.plugins.tooltip.backgroundColor = C.white;
    Chart.defaults.plugins.tooltip.titleColor = C.maroon;
    Chart.defaults.plugins.tooltip.bodyColor = C.maroon;
    Chart.defaults.plugins.tooltip.footerColor = C.maroon; // default is white = invisible on the white tooltip
    Chart.defaults.plugins.tooltip.borderColor = C.outline;
    Chart.defaults.plugins.tooltip.borderWidth = 2;
    Chart.defaults.plugins.tooltip.cornerRadius = 10;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.maintainAspectRatio = false;
    // per-chart animation is set in js/motion.js (chartMotion)
  }

  /** Axis config with a title and unit. Short titles, 11px, tight padding:
      a vertical title longer than the plot height gets clipped by the canvas. */
  function axis(title, extra) {
    return Object.assign({
      title: { display: true, text: title, font: { weight: "bold", size: 11 }, padding: { top: 2, bottom: 4 } },
      grid: { color: alpha(C.maroon, 0.12) },
    }, extra || {});
  }

  /** Bar dataset style: every bar outlined in maroon so pale fills read on white. */
  function bars(fill) {
    return { backgroundColor: fill, borderColor: C.maroon, borderWidth: 1.5, borderRadius: 6, borderSkipped: false };
  }

  // ---- phones ------------------------------------------------------------------
  // Same breakpoint as the phone layout in css/dashboard.css. Charts are built
  // for the current width; pages that own charts redraw them when it flips.
  const narrowMq = window.matchMedia("(max-width: 600px)");
  const narrow = () => narrowMq.matches;
  function onNarrowChange(fn) { narrowMq.addEventListener("change", fn); }

  /** "Transformer as in the app*" -> ["Transformer", "as in the", "app*"] (lines of <= n chars). */
  function wrapLabel(label, n = 12) {
    const text = Array.isArray(label) ? label.join(" ") : String(label);
    if (text.length <= n || !text.includes(" ")) return text;
    const lines = [];
    let line = "";
    for (const word of text.split(" ")) {
      if (line && (line + " " + word).length > n) { lines.push(line); line = word; }
      else line = line ? line + " " + word : word;
    }
    lines.push(line);
    return lines;
  }

  /** Phone settings for a narrow canvas: legend under the chart with small
      keys, no rotated tick labels, bar labels wrapped onto short lines and all
      shown, and no vertical axis title (it eats the width; the caption and the
      tick units say what the axis is). */
  function phoneOptions(config) {
    const o = config.options;
    o.plugins = o.plugins || {};
    const legend = o.plugins.legend;
    if (legend && legend.display) {
      o.plugins.legend = Object.assign({}, legend, {
        position: "bottom",
        labels: Object.assign({}, legend.labels, { boxWidth: 10, boxHeight: 10, padding: 8, font: { size: 11 } }),
      });
    }
    const categoryAxis = config.type === "bar" ? (o.indexAxis === "y" ? "y" : "x") : null;
    // config.phoneWrap: a chart can ask for longer label lines (default 12 characters)
    if (categoryAxis && config.data && config.data.labels) config.data.labels = config.data.labels.map((l) => wrapLabel(l, config.phoneWrap || 12));
    Object.entries(o.scales || {}).forEach(([id, s]) => {
      const ticks = Object.assign({}, s.ticks, { maxRotation: 0, minRotation: 0 });
      if (id === categoryAxis && config.data.labels.length <= 8) ticks.autoSkip = false;
      if (ticks.font && ticks.font.size < 11) ticks.font = Object.assign({}, ticks.font, { size: 11 });
      o.scales[id] = Object.assign({}, s, { ticks });
      if (id === "y" && s.title) o.scales[id].title = Object.assign({}, s.title, { display: false });
    });
  }

  /** Destroys a previous chart on the same canvas and creates a new one that
      grows in once and then freezes (js/motion.js chartMotion). */
  function make(canvas, config) {
    const old = Chart.getChart(canvas);
    if (old) old.destroy();
    // fill the flex-sized .chart-box instead of keeping a ratio (and pushing text out)
    config.options = Object.assign({}, config.options, { responsive: true, maintainAspectRatio: false });
    if (narrow()) phoneOptions(config);
    if (window.DashMotion) window.DashMotion.chartMotion(config);
    return new Chart(canvas, config);
  }

  window.DashCharts = { C, ROLE, alpha, axis, bars, make, narrow, onNarrowChange, available: Boolean(window.Chart) };
})();
