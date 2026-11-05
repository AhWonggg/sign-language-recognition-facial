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
  const C = {
    maroon: v("--maroon"),
    dusty: v("--dusty-pink"),
    hot: v("--hot-pink"),
    mauve: v("--mauve"),
    outline: v("--outline"),
  };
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
    Chart.defaults.borderColor = "rgba(118, 66, 72, 0.15)";
    Chart.defaults.plugins.legend.labels.boxWidth = 14;
    Chart.defaults.plugins.legend.labels.boxHeight = 14;
    Chart.defaults.plugins.tooltip.backgroundColor = "#FFFFFF";
    Chart.defaults.plugins.tooltip.titleColor = C.maroon;
    Chart.defaults.plugins.tooltip.bodyColor = C.maroon;
    Chart.defaults.plugins.tooltip.borderColor = C.outline;
    Chart.defaults.plugins.tooltip.borderWidth = 2;
    Chart.defaults.plugins.tooltip.cornerRadius = 10;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.animation.duration = 400;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) Chart.defaults.animation = false;
  }

  /** Axis config with a title and unit. */
  function axis(title, extra) {
    return Object.assign({ title: { display: true, text: title, font: { weight: "bold" } }, grid: { color: "rgba(118,66,72,0.12)" } }, extra || {});
  }

  /** Bar dataset style: every bar outlined in maroon so pale fills read on white. */
  function bars(fill) {
    return { backgroundColor: fill, borderColor: C.maroon, borderWidth: 1.5, borderRadius: 6, borderSkipped: false };
  }

  /** Destroys a previous chart on the same canvas and creates a new one. */
  function make(canvas, config) {
    const old = Chart.getChart(canvas);
    if (old) old.destroy();
    return new Chart(canvas, config);
  }

  window.DashCharts = { C, ROLE, axis, bars, make, available: Boolean(window.Chart) };
})();
