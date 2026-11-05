/* Tab 3: Findings. Each window has one or more "views" (a chart or table);
   pill buttons switch between them. Every view has a plain-language
   "What this shows" caption and a "Key takeaway". Numbers come from
   js/data/findings-data.js. Charts are built the first time they are shown
   (Chart.js needs a visible canvas to size itself). */
(function () {
  "use strict";

  const F = window.FINDINGS;
  const DC = window.DashCharts;
  const { C, ROLE, axis, bars, make } = DC;

  const fmtInt = (n) => n.toLocaleString("en-US");
  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    Object.entries(props || {}).forEach(([k, v]) => (k === "class" ? (node.className = v) : node.setAttribute(k, v)));
    children.flat().forEach((c) => c != null && node.append(c instanceof Node ? c : String(c)));
    return node;
  }
  const fill = (text) => h("span", { class: "fill" }, text);
  const canvasBox = (label) => {
    const canvas = h("canvas", { role: "img", "aria-label": label });
    return { box: h("div", { class: "chart-box" }, canvas), canvas };
  };
  /** Legend that explains the highlight colours of a single-series bar chart. */
  const highlightLegend = (bestLabel, otherLabel) => ({
    display: true,
    labels: {
      generateLabels: () => [
        { text: bestLabel, fillStyle: ROLE.best, strokeStyle: C.maroon, lineWidth: 1.5 },
        { text: otherLabel, fillStyle: ROLE.muted, strokeStyle: C.maroon, lineWidth: 1.5 },
      ],
    },
    onClick: () => {},
  });
  const range = (n) => Array.from({ length: n }, (_, i) => i + 1);

  // =========================================================== Sub 1: compare
  const compareRows = F.compare;
  const measured = compareRows.filter((r) => r.acc != null);
  const best = measured.reduce((a, b) => (b.acc > a.acc ? b : a));
  const handOnly = compareRows.find((r) => r.name === "Hand");

  const compareViews = [
    {
      id: "table", label: "Table",
      caption: "how often the sign model names the right sign, depending on which body parts it looks at. Macro-F1 is accuracy averaged evenly over the ten signs; time is for one clip on a laptop CPU.",
      takeaway: `Hand + Facial scores highest (${best.acc}%), but only ${(best.acc - handOnly.acc).toFixed(1)} points above Hand alone. That gap is within run-to-run noise, so the app uses the simpler, faster hand-only model.`,
      render(view) {
        const table = h("table", { class: "table table--compare" },
          h("thead", {}, h("tr", {},
            h("th", { scope: "col" }, "Input"),
            h("th", { scope: "col", class: "num" }, "Accuracy %"),
            h("th", { scope: "col", class: "num" }, "Macro-F1 %"),
            h("th", { scope: "col", class: "num" }, "Time per clip (ms)")
          )),
          h("tbody", {}, compareRows.map((r) => {
            const cls = [r === best ? "is-best" : "", r.inApp ? "is-app" : ""].join(" ").trim();
            return h("tr", cls ? { class: cls } : {},
              h("td", {}, r.name),
              h("td", { class: "num" }, `${r.acc.toFixed(1)} ± ${r.sd.toFixed(1)}`),
              h("td", { class: "num" }, r.f1.toFixed(1)),
              h("td", { class: "num" }, r.ms == null ? "not measured" : fmtInt(r.ms))
            );
          }))
        );
        view.append(
          h("div", { class: "table-wrap" }, table),
          h("p", { class: "table-legend" }, "Pink row = highest accuracy · ★ = model used in the app · ± = spread over 5 training runs")
        );
      },
    },
    {
      id: "bar", label: "Bar Chart",
      caption: "test accuracy for each input, highest first. Random guessing among 10 signs would score 10%.",
      takeaway: "The hands carry the sign: every input that includes hands scores 85–91%, while the face alone (10%) is no better than guessing.",
      render(view) {
        const rows = [...measured].sort((a, b) => b.acc - a.acc);
        const { box, canvas } = canvasBox("Bar chart of test accuracy per input combination");
        view.append(box);
        return () => make(canvas, {
          type: "bar",
          data: {
            labels: rows.map((r) => r.name.split(" + ").map((s, i) => (i ? "+ " + s : s))),
            datasets: [{ label: "Accuracy", data: rows.map((r) => r.acc), ...bars(rows.map((r) => (r === best ? ROLE.best : ROLE.muted))) }],
          },
          options: {
            plugins: {
              legend: highlightLegend("Best result", "Other inputs"),
              tooltip: {
                callbacks: {
                  title: (items) => rows[items[0].dataIndex].name,
                  label: (c) => {
                    const r = rows[c.dataIndex];
                    return [` Accuracy: ${r.acc}% ± ${r.sd} (5 runs)`, ` Macro-F1: ${r.f1}%`, r.inApp ? " ★ used in the app" : ""].filter(Boolean);
                  },
                },
              },
            },
            scales: {
              y: axis("Test accuracy (%)", { min: 0, max: 100, ticks: { callback: (v) => v + "%" } }),
              x: axis("Input given to the sign model", { grid: { display: false }, ticks: { autoSkip: false, maxRotation: 0, font: { size: 10.5 } } }),
            },
          },
        });
      },
    },
  ];

  // ============================================================ Sub 2: device
  const D = F.device;
  const deviceViews = [
    {
      id: "line", label: "Line",
      caption: `total time spent training the same model (${D.model}) epoch by epoch, on a laptop CPU vs a cloud GPU. One epoch = one pass over all training clips.`,
      takeaway: `The GPU finished training in about ${Math.round(D.gpuCumulativeMinutes.at(-1))} minutes while the CPU needed about ${Math.round(D.cpuCumulativeMinutes.at(-1))}, with the same accuracy (${D.accuracy.cpu}% vs ${D.accuracy.gpu}%).`,
      render(view) {
        const { box, canvas } = canvasBox("Line chart of cumulative training time per epoch, CPU vs GPU");
        view.append(box);
        const n = Math.max(D.cpuCumulativeMinutes.length, D.gpuCumulativeMinutes.length);
        const line = (label, data, colour) => ({ label, data, borderColor: colour, backgroundColor: colour, borderWidth: 3, pointRadius: 0, pointHoverRadius: 5, tension: 0.15 });
        return () => make(canvas, {
          type: "line",
          data: { labels: range(n), datasets: [line("CPU (laptop)", D.cpuCumulativeMinutes, ROLE.cpu), line("GPU (NVIDIA L4)", D.gpuCumulativeMinutes, ROLE.gpu)] },
          options: {
            interaction: { mode: "index", intersect: false },
            plugins: {
              legend: { display: true },
              tooltip: { callbacks: { title: (i) => `After epoch ${i[0].label}`, label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(1)} min` } },
            },
            scales: {
              x: axis("Training epoch", { ticks: { maxTicksLimit: 12 } }),
              y: axis("Total training time (minutes)", { beginAtZero: true }),
            },
          },
        });
      },
    },
    {
      id: "stacked", label: "Stacked Bar",
      caption: "where the time goes in one epoch: learning from the training clips vs checking the validation clips.",
      takeaway: `Almost all the time is the learning step; the GPU cuts one epoch from about ${Math.round(D.perEpoch.cpu.train + D.perEpoch.cpu.val)} s to ${Math.round(D.perEpoch.gpu.train + D.perEpoch.gpu.val)} s, and across models the speed-up was ${Math.min(...Object.values(D.speedupPerEpoch))}× to ${Math.max(...Object.values(D.speedupPerEpoch))}×.`,
      render(view) {
        const { box, canvas } = canvasBox("Stacked bar chart of seconds per epoch, CPU vs GPU, split into training and validation");
        const speed = Object.entries(D.speedupPerEpoch).map(([m, x]) => `${m} ${x}×`).join(" · ");
        view.append(box, h("p", { class: "view__extra" }, `GPU speed-up per epoch (5-run mean): ${speed}`), h("p", { class: "view__extra" }, fill(D.stageFill)));
        return () => make(canvas, {
          type: "bar",
          data: {
            labels: ["CPU (laptop)", "GPU (NVIDIA L4)"],
            datasets: [
              { label: "Training", data: [D.perEpoch.cpu.train, D.perEpoch.gpu.train], ...bars(C.dusty) },
              { label: "Validation", data: [D.perEpoch.cpu.val, D.perEpoch.gpu.val], ...bars(C.hot) },
            ],
          },
          options: {
            plugins: {
              legend: { display: true },
              tooltip: {
                mode: "index",
                callbacks: {
                  label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(2)} s`,
                  footer: (items) => `Total: ${items.reduce((s, i) => s + i.parsed.y, 0).toFixed(2)} s per epoch`,
                },
              },
            },
            scales: {
              x: axis("Device", { stacked: true, grid: { display: false } }),
              y: axis("Seconds per epoch (s)", { stacked: true, beginAtZero: true }),
            },
          },
        });
      },
    },
  ];

  // ============================================================== Sub 3: flow
  const FLOW_SVG = `
<svg viewBox="0 0 600 430" role="img" aria-labelledby="flow-title flow-desc">
  <title id="flow-title">How the model works</title>
  <desc id="flow-desc">Video input, then frame decoding with OpenCV, then landmark extraction with MediaPipe. Hand points go to the Transformer sign model; a face crop goes to the ResNet-18 facial expression model trained on FER-2013. Both feed the result: sign plus expression.</desc>
  <defs>
    <marker id="flow-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 10 5 0 10z" style="fill: var(--maroon)"/>
    </marker>
  </defs>
  ${box(8, 20, 176, 96, "var(--dusty-pink)", false, ["Video input", "webcam / upload", "you sign one word", "on camera"])}
  ${box(212, 20, 176, 96, "var(--dusty-pink)", false, ["Frame decoding", "OpenCV", "splits the video", "into still frames"])}
  ${box(416, 20, 176, 96, "var(--mauve)", false, ["Landmarks", "MediaPipe hand+face", "finds the points on", "your hands and face"])}
  <path class="edge" d="M184 68H210" marker-end="url(#flow-arrow)"/>
  <path class="edge" d="M388 68H414" marker-end="url(#flow-arrow)"/>
  <path class="edge" d="M504 116V140H160V166" marker-end="url(#flow-arrow)"/>
  <path class="edge" d="M504 140V166" marker-end="url(#flow-arrow)"/>
  <text class="edge-label" x="200" y="134">hand points</text>
  <text class="edge-label" x="512" y="158">face crop</text>
  ${box(30, 168, 260, 112, "var(--maroon)", true, ["Sign model", "Transformer · 10 signs", "reads the hand points", "and picks the sign", "(needs a 55% score)"])}
  ${box(330, 168, 260, 112, "var(--hot-pink)", false, ["Facial expression", "ResNet-18 · FER-2013", "reads the face crop and", "picks 1 of 5 expressions", "(runs after the sign)"])}
  <path class="edge" d="M160 280V304H262V328" marker-end="url(#flow-arrow)"/>
  <path class="edge" d="M460 280V304H338V328" marker-end="url(#flow-arrow)"/>
  ${box(170, 330, 260, 88, "var(--bg-card)", false, ["Result", "sign + expression", "e.g. GO · Happy", "score too low: Try again"])}
</svg>`;

  function box(x, y, w, hgt, fillColour, dark, lines) {
    const [title, tech, ...plain] = lines;
    const cx = x + w / 2;
    const tspans = plain.map((t, i) => `<tspan x="${cx}" dy="${i ? 14 : 0}">${t}</tspan>`).join("");
    return `<g class="box${dark ? " box--dark" : ""}">
      <rect x="${x}" y="${y}" width="${w}" height="${hgt}" rx="14" style="fill:${fillColour}"/>
      <text class="t" x="${cx}" y="${y + 22}" text-anchor="middle">${title}</text>
      <text class="s" x="${cx}" y="${y + 39}" text-anchor="middle" font-style="italic">${tech}</text>
      <text class="s" x="${cx}" y="${y + 58}" text-anchor="middle">${tspans}</text>
    </g>`;
  }

  const flowViews = [
    {
      id: "flow", label: "Flow Chart",
      caption: "what happens to your video, step by step, from recording to the answer. Each box shows the technical name, the tool used, and what it does in plain words.",
      takeaway: "Two separate models work side by side: one reads your hands for the sign, the other reads your face for the expression, and the sign model never sees the face.",
      render(view) {
        view.append(
          h("div", { class: "flow" }),
          h("p", { class: "view__extra" },
            "Body pose (MediaPipe Pose) was tested in the research (see Model Comparison) but is not used by the app. Expressions: angry, happy, neutral, sad, surprise. The expression model was trained on photos of non-signers and has not been validated on signing.")
        );
        view.querySelector(".flow").innerHTML = FLOW_SVG; // static markup, no user data
      },
    },
  ];

  // ============================================================== Sub 4: arch
  const A = F.arch;
  const archViews = [
    {
      id: "line", label: "Line",
      caption: "how often each model is right on clips held back for checking (validation), as training goes on. One training run each.",
      takeaway: "The Transformer passes 90% within about 15 epochs; the CNN never gets past 50%.",
      render(view) {
        const { box, canvas } = canvasBox("Line chart of validation accuracy per epoch, Transformer vs CNN");
        view.append(box);
        const n = Math.max(A.transformerValAcc.length, A.cnnValAcc.length);
        const line = (label, data, colour) => ({ label, data, borderColor: colour, backgroundColor: colour, borderWidth: 3, pointRadius: 0, pointHoverRadius: 5, tension: 0.2 });
        return () => make(canvas, {
          type: "line",
          data: { labels: range(n), datasets: [line("Transformer (hand points)", A.transformerValAcc, ROLE.transformer), line("CNN (video pixels)", A.cnnValAcc, ROLE.cnn)] },
          options: {
            interaction: { mode: "index", intersect: false },
            plugins: {
              legend: { display: true },
              tooltip: { callbacks: { title: (i) => `Epoch ${i[0].label}`, label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(1)}%` } },
            },
            scales: {
              x: axis("Training epoch", { ticks: { maxTicksLimit: 12 } }),
              y: axis("Validation accuracy (%)", { min: 0, max: 100, ticks: { callback: (v) => v + "%" } }),
            },
          },
        });
      },
    },
    {
      id: "stacked", label: "Stacked Bar",
      caption: "how long each model takes to handle one clip on a laptop CPU, split by step. 'Preparing input' means finding hand points (Transformer) or shrinking the video frames (CNN).",
      takeaway: (() => {
        const tot = (r) => r.decode + r.features + r.model;
        const t = tot(A.latency[0]), c = tot(A.latency[2]);
        return `The CNN is about ${(t / c).toFixed(0)}× faster (${(c / 1000).toFixed(2)} s vs ${(t / 1000).toFixed(1)} s per clip) because finding hand points is the slow step, but it is far less accurate.`;
      })(),
      render(view) {
        const { box, canvas } = canvasBox("Stacked bar chart of processing time per clip by stage for each model");
        view.append(box, h("p", { class: "view__extra" }, "* The app also runs the face detector, for the facial-expression step."));
        return () => make(canvas, {
          type: "bar",
          data: {
            labels: A.latency.map((r) => r.name),
            datasets: [
              { label: "Video decoding", data: A.latency.map((r) => r.decode), ...bars(ROLE.stageDecode) },
              { label: "Preparing input", data: A.latency.map((r) => r.features), ...bars(ROLE.stageFeatures) },
              { label: "Model", data: A.latency.map((r) => r.model), ...bars(ROLE.stageModel) },
            ],
          },
          options: {
            indexAxis: "y",
            plugins: {
              legend: { display: true },
              tooltip: {
                mode: "index",
                callbacks: {
                  label: (c) => ` ${c.dataset.label}: ${fmtInt(c.parsed.x)} ms`,
                  footer: (items) => `Total: ${fmtInt(items.reduce((s, i) => s + i.parsed.x, 0))} ms per clip`,
                },
              },
            },
            scales: {
              x: axis("Time per clip (milliseconds)", { stacked: true, beginAtZero: true }),
              y: { stacked: true, grid: { display: false }, ticks: { font: { size: 11 } } },
            },
          },
        });
      },
    },
    {
      id: "bar", label: "Bar",
      caption: "final test scores, averaged over 5 training runs. Top-5 = the right sign is among the model's 5 best guesses; Macro-F1 = accuracy averaged evenly over the ten signs.",
      takeaway: `The Transformer is more than twice as accurate (${A.metrics.transformer[0]}% vs ${A.metrics.cnn[0]}%) while being about ${Math.round(A.size.cnn.params / A.size.transformer.params)}× smaller.`,
      render(view) {
        const { box, canvas } = canvasBox("Grouped bar chart of final test metrics, Transformer vs CNN");
        view.append(box, h("p", { class: "view__extra" },
          `Model size: Transformer ${fmtInt(A.size.transformer.params)} parameters (${A.size.transformer.mb} MB) · CNN ${fmtInt(A.size.cnn.params)} parameters (${A.size.cnn.mb} MB)`));
        return () => make(canvas, {
          type: "bar",
          data: {
            labels: A.metrics.labels,
            datasets: [
              { label: "Transformer (hand points)", data: A.metrics.transformer, ...bars(ROLE.transformer) },
              { label: "CNN (video pixels)", data: A.metrics.cnn, ...bars(ROLE.cnn) },
            ],
          },
          options: {
            plugins: { legend: { display: true }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(1)}%` } } },
            scales: {
              y: axis("Score on the test set (%)", { min: 0, max: 100, ticks: { callback: (v) => v + "%" } }),
              x: axis("Metric", { grid: { display: false } }),
            },
          },
        });
      },
    },
  ];

  // ======================================================== window plumbing
  function mountWindow(key, views) {
    const body = document.querySelector(`[data-findings="${key}"] .window__body`);
    const title = document.querySelector(`[data-findings="${key}"] .window__title`).textContent;
    let pills = null;
    if (views.length > 1) {
      pills = h("div", { class: "pills", role: "group", "aria-label": `${title}: choose a chart` },
        views.map((v, i) => h("button", { type: "button", class: "pill", "aria-pressed": String(i === 0), "data-view": v.id }, v.label)));
      body.append(pills);
    }
    const caption = h("p", { class: "caption" });
    const holder = h("div");
    const takeaway = h("p", { class: "takeaway" });
    body.append(caption, holder, takeaway);

    function show(v) {
      caption.replaceChildren(h("b", {}, "What this shows: "), v.caption);
      takeaway.replaceChildren(h("b", {}, "Key takeaway: "), v.takeaway);
      const view = h("div", { class: "view" });
      holder.replaceChildren(view);
      const draw = v.render(view);
      if (typeof draw === "function" && DC.available) draw();
      else if (typeof draw === "function") view.prepend(h("p", { class: "fill" }, "Chart.js failed to load (vendor/chart.umd.min.js)."));
    }
    if (pills) {
      pills.addEventListener("click", (e) => {
        const b = e.target.closest(".pill");
        if (!b || b.getAttribute("aria-pressed") === "true") return;
        pills.querySelectorAll(".pill").forEach((p) => p.setAttribute("aria-pressed", String(p === b)));
        show(views.find((v) => v.id === b.dataset.view));
      });
    }
    show(views[0]);
  }

  let mounted = false;
  window.DashFindings = {
    onShow() {
      if (mounted) return;
      mounted = true;
      mountWindow("compare", compareViews);
      mountWindow("flow", flowViews);
      mountWindow("device", deviceViews);
      mountWindow("arch", archViews);
    },
  };
})();
