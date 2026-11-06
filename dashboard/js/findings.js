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
  const canvasBox = (label, extraClass) => {
    const canvas = h("canvas", { role: "img", "aria-label": label });
    return { box: h("div", { class: extraClass ? `chart-box ${extraClass}` : "chart-box" }, canvas), canvas };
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
        window.DashMotion.rowsIn(table); // rows fade in one by one
      },
    },
    {
      id: "bar", label: "Bar Chart",
      caption: "test accuracy for each input, highest first. Random guessing among 10 signs would score 10%.",
      takeaway: "The hands carry the sign: every input that includes hands scores 85–91%, while the face alone (10%) is no better than guessing.",
      render(view) {
        const rows = [...measured].sort((a, b) => b.acc - a.acc);
        // phones: horizontal bars, so the five long input names sit beside their bars
        const flat = DC.narrow();
        const { box, canvas } = canvasBox("Bar chart of test accuracy per input combination", flat ? "chart-box--rows" : "");
        view.append(box);
        const accAxis = axis("Test accuracy (%)", { min: 0, max: 100, ticks: { callback: (v) => v + "%" } });
        const inputAxis = axis("Input given to the sign model", { grid: { display: false }, ticks: { autoSkip: false, maxRotation: 0, font: { size: 10.5 } } });
        return () => make(canvas, {
          type: "bar",
          phoneWrap: 14, // "Hand + Facial" on one line, the longest name on two
          dashPop: { datasetIndex: 0, index: 0 }, // best bar (sorted first) pops at the end
          data: {
            labels: rows.map((r) => r.name.split(" + ").map((s, i) => (i ? "+ " + s : s))),
            datasets: [{ label: "Accuracy", data: rows.map((r) => r.acc), ...bars(rows.map((r) => (r === best ? ROLE.best : ROLE.muted))) }],
          },
          options: {
            indexAxis: flat ? "y" : "x",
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
            scales: flat ? { x: accAxis, y: inputAxis } : { y: accAxis, x: inputAxis },
          },
        });
      },
    },
  ];

  // ============================================================ Sub 2: device
  const D = F.device;
  const I = D.inference;
  const sec = (ms) => (ms / 1000).toFixed(2);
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
              x: axis("Epoch", { ticks: { maxTicksLimit: 12 } }),
              y: axis("Time (min)", { beginAtZero: true, ticks: { callback: (v) => (DC.narrow() ? `${v} min` : v) } }), // phones hide the title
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
        view.append(box, h("p", { class: "view__extra" }, `GPU speed-up per epoch (5-run mean): ${speed}`));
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
              y: axis("Sec / epoch", { stacked: true, beginAtZero: true }),
            },
          },
        });
      },
    },
    {
      id: "inference", label: "Inference",
      caption: `time the website needs to read one clip (sign + facial expression), split by step. "GPU: models" = only the two neural networks on the GPU; "GPU: all" = finding the hand and face points (MediaPipe) on the GPU too. Same ${I.clips} clips each time.`,
      takeaway: `Moving only the neural networks to the GPU barely helps (${sec(I.endToEnd[1])} s → ${sec(I.endToEnd[2])} s), because finding hand and face points is the slow step. Running MediaPipe on the GPU as well about halves the time (${sec(I.endToEnd[3])} s, ${I.speedupVsCloudCpu[3].toFixed(1)}× faster).`,
      render(view) {
        const { box, canvas } = canvasBox("Stacked bar chart of website processing time per clip by stage, laptop CPU, cloud CPU and two cloud GPU set-ups", "chart-box--rows");
        const S = I.stages;
        view.append(box,
          h("p", { class: "view__extra" },
            `Expression model alone: ${Math.round(I.expressionModelOnly[1])} → ${Math.round(I.expressionModelOnly[3])} ms on the GPU · ` +
            `sign model only: ${sec(I.signOnly.cloudCpu)} → ${sec(I.signOnly.gpuAll)} s (${I.signOnly.speedup.toFixed(1)}×). ` +
            "Cloud = 4-core AMD EPYC + NVIDIA L4; laptop = 16-thread AMD. GPU MediaPipe was timed only, its predictions were not compared."));
        return () => make(canvas, {
          type: "bar",
          dashPop: { datasetIndex: 1, index: 3 }, // the halved landmark step pops at the end
          data: {
            labels: I.short,
            datasets: [
              { label: "Decoding", data: S.decode, ...bars(ROLE.stageDecode) },
              { label: "Hand + face points", data: S.landmarks, ...bars(ROLE.stageFeatures) },
              { label: "Sign model", data: S.sign, ...bars(ROLE.stageModel) },
              { label: "Expression", data: S.expression, ...bars(ROLE.stageFacial) },
            ],
          },
          options: {
            indexAxis: "y",
            plugins: {
              legend: { display: true },
              tooltip: {
                mode: "index",
                callbacks: {
                  title: (items) => I.configs[items[0].dataIndex],
                  label: (c) => ` ${c.dataset.label}: ${c.parsed.x < 10 ? c.parsed.x.toFixed(1) : fmtInt(Math.round(c.parsed.x))} ms`,
                  footer: (items) => {
                    const i = items[0].dataIndex, x = I.speedupVsCloudCpu[i];
                    return `Total: ${fmtInt(I.endToEnd[i])} ms per clip` + (x && i > 1 ? ` (${x.toFixed(2)}× vs cloud CPU)` : "");
                  },
                },
              },
            },
            scales: {
              x: axis("Time per clip (ms)", { stacked: true, beginAtZero: true }),
              y: { stacked: true, grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } },
            },
          },
        });
      },
    },
  ];

  // ============================================================== Sub 3: flow
  const FLOW_SVG = `
<svg viewBox="0 0 600 430" role="group" aria-labelledby="flow-title flow-desc">
  <title id="flow-title">How the model works</title>
  <desc id="flow-desc">Video input, then frame decoding with OpenCV, then landmark extraction with MediaPipe. Hand points go to the Transformer sign model; a face crop goes to the ResNet-18 facial expression model trained on FER-2013. Both feed the result: sign plus expression.</desc>
  <defs>
    <marker id="flow-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 10 5 0 10z" style="fill: var(--burnt-rose)"/>
    </marker>
  </defs>
  ${box(0, 8, 20, 176, 96, "var(--almond-silk)", false, ["Video input", "webcam / upload", "you sign one word", "on camera"])}
  ${edge(1, "M184 68H210")}
  ${box(2, 212, 20, 176, 96, "var(--almond-silk)", false, ["Frame decoding", "OpenCV", "splits the video", "into still frames"])}
  ${edge(3, "M388 68H414")}
  ${box(4, 416, 20, 176, 96, "var(--pink-mist)", false, ["Landmarks", "MediaPipe hand+face", "finds the points on", "your hands and face"])}
  ${edge(5, "M504 116V140H160V166")}
  ${edge(5, "M504 140V166")}
  <text class="edge-label" data-seq="5" x="200" y="134">hand points</text>
  <text class="edge-label" data-seq="5" x="512" y="158">face crop</text>
  ${box(7, 30, 168, 260, 112, "var(--burnt-rose)", true, ["Sign model", "Transformer · 10 signs", "reads the hand points", "and picks the sign", "(needs a 55% score)"])}
  ${box(7, 330, 168, 260, 112, "var(--baby-pink)", false, ["Facial expression", "ResNet-18 · FER-2013", "reads the face crop and", "picks 1 of 5 expressions", "(runs after the sign)"])}
  ${edge(9, "M160 280V304H262V328")}
  ${edge(9, "M460 280V304H338V328")}
  ${box(11, 170, 330, 260, 88, "var(--eggshell)", false, ["Result", "sign + expression", "e.g. GO · Happy", "score too low: Try again"])}
</svg>`;

  /** data-seq = order of appearance (js/motion.js flowIn): box, arrow, box, ... */
  function edge(seq, d) {
    return `<path class="edge" data-seq="${seq}" pathLength="1" d="${d}" marker-end="url(#flow-arrow)"/>`;
  }

  function box(seq, x, y, w, hgt, fillColour, dark, lines) {
    const [title, tech, ...plain] = lines;
    const cx = x + w / 2;
    const tspans = plain.map((t, i) => `<tspan x="${cx}" dy="${i ? 14 : 0}">${t}</tspan>`).join("");
    // tabindex + data-x/y/w/h: keyboard focus and geometry for the hover zoom (flowZoom)
    return `<g class="box${dark ? " box--dark" : ""}" data-seq="${seq}" tabindex="0" role="img"
       aria-label="${title}: ${tech}. ${plain.join(" ")}" data-x="${x}" data-y="${y}" data-w="${w}" data-h="${hgt}">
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
        const flow = view.querySelector(".flow");
        flow.innerHTML = FLOW_SVG; // static markup, no user data
        window.DashMotion.flowIn(flow); // boxes pop in, arrows draw, in flow order
        flowZoom(flow);
      },
    },
  ];

  /* Hover / keyboard focus / tap on a flow box -> that box grows ~2x so its
     text is readable. SVG has no z-index, so instead of scaling the box in
     place, a copy is drawn in an HTML layer (.flow__lens) exactly over it and
     scaled with transform only; the chart itself never moves or reflows, and
     the original keeps its focus and tab order. The copy is scaled from the
     side that keeps it inside the window body (the window clips overflow). */
  function flowZoom(flow) {
    const svg = flow.querySelector("svg");
    const VB = svg.viewBox.baseVal;
    const PAD = 4;        // svg units around the box: room for the border
    const SCALE = () => (DC.narrow() ? 3.6 : 2); // phones: the drawing is small, so zoom further (still kept inside the window)
    const EDGE = 6;       // px kept free at the window edges
    const body = flow.closest(".window__body");
    const reduced = () => window.DashMotion && window.DashMotion.reduced();
    let current = null, source = null, lens = null, lastPointer = "mouse";

    /** Where one box sits, in px relative to .flow (svg uses xMidYMid meet). */
    function geometry(g) {
      const r = svg.getBoundingClientRect(), f = flow.getBoundingClientRect();
      const k = Math.min(r.width / VB.width, r.height / VB.height);
      const ox = r.left - f.left + (r.width - VB.width * k) / 2;
      const oy = r.top - f.top + (r.height - VB.height * k) / 2;
      const x = +g.dataset.x - PAD, y = +g.dataset.y - PAD, w = +g.dataset.w + 2 * PAD, hh = +g.dataset.h + 2 * PAD;
      return { x, y, w, h: hh, left: ox + (x - VB.x) * k, top: oy + (y - VB.y) * k, width: w * k, height: hh * k, f };
    }
    /** Origin (px from the box's start) so start..start+size*s stays in lo..hi. */
    function origin(start, size, s, lo, hi) {
      const grown = size * s;
      if (grown <= size) return size / 2;
      const want = Math.max(lo, Math.min(start - (grown - size) / 2, hi - grown));
      return Math.max(0, Math.min(1, (start - want) / (grown - size))) * size;
    }

    function open(g, how) {
      if (flow.classList.contains("is-pending")) return; // not drawn yet
      if (current === g) { if (how !== "hover") source = how; return; }
      close();
      current = g;
      source = how;
      const geo = geometry(g);
      const b = body.getBoundingClientRect();
      const lo = { x: b.left - geo.f.left + body.clientLeft + EDGE, y: b.top - geo.f.top + body.clientTop + EDGE };
      const hi = { x: lo.x + body.clientWidth - 2 * EDGE, y: lo.y + body.clientHeight - 2 * EDGE };
      const s = Math.max(1, Math.min(SCALE(), (hi.x - lo.x) / geo.width, (hi.y - lo.y) / geo.height));

      const copy = g.cloneNode(true);
      ["tabindex", "role", "aria-label", "data-seq", "style"].forEach((a) => copy.removeAttribute(a));
      copy.setAttribute("class", "box box--zoom");
      copy.querySelector("rect").removeAttribute("style"); // white fill + burnt-rose border (css)
      const NS = "http://www.w3.org/2000/svg";
      const inner = document.createElementNS(NS, "svg");
      inner.setAttribute("viewBox", `${geo.x} ${geo.y} ${geo.w} ${geo.h}`);
      inner.setAttribute("aria-hidden", "true");
      inner.append(copy);

      lens = h("div", { class: "flow__lens", "aria-hidden": "true" });
      Object.assign(lens.style, {
        left: `${geo.left}px`, top: `${geo.top}px`, width: `${geo.width}px`, height: `${geo.height}px`,
        transformOrigin: `${origin(geo.left, geo.width, s, lo.x, hi.x)}px ${origin(geo.top, geo.height, s, lo.y, hi.y)}px`,
      });
      lens.style.setProperty("--zoom", s.toFixed(3));
      lens.append(inner);
      flow.append(lens);
      flow.classList.add("is-zooming");
      void lens.offsetWidth; // commit scale(1) so the grow transitions
      lens.classList.add("is-open");
    }

    function close() {
      if (!lens) return;
      const old = lens;
      lens = current = source = null;
      flow.classList.remove("is-zooming");
      if (reduced()) { old.remove(); return; }
      old.classList.remove("is-open"); // shrinks back, then goes
      old.addEventListener("transitionend", () => old.remove(), { once: true });
      setTimeout(() => old.remove(), 400);
    }

    flow.addEventListener("pointerdown", (e) => { lastPointer = e.pointerType; }, true);
    svg.querySelectorAll(".box").forEach((g) => {
      g.addEventListener("pointerenter", (e) => { if (e.pointerType !== "touch") open(g, "hover"); });
      g.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch" && current === g && source === "hover") close(); });
      g.addEventListener("focus", () => { if (g.matches(":focus-visible")) open(g, "focus"); });
      g.addEventListener("blur", () => { if (current === g && source === "focus") close(); });
      g.addEventListener("click", () => {
        if (lastPointer !== "touch") return;
        if (current === g) close(); else open(g, "tap"); // tap to zoom, tap again to close
      });
    });
    document.addEventListener("pointerdown", (e) => { // tap elsewhere closes
      if (source === "tap" && !(e.target.closest && e.target.closest(".flow .box"))) close();
    });
    flow.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
    window.addEventListener("resize", () => { if (lens) { lens.remove(); lens = current = source = null; flow.classList.remove("is-zooming"); } });
  }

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
              x: axis("Epoch", { ticks: { maxTicksLimit: 12 } }),
              y: axis("Val. accuracy (%)",{ min: 0, max: 100, ticks: { callback: (v) => v + "%" } }),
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
          dashPop: { datasetIndex: 0, index: 0 }, // Transformer top-1 pops at the end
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
              y: axis("Test score (%)", { min: 0, max: 100, ticks: { callback: (v) => v + "%" } }),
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
    const holder = h("div", { class: "view-holder" });
    const takeaway = h("p", { class: "takeaway" });
    body.append(caption, holder, takeaway);

    function show(v) {
      caption.replaceChildren(h("b", {}, "What this shows: "), v.caption);
      takeaway.replaceChildren(h("b", {}, "Key takeaway: "), v.takeaway);
      const view = h("div", { class: "view" });
      holder.replaceChildren(view);
      const draw = v.render(view);
      // charts grow in once, when first on screen (or when their pill is clicked)
      if (typeof draw === "function" && DC.available) window.DashMotion.whenVisible(view, draw);
      else if (typeof draw === "function") view.prepend(h("p", { class: "fill" }, "Chart.js failed to load (vendor/chart.umd.min.js)."));
    }
    let shown = views[0];
    if (pills) {
      pills.addEventListener("click", (e) => {
        const b = e.target.closest(".pill");
        if (!b || b.getAttribute("aria-pressed") === "true") return;
        pills.querySelectorAll(".pill").forEach((p) => p.setAttribute("aria-pressed", String(p === b)));
        shown = views.find((v) => v.id === b.dataset.view);
        show(shown);
      });
    }
    show(shown);
    DC.onNarrowChange(() => show(shown)); // phone <-> wider (e.g. rotating): rebuild for the new width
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
