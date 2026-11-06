/* Tab 2: Test Yourself. Webcam recording (MediaRecorder) or file upload ->
   DashboardAPI.predictVideo -> Result box + Sign Prediction / Processing
   Time / History folder tabs. */
(function () {
  "use strict";

  const $ = (s) => document.querySelector(s);
  const API = window.DashboardAPI;
  const DC = window.DashCharts;
  const M = window.DashMotion;

  const ALLOWED = [".mp4", ".mov", ".avi", ".mkv", ".webm"];
  const MAX_RECORD_MS = 8000;
  const HISTORY_KEY = "asl-dashboard-history";
  const HISTORY_MAX = 50;

  const el = {
    backend: $("#backend-status"),
    preview: $("#cam-preview"), camStatus: $("#cam-status"),
    camStart: $("#cam-start"), camRecord: $("#cam-record"), camStop: $("#cam-stop"), camPredict: $("#cam-predict"),
    input: $("#upload-input"), choose: $("#upload-choose"), uploadStatus: $("#upload-status"), uploadPredict: $("#upload-predict"),
    result: $("#result"), resultText: $("#result-text"), resultReason: $("#result-reason"),
    folder: $("#folder"), signDetails: $("#sign-details"),
    timeCanvas: $("#time-chart"), timeEmpty: $("#time-empty"),
    historyBody: $("#history-body"), historyEmpty: $("#history-empty"), historyTable: $("#history-table"), historyClear: $("#history-clear"),
  };

  const pct = (x, digits = 1) => (x == null ? "n/a" : `${(x * 100).toFixed(digits)}%`);
  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    Object.entries(props || {}).forEach(([k, v]) => {
      if (k === "class") node.className = v; else if (k === "style") node.style.cssText = v; else node.setAttribute(k, v);
    });
    children.flat().forEach((c) => c != null && node.append(c instanceof Node ? c : String(c)));
    return node;
  }

  // ---- backend status ---------------------------------------------------------
  let modelReady = true;
  async function checkHealth() {
    const s = await API.health();
    el.backend.classList.toggle("is-error", !s.ok || !s.modelLoaded);
    if (!s.ok) {
      modelReady = false;
      el.backend.textContent = "Prediction server not reachable. Start it with `python app.py`, then open http://127.0.0.1:5000/dashboard/";
    } else if (!s.modelLoaded) {
      modelReady = false;
      el.backend.textContent = `Sign model not loaded: ${s.error || "unknown error"}`;
    } else {
      modelReady = true;
      // e.g. "FER-2013 resnet18 (seed 44)" -> "FER-2013 ResNet18 (seed 44)"
      const fer = s.expressionModel ? s.expressionModel.replace(/resnet(\d+)/i, "ResNet$1") : "off";
      el.backend.textContent = `Facial expression model: ${fer}`;
    }
    refreshButtons();
  }

  // ---- busy state + buttons -------------------------------------------------------
  let busy = false;
  let stream = null, recorder = null, chunks = [], recording = null, stopTimer = null;
  let chosenFile = null;
  const canRecord = Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);

  function refreshButtons() {
    const isRecording = recorder && recorder.state === "recording";
    el.camStart.disabled = !canRecord || Boolean(stream) || busy;
    el.camRecord.disabled = !stream || isRecording || busy;
    el.camStop.disabled = !isRecording;
    el.camPredict.disabled = !recording || isRecording || busy || !modelReady;
    el.choose.disabled = busy;
    el.uploadPredict.disabled = !chosenFile || busy || !modelReady;
  }

  // ---- webcam ------------------------------------------------------------------
  const camWindow = el.preview.closest(".window");
  const camSay = (msg) => { el.camStatus.textContent = msg; el.camStatus.title = msg; }; // title: full text if the one line is cut

  /* Size the preview from the real frame shape (live stream and recorded
     playback alike), so the whole image shows with no bars (css .cam__video). */
  function fitPreview() {
    const w = el.preview.videoWidth, h = el.preview.videoHeight;
    if (w && h) el.preview.style.setProperty("--cam-ar", (w / h).toFixed(4));
  }
  el.preview.addEventListener("loadedmetadata", fitPreview);
  el.preview.addEventListener("resize", fitPreview); // camera switches resolution / orientation

  function showLive() {
    el.preview.removeAttribute("src");
    el.preview.controls = false;
    el.preview.srcObject = stream;
    el.preview.play().catch(() => {});
  }

  el.camStart.addEventListener("click", async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      showLive();
      camSay("Camera on. Press Record, sign one word, then press Stop.");
    } catch (err) {
      stream = null;
      camSay(`Could not open the camera (${err.name}). Check browser permissions, or upload a file instead.`);
    }
    refreshButtons();
  });

  el.camRecord.addEventListener("click", () => {
    chunks = [];
    recording = null;
    if (!el.preview.srcObject) showLive();
    const type = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((t) => MediaRecorder.isTypeSupported(t)) || "";
    recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
    recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      clearTimeout(stopTimer);
      camWindow.classList.remove("is-recording");
      const blob = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
      recording = blob.size ? blob : null;
      if (recording) {
        el.preview.srcObject = null;
        el.preview.src = URL.createObjectURL(blob);
        el.preview.controls = true;
        camSay("Recording ready. Review it, then press Predict recording.");
      } else {
        camSay("Nothing was recorded. Try again.");
      }
      refreshButtons();
    };
    recorder.start();
    camWindow.classList.add("is-recording"); // title-bar circle pulses fast (css/motion.css)
    camSay("Recording… (stops by itself after 8 seconds)");
    stopTimer = setTimeout(() => recorder.state === "recording" && recorder.stop(), MAX_RECORD_MS);
    refreshButtons();
  });

  el.camStop.addEventListener("click", () => { if (recorder && recorder.state === "recording") recorder.stop(); });

  el.camPredict.addEventListener("click", () => {
    if (!recording) return;
    const ext = recording.type.includes("mp4") ? ".mp4" : ".webm";
    const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "");
    runPrediction(recording, `webcam_${stamp}${ext}`);
  });

  function stopCamera() {
    if (recorder && recorder.state === "recording") recorder.stop();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    if (el.preview.srcObject) { el.preview.srcObject = null; camSay("Camera off. Press Start camera to record again."); }
    refreshButtons();
  }

  /** Webcam window X: camera fully off. Stops any recording (and discards
      it), stops every track, clears the preview; only Start camera stays on. */
  const CAM_DEFAULT_HINT = el.camStatus.textContent;
  function cameraOff() {
    clearTimeout(stopTimer);
    if (recorder && recorder.state === "recording") {
      recorder.onstop = null;          // discard: do not turn it into a playback
      recorder.ondataavailable = null;
      recorder.stop();
    }
    recorder = null;
    chunks = [];
    recording = null;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    camWindow.classList.remove("is-recording");
    el.preview.pause();
    el.preview.srcObject = null;
    el.preview.removeAttribute("src");
    el.preview.controls = false;
    el.preview.load(); // blank frame
    camSay(CAM_DEFAULT_HINT);
    refreshButtons();
  }
  document.getElementById("cam-off").addEventListener("click", cameraOff);

  if (!canRecord) camSay("This browser cannot record video here. Use the upload option instead.");

  // ---- upload ------------------------------------------------------------------
  el.choose.addEventListener("click", () => el.input.click());
  el.input.addEventListener("change", () => {
    const f = el.input.files && el.input.files[0];
    if (!f) return;
    const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED.includes(ext)) {
      chosenFile = null;
      el.uploadStatus.textContent = `${f.name} is not a supported video type`;
      el.input.value = "";
    } else {
      chosenFile = f;
      el.uploadStatus.textContent = `${f.name} chosen`;
    }
    refreshButtons();
  });
  el.uploadPredict.addEventListener("click", () => { if (chosenFile) runPrediction(chosenFile, chosenFile.name); });

  // ---- prediction ------------------------------------------------------------------
  function setResult(state, text, reason) {
    el.result.dataset.state = state;
    el.result.setAttribute("aria-busy", String(state === "loading"));
    el.resultText.textContent = text;
    el.resultReason.textContent = reason || "";
    // success: box pops and the text fades in; failure: small side-to-side shake
    if (state === "success") {
      M.pop(el.result, 1.05);
      if (!M.reduced()) el.resultText.animate([{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 420, easing: M.ease() });
    } else if (state === "error") {
      M.shake(el.result);
    }
  }

  async function runPrediction(file, name) {
    busy = true;
    refreshButtons();
    setResult("loading", "Interpreting", "Decoding frames, finding hand and face points, predicting. This takes a few seconds.");
    try {
      const r = await API.predictVideo(file, name);
      render(r);
    } catch (err) {
      setResult("error", "Try Again Recording or Upload!", err.message);
    } finally {
      busy = false;
      refreshButtons();
    }
  }

  function render(r) {
    // The backend can still accept a sign when no hand was found in any frame
    // (it only adds a warning); the dashboard treats that as a failure.
    const noHand = r.handRate === 0;
    if (noHand) {
      setResult("error", "Try Again Recording or Upload!",
        `No hand was detected in any frame, so the sign cannot be trusted (the model's top guess was ${r.topLabel}). Keep both hands in view and try again.`);
    } else if (r.accepted) {
      setResult("success", `Interpretation: ${r.sign.toUpperCase()} · Facial Expression: ${r.expression}`, r.warning);
    } else {
      setResult(
        "error",
        "Try Again Recording or Upload!",
        `Not confident enough to name a sign: the top score was ${pct(r.topScore)} (${r.topLabel}), and ${pct(r.minConfidence, 0)} is needed. ` +
          "Keep both hands and your face in view and sign one of the ten words."
      );
    }
    renderSign(r);
    lastTimings = r.timings;
    drawTimeChart();
    addHistory(r);
  }

  function renderSign(r) {
    const header = r.accepted
      ? `Sign prediction: ${r.sign} (model score ${pct(r.topScore)})`
      : `Sign prediction: no sign result (top guess ${r.topLabel}, model score ${pct(r.topScore)})`;
    const bars = h("ol", { class: "bars", "aria-label": "Top 5 predictions with model scores" },
      r.predictions.slice(0, 5).map((p, i) =>
        h("li", { class: `bar${i === 0 ? " bar--top" : ""}` },
          h("span", {}, `${i + 1}. ${p.label}`),
          h("span", { class: "bar__track", "aria-hidden": "true" }, h("span", { class: "bar__fill", style: "display:block;width:100%;transform:scaleX(0)" })),
          h("span", { class: "bar__pct" }, pct(p.score))
        )
      )
    );
    const stats = h("div", { class: "stats" },
      h("div", { class: "stat" }, h("b", {}, r.frames ?? "n/a"), "frames processed"),
      h("div", { class: "stat" }, h("b", {}, pct(r.handRate, 0)), "frames with a hand"),
      h("div", { class: "stat" }, h("b", {}, r.faceRate == null ? "not run" : pct(r.faceRate, 0)), "frames with a face"),
      h("div", { class: "stat" }, h("b", {}, r.signal || "n/a"), "used for the sign")
    );
    el.signDetails.replaceChildren(...[
      h("h3", {}, header),
      h("p", { class: "sign-note" },
        `Source: ${r.source}. Scores are the model's softmax outputs over the ten signs. They rank the signs but are not calibrated probabilities, and a sign outside these ten still gets ten scores.`),
      r.warning ? h("p", { class: "warn", role: "note" }, r.warning) : null,
      bars,
      stats
    ].filter(Boolean));
    // Top 5 bars grow to their new values on every prediction; the top one pops
    M.growBars(Array.from(bars.querySelectorAll(".bar__fill")), r.predictions.slice(0, 5).map((p) => p.score), bars.querySelector(".bar--top"));
  }

  // ---- processing-time chart --------------------------------------------------------
  let lastTimings = null;
  const TIME_COLOURS = {
    decode_seconds: DC.ROLE.stageDecode,
    landmark_extraction_seconds: DC.ROLE.stageFeatures,
    model_seconds: DC.ROLE.stageModel,
    pipeline_seconds: DC.C.white,
    request_seconds: DC.C.white,
    facial_affect_seconds: DC.ROLE.stageFacial,
  };

  function drawTimeChart() {
    if (!lastTimings || !DC.available) return;
    el.timeEmpty.hidden = true;
    if ($("#fpanel-time").hidden) return; // drawn when the tab is opened (canvas needs a size)
    const fields = API.TIMING_FIELDS.filter((f) => typeof lastTimings[f.key] === "number");
    DC.make(el.timeCanvas, {
      type: "bar",
      data: {
        // wrap long labels onto two lines so the axis does not clip them
        // phones: one short word per bar; otherwise long labels wrap onto two lines so the axis does not clip them
        labels: fields.map((f) => (DC.narrow() ? f.short
          : f.label.length > 24 && f.label.includes(" (") ? [f.label.slice(0, f.label.indexOf(" (")), f.label.slice(f.label.indexOf(" (") + 1)] : f.label)),
        datasets: [{
          label: "Seconds",
          data: fields.map((f) => lastTimings[f.key]),
          ...DC.bars(fields.map((f) => TIME_COLOURS[f.key])),
        }],
      },
      options: {
        indexAxis: "y",
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { title: (i) => fields[i[0].dataIndex].label, label: (c) => ` ${c.parsed.x.toFixed(3)} s` } },
        },
        scales: {
          x: DC.axis("Time (seconds)", { beginAtZero: true }),
          y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } },
        },
      },
    });
  }

  // ---- history (this browser session) --------------------------------------------------
  function loadHistory() {
    try { return JSON.parse(sessionStorage.getItem(HISTORY_KEY)) || []; } catch (_) { return []; }
  }
  function saveHistory() {
    try { sessionStorage.setItem(HISTORY_KEY, JSON.stringify(history)); } catch (_) { /* storage blocked: keep in memory */ }
  }
  let history = loadHistory();

  function addHistory(r) {
    const time = (r.timestamp && r.timestamp.split(" ")[1]) || new Date().toTimeString().slice(0, 8);
    history.unshift({
      time,
      file: r.source,
      interpretation: r.handRate === 0 ? `No hand detected (${r.topLabel})`
        : r.accepted ? `${r.sign.toUpperCase()} · ${r.expression}` : `No sign result (${r.topLabel})`,
      score: r.topScore,
      pipeline: r.timings.pipeline_seconds,
    });
    history = history.slice(0, HISTORY_MAX);
    saveHistory();
    renderHistory(true);
  }

  function renderHistory(slideInNewest) {
    el.historyBody.replaceChildren(
      ...history.map((row) =>
        // data-label: the column name shown beside each value in the phone layout (css)
        h("tr", {},
          h("td", { "data-label": "Time" }, row.time),
          h("td", { "data-label": "File" }, row.file),
          h("td", { "data-label": "Result" }, row.interpretation),
          h("td", { class: "num", "data-label": "Score" }, pct(row.score)),
          h("td", { class: "num", "data-label": "Pipeline (s)" }, typeof row.pipeline === "number" ? row.pipeline.toFixed(2) : "n/a")
        )
      )
    );
    el.historyEmpty.hidden = history.length > 0;
    el.historyTable.hidden = history.length === 0;
    const newest = el.historyBody.firstElementChild;
    if (slideInNewest && newest && !M.reduced()) {
      newest.animate([{ opacity: 0, transform: "translateY(-14px)" }, { opacity: 1, transform: "none" }], { duration: 380, easing: M.ease() });
    }
  }

  el.historyClear.addEventListener("click", () => { history = []; saveHistory(); renderHistory(); });

  // ---- folder tabs ----------------------------------------------------------------
  const folderTabs = Array.from(document.querySelectorAll(".folder__tab"));
  function selectFolder(tab, focus) {
    folderTabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
    el.folder.dataset.active = tab.dataset.folder;
    if (focus) tab.focus();
    if (tab.dataset.folder === "time") drawTimeChart();
  }
  folderTabs.forEach((t, i) => {
    t.addEventListener("click", () => selectFolder(t));
    t.addEventListener("keydown", (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (d) { e.preventDefault(); selectFolder(folderTabs[(i + d + folderTabs.length) % folderTabs.length], true); }
      if (e.key === "Home") { e.preventDefault(); selectFolder(folderTabs[0], true); }
      if (e.key === "End") { e.preventDefault(); selectFolder(folderTabs[folderTabs.length - 1], true); }
    });
  });

  renderHistory();
  refreshButtons();
  DC.onNarrowChange(drawTimeChart); // phone <-> wider: relabel the processing-time chart

  window.DashTest = {
    onShow() { checkHealth(); },
    onHide() { stopCamera(); },
  };
})();
