/* All backend calls live here. The dashboard is served by app.py at
   /dashboard/, so the API is same-origin and API_BASE stays "".
   To point it at another server, set API_BASE (that server must then allow
   CORS from this page).

   Backend: app.py
     POST /api/predict   multipart form, field "video" -> JSON (see normalise())
     GET  /api/health    model status -> JSON
*/
(function () {
  "use strict";

  const API_BASE = "";
  const ENDPOINTS = { predict: "/api/predict", health: "/api/health" };

  // Timing fields returned by /api/predict -> "timings" (app.py _run_prediction).
  // facial_affect_seconds is only present when the facial expression stage ran.
  // short = axis label on phones (the full label stays in the tooltip)
  const TIMING_FIELDS = [
    { key: "decode_seconds",              label: "Video decoding (OpenCV)",                 short: "Decoding" },
    { key: "landmark_extraction_seconds", label: "Landmark extraction (MediaPipe)",         short: "Landmarks" },
    { key: "model_seconds",               label: "Model (Transformer)",                     short: "Sign model" },
    { key: "pipeline_seconds",            label: "Pipeline total",                          short: "Pipeline" },
    { key: "request_seconds",             label: "Whole request (incl. saving the upload)", short: "Request" },
    { key: "facial_affect_seconds",       label: "Facial expression model",                 short: "Expression" },
  ];

  const EXPRESSION_TEXT = { no_face: "no face detected", unavailable: "not available" };
  const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);

  /** Turns the /api/predict JSON into the shape the dashboard renders. */
  function normalise(d) {
    const interp = d.interpretation || {};
    const expression = interp.expression
      ? cap(interp.expression)
      : EXPRESSION_TEXT[interp.expression_status] || "not available";
    return {
      accepted: Boolean(d.accepted),
      sign: interp.sign || d.top1_gloss,          // display name, e.g. "Really"
      topLabel: d.top1_gloss,
      topScore: d.top1_confidence,                // 0..1 softmax score
      minConfidence: d.min_confidence,
      expression,                                  // "Happy" / "no face detected" / "not available"
      expressionStatus: interp.expression_status,  // detected | no_face | unavailable
      predictions: (d.predictions || []).map((p) => ({ label: p.label, score: p.confidence })),
      frames: d.num_frames,
      handRate: d.hand_detection_rate,
      faceRate: d.face_detection_rate,             // null when the face detector did not run
      signal: d.modalities_used,                   // e.g. "hand"
      timings: d.timings || {},
      source: d.source_name,
      timestamp: d.timestamp,
      warning: d.warning || null,
      raw: d,
    };
  }

  /** Sends one video (File or Blob) to the backend. Resolves to normalise()'d
      data; rejects with an Error whose message is safe to show the user. */
  async function predictVideo(file, filename) {
    const form = new FormData();
    form.append("video", file, filename || file.name || "recording.webm");
    let res;
    try {
      res = await fetch(API_BASE + ENDPOINTS.predict, { method: "POST", body: form });
    } catch (err) {
      throw new Error("Could not reach the prediction server. Is `python app.py` running?");
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON error page */ }
    if (!res.ok || !data || !data.ok) {
      throw new Error((data && data.error) || `The server answered ${res.status}.`);
    }
    return normalise(data);
  }

  /** Resolves to { ok, modelLoaded, modelName, expressionModel, error }. Never rejects. */
  async function health() {
    try {
      const res = await fetch(API_BASE + ENDPOINTS.health);
      const d = await res.json();
      const fem = (d.configuration && d.configuration.facial_expression_model) || {};
      return { ok: true, modelLoaded: d.model_loaded, modelName: d.model_name, expressionModel: fem.enabled ? fem.model : null, error: d.error };
    } catch (err) {
      return { ok: false, modelLoaded: false, error: "Prediction server not reachable." };
    }
  }

  window.DashboardAPI = { API_BASE, ENDPOINTS, TIMING_FIELDS, predictVideo, health };
})();
