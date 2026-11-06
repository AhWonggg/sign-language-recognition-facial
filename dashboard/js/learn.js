/* Tab 1: word grid -> "Learn With Me!" video window, as a zoom in/out.
   Open:  the clicked word pops, the 5x2 grid glides into a 2-column list
          (FLIP: measure, change layout, animate each button from its old box
          to its new one) and the window zooms in out of the clicked word.
   Close: the window zooms back into the selected word, then the grid
          glides back to 5x2.
   Swap:  the video area dips (1 -> 0.92 -> 1) while the video changes. */
(function () {
  "use strict";

  const $ = (s) => document.querySelector(s);
  const M = window.DashMotion;
  const words = window.LEARN_WORDS || [];
  const learn = $("#learn");
  const grid = $("#word-grid");
  const win = $("#learn-window");
  const slot = $("#learn-video-slot");
  const subtitle = $("#learn-subtitle");
  const wordLabel = $("#learn-word-label");
  const btnStart = $("#vid-start");
  const btnSlow = $("#vid-slow");
  const btnPause = $("#vid-pause");

  let selectedIndex = -1;
  let video = null;
  let slow = false;
  let animating = false; // open/close in progress

  // ---- build the 10 buttons ------------------------------------------------
  const buttons = words.map((w, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "word-btn";
    b.textContent = w.word;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => select(i));
    grid.appendChild(b);
    return b;
  });
  M.wave(buttons); // pop in one by one on first load

  /** FLIP around each button's centre, so a pop (scale) can layer on top. */
  function flip(mutate) {
    if (M.reduced()) { mutate(); return Promise.resolve(); }
    const first = buttons.map((b) => b.getBoundingClientRect());
    mutate();
    const duration = M.ms("--t-zoom", 520), easing = M.ease();
    return Promise.all(buttons.map((b, i) => {
      const l = b.getBoundingClientRect(), f = first[i];
      const dx = f.left + f.width / 2 - (l.left + l.width / 2);
      const dy = f.top + f.height / 2 - (l.top + l.height / 2);
      const sx = f.width / l.width, sy = f.height / l.height;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(sx - 1) < 0.01 && Math.abs(sy - 1) < 0.01) return null;
      return M.done(b.animate(
        [{ transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` }, { transform: "none" }],
        { duration, easing }
      ));
    }));
  }

  const isOpen = () => learn.classList.contains("learn--open");

  function select(i) {
    if (animating) return;
    const prev = selectedIndex;
    selectedIndex = i;
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
    if (!isOpen()) {
      loadVideo(words[i]);
      open(i);
    } else if (prev !== i) {
      M.pop(buttons[i]);
      M.bounceSwap(slot, () => loadVideo(words[i]));
    }
  }

  async function open(i) {
    animating = true;
    const grow = flip(() => {
      subtitle.hidden = true;
      learn.classList.add("learn--open");
      win.hidden = false;
    });
    M.pop(buttons[i]);                       // layered on the FLIP (composite add)
    await Promise.all([grow, M.zoomFrom(win, buttons[i])]);
    animating = false;
  }

  async function close() {
    if (!isOpen() || animating) return;
    animating = true;
    if (video) video.pause();
    const back = buttons[selectedIndex];
    await M.zoomInto(win, back);
    const settle = flip(() => {
      win.hidden = true;
      learn.classList.remove("learn--open");
      subtitle.hidden = false;
    });
    M.cancelAll(win); // drop the "zoomed out" end state now it is hidden
    buttons.forEach((b) => b.setAttribute("aria-pressed", "false"));
    selectedIndex = -1;
    slot.replaceChildren();
    video = null;
    if (back) back.focus({ preventScroll: true, focusVisible: false }); // no ring after a mouse click
    await settle;
    animating = false;
  }

  // ---- video ----------------------------------------------------------------
  function setControlsEnabled(on) {
    [btnStart, btnSlow, btnPause].forEach((b) => { b.disabled = !on; });
  }

  function applyRate() {
    const rate = slow ? 0.5 : 1;
    if (video) { video.defaultPlaybackRate = rate; video.playbackRate = rate; }
    btnSlow.setAttribute("aria-pressed", String(slow));
    btnSlow.textContent = `Slow 0.5×: ${slow ? "on" : "off"}`;
  }

  function placeholder(text) {
    const p = document.createElement("div");
    p.className = "fill fill--block";
    p.textContent = text;
    slot.replaceChildren(p);
    video = null;
    setControlsEnabled(false);
  }

  function loadVideo(w) {
    wordLabel.textContent = w.word;
    if (!w.video) {
      placeholder(`[FILL: video file for "${w.word}", e.g. assets/videos/${w.word.toLowerCase()}.mp4]`);
      return;
    }
    const el = document.createElement("video");
    el.src = w.video;
    el.muted = true;
    el.loop = true;
    el.playsInline = true;
    el.preload = "auto";
    el.setAttribute("aria-label", `Training video for the sign ${w.word}`);
    el.addEventListener("error", () => placeholder(`[FILL: video for "${w.word}" not found at ${w.video}]`), { once: true });
    el.addEventListener("play", syncPause);
    el.addEventListener("pause", syncPause);
    slot.replaceChildren(el);
    video = el;
    setControlsEnabled(true);
    applyRate();
    el.play().catch(() => {}); // autoplay may be refused; Start still works
    syncPause();
  }

  function syncPause() {
    btnPause.textContent = video && video.paused ? "Resume" : "Pause";
  }

  btnStart.addEventListener("click", () => {
    if (!video) return;
    video.currentTime = 0;
    applyRate();
    video.play().catch(() => {});
  });
  btnSlow.addEventListener("click", () => { slow = !slow; applyRate(); });
  btnPause.addEventListener("click", () => {
    if (!video) return;
    if (video.paused) video.play().catch(() => {}); else video.pause();
  });
  $("#learn-close").addEventListener("click", close);
  win.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });

  window.DashLearn = {
    onHide() { if (video) video.pause(); },
  };
})();
