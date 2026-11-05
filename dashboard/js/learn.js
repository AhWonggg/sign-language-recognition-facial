/* Tab 1: word grid -> "Learn With Me!" video window.
   Grid moves between 5x2 (closed) and 2x5 (open) with a FLIP animation:
   measure every button, change the layout, then animate each button from
   its old box to its new one. */
(function () {
  "use strict";

  const $ = (s) => document.querySelector(s);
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
  const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const FLIP_MS = 400;

  let selectedIndex = -1;
  let video = null;
  let slow = false;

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

  function flip(mutate) {
    if (reduceMotion()) { mutate(); return; }
    const first = buttons.map((b) => b.getBoundingClientRect());
    mutate();
    buttons.forEach((b, i) => {
      const last = b.getBoundingClientRect();
      const f = first[i];
      const dx = f.left - last.left, dy = f.top - last.top;
      const sx = f.width / last.width, sy = f.height / last.height;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(sx - 1) < 0.01 && Math.abs(sy - 1) < 0.01) return;
      b.animate(
        [{ transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` }, { transform: "none" }],
        { duration: FLIP_MS, easing: "cubic-bezier(.2,.7,.2,1)" }
      );
    });
  }

  const isOpen = () => learn.classList.contains("learn--open");

  function select(i) {
    if (win.classList.contains("is-leaving")) return; // closing animation in progress
    selectedIndex = i;
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
    loadVideo(words[i]);
    if (!isOpen()) open();
  }

  function open() {
    flip(() => {
      subtitle.hidden = true;
      learn.classList.add("learn--open");
      win.hidden = false;
    });
    if (!reduceMotion()) {
      win.classList.add("is-entering");
      win.addEventListener("animationend", () => win.classList.remove("is-entering"), { once: true });
    }
  }

  function close() {
    if (!isOpen()) return;
    if (video) video.pause();
    const finish = () => {
      flip(() => {
        win.hidden = true;
        win.classList.remove("is-leaving");
        learn.classList.remove("learn--open");
        subtitle.hidden = false;
      });
      const back = buttons[selectedIndex];
      buttons.forEach((b) => b.setAttribute("aria-pressed", "false"));
      selectedIndex = -1;
      slot.replaceChildren();
      video = null;
      if (back) back.focus({ preventScroll: true });
    };
    if (reduceMotion()) { finish(); return; }
    win.classList.add("is-leaving");
    win.addEventListener("animationend", finish, { once: true });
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
