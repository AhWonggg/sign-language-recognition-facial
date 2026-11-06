/* Hash routing for the four rail tabs: #learn, #test, #findings, #timeline.
   Changing tab runs the "splash of colour" transition (js/motion.js); the
   page swaps while the card is covered, and tab clicks are ignored until it
   has finished. */
(function () {
  "use strict";

  const M = window.DashMotion;
  const ROUTES = ["learn", "test", "findings", "timeline"];
  const HOOKS = {
    learn: window.DashLearn,
    test: window.DashTest,
    findings: window.DashFindings,
    timeline: { onShow: () => M.timeline.start(), onHide: () => M.timeline.stop() },
  };
  const card = document.querySelector(".card");
  const cardBody = document.getElementById("card-body");
  const rail = document.querySelector(".rail");
  const tabs = Array.from(document.querySelectorAll(".rail__tab"));
  let current = null;
  let busy = false;

  function route() {
    const name = location.hash.replace("#", "");
    return ROUTES.includes(name) ? name : "learn";
  }

  /** Swaps the visible panel and the active tab colours. Returns the new panel. */
  function apply(name) {
    const prev = current;
    current = name;
    let panel = null;
    tabs.forEach((t) => {
      const on = t.dataset.route === name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const p = document.getElementById(t.getAttribute("aria-controls"));
      p.hidden = !on;
      if (on) panel = p;
    });
    if (prev && HOOKS[prev] && HOOKS[prev].onHide) HOOKS[prev].onHide();
    if (HOOKS[name] && HOOKS[name].onShow) HOOKS[name].onShow();
    return panel;
  }

  async function show(name) {
    if (name === current || busy) return;
    if (!current) { M.enterPage(apply(name)); return; } // first load: no splash
    busy = true;
    rail.setAttribute("aria-busy", "true");
    await M.pageTransition(card, () => {
      const panel = apply(name);
      cardBody.scrollTop = 0; // only the card scrolls, never the page
      return panel;
    });
    busy = false;
    rail.removeAttribute("aria-busy");
    if (route() !== current) show(route()); // back/forward pressed during the transition
  }

  function go(name, focus) {
    if (busy) return;
    if (location.hash !== "#" + name) history.pushState(null, "", "#" + name);
    show(name);
    if (focus) tabs.find((t) => t.dataset.route === name).focus();
  }

  tabs.forEach((t, i) => {
    t.addEventListener("click", () => go(t.dataset.route));
    t.addEventListener("keydown", (e) => {
      const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      let next = null;
      if (d) next = tabs[(i + d + tabs.length) % tabs.length];
      if (e.key === "Home") next = tabs[0];
      if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) { e.preventDefault(); go(next.dataset.route, true); }
    });
  });

  // the rail is a column beside the card, or a row under it on phones (css)
  const barMq = window.matchMedia("(max-width: 600px)");
  const orient = () => rail.setAttribute("aria-orientation", barMq.matches ? "horizontal" : "vertical");
  orient();
  barMq.addEventListener("change", orient);

  window.addEventListener("hashchange", () => show(route()));
  window.addEventListener("popstate", () => show(route()));
  show(route());
})();
