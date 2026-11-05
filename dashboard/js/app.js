/* Hash routing for the four rail tabs: #learn, #test, #findings, #timeline. */
(function () {
  "use strict";

  const ROUTES = ["learn", "test", "findings", "timeline"];
  const HOOKS = { learn: window.DashLearn, test: window.DashTest, findings: window.DashFindings };
  const tabs = Array.from(document.querySelectorAll(".rail__tab"));
  let current = null;

  function route() {
    const name = location.hash.replace("#", "");
    return ROUTES.includes(name) ? name : "learn";
  }

  function show(name) {
    if (name === current) return;
    const prev = current;
    current = name;
    tabs.forEach((t) => {
      const on = t.dataset.route === name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
    if (prev && HOOKS[prev] && HOOKS[prev].onHide) HOOKS[prev].onHide();
    if (HOOKS[name] && HOOKS[name].onShow) HOOKS[name].onShow();
  }

  function go(name, focus) {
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

  window.addEventListener("hashchange", () => show(route()));
  window.addEventListener("popstate", () => show(route()));
  show(route());
})();
