// The Advanced view as five pages instead of one long one. The Studio lives in Track record
// and loads only when it is opened. Uses $, el, state, saved and remember from app.js.
"use strict";

const TABS = { chart: "Chart", market: "Market", news: "News", record: "Track record", practice: "Practice" };

function showTab(name) {
  if (!Object.hasOwn(TABS, name)) name = "chart";
  document.body.dataset.view = name;
  remember("tab", name);
  for (const b of $("tabs").children) {
    const on = b.dataset.name === name;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
  }
  openStudio();
}

// Starts the Studio the first time its page is visible, never in the Simple view.
function openStudio() {
  const body = document.body, frame = $("studio-frame");
  if (body.dataset.view !== "record" || body.classList.contains("simple") || frame.src) return;
  frame.onload = () => {
    const inside = frame.contentDocument;
    if (!inside?.body) return;
    // Grow with the content, so there is one scroll bar and not two.
    const fit = () => { frame.style.height = inside.documentElement.offsetHeight + "px"; };
    new ResizeObserver(fit).observe(inside.documentElement);
    fit();
  };
  frame.src = "/studio?inside=1";
}

let studioCoin = null;
function syncStudio() {
  openStudio();
  const pair = state.coin?.pair, frame = $("studio-frame");
  if (!pair || state.coin.extra || pair === studioCoin || !frame.src) return;
  const pick = frame.contentDocument?.getElementById("coin");
  if (![...(pick?.options ?? [])].some((o) => o.value === pair)) return;  // still loading
  studioCoin = pair;
  if (pick.value === pair) return;
  pick.value = pair;
  pick.dispatchEvent(new Event("change"));
}

for (const [name, label] of Object.entries(TABS)) {
  const b = el("button", "", label);
  b.type = "button";
  b.dataset.name = name;
  b.setAttribute("role", "tab");
  b.onclick = () => showTab(name);
  $("tabs").append(b);
}
$("tabs").onkeydown = (e) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], names = Object.keys(TABS);
  if (!step) return;
  const at = names.indexOf(document.body.dataset.view);
  showTab(names[(at + step + names.length) % names.length]);
  $("tabs").children[names.indexOf(document.body.dataset.view)].focus();
};
showTab(saved("tab", "chart"));
setInterval(syncStudio, 500);
