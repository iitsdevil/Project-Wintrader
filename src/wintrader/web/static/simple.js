// The simple view: one answer, three timeframes, plain words. Detailed panels stay
// behind the "Advanced" switch. Uses state, el, $, money, pct, segment from app.js.
"use strict";

const ACTIONS = {
  buy: { icon: "▲", title: "Buy signal", text: "A rule that passed testing and a live trial says buy." },
  sell: { icon: "▼", title: "Sell signal", text: "A rule that passed testing and a live trial says sell." },
  wait: { icon: "⏸", title: "Wait", text: "There is no buy or sell signal you can trust right now." },
};
const LEANS = {
  up: { icon: "▲", text: "Most checks point up" },
  down: { icon: "▼", text: "Most checks point down" },
  mixed: { icon: "◆", text: "Checks disagree" },
};
let simpleData = null, simpleFor = null;

// The range on the card for this timeframe, while it is still running.
function plainRange(horizon) {
  const range = simpleFor === state.coin &&
    simpleData?.horizons.find((h) => h.horizon === horizon)?.range;
  return range && range.until > Date.now() / 1000 ? range : null;
}

function clockTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function signalBox(data) {
  const a = ACTIONS[data.action] || ACTIONS.wait;
  const box = el("div", "signal " + data.action);
  const words = el("div");
  words.append(el("strong", "signal-title", a.title), el("p", "", a.text));
  if (data.action === "wait") {
    words.append(el("p", "signal-why", "Why: no buy or sell rule has passed all our tests " +
      "yet. Until one does, this tool will not tell you to trade."));
  }
  const icon = el("span", "signal-icon", a.icon);
  icon.setAttribute("aria-hidden", "true");
  box.append(icon, words);
  return box;
}

function checkList(h) {
  const more = el("details", "checks");
  more.append(el("summary", "", `See the ${h.total} checks`));
  const frames = [...new Set(h.checks.map((c) => c.timeframe))];
  for (const frame of frames) {
    more.append(el("h4", "", frame + " candles"));
    const list = el("ul");
    for (const c of h.checks.filter((x) => x.timeframe === frame)) {
      const side = c.side > 0 ? "up" : c.side < 0 ? "down" : "mixed";
      const li = el("li");
      li.append(el("span", "", c.name), el("b", side, c.side > 0 ? "▲ Up" : c.side < 0 ? "▼ Down" : "Neutral"));
      list.append(li);
    }
    more.append(list);
  }
  return more;
}

function rangeRecord(h, minimum) {
  const { live, range_tested: tested } = h;
  const past = tested ? `Closed inside ${pct(tested)} of the time across BTC, SOL and JUP in past tests.` : "";
  if (!live.n) return past || "No finished ranges yet.";
  const score = `${live.in_range} of ${live.n}`;
  return past + (live.n < minimum ? ` Live so far: ${score}.`
    : ` Live: ${pct(live.in_range / live.n)} (${score}).`);
}

function frameCard(h, data) {
  const c = el("article", "card plain" + (h.horizon === state.overlay ? " selected" : ""));
  c.append(el("h3", "", "Next " + h.label));
  const fact = (label, value, note) => {
    const box = el("div", "fact");
    box.append(el("small", "", label), el("strong", "", value), el("span", "", note));
    return box;
  };
  if (!state.coin.extra) c.append(h.range
    ? fact(`Likely price at ${clockTime(h.range.until)}`, `${money(h.range.low)} – ${money(h.range.high)}`,
      rangeRecord(h, data.min_live))
    : fact("Likely price", "Updating…", "A new range comes with each closed candle."));

  const lean = h.total ? LEANS[h.lean] : { icon: "◆", text: "Too new to check" };
  const box = el("div", "lean " + h.lean);
  box.append(el("strong", "", `${lean.icon} ${lean.text}`));
  const bar = el("div", "meter");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `${h.up} of ${h.total} checks point up`);
  const fill = el("span");
  fill.style.width = pct(h.total ? h.up / h.total : 0);
  bar.append(fill);
  if (h.total) box.append(bar, el("span", "", `${h.up} of ${h.total} point up`));
  else box.append(el("span", "", "These checks need more price history."));
  if (h.lean !== "mixed") {
    box.append(el("span", "warn", (h.past
      ? `The next candle went this way only ${h.past.right_pct.toFixed(0)}% of the time in past tests. `
      : "") + "This is no better than a coin flip, so don't trade on it."));
  }
  c.append(box);
  if (h.total) c.append(checkList(h));

  if (h.typical_move !== null) c.append(fact("Typical move", "±" + pct(h.typical_move, 2),
    h.typical_move < data.cost
      ? `Smaller than the ${pct(data.cost, 2)} cost of buying and selling. Fees would usually eat the gain.`
      : `The cost of buying and selling is about ${pct(data.cost, 2)}.`));
  const show = el("button", "show", "Show on chart");
  show.type = "button";
  show.onclick = () => showOnChart(h.horizon);
  c.append(show);
  return c;
}

function showOnChart(horizon) {
  [...$("intervals").children].find((b) => b.textContent === horizon)?.onclick();
  state.overlay = horizon;
  renderPulse();
  renderSimple();
  $("chart-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------- how much could I lose?
const LOSS_TIMES = ["15 minutes", "1 hour", "4 hours"];
const MAX_AMOUNT = 1e6;

// What `amount` dollars gain or lose, after costs, when sold one full period later. Moves
// count from the moment of buying, so the live price plays no part.
function lossResult(amount, h, cost) {
  const after = (move) => amount * (move - cost);
  return { bad: after(h.range.down), good: after(h.range.up) };
}

function dollars(x) {
  const digits = Math.abs(x) < 1000 ? 2 : 0;
  const size = Math.abs(x).toLocaleString(undefined,
    { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return (Math.round(Math.abs(x) * 100) === 0 ? "" : x < 0 ? "−" : "+") + "$" + size;
}

function lossAmount() {
  const amount = Number($("loss-amount").value);
  return amount >= 1 && amount <= MAX_AMOUNT ? amount : null;
}

// No amount or no fresh range means no numbers: an old result must never look current.
function renderLoss() {
  const data = simpleFor === state.coin ? simpleData : null;
  const amount = lossAmount();
  const tight = [];
  $("loss-coin").textContent = state.coin?.name ?? "this coin";
  $("loss-error").textContent = amount === null ? "Enter an amount from $1 to $1,000,000." : "";
  $("loss-rows").replaceChildren(...LOSS_TIMES.map((time, i) => {
    const h = data?.horizons[i];
    const row = el("tr"), name = el("th", "", time);
    name.scope = "row";
    const cell = (x) => el("td", x === null ? "" : x < 0 ? "down" : "up", x === null ? "—" : dollars(x));
    const ready = amount !== null && h && plainRange(h.horizon);
    const result = ready ? lossResult(amount, h, data.cost) : { bad: null, good: null };
    if (ready && result.good <= 0) tight.push(time);
    row.append(name, cell(result.bad), cell(result.good),
      cell(amount !== null && h?.worst ? amount * (h.worst.move - data.cost) : null));
    return row;
  }));
  $("loss-tip").textContent = tight.length
    ? `After fees, even the good result is a loss for ${tight.join(" and ")}.` : "";
  const since = data?.horizons[0].worst?.since;
  $("loss-note").textContent = !data ? "Waiting for live data…"
    : "About 8 in 10 times you end up between bad and good. About 1 in 10 times you lose more " +
      "than the bad result. " + (since ? `Worst seen is the biggest drop from ${since} to February ` +
      "2026, and a bigger one is possible. " : "") + `Fees of about ${pct(data.cost, 2)} are ` +
      "included. This shows how much you could gain or lose, not which way the price will go.";
}

function renderSimple() {
  if (!simpleData) return;
  const open = [...$("plain-cards").children].map((c) => c.querySelector("details.checks")?.open);
  $("plain-signal").replaceChildren(signalBox(simpleData));
  $("plain-cards").replaceChildren(...simpleData.horizons.map((h) => frameCard(h, simpleData)));
  [...$("plain-cards").children].forEach((c, i) => {
    const d = c.querySelector("details.checks");
    if (d && open[i]) d.open = true;
  });
  renderLoss();
}

async function loadSimple() {
  const coin = state.coin;
  if (!coin) return;
  if (simpleFor !== coin) {
    simpleFor = coin;
    simpleData = null;
    $("plain-cards").replaceChildren();
    $("plain-signal").replaceChildren(el("p", "hint", `Checking ${coin.name}…`));
    renderLoss();
  }
  try {
    const r = await fetch("/api/simple/" + coin.pair, { signal: AbortSignal.timeout(15000) });
    if (!r.ok) throw new Error();
    const data = await r.json();
    if (coin !== state.coin) return;
    simpleData = data;
    renderSimple();
    drawRange();
  } catch {
    if (coin !== state.coin) return;
    // Old numbers must never look current.
    simpleData = null;
    $("plain-cards").replaceChildren();
    $("plain-signal").replaceChildren(el("p", "hint",
      "Live data is not available right now, so there is no signal. Trying again…"));
    renderLoss();
  }
}

// The Advanced panels hold research on the tested coins, so other coins always use the
// simple view. The chosen mode comes back with the next tested coin.
let chosenMode = "Simple";
function applyMode() {
  const extra = Boolean(state.coin?.extra);
  document.body.classList.toggle("extra", extra);
  document.body.classList.toggle("simple", extra || chosenMode === "Simple");
}

function setMode(mode) {
  chosenMode = mode;
  applyMode();
  remember("mode", mode);
  segment($("mode"), ["Simple", "Advanced"], mode, setMode);
  if (chart?.priceScale && latestBar) studies.rebuild();
  drawRange();
}

setMode(saved("mode", "Simple") === "Advanced" ? "Advanced" : "Simple");
$("loss-amount").value = saved("amount", 100);
$("loss-amount").oninput = () => {
  if (lossAmount() !== null) remember("amount", lossAmount());
  renderLoss();
};
renderLoss();
let shownCoin = null, shownRange = null, lastLoad = 0;
setInterval(() => {
  if (shownRange !== state.overlay) { shownRange = state.overlay; renderSimple(); }
  const due = state.coin !== shownCoin || Date.now() - lastLoad > 20000;
  if (!state.coin || !due) return;
  shownCoin = state.coin;
  lastLoad = Date.now();
  loadSimple();
}, 500);
