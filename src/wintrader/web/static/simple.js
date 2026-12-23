// The simple view: one answer, four timeframes, plain words. Detailed panels stay
// behind the "Advanced" switch. Uses state, el, $, money, pct, segment from app.js.
"use strict";

const ACTIONS = {
  buy: { icon: "▲", title: "Buy signal", text: "A rule that passed testing and a live trial says buy." },
  sell: { icon: "▼", title: "Sell signal", text: "A rule that passed testing and a live trial says sell." },
  wait: { icon: "⏸", title: "Wait", text: "There is no buy or sell signal you can trust right now." },
};
let simpleData = null, simpleFor = null;

// The range on the card for this timeframe, while it is still running.
function plainRange(horizon) {
  const range = simpleFor === state.coin &&
    simpleData?.horizons.find((h) => h.horizon === horizon)?.range;
  return range && range.until > Date.now() / 1000 ? range : null;
}

// The newest forecast for the same closing time: tightened while the candle runs, or else the
// range from its start. The loss calculator never uses it, because it is about a full period.
function closingRange(h) {
  const open = h?.range;
  if (!open || open.until <= Date.now() / 1000) return null;
  return h.now ? { ...h.now, until: open.until, tightened: true } : open;
}

function likelyRange(horizon) {
  return simpleFor === state.coin
    ? closingRange(simpleData?.horizons.find((h) => h.horizon === horizon)) : null;
}

function timeLeft(until) {
  const s = Math.max(0, Math.round(until - Date.now() / 1000));
  const two = (n) => String(n).padStart(2, "0");
  return s >= 3600 ? `${Math.floor(s / 3600)}h ${two(Math.floor(s / 60) % 60)}m`
    : `${Math.floor(s / 60)}:${two(s % 60)}`;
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

function rangeRecord(h, minimum) {
  const { live, range_tested: tested } = h;
  const similar = simpleData.basis === "similar";
  const past = tested ? `Closed inside ${pct(tested)} of the time across ` +
    `${similar ? "55 sample coins" : "BTC, SOL and JUP"} in past tests.` : "";
  if (similar) return past;
  if (!live.n) return past || "No finished ranges yet.";
  const score = `${live.in_range} of ${live.n}`;
  return past + (live.n < minimum ? ` Live so far: ${score}.`
    : ` Live: ${pct(live.in_range / live.n)} (${score}).`);
}

function frameCard(h, data) {
  const c = el("article", "card plain" + (h.horizon === state.overlay ? " selected" : ""));
  const shown = data.basis !== "none" && closingRange(h);
  const head = el("div", "card-head");
  head.append(el("h3", "", h.label));
  if (shown) head.append(el("span", "left", ""));
  c.append(head);
  const fact = (label, value, note) => {
    const box = el("div", "fact");
    box.append(el("small", "", label), el("strong", "", value), el("span", "", note));
    return box;
  };
  if (shown) {
    c.append(fact(`Likely price at ${clockTime(shown.until)}`,
      `${money(shown.low)} – ${money(shown.high)}`, ""), rangeBar(h, shown, head.children[1]));
    c.append(el("span", "note", shown.tightened ? tightNote(h, shown) : rangeRecord(h, data.min_live)));
  } else if (data.basis !== "none") {
    c.append(fact("Likely price", "Updating…", "A new range comes with each closed candle."));
  }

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

function tightNote(h, shown) {
  const less = 1 - (shown.high - shown.low) / (h.range.high - h.range.low);
  return (less >= 0.01 ? `${pct(less)} narrower than at the start, because less time is left. ` : "") +
    `Updated every 5 minutes. Held ${pct(h.now_tested)} of the time in past tests.`;
}

// Where the live price is inside the likely range. The faint band is the range from the start.
let bars = [];
function rangeBar(h, shown, left) {
  const box = el("div", "bar"), start = el("span", "bar-start"), band = el("span", "bar-now");
  const mark = el("span", "bar-price"), where = el("span", "where", "");
  const wrap = el("div", "bar-wrap");
  box.append(start, band, mark);
  wrap.append(box, where);
  bars.push({ h, shown, box, start, band, mark, where, left });
  return wrap;
}

// Moves the markers and the clocks. Runs twice a second without rebuilding the cards.
function tickBars() {
  const price = simpleFor === state.coin && state.lastPrice > 0 ? state.lastPrice : null;
  for (const b of bars) {
    const { low, high, until } = b.shown, open = b.h.range;
    const edges = [low, high, open.low, open.high, ...(price ? [price] : [])];
    const min = Math.min(...edges), size = Math.max(...edges) - min || 1;
    const at = (p) => 4 + 92 * (p - min) / size;
    const place = (node, a, z) => { node.style.left = at(a) + "%"; node.style.width = at(z) - at(a) + "%"; };
    place(b.start, open.low, open.high);
    place(b.band, low, high);
    const over = until <= Date.now() / 1000;
    b.left.textContent = over ? "closing…" : timeLeft(until) + " left";
    b.mark.hidden = !price;
    if (price) b.mark.style.left = at(price) + "%";
    const out = price && (price > high ? "above" : price < low ? "below" : "");
    b.box.className = "bar" + (out ? " out" : "");
    b.where.textContent = !price ? "" : out ? `Price is ${out} the likely range now` : "Price is inside now";
  }
}

function showOnChart(horizon) {
  [...$("intervals").children].find((b) => b.textContent === horizon)?.onclick();
  state.overlay = horizon;
  renderPulse();
  renderSimple();
  $("chart-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------- how much could I lose?
const LOSS_TIMES = { "5m": "5 minutes", "15m": "15 minutes", "1h": "1 hour", "4h": "4 hours" };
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
  $("loss-rows").replaceChildren(...Object.entries(LOSS_TIMES).map(([horizon, time]) => {
    const h = data?.horizons.find((x) => x.horizon === horizon);
    const row = el("tr"), name = el("th", "", time);
    name.scope = "row";
    const cell = (x) => el("td", x === null ? "" : x < 0 ? "down" : "up", x === null ? "—" : dollars(x));
    const ready = amount !== null && h && plainRange(horizon);
    const result = ready ? lossResult(amount, h, data.cost) : { bad: null, good: null };
    if (ready && result.good <= 0) tight.push(time);
    row.append(name, cell(result.bad), cell(result.good),
      cell(amount !== null && h?.worst ? amount * (h.worst.move - data.cost) : null));
    return row;
  }));
  $("loss-tip").textContent = tight.length
    ? `After fees, even the good result is a loss for ${tight.join(" and ")}.` : "";
  const since = data?.horizons.find((h) => h.worst)?.worst.since;
  $("loss-tested").textContent = data?.basis === "similar"
    ? "We checked it on 55 sample coins, not on every coin, from July 2025 to January 2026, buying " +
      "every 5 minutes. About 80% of results landed between bad and good."
    : "We checked it on old BTC, SOL and JUP prices from January 2025 to February 2026, buying " +
      "at every single minute. About 80% of results landed between bad and good.";
  $("loss-note").textContent = !data ? "Waiting for live data…"
    : "About 8 in 10 times you end up between bad and good. About 1 in 10 times you lose more " +
      "than the bad result. " + (since ? `Worst seen is the biggest drop from ${since} to February ` +
      "2026, and a bigger one is possible. " : "") + `Fees of about ${pct(data.cost, 2)} are ` +
      "included. This shows how much you could gain or lose, not which way the price will go.";
}

function renderSimple() {
  if (!simpleData) return;
  showBasis(simpleData.basis);
  $("plain-signal").replaceChildren(signalBox(simpleData));
  bars = [];
  $("plain-cards").replaceChildren(...simpleData.horizons.map((h) => frameCard(h, simpleData)));
  tickBars();
  renderMood(simpleData.mood);
  renderLoss();
}

const MOODS = {
  calm: { icon: "☀", title: "Calm", text: "Moves are smaller than usual" },
  normal: { icon: "⛅", title: "Normal", text: "Moves are about the usual size" },
  stormy: { icon: "⛈", title: "Stormy", text: "Moves are bigger than usual" },
};
function renderMood(mood) {
  const m = MOODS[mood?.name], box = $("mood");
  box.hidden = !m;
  if (!m) return;
  box.className = "mood " + mood.name;
  const icon = el("span", "mood-icon", m.icon), words = el("div");
  icon.setAttribute("aria-hidden", "true");
  words.append(el("small", "", "Market mood"), el("strong", "", m.title),
    el("span", "", `${m.text}: bigger than ${pct(mood.rank)} of the last week.`));
  box.replaceChildren(icon, words);
}

// What a searched coin's numbers rest on. Without a range there is no loss calculator.
function showBasis(basis) {
  document.body.classList.toggle("norange", basis === "none");
  $("untested").replaceChildren(...(basis === "similar" ? [
    el("strong", "", "We have no separate test result for this coin."),
    " Its price range uses a method that worked on 55 coins picked at random. We keep no live score for it."] : [
    el("strong", "", "No price range for this coin."),
    " It is too new, tied to another price, or its data is incomplete. You get its live price and chart."]));
  $("untested").hidden = basis === null;
}

async function loadSimple() {
  const coin = state.coin;
  if (!coin) return;
  if (simpleFor !== coin) {
    simpleFor = coin;
    simpleData = null;
    bars = [];
    renderMood(null);
    showBasis(coin.extra ? null : "own");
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
    bars = [];
    renderMood(null);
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
let shownCoin = null, shownRange = null, shownSlot = null, lastLoad = 0;
setInterval(() => {
  if (shownRange !== state.overlay) { shownRange = state.overlay; renderSimple(); }
  tickBars();
  // Ranges are saved about 5 seconds after each 5-minute close, so ask again just after that.
  const slot = Math.floor((Date.now() - 7000) / 300000);
  const due = state.coin !== shownCoin || Date.now() - lastLoad > 15000 || slot !== shownSlot;
  if (!state.coin || !due) return;
  shownCoin = state.coin;
  shownSlot = slot;
  lastLoad = Date.now();
  loadSimple();
}, 500);
