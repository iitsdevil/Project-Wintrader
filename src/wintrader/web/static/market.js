// The scoreboard of finished ranges, and the list of popular coins with favourites.
// Uses state, el, $, money, pct, saved, remember and pickCoin from app.js.
"use strict";

function scoreRow(row) {
  const line = el("div", "score-row"), dots = el("div", "dots");
  for (const r of row.recent) {
    const dot = el("span", r.inside ? "dot-in" : "dot-out", r.inside ? "" : "×");
    dot.title = `${new Date(r.until * 1000).toLocaleString()}: closed at ${money(r.close)}, ` +
      `${r.inside ? "inside" : "outside"} ${money(r.low)} – ${money(r.high)}`;
    dots.append(dot);
  }
  dots.setAttribute("role", "img");
  dots.setAttribute("aria-label", `Last ${row.recent.length}: ` +
    `${row.recent.filter((r) => r.inside).length} inside`);
  line.append(el("b", "", row.label), dots, el("span", "score-sum", row.n
    ? `${row.in_range} of ${row.n} inside` + (row.n >= 30 ? ` (${pct(row.in_range / row.n)})` : "")
    : "First result soon"));
  return line;
}

async function loadScore() {
  const coin = state.coin;
  if (!coin) return;
  $("score").hidden = Boolean(coin.extra);
  if (coin.extra) return;
  try {
    const r = await fetch("/api/score/" + coin.pair, { signal: AbortSignal.timeout(10000) });
    if (!r.ok) throw new Error();
    const rows = await r.json();
    if (coin === state.coin) $("score-rows").replaceChildren(...rows.map(scoreRow));
  } catch {
    if (coin === state.coin) $("score-rows").replaceChildren(el("p", "hint", "The scoreboard is not available right now."));
  }
}

const SHOWN = 16;
let marketRows = [], stars = new Set([].concat(saved("stars", []) || []));

function toggleStar(name) {
  if (!stars.delete(name)) stars.add(name);
  remember("stars", [...stars]);
  renderMarket();
}

function openCoin(row) {
  const known = state.coins.find((c) => c.pair === row.pair);
  pickCoin(known || { name: row.name, pair: row.pair, symbol: row.name + "/USDT", full: row.full, extra: true });
  window.scrollTo?.({ top: 0, behavior: "smooth" });
}

function coinTile(row) {
  const tile = el("div", "tile"), open = el("button", "tile-open"), star = el("button", "star",
    stars.has(row.name) ? "★" : "☆");
  open.type = star.type = "button";
  const up = row.change >= 0;
  open.append(el("b", "", row.name), el("span", "tile-price", money(row.price)),
    el("span", up ? "up" : "down", `${up ? "▲" : "▼"} ${pct(Math.abs(row.change), 1)}`));
  open.title = row.full || row.name;
  open.onclick = () => openCoin(row);
  star.setAttribute("aria-label", (stars.has(row.name) ? "Remove " : "Add ") + row.name + " as a favourite");
  star.setAttribute("aria-pressed", String(stars.has(row.name)));
  star.onclick = () => toggleStar(row.name);
  tile.append(open, star);
  return tile;
}

function renderMarket() {
  const first = marketRows.filter((r) => stars.has(r.name));
  const rest = marketRows.filter((r) => !stars.has(r.name));
  $("market-tiles").replaceChildren(...[...first, ...rest].slice(0, Math.max(SHOWN, first.length)).map(coinTile));
  if (!marketRows.length) return;
  const up = marketRows.filter((r) => r.change >= 0).length;
  $("market-note").textContent = `${up} of the ${marketRows.length} most traded coins are up over 24 hours. ` +
    "This is what already happened, not a forecast.";
}

async function loadMarket() {
  if (document.hidden) return;
  try {
    const r = await fetch("/api/market", { signal: AbortSignal.timeout(15000) });
    if (!r.ok) throw new Error();
    marketRows = await r.json();
    renderMarket();
  } catch {
    // Old prices must never look current.
    marketRows = [];
    renderMarket();
    $("market-note").textContent = "Coin prices are not available right now. Trying again…";
  }
}

let scoreFor = null, scoreAt = 0, marketAt = 0;
setInterval(() => {
  if (state.coin && (state.coin !== scoreFor || Date.now() - scoreAt > 30000)) {
    if (state.coin !== scoreFor) $("score-rows").replaceChildren();
    scoreFor = state.coin;
    scoreAt = Date.now();
    loadScore();
  }
  if (Date.now() - marketAt > 30000 && !document.hidden) { marketAt = Date.now(); loadMarket(); }
}, 500);
