// The coin search. Type a ticker or a name and pick any Binance USDT coin. Coins outside
// the tested list are marked "extra": live price, chart and checks, but no range or record.
"use strict";

const MAX_RESULTS = 8;

// Exact ticker first, then tickers and names that start with the text, then the rest.
// The list arrives most traded first, and that order is kept within each group.
function matchCoins(list, text) {
  const q = text.trim().toLowerCase().replace(/[\s/-]*usdt$/, "") || text.trim().toLowerCase();
  if (!q) return list.slice(0, MAX_RESULTS);
  const rank = (c) => {
    const ticker = c.name.toLowerCase(), name = (c.full || "").toLowerCase();
    return ticker === q ? 0 : name === q ? 1 : ticker.startsWith(q) ? 2 : name.startsWith(q) ? 3
      : ticker.includes(q) || name.includes(q) ? 4 : 9;
  };
  return [0, 1, 2, 3, 4].flatMap((n) => list.filter((c) => rank(c) === n)).slice(0, MAX_RESULTS);
}

function setupSearch(onPick) {
  const input = $("coin-search"), box = $("coin-results");
  let request = null, shown = [], active = -1;

  function listing() {
    request ??= fetch("/api/listing").then(async (r) => {
      if (!r.ok) throw new Error("listing " + r.status);
      return (await r.json()).map((c) => {
        const tested = state.coins.find((k) => k.pair === c.pair);
        return tested ? Object.assign(tested, { full: c.full }) : { ...c, extra: true };
      });
    }).catch((e) => { request = null; throw e; });
    return request;
  }
  function close() {
    shown = [];
    active = -1;
    box.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.setAttribute("aria-activedescendant", "");
  }
  function message(text) {
    close();
    box.replaceChildren(el("li", "none", text));
    box.hidden = false;
  }
  function mark(i) {
    active = i;
    [...box.children].forEach((li, n) => li.setAttribute("aria-selected", String(n === i)));
    input.setAttribute("aria-activedescendant", i < 0 ? "" : "coin-option-" + i);
  }
  function pick(coin) {
    input.value = "";
    close();
    input.blur?.();
    onPick(coin);
  }
  async function show() {
    const text = input.value;
    let list;
    try { list = await listing(); } catch {
      if (input.value === text) message("Can't reach Binance right now. Try again in a moment.");
      return;
    }
    if (input.value !== text) return;
    const found = matchCoins(list, text);
    if (!found.length) { message(`No coin called "${text.trim()}" trades against USDT on Binance.`); return; }
    shown = found;
    box.replaceChildren(...found.map((c, i) => {
      const li = el("li");
      li.id = "coin-option-" + i;
      li.setAttribute("role", "option");
      li.append(el("b", "", c.name), el("span", "", c.full || ""));
      // mousedown comes before blur, which would close the list first.
      li.onmousedown = (e) => { e.preventDefault(); pick(c); };
      return li;
    }));
    box.hidden = false;
    input.setAttribute("aria-expanded", "true");
    mark(text.trim() ? 0 : -1);
  }
  input.oninput = input.onfocus = show;
  input.onblur = close;
  input.onkeydown = async (e) => {
    if (e.key === "Escape") { input.value = ""; close(); return; }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!shown.length) return;
      const step = e.key === "ArrowDown" ? 1 : -1;
      mark(active < 0 && step < 0 ? shown.length - 1 : (active + step + shown.length) % shown.length);
    }
    if (e.key === "Enter") {
      e.preventDefault();
      // Enter can come before the list has loaded.
      if (!shown.length && input.value.trim()) await show();
      if (shown[active]) pick(shown[active]);
    }
  };
  return { find: async (name) => (await listing()).find((c) => c.name === name) };
}
