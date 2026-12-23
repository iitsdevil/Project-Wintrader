// Practice trading. The server holds the account and looks up every price; this only shows it.
// Uses state, el, $, money, pct, dollars, saved and remember from the scripts before it.
"use strict";

let paperData = null, paperBusy = false, paperAt = 0, paperCoin = null, restartArmed = 0, paperAsk = 0;
const newKey = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
  (b) => b.toString(16).padStart(2, "0")).join("");
const usd = (x) => x === null ? "—" : "$" + x.toLocaleString(undefined,
  { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const tone = (x) => x === null || Math.abs(x) < 0.005 ? "" : x < 0 ? "down" : "up";
const change = (x) => x === null ? "—" : dollars(x);

function paperSay(text, bad) {
  $("paper-message").textContent = text;
  $("paper-message").className = "paper-message" + (bad ? " bad" : "");
}

function paperStat(label, value, cls, note) {
  const box = el("div");
  box.append(el("small", "", label), el("strong", cls, value), el("span", "", note));
  return box;
}

function paperNote(d) {
  if (!d.count) return "";
  const done = d.sales ? `${d.wins} of ${d.sales} finished ${d.sales === 1 ? "sale" : "sales"} made money. ` : "";
  return done + (d.sales < d.min_sales
    ? `It is too early to judge: a few good trades can be luck. Look again after ${d.min_sales} sales.`
    : "Doing nothing would be $0.00, so compare with that and with holding Bitcoin.") +
    " A practice profit does not mean real trades will profit.";
}

function paperHolding(h) {
  const row = el("tr"), name = el("th", "", h.name), sell = el("td");
  name.scope = "row";
  for (const [label, share] of [["Half", 0.5], ["All", 1]]) {
    const b = el("button", "show", label);
    b.type = "button";
    b.disabled = paperBusy;
    b.setAttribute("aria-label", `Sell ${label.toLowerCase()} of ${h.name}`);
    b.onclick = () => paperOrder({ pair: h.pair, side: "sell", share }, h.name);
    sell.append(b);
  }
  row.append(name, el("td", "", usd(h.cost)), el("td", "", usd(h.value)), el("td", tone(h.gain), change(h.gain)), sell);
  return row;
}

function paperTrade(t) {
  const row = el("tr"), when = el("th", "", new Date(t.at * 1000).toLocaleString([],
    { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }));
  when.scope = "row";
  row.append(when, el("td", "", `${t.side === "buy" ? "Bought" : "Sold"} ${usd(t.qty * t.price)} of ${t.pair.replace(/USDT$/, "")}`),
    el("td", "", money(t.price)), el("td", "", usd(t.fee)), el("td", tone(t.gain), change(t.gain)));
  return row;
}

function renderPaper() {
  const d = paperData, name = state.coin?.name;
  $("paper-buy").textContent = paperBusy ? "Working…" : name ? `Buy ${name}` : "Buy";
  $("paper-buy").disabled = paperBusy || !d || !name;
  $("paper-cash").textContent = d ? `You have ${usd(d.cash)} of pretend cash.` : "";
  $("paper-stats").replaceChildren(...(d?.count ? [
    paperStat("Account now", usd(d.value), "", `Started with ${usd(d.start)}`),
    paperStat("Gain or loss", change(d.gain), tone(d.gain), "After fees, if you sold everything now"),
    paperStat("Just holding Bitcoin", change(d.btc_gain), tone(d.btc_gain), "All of it, since your first trade"),
    paperStat("Fees paid", usd(d.fees), "", `${pct(d.fee, 1)} on every buy and sell`)] : []));
  $("paper-held").hidden = !d?.holdings.length;
  $("paper-rows").replaceChildren(...(d?.holdings ?? []).map(paperHolding));
  $("paper-note").textContent = d ? paperNote(d) : "";
  $("paper-more").hidden = !d?.count;
  $("paper-trades").replaceChildren(...(d?.trades ?? []).map(paperTrade));
  $("paper-restart").textContent = restartArmed > Date.now() ? "Yes, start over" : "Start over";
}

async function paperAskServer(path, body) {
  const r = await fetch("/api/paper" + path, { signal: AbortSignal.timeout(20000), ...(body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  const reply = await r.json().catch(() => null);
  if (!r.ok || !reply) throw Object.assign(new Error(), { text: typeof reply?.detail === "string" ? reply.detail : null });
  return reply;
}

async function loadPaper() {
  const id = ++paperAsk;
  paperAt = Date.now();
  let got = null;
  try { got = await paperAskServer(""); } catch { /* an old value must never look current */ }
  // An answer that a trade or a later question overtook is out of date.
  if (id !== paperAsk || paperBusy) return;
  if (got && $("paper-message").textContent === "The practice account can't be reached. Trying again…") paperSay("");
  if (!got) paperSay("The practice account can't be reached. Trying again…", true);
  paperData = got;
  renderPaper();
}

// Sends one order. If the answer gets lost, the same key is sent again: the server makes a
// trade only once per key, so asking twice is safe.
async function paperChange(path, body, done) {
  if (paperBusy) return;
  paperBusy = true;
  paperAsk++;
  paperSay("");
  renderPaper();
  let result = null, text = null;
  for (let tries = 0; tries < 2 && !result && !text; tries++) {
    try { result = await paperAskServer(path, body); } catch (e) { text = e.text; }
  }
  paperBusy = false;
  if (result) paperData = result;
  paperSay(result ? done(result) : text ?? "No answer, so check the list below before you try again.", !result);
  paperAt = result ? Date.now() : 0;
  renderPaper();
}

function paperOrder(order, name) {
  return paperChange("/trade", { ...order, key: newKey() }, (d) => {
    const t = d.trades[0];
    return `${t.side === "buy" ? "Bought" : "Sold"} ${usd(t.qty * t.price)} of ${name} at ${money(t.price)}. Fee ${usd(t.fee)}.` +
      (t.gain === null ? "" : ` Result: ${dollars(t.gain)}.`);
  });
}

$("paper-amount").value = saved("practice", 100);
$("paper-buy").onclick = () => {
  const amount = Number($("paper-amount").value), least = paperData?.min_usd ?? 10;
  if (!state.coin || !(amount >= least && amount <= 1e6)) {
    paperSay(`Enter an amount from $${least} to $1,000,000.`, true);
    return;
  }
  remember("practice", amount);
  return paperOrder({ pair: state.coin.pair, side: "buy", usd: amount }, state.coin.name);
};
$("paper-restart").onclick = () => {
  if (restartArmed <= Date.now()) {
    restartArmed = Date.now() + 6000;
    renderPaper();
    return;
  }
  restartArmed = 0;
  return paperChange("/restart", {}, () => "You have a new $10,000 practice account.");
};
renderPaper();
setInterval(() => {
  if (restartArmed && restartArmed <= Date.now()) { restartArmed = 0; renderPaper(); }
  if (state.coin !== paperCoin) { paperCoin = state.coin; renderPaper(); }
  if (!paperBusy && !document.hidden && Date.now() - paperAt > 10000) loadPaper();
}, 500);
