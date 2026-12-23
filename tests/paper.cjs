// The practice panel: what it shows, bad amounts, double clicks, lost answers, starting over.
// Run with node tests/paper.cjs.
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm");
const base = "src/wintrader/web/static/";
const make = (tag, cls, text) => ({ tag, className: cls || "", textContent: text ?? "", children: [],
  setAttribute() {}, append(...x) { this.children.push(...x); }, replaceChildren(...x) { this.children = x; } });
const nodes = {}, kept = {}, sent = [], timers = [];
for (const [, id] of fs.readFileSync(base + "index.html", "utf8").matchAll(/id="([^"]+)"/g)) nodes[id] = make();
const empty = { start: 10000, cash: 10000, value: 10000, gain: 0, btc_gain: null, fees: 0, fee: 0.001, sales: 0,
  wins: 0, min_sales: 30, min_usd: 10, holdings: [], count: 0, trades: [], earlier_accounts: 0 };
const bought = { ...empty, cash: 9900, value: 9999.8, gain: -0.2, btc_gain: 12, fees: 0.1, count: 1,
  holdings: [{ pair: "BTCUSDT", name: "BTC", qty: 1, cost: 100, value: 99.8, gain: -0.2 }],
  trades: [{ at: 1, pair: "BTCUSDT", side: "buy", qty: 1, price: 99.9, fee: 0.1, gain: null }] };
let reply = async () => ({ ok: true, json: async () => empty }), now = 1e12;
class Clock extends Date { static now() { return now; } }
const ctx = vm.createContext({ state: { coin: { name: "BTC", pair: "BTCUSDT" } }, $: (id) => nodes[id], el: make,
  money: (p) => "$" + p, pct: (x, d = 0) => (100 * x).toFixed(d) + "%", saved: (k, f) => kept[k] ?? f,
  dollars: (x) => (x < 0 ? "−" : "+") + "$" + Math.abs(x).toFixed(2), remember: (k, v) => { kept[k] = v; },
  crypto, AbortSignal, Date: Clock, document: { hidden: false }, setInterval: (f) => timers.push(f),
  fetch: (url, o) => { sent.push([url, o?.body && JSON.parse(o.body)]); return reply(url, o); } });
vm.runInContext(fs.readFileSync(base + "paper.js", "utf8"), ctx);
const settle = () => new Promise((r) => setTimeout(r, 5));
const stats = () => nodes["paper-stats"].children.map((c) => c.children[1].textContent);

(async () => {
  assert.equal(nodes["paper-buy"].disabled, true, "no buying before the account arrives");
  timers[0]();
  await settle();
  assert.equal(nodes["paper-buy"].textContent, "Buy BTC");
  assert.deepEqual([stats().length, nodes["paper-held"].hidden, nodes["paper-more"].hidden], [0, true, true]);

  const before = sent.length;
  for (const bad of ["", "9", "-5", "abc", "1000001"]) {
    nodes["paper-amount"].value = bad;
    nodes["paper-buy"].onclick();
    assert.match(nodes["paper-message"].textContent, /Enter an amount/);
  }
  assert.equal(sent.length, before, "bad amounts are never sent");

  // A double click sends one order, and the order carries no price.
  nodes["paper-amount"].value = "100";
  reply = async () => ({ ok: true, json: async () => bought });
  const first = nodes["paper-buy"].onclick();
  assert.equal(nodes["paper-buy"].disabled, true);
  nodes["paper-buy"].onclick();
  await first;
  assert.equal(sent.length, before + 1);
  assert.deepEqual(Object.keys(sent.at(-1)[1]).sort(), ["key", "pair", "side", "usd"]);
  assert.deepEqual(stats(), ["$9,999.80", "−$0.20", "+$12.00", "$0.10"]);
  assert.match(nodes["paper-message"].textContent, /Bought \$99\.90 of BTC/);
  assert.match(nodes["paper-note"].textContent, /too early to judge/);

  // A lost answer is asked again with the same key, so it cannot trade twice.
  let lost = true;
  reply = async () => { if (lost) { lost = false; throw new Error("offline"); } return { ok: true, json: async () => bought }; };
  await nodes["paper-rows"].children[0].children[4].children[1].onclick();
  const [a, b] = sent.slice(-2).map((s) => s[1]);
  assert.deepEqual(a, b);
  assert.deepEqual([a.side, a.share], ["sell", 1]);

  // A refusal shows the server's words and is not repeated.
  reply = async () => ({ ok: false, json: async () => ({ detail: "You only have $1.00" }) });
  const count = sent.length;
  await nodes["paper-buy"].onclick();
  assert.equal(sent.length, count + 1);
  assert.equal(nodes["paper-message"].textContent, "You only have $1.00");

  // No connection: old values disappear and buying stops.
  reply = async () => { throw new Error("offline"); };
  now += 20000;
  timers[0]();
  await settle();
  assert.equal(stats().length, 0);
  assert.equal(nodes["paper-buy"].disabled, true);

  // Starting over needs a second click, and the first one expires.
  reply = async () => ({ ok: true, json: async () => empty });
  const calls = sent.length;
  nodes["paper-restart"].onclick();
  assert.equal(nodes["paper-restart"].textContent, "Yes, start over");
  now += 7000;
  nodes["paper-restart"].onclick();
  assert.equal(sent.length, calls, "an expired first click does not count");
  await nodes["paper-restart"].onclick();
  assert.equal(sent.at(-1)[0], "/api/paper/restart");
  console.log("Practice: display, bad amounts, double click, lost answer, outage and restart passed");
})().catch((e) => { console.error(e); process.exit(1); });
