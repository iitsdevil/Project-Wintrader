// The loss calculator: hand-worked sums, bad input, and no stale numbers.
// Run with node tests/loss_calc.cjs.
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm");
const base = "src/wintrader/web/static/";
const make = (tag, cls, text) => ({ tag, className: cls || "", textContent: text ?? "", children: [],
  style: {}, value: "", setAttribute() {}, querySelector() { return null; },
  append(...x) { this.children.push(...x); }, replaceChildren(...x) { this.children = x; } });
const nodes = {};
for (const [, id] of fs.readFileSync(base + "index.html", "utf8").matchAll(/id="([^"]+)"/g)) nodes[id] = make();

const now = Date.now() / 1000, kept = {};
const BTC = { name: "BTC", pair: "BTCUSDT" }, JUP = { name: "JUP", pair: "JUPUSDT" };
const frame = (horizon, label, down, up, worst, since) => ({ horizon, label,
  typical_move: 0.003, range_tested: 0.8, live: { n: 0, in_range: 0 },
  range: { low: 1, high: 2, down, up, from: now - 60, until: now + 600 }, worst: { move: worst, since } });
const btc = () => ({ action: "wait", basis: "own", cost: 0.002, min_live: 30, horizons: [
  frame("5m", "5 minutes", -0.002, 0.0025, -0.0989, 2021),
  frame("15m", "15 minutes", -0.003, 0.0015, -0.1333, 2021),
  frame("1h", "1 hour", -0.01, 0.006, -0.2238, 2021),
  frame("4h", "4 hours", -0.02, 0.015, -0.2587, 2021)] });
const state = { coin: BTC, overlay: "1h" };
let reply = btc();
const ctx = vm.createContext({ state, $: (id) => nodes[id], el: make, money: (p) => "$" + p,
  pct: (x, d = 0) => (100 * x).toFixed(d) + "%", saved: (k, f) => kept[k] ?? f,
  remember: (k, v) => { kept[k] = v; }, segment() {}, drawRange() {}, renderPulse() {}, chart: undefined,
  latestBar: null, AbortSignal, setInterval() {}, document: { body: { classList: { toggle() {} } } },
  fetch: async () => { if (!reply) throw new Error("offline"); return { ok: true, json: async () => reply }; } });
vm.runInContext(fs.readFileSync(base + "simple.js", "utf8"), ctx);

const cells = () => nodes["loss-rows"].children.map((r) => r.children.map((c) => c.textContent));
const type = (text) => { nodes["loss-amount"].value = text; nodes["loss-amount"].oninput(); };
const empty = () => cells().every((r) => r.slice(1).every((c) => c === "—"));

(async () => {
  assert.equal(nodes["loss-amount"].value, 100);
  assert.ok(empty(), "no numbers before data arrives");
  assert.match(nodes["loss-note"].textContent, /Waiting for live data/);

  // $100: 100 x (-1% - 0.2%) = -$1.20, 100 x (0.6% - 0.2%) = +$0.40, and so on.
  await ctx.loadSimple();
  assert.deepEqual(cells(), [["5 minutes", "−$0.40", "+$0.05", "−$10.09"], ["15 minutes", "−$0.50", "−$0.05", "−$13.53"],
    ["1 hour", "−$1.20", "+$0.40", "−$22.58"], ["4 hours", "−$2.20", "+$1.30", "−$26.07"]]);
  assert.equal(nodes["loss-rows"].children[1].children[2].className, "down");
  assert.equal(nodes["loss-rows"].children[2].children[2].className, "up");
  assert.equal(nodes["loss-tip"].textContent, "After fees, even the good result is a loss for 15 minutes.");
  assert.match(nodes["loss-note"].textContent, /8 in 10.*1 in 10.*from 2021 to February 2026.*0\.20%.*not which way/);

  // Amounts: each result scales, large ones drop the cents, and bad input shows no numbers.
  type("2500");
  assert.deepEqual(cells()[2], ["1 hour", "−$30.00", "+$10.00", "−$564.50"]);
  type("1000000");
  assert.deepEqual(cells()[2], ["1 hour", "−$12,000", "+$4,000", "−$225,800"]);
  assert.equal(kept.amount, 1000000);
  for (const bad of ["", "0", "0.5", "-5", "1000001", "1e99", "abc"]) {
    type(bad);
    assert.ok(empty(), `no numbers for "${bad}"`);
    assert.match(nodes["loss-error"].textContent, /Enter an amount/);
    assert.equal(nodes["loss-tip"].textContent, "");
  }
  assert.equal(kept.amount, 1000000, "a bad amount is not remembered");
  type("100");
  assert.equal(nodes["loss-error"].textContent, "");

  // A refresh keeps what was typed. A finished or missing range shows no result.
  nodes["loss-amount"].value = "250";
  reply = btc();
  reply.horizons[1].range = null;
  reply.horizons[2].range.until = now - 1;
  await ctx.loadSimple();
  assert.equal(nodes["loss-amount"].value, "250");
  assert.deepEqual(cells()[1], ["15 minutes", "—", "—", "−$33.83"]);
  assert.deepEqual(cells()[2].slice(1, 3), ["—", "—"]);
  assert.deepEqual(cells()[3].slice(1, 3), ["−$5.50", "+$3.25"]);

  // Switching coin clears the old coin's numbers before the new ones arrive.
  type("100");
  state.coin = JUP;
  reply = btc();
  reply.horizons.forEach((h) => { h.worst = { move: -0.7, since: 2024 }; });
  const loading = ctx.loadSimple();
  assert.ok(empty(), "no BTC numbers under JUP");
  assert.equal(nodes["loss-coin"].textContent, "JUP");
  await loading;
  assert.equal(cells()[0][3], "−$70.20");
  assert.match(nodes["loss-note"].textContent, /from 2024 to/);

  // Without the old-data file there is no worst case, and nothing claims one.
  reply.horizons.forEach((h) => { h.worst = null; });
  await ctx.loadSimple();
  assert.deepEqual(cells().map((r) => r[3]), ["—", "—", "—", "—"]);
  assert.doesNotMatch(nodes["loss-note"].textContent, /Worst seen/);

  // Rows follow their timeframe, never their position in the reply.
  assert.match(nodes["loss-tested"].textContent, /BTC, SOL and JUP/);
  reply = btc();
  reply.horizons.reverse();
  await ctx.loadSimple();
  assert.deepEqual(cells().map((r) => r[1]), ["−$0.40", "−$0.50", "−$1.20", "−$2.20"]);

  // A searched coin quotes the other coins' test, with no worst case or live score of its own.
  const words = (n) => [n.textContent ?? n, ...(n.children || []).map(words)].join(" ");
  reply = { ...btc(), basis: "similar" };
  reply.horizons.forEach((h) => { h.worst = null; });
  await ctx.loadSimple();
  assert.match(nodes["loss-tested"].textContent, /55 sample coins, not on every coin/);
  assert.match(words(nodes.untested), /no separate test result/);
  assert.match(words(nodes["plain-cards"]), /80% of the time across 55 sample coins/);
  assert.doesNotMatch(words(nodes["plain-cards"]), /BTC, SOL and JUP|Live/);
  assert.deepEqual(cells()[0], ["5 minutes", "−$0.40", "+$0.05", "—"]);

  // A coin without a range says so and shows none.
  reply = { ...btc(), basis: "none" };
  reply.horizons.forEach((h) => { h.worst = h.range = null; });
  await ctx.loadSimple();
  assert.match(words(nodes.untested), /No price range for this coin/);
  assert.doesNotMatch(words(nodes["plain-cards"]), /Likely price|80%/);

  // The card shows the tightened range for its closing time. The calculator keeps the first one.
  reply = btc();
  reply.horizons[2] = { ...reply.horizons[2], now: { low: 1.4, high: 1.8, at: now }, now_tested: 0.81 };
  state.lastPrice = 1.9;
  await ctx.loadSimple();
  const hour = nodes["plain-cards"].children[2];
  assert.match(words(hour), /\$1\.4 – \$1\.8/);
  assert.match(words(hour), /60% narrower than at the start.*Held 81%/);
  assert.match(words(hour), /Price is above the likely range now/);
  assert.match(words(hour), /\d+:\d\d left/);
  assert.equal(cells()[2][1], "−$1.20");
  state.lastPrice = 1.5;
  ctx.tickBars();
  assert.match(words(hour), /Price is inside now/);

  // Losing the connection clears everything.
  reply = null;
  await ctx.loadSimple();
  assert.ok(empty(), "no numbers while offline");
  assert.match(nodes["loss-note"].textContent, /Waiting for live data/);

  assert.equal(ctx.dollars(-0.004), "$0.00");
  assert.equal(ctx.dollars(999.5), "+$999.50");
  console.log("Loss calculator: sums, bad amounts, refresh, coin switch and lost connection passed");
})().catch((e) => { console.error(e); process.exit(1); });