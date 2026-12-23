// The scoreboard and the popular-coin list. Run with node tests/market_list.cjs.
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm");
const make = (tag, cls, text) => ({ tag, className: cls || "", textContent: text ?? "", children: [], attrs: {},
  setAttribute(k, v) { this.attrs[k] = v; }, append(...x) { this.children.push(...x); },
  replaceChildren(...x) { this.children = x; } });
const nodes = {};
for (const [, id] of fs.readFileSync("src/wintrader/web/static/index.html", "utf8").matchAll(/id="([^"]+)"/g)) nodes[id] = make();
const BTC = { name: "BTC", pair: "BTCUSDT" }, state = { coin: BTC, coins: [BTC] }, picked = [], kept = {};
let online = true;
const recent = [true, false, true].map((inside, i) => ({ until: 1e9 + i, low: 1, high: 2, close: 1.5, inside }));
const coins = Array.from({ length: 30 }, (_, i) => ({ name: "C" + i, pair: `C${i}USDT`, full: "", price: 1, change: i % 2 ? -0.01 : 0.02 }));
coins[0] = { ...coins[0], name: "BTC", pair: "BTCUSDT" };
const ctx = vm.createContext({ state, $: (id) => nodes[id], el: make, money: (p) => "$" + p, window: {},
  pct: (x, d = 0) => (100 * x).toFixed(d) + "%", saved: (k, f) => f, remember: (k, v) => { kept[k] = v; },
  pickCoin: (c) => picked.push(c), setInterval() {}, document: { hidden: false }, AbortSignal,
  fetch: async (path) => { if (!online) throw new Error("offline"); return { ok: true, json: async () =>
    path.includes("score") ? [{ label: "5 minutes", n: 3, in_range: 2, recent }, { label: "1 hour", n: 50, in_range: 40, recent: [] }] : coins }; } });
vm.runInContext(fs.readFileSync("src/wintrader/web/static/market.js", "utf8"), ctx);
const tiles = () => nodes["market-tiles"].children, name = (t) => t.children[0].children[0].textContent;
(async () => {
  await ctx.loadScore();
  const [five, hour] = nodes["score-rows"].children;
  assert.equal(nodes.score.hidden, false);
  assert.deepEqual(five.children[1].children.map((d) => d.className), ["dot-in", "dot-out", "dot-in"], "misses are shown");
  assert.equal(five.children[2].textContent, "2 of 3 inside", "no percentage from a handful");
  assert.equal(hour.children[2].textContent, "40 of 50 inside (80%)");

  await ctx.loadMarket();
  assert.equal(tiles().length, 16);
  assert.match(nodes["market-note"].textContent, /15 of the 30.*not a forecast/);
  tiles()[0].children[0].onclick();
  assert.equal(picked[0], BTC, "a tested coin opens its full page");
  tiles()[1].children[0].onclick();
  assert.equal(picked[1].extra, true);
  ctx.toggleStar("C29");
  assert.equal(name(tiles()[0]), "C29", "favourites come first");
  assert.equal(kept.stars.join(), "C29");
  ctx.toggleStar("C29");
  assert.equal(name(tiles()[0]), "BTC");

  online = false;
  await ctx.loadMarket();
  assert.equal(tiles().length, 0, "old prices are not left on screen");
  assert.match(nodes["market-note"].textContent, /not available/);
  state.coin = { name: "DOGE", pair: "DOGEUSDT", extra: true };
  await ctx.loadScore();
  assert.equal(nodes.score.hidden, true, "a searched coin has no scoreboard");
  console.log("Scoreboard and popular coins passed");
})().catch((e) => { console.error(e); process.exit(1); });
