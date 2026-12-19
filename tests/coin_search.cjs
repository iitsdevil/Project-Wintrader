// The coin search box: matching, keyboard and mouse. Run with node tests/coin_search.cjs.
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm");
const make = (tag, cls, text) => ({ tag, className: cls || "", textContent: text ?? "", children: [],
  value: "", attrs: {}, setAttribute(k, v) { this.attrs[k] = v; },
  append(...x) { this.children.push(...x); }, replaceChildren(...x) { this.children = x; } });
const nodes = { "coin-search": make(), "coin-results": make() };
const BTC = { name: "BTC", pair: "BTCUSDT" };
const list = [["BTC", "Bitcoin"], ["SOL", "Solana"], ["DOGE", "Dogecoin"], ["PEPE", "Pepe"], ["BCH", "Bitcoin Cash"],
  ["WBTC", "Wrapped Bitcoin"], ["S", "Sonic"], ["1MBABYDOGE", "1M x BABYDOGE"]]
  .map(([name, full]) => ({ name, full, pair: name + "USDT" }));
let online = false, requests = 0;
const ctx = vm.createContext({ state: { coins: [BTC] }, $: (id) => nodes[id], el: make,
  fetch: async () => { requests++; if (!online) throw new Error("offline"); return { ok: true, json: async () => list }; } });
vm.runInContext(fs.readFileSync("src/wintrader/web/static/search.js", "utf8"), ctx);
const names = (q) => ctx.matchCoins(list, q).map((c) => c.name).join();
const input = nodes["coin-search"], box = nodes["coin-results"];
const type = (text) => { input.value = text; return input.oninput(); };
const key = (k) => input.onkeydown({ key: k, preventDefault() {} });
const options = () => box.children.map((li) => li.children[0]?.textContent);

(async () => {
  assert.equal(names("doge"), "DOGE,1MBABYDOGE");
  assert.equal(names("Dogecoin"), "DOGE");
  assert.equal(names("bitcoin"), "BTC,BCH,WBTC");
  assert.equal(names("s"), "S,SOL,BCH", "exact ticker first");
  for (const q of ["PEPEUSDT", "pepe/usdt", " pepe "]) assert.equal(names(q), "PEPE");
  assert.equal(names("zzz"), "");

  const picked = [];
  const search = ctx.setupSearch((c) => picked.push(c));
  await type("doge");
  assert.match(box.children[0].textContent, /Can't reach Binance/);
  online = true;
  await type("doge");
  assert.deepEqual(options(), ["DOGE", "1MBABYDOGE"]);
  assert.equal(requests, 2, "a failed list is asked for again");
  await key("ArrowDown");
  await key("ArrowDown");
  assert.equal(input.attrs["aria-activedescendant"], "coin-option-0", "arrows wrap around");
  await key("Enter");
  assert.equal(picked[0].name, "DOGE");
  assert.equal(picked[0].extra, true);
  assert.equal(input.value, "");
  assert.equal(box.hidden, true);

  await type("bitcoin");
  box.children[0].onmousedown({ preventDefault() {} });
  assert.equal(picked[1], BTC, "a tested coin opens its full page");
  await type("zzz");
  assert.match(box.children[0].textContent, /No coin called "zzz"/);
  await key("Enter");
  assert.equal(picked.length, 2, "Enter on no match does nothing");
  await key("Escape");
  assert.equal(box.hidden, true);

  // Fast typing: an answer for older text never replaces the newer one.
  const slow = type("pepe");
  const quick = type("sol");
  await Promise.all([slow, quick]);
  assert.deepEqual(options(), ["SOL"]);
  assert.equal((await search.find("DOGE")).pair, "DOGEUSDT");
  assert.equal(await search.find("NOPE"), undefined);
  assert.equal(requests, 2, "the list is fetched once");
  console.log("Coin search: matching, keyboard, mouse, outage and fast typing passed");
})().catch((e) => { console.error(e); process.exit(1); });
