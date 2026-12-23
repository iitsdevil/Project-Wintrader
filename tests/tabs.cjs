// The Advanced pages: every panel has a page, and the Studio loads only when it is opened.
// Run with node tests/tabs.cjs.
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm");
const base = "src/wintrader/web/static/", page = fs.readFileSync(base + "index.html", "utf8");
const make = (tag, cls, text) => ({ tag, textContent: text ?? "", children: [], attrs: {}, dataset: {}, style: {},
  setAttribute(k, v) { this.attrs[k] = v; }, append(...x) { this.children.push(...x); }, focus() { this.focused = true; } });
const nodes = { tabs: make("nav"), "studio-frame": make("iframe") }, kept = { tab: "nonsense" }, timers = [];
let simple = true;
const body = { dataset: {}, classList: { contains: () => simple } };
const state = { coin: { pair: "SOLUSDT" } };
vm.runInContext(fs.readFileSync(base + "tabs.js", "utf8"), vm.createContext({ state, $: (id) => nodes[id],
  el: make, saved: (k, f) => kept[k] ?? f, remember: (k, v) => { kept[k] = v; }, document: { body },
  setInterval: (f) => timers.push(f), ResizeObserver: class { observe() {} } }));
const tabs = nodes.tabs.children, frame = nodes["studio-frame"], names = tabs.map((b) => b.dataset.name);

assert.equal(body.dataset.view, "chart", "an unknown saved page falls back to the chart");
for (const name of names) assert.ok(page.includes(`data-tab="${name}"`), name + " has content");
for (const [, name] of page.matchAll(/data-tab="([^"]+)"/g)) assert.ok(names.includes(name), name + " has a button");
const css = fs.readFileSync(base + "app.css", "utf8");
for (const name of names) assert.ok(css.includes(`[data-view=${name}] [data-tab]:not([data-tab=${name}])`), name);

assert.ok(!page.includes("/forward-15m"), "only the preview program serves the trial scorecard");
tabs[3].onclick();
assert.equal(kept.tab, "record");
assert.deepEqual(tabs.map((b) => b.attrs["aria-selected"]), ["false", "false", "false", "true", "false"]);
assert.equal(frame.src, undefined, "the Simple view never loads the Studio");
simple = false;
timers[0]();
assert.equal(frame.src, "/studio?inside=1");

let changes = 0;
const pick = { value: "BTCUSDT", options: [], dispatchEvent() { changes++; } };
frame.contentDocument = { getElementById: () => pick };
timers[0]();
assert.equal(changes, 0, "waits until the Studio has its coins");
nodes.tabs.onkeydown({ key: "ArrowRight" });
assert.equal(body.dataset.view, "practice");
nodes.tabs.onkeydown({ key: "ArrowRight" });
assert.equal(body.dataset.view, "chart");
assert.ok(tabs[0].focused);
console.log("Pages: content, saved choice, keyboard and lazy Studio passed");
