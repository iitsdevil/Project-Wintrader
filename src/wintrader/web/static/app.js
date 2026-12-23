// Wintrader site: live spot price chart from Binance plus the model's forecasts.
// Live prices come straight from Binance's public stream (no key); forecasts come from
// this server and refresh every minute. All dynamic text is set with textContent.
"use strict";

const STREAM = "wss://stream.binance.com:443/stream?streams=";
const INTERVALS = ["1m", "5m", "15m", "1h", "4h", "1d"];
const CANDLES = 1200; // loaded per chart
const TZ = -new Date().getTimezoneOffset() * 60; // chart shows local time
const state = { coins: [], coin: null, interval: "5m", overlay: "5m", overview: null,
  ws: null, wsTimer: null, retry: 0, lines: [], lastPrice: null };

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
// Tiny prices (PEPE, SHIB) get enough digits to show three that matter.
function decimals(p) {
  return p >= 1000 ? 2 : p >= 1 ? 3 : p >= 0.1 ? 4 : p >= 0.01 ? 5 : p >= 0.0001 || !(p > 0) ? 6 :
    Math.min(12, 2 - Math.floor(Math.log10(p)));
}
function money(p) {
  if (p === null || p === undefined || !isFinite(p)) return "—";
  const d = decimals(Math.abs(p));
  return "$" + p.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}
function pct(x, digits = 0) { return (100 * x).toFixed(digits) + "%"; }
function localTime(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short",
    hour: "2-digit", minute: "2-digit" });
}
function ago(iso) {
  const min = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (min < 90) return `${min} min ago`;
  if (min < 48 * 60) return `${Math.round(min / 60)} hours ago`;
  return `${Math.round(min / 1440)} days ago`;
}

// ------------------------------------------------------------------------ chart
const chart = window.LightweightCharts?.createChart($("chart"), {
  autoSize: true,
  layout: { background: { color: "#111a2e" }, textColor: "#93a0bb" },
  grid: { vertLines: { color: "#1b2742" }, horzLines: { color: "#1b2742" } },
  timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#24314f",rightOffset:18 },
  rightPriceScale: { borderColor: "#24314f" },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
});
const candles = chart?.addCandlestickSeries({
  upColor: "#22c55e", downColor: "#ef4444", borderVisible: false,
  wickUpColor: "#22c55e", wickDownColor: "#ef4444",
});

function toBar(c) { return { time: c.time + TZ, open: c.open, high: c.high, low: c.low, close: c.close, volume:c.volume }; }

let latestBar = null, hoveredBar = null, displayedBar = null;
function showBar() {
  const bar = hoveredBar || latestBar;
  if (!bar) {
    displayedBar = null;
    $("ohlc").className = "ohlc hidden";
    return;
  }
  if (displayedBar && ["time","open","high","low","close"].every(k => displayedBar[k] === bar[k])) return;
  displayedBar = bar;
  const delta = bar.close - bar.open;
  const sign = delta > 0 ? "+" : delta < 0 ? "−" : "";
  const precision = decimals(bar.open);
  const format = n => n.toLocaleString(undefined, {minimumFractionDigits:precision, maximumFractionDigits:precision});
  $("ohlc").className = "ohlc" + (delta > 0 ? " up" : delta < 0 ? " down" : "");
  for (const key of ["open","high","low","close"]) $("bar-"+key).textContent = format(bar[key]);
  const fraction = Math.abs(delta) / bar.open;
  const digits = fraction && fraction < .00005 ? Math.ceil(-Math.log10(fraction))-2 : 2;
  $("bar-change").textContent = sign + format(Math.abs(delta)) + " (" + sign + pct(fraction,digits) + ")";
  $("bar-time").textContent = state.interval + " · " + localTime((bar.time-TZ)*1000);
}

chart?.subscribeCrosshairMove(event => {
  hoveredBar = event.seriesData.get(candles) ?? null;
  showBar();
  studies.describe(hoveredBar||latestBar);
});

async function loadCandles(id) {
  const coin = state.coin;
  const res = await fetch(`/api/candles/${coin.pair}?interval=${state.interval}&limit=${CANDLES}`);
  if (!res.ok) throw new Error(`candles ${res.status}`);
  const rows = await res.json();
  if (id !== view) return;
  const bars = rows.map(toBar);
  latestBar = bars.at(-1);
  candles?.setData(bars);
  showBar();
  chart?.applyOptions({ localization: { priceFormatter: (p) => money(p).replace("$", "") } });
  candles?.applyOptions({ priceFormat: { type: "price", precision: decimals(rows.at(-1)?.close ?? 1),
    minMove: Math.pow(10, -decimals(rows.at(-1)?.close ?? 1)) } });
  studies.load(bars);
  showPrice(rows.at(-1).close);
  gaps.load(bars);
  connect();
  if(jupiter()) connectTrades(id);
}

const horizons = INTERVALS.slice(0, 5);
const stamp = seconds => new Date(seconds * 1000).toLocaleTimeString();
let batch = 0, view = 0, newsId = 0, lastTick = 0;
let pulses = {}, pending = new Set();

function activePulse(h, now=Date.now()/1000) {
  const a=pulses[h];
  return Number.isFinite(a?.origin) && Number.isFinite(a.target) &&
    a.origin<=now+3 && a.target>now && a.target>a.origin ? a : null;
}
function projectionSignal(a) {
  const p=a.projection, change=p.point/a.price-1;
  if(p.version!==2 || !Number.isFinite(change) || !Number.isFinite(p.error) || p.error<0 ||
     !Number.isFinite(p.baseline) || p.baseline<0 || !(a.price>0) || !(p.point>0))
    return {note:"Recent error comparison unavailable", change};
  if(p.error>=p.baseline) return {note:"Did not beat unchanged prices in recent replay", change};
  if(Math.abs(change)<=p.error || money(p.point)===money(a.price))
    return {note:"Estimated move is within recent error or rounds to zero", change};
  return {arrow:change>0?"↗":"↘", change};
}
function estimateLabel(a, signal=projectionSignal(a)) {
  return (signal.arrow ? signal.arrow+" " : "")+money(a.projection.point);
}
function showProbability(p) {
  return Number.isFinite(p) && p>=0 && p<=1;
}
let quoteAt=0, lastExchangeEvent=0, openedAt=0;
function updateDistance(){
  const a=activePulse(state.overlay),p=a?.projection;
  const live=$("distance");
  if(!live || !p) return;
  const remaining=Math.ceil(a.target-Date.now()/1000);
  if(remaining<=0){live.textContent="Close reached · refreshing";return;}
  const clock=[Math.floor(remaining/3600),Math.floor(remaining/60)%60,remaining%60]
    .map(n=>String(n).padStart(2,"0")).join(":");
  if(Date.now()-quoteAt>12000){live.textContent="Waiting for live quote · "+clock;return;}
  const gap=p.point/state.lastPrice-1;
  const outside=state.lastPrice>p.upper || state.lastPrice<p.lower;
  live.textContent=(outside?"Outside range · ":"")+(gap>0?"+":"")+pct(gap,3)+" from live · "+clock+" left";
}
function positionPointer(){
  const marker=$("pointer"), a=activePulse(state.overlay);
  marker.hidden=true;
  if(!chart || !latestBar || !a?.projection ||
     !candles.priceToCoordinate || Date.now()-quoteAt>12000) return;
  const scale=chart.timeScale(), x=scale.timeToCoordinate(latestBar.time);
  const y=candles.priceToCoordinate(a.projection.point);
  if(x==null || x<0 || x>scale.width() || y==null || y<15 || y>$("chart").clientHeight-15) return;
  marker.hidden=false;
  marker.style.left=Math.max(7,Math.min(x+18,scale.width()-marker.offsetWidth-4))+"px";
  marker.style.top=y+"px";
}
chart?.timeScale().subscribeVisibleLogicalRangeChange?.(positionPointer);
if(candles?.priceToCoordinate) setInterval(positionPointer,200);
function drawRange() {
  const h=state.overlay, a=activePulse(h), p=a?.projection;
  $("pointer").hidden=true;
  if(state.coin?.extra){
    if(!chart){$("chart-hint").textContent="Chart library unavailable"; return;}
    state.lines.forEach(l => candles.removePriceLine(l));
    state.lines = [];
    drawLikely(h);
    return;
  }
  $("outlook").textContent=h+" · Waiting for fresh indicator data";
  if(p){
    const signal=projectionSignal(a), {change}=signal;
    const direction=signal.arrow?(change>0?"Estimate leans up":"Estimate leans down"):"No clear edge";
    $("pointer").textContent=h+" "+estimateLabel(a,signal);
    const distance=el("span","");distance.id="distance";
    const block=(label,value,detail)=>{
      const box=el("div","forecast-block");
      box.append(el("small","",label),el("strong","",value),detail);
      return box;
    };
    const scored=p.version===2;
    const paired=scored && Number.isInteger(p.model_directional);
    $("outlook").replaceChildren(
      block(h+" experimental estimate · "+stamp(a.target),estimateLabel(a,signal),distance),
      block("Projected range",money(p.lower)+" – "+money(p.upper),
        el("span","",scored?p.covered+"/100 closes inside prior ranges":"Coverage unavailable")),
      block("From "+money(a.price)+(Number.isFinite(change)?" · "+(change>0?"+":"")+pct(change,3):""),direction,
        el("span","",signal.note || "Avg error "+pct(p.error,3)+" · unchanged "+pct(p.baseline,3))),
      block("Direction replay · last 100",paired && p.directional?p.correct+" / "+p.directional+" correct":paired?"No paired moves":"Pending",
        el("span","",paired && p.directional?"Reversal "+p.reversal+" / "+p.directional+" · same moves":"No reversal comparison")));
    updateDistance();
    positionPointer();
  }
  if (!chart) {
    $("chart").classList.add("hidden");
    $("chart-hint").textContent="Chart library unavailable · price and estimates run independently";
    return;
  }
  state.lines.forEach(l => candles.removePriceLine(l));
  state.lines = [];
  $("chart-hint").textContent = a?.target
    ? h + " · " + stamp(a.origin) + " → " + stamp(a.target) + " · P10 / median / P90 · reference " + money(a.price)
    : h + " · Range unavailable";
  if (!a?.target) return;
  // The simple view draws exactly the range its cards show.
  if(plainView()) {
    drawLikely(h);
    return;
  }
  const range=p?{low:p.lower,mid:p.point,high:p.upper}:a;
  if(p) $("chart-hint").textContent=h+" · Projected close "+stamp(a.target)+" · dashed range from similar candles · experimental";
  for (const [key, label, color] of [["low",p?"Low":"P10","#fb918b"],["mid",p?"Estimate":"P50","#74bfff"],["high",p?"High":"P90","#52dabe"]]) {
    state.lines.push(candles.createPriceLine({price:range[key], color, lineWidth:1,
      lineStyle:LightweightCharts.LineStyle.Dashed, axisLabelVisible:true, title:h+" "+label}));
  }
}

function drawLikely(h) {
  const shown=typeof likelyRange==="function" && likelyRange(h);
  $("chart-hint").textContent=shown?"Dashed lines: likely price range at "+stamp(shown.until)+" ("+h+"). About 8 in 10 closes land inside.":
    "No likely price range to draw right now.";
  if(shown) for(const [key,label] of [["low","Likely low"],["high","Likely high"]])
    state.lines.push(candles.createPriceLine({price:shown[key],color:"#74bfff",lineWidth:1,
      lineStyle:LightweightCharts.LineStyle.Dashed,axisLabelVisible:true,title:label}));
}

let regimeData=[],holdingData=[],regimePeriod="Development",regimeFilter="All";
function regimeHistory(){
  const period=regimePeriod.toLowerCase();
  const holding=holdingData.filter(r=>r.period===period && r.pair===state.coin?.pair);
  $("holding-test").hidden=!holding.length;
  $("holding-rows").replaceChildren(...horizons.flatMap(h=>{
    const get=key=>holding.find(r=>r.h===h && r.rule===key);
    const avg=r=>r?.trades?pct(r.net_sum/r.trades,3):"—";
    const r=get("score");
    if(!r)return [];
    const tr=el("tr");
    tr.append(...[h,avg(get("trend")),avg(get("base")),avg(r),r.trades,
      r.trades?pct(r.wins/r.trades,1):"—",r.trades?pct(r.stress_sum/r.trades,3):"—",
      r.trades?pct(r.drawdown,2):"—"].map(v=>el("td","",v)));
    return [tr];
  }));
  const rows=regimeData.filter(r=>r.period===period && r.pair===state.coin?.pair && r.state===regimeFilter);
  const desc={development:"Annual replays through 13 Feb 2026",recent:"15 Nov – 14 Dec 2026 · frozen corrections",futures:"Matched futures subset · Mar 2024 and Dec 2025 where available"};
  $("regime-description").textContent=desc[period]+(rows.length?" · average net per long":" · No matching history");
  const net=(r,key)=>r[key+"_calls"]?pct(r[key+"_net"]/r[key+"_calls"]/10000,3):"—";
  $("regime-rows").replaceChildren(...horizons.map(h=>{
    const r=rows.find(x=>x.h===h), tr=el("tr");
    if (!r) return tr;
    const delta=r.n?(r.correct-r.original)*100/r.n:0;
    const values=[h,r.n.toLocaleString(),r.n?pct(r.original/r.n,2):"—",r.n?pct(r.correct/r.n,2):"—",
      r.n?(delta>0?"+":"")+delta.toFixed(3)+" pp":"—",net(r,"base"),net(r,"model"),r.filter_calls.toLocaleString(),net(r,"filter")];
    tr.append(...values.map(v=>el("td","",v)));
    return tr;
  }));
}
function regimeNow(){
  $("regime-live").replaceChildren(...horizons.map(h=>{
    const a=pulses[h],r=a?.target>Date.now()/1000?a.regime:null;
    const box=el("div","forecast-block");
    box.append(el("small","",h+" · "+(r?stamp(a.origin):"Pending")),el("strong","",r?.name||"—"),
      el("span","",r?"Volatility "+r.ratio.toFixed(2)+"× · trend "+pct(r.efficiency,0):"Updating"));
    return box;
  }));
  const f=observation?.futures;
  const net=(f?.events||[]).reduce((s,e)=>s+(e.side==="BUY"?e.n:-e.n),0);
  $("regime-pressure").textContent=f?.connected && Date.now()/1000-f.connected<25?
    "Live USD-M · "+(Math.abs(net)>=10?"Elevated liquidation pressure":"Below pressure threshold")+" · observed buys minus sells "+net+" over up to 1h · partial coverage":
    "Liquidation stream unavailable · price states only";
}
function renderPulse() {
  regimeNow();
  segment($("overlay"), horizons, state.overlay, select);
  segment($("strip"), horizons, state.overlay, select, h => {
    const a=activePulse(h);
    if(!a) return h+" · Pending";
    if(!a.projection) return h+" · Estimate only";
    const signal=projectionSignal(a);
    return h+(signal.arrow?" "+signal.arrow:" · No clear edge")+"\n"+money(a.projection.point);
  });
  function select(h) { state.overlay = h; renderPulse(); }
  $("pulse").replaceChildren(...horizons.map(h => {
    const a=activePulse(h), c=el("article","card"+(h===state.overlay?" selected":""));
    c.append(el("h3","",h+" · Next close"));
    if(!a) {
      c.append(el("b","","Wait"),el("small","",pulses[h]?.error || "Waiting for a fresh forecast…"));
      return c;
    }
    c.append(el("b","","Wait · edge unproven"));
    if(a.projection) {
      const signal=projectionSignal(a);
      c.append(el("strong","",estimateLabel(a,signal)),
        el("small","",signal.note?"Experimental estimate · no clear edge":"Experimental estimate"),
        el("small","","Indicator range "+money(a.projection.lower)+" – "+money(a.projection.upper)),el("hr"));
    }
    c.append(el("small","",showProbability(a.p)?
      "Uncalibrated price-only estimate: "+pct(a.p,1)+" up / "+pct(1-a.p,1)+" flat or down":
      "Price-only estimate unavailable"),el("hr"),
      el("small","","Close "+stamp(a.origin)+" → "+stamp(a.target)),
      el("span","",money(a.price)+" reference"),
      el("small","","P10 – P90"),el("span","",money(a.low)+" – "+money(a.high)),
      el("small","","Median "+money(a.mid)), el("hr"),
      el("span","","Last move "+pct(a.last,2)),
      el("span","","Volatility "+pct(a.sigma,2)),
      el("small","",a.matches+" matching moves"),
      el("small","","Cost scenario "+pct(a.cost,2)),
      el("small","",a.n ? "Timely calls correct "+a.right+"/"+a.n : "No timely outcomes"),
      ...(a.n && Number.isInteger(a.up) ? [
        el("small","","Always flat/down "+(a.n-a.up)+"/"+a.n),
        el("small","","Actual ↑ "+a.up+" · Flat "+a.flat+" · ↓ "+(a.n-a.up-a.flat))
      ] : []),
      el("small","",a.issued-a.origin>10 ? "Late snapshot · excluded from live score" : "Issued within 10s"),
      el("small","","Issued "+stamp(a.issued)+" · "+a.version));
    const f=observation?.shadow?.[h];
    if(f?.origin===a.origin) c.append(el("hr"),el("span","","Taker imbalance "+pct(f.imbalance,1)),
      el("small","",f.thin?"Above median price impact":"Normal or lower price impact"),
      el("small","",showProbability(f.joint)?"Uncalibrated flow test: "+pct(f.joint,1)+" up":
        "Flow test unavailable"));
    return c;
  }));
  drawRange();
}

function refreshPulse() {
  if(state.coin.extra) return;
  const id = batch, now = Date.now()/1000;
  for (const h of horizons) {
    if (pending.has(h) || pulses[h]?.target > now || pulses[h]?.retry > now) continue;
    pending.add(h);
    delete pulses[h];
    renderPulse();
    fetch("/api/pulse/"+state.coin.pair+"/"+h,{signal:AbortSignal.timeout(12000)})
      .then(async r => {
        const a = await r.json();
        if (!r.ok) throw Error(a.detail || "Source unavailable");
        if (a.target <= Date.now()/1000 || a.origin > Date.now()/1000 + 3) throw Error("Check clock or feed");
        if (batch===id) pulses[h]=a;
      }).catch(e => {
        if (batch===id) pulses[h]={error:e.message,retry:Date.now()/1000+10};
      }).finally(() => {
        if (batch===id) { pending.delete(h); renderPulse(); }
      });
  }
}

function resetChart() {
  const id = ++view;
  state.retry=0;
  resetTrades();
  clearTimeout(state.wsTimer);
  if (state.ws) { state.ws.onclose=null; state.ws.close(); state.ws=null; }
  latestBar = hoveredBar = null;
  quoteAt=lastExchangeEvent=0;
  openedAt=Date.now();
  updateDistance();
  studies.reset();
  gaps.reset();
  candles?.setData([]);
  showBar();
  $("price").textContent="—";
  setConn("", "Loading");
  function initialLoad() {
    if (id!==view) return;
    loadCandles(id).catch(() => {
      if (id!==view) return;
      setConn("down","Chart offline");
      state.wsTimer=setTimeout(initialLoad,5000);
    });
  }
  initialLoad();
}

const seconds = {"1m":60,"5m":300,"15m":900,"1h":3600,"4h":14400,"1d":86400};
function applyBar(bar) {
  if (latestBar && bar.time < latestBar.time) return;
  latestBar = bar;
  if (hoveredBar?.time === bar.time) hoveredBar = bar;
  candles?.update(bar);
  studies.update(bar);
  showBar();
  if(!jupiter() || !fresh(lastTradeAt)) showPrice(bar.close);
  gaps.update(bar);
}

// Only append completed candles missed during a disconnect. Never replace
// chart history or touch the user's time or price scales on a retry.
async function resumeStream(id) {
  if (id!==view || state.ws) return;
  const step = seconds[state.interval];
  const now = Math.floor(Date.now()/1000);
  const start = latestBar.time - TZ;
  if (now >= start + step) {
    const limit = Math.min(1000, Math.max(10, Math.floor((now-start)/step)+3));
    try {
      const url = "/api/candles/"+state.coin.pair+"?interval="+state.interval+"&limit="+limit;
      const res = await fetch(url,{signal:AbortSignal.timeout(5000)});
      if (!res.ok) throw Error("History unavailable");
      const rows = await res.json();
      if (id!==view) return;
      for (const row of rows) {
        if (row.time>=start && row.time+step<=now) applyBar(toBar(row));
      }
    } catch {
      // A history outage must not prevent the realtime stream from reconnecting.
    }
  }
  if (id===view) connect();
}

function retryStream(id) {
    if (id!==view) return;
  if(jupiter()) {candleRoute=1-candleRoute;jupiterStatus();}
  else {
    quoteAt=0;
    $("pointer").hidden=true;
    updateDistance();
    setConn("down","Stale · retrying");
  }
  clearTimeout(state.wsTimer);
    state.retry=Math.min(state.retry+1,5);
    state.wsTimer=setTimeout(()=>resumeStream(id),1000*2**state.retry);
}

function showPrice(p) {
  state.lastPrice = p;
  updateDistance();
  $("price").textContent = money(p);
  document.title = `${money(p)} ${state.coin.name} · Wintrader`;
}

function setConn(kind, text) {
  const c = $("conn");
  c.className = "conn " + kind;
  c.querySelector(".txt").textContent = text;
}

const HEARTBEAT="BTCUSDT";
const JUP_STREAMS=["wss://stream.binance.com:443/ws/","wss://data-stream.binance.vision/ws/"];
let tradeSocket=null, tradeRoute=0, candleRoute=0, tradeWaitAt=0, lastTradeAt=0;
let tradeNextAt=0, tradeFailures=0, lastTradeId=-1;
const jupiter=()=>state.coin?.pair==="JUPUSDT";
const fresh=(time,now=Date.now())=>time>0 && now-time<=12000;
function resetTrades(){
  if(tradeSocket){tradeSocket.onclose=null;tradeSocket.close();}
  tradeSocket=null;
  tradeRoute=candleRoute=tradeWaitAt=lastTradeAt=tradeNextAt=tradeFailures=0;
  lastTradeId=-1;
}
function jupiterStatus(now=Date.now()){
  if(fresh(lastExchangeEvent,now)) setConn("live","Live");
  else if(fresh(lastTradeAt,now)) setConn("live","Live price · chart reconnecting");
  else if(!lastExchangeEvent && !lastTradeAt && now-openedAt<12000) setConn("","Connecting");
  else {
    quoteAt=0;
    $("pointer").hidden=true;
    updateDistance();
    setConn("down","Stale · retrying");
  }
}
function retryTrade(ws){
  if(ws!==tradeSocket) return;
  tradeSocket=null;
  tradeRoute=1-tradeRoute;
  tradeFailures=Math.min(tradeFailures+1,5);
  tradeNextAt=Date.now()+1000*2**tradeFailures;
  jupiterStatus();
}
function connectTrades(id){
  if(id!==view || !jupiter() || tradeSocket) return;
  let ws;
  try {ws=new WebSocket(JUP_STREAMS[tradeRoute]+"jupusdt@trade");}
  catch {retryTrade(null);return;}
  tradeSocket=ws;
  tradeWaitAt=Date.now();
  ws.onmessage=msg=>{
    if(id!==view || ws!==tradeSocket) return;
    const d=JSON.parse(msg.data), now=Date.now(), price=Number(d.p);
    if(d.s!=="JUPUSDT" || d.e!=="trade" || !Number.isSafeInteger(d.t) ||
        d.t<=lastTradeId || !Number.isFinite(d.T) || d.T<lastTradeAt ||
        d.T>now+3000 || !fresh(d.T,now) || !(price>0) || !Number.isFinite(price)) return;
    lastTradeId=d.t;
    lastTradeAt=d.T;
    tradeWaitAt=now;
    tradeFailures=0;
    quoteAt=Math.min(now,d.T);
    showPrice(price);
    jupiterStatus(now);
  };
  ws.onclose=()=>retryTrade(ws);
}
function watchJupiter(now){
  if(!jupiter() || !latestBar) return;
  if(tradeSocket && now-tradeWaitAt>12000){
    const ws=tradeSocket;
    ws.onclose=null;
    ws.close();
    retryTrade(ws);
  }
  if(!tradeSocket && now>=tradeNextAt) connectTrades(view);
  jupiterStatus(now);
}
function render24h(open,close){
  if(!(open>0) || !Number.isFinite(close)) return;
  const ch=(close-open)/open;
  const e=$("change");
  e.textContent=(ch>=0?"+":"")+pct(ch,2)+" in 24h";
  e.className="change "+(ch>=0?"up":"down");
}

function connect() {
  if (state.ws) { state.ws.onclose = null; state.ws.close(); }
  clearTimeout(state.wsTimer);
  const s = state.coin.pair.toLowerCase();
  const id=view;
  let ws;
  try {
    const stream=`${s}@kline_${state.interval}`;
    // A quiet coin can go minutes without a trade. BTC's ticker on the same connection
    // shows that the connection itself is alive.
    const url=state.coin.extra?`${STREAM}${stream}/${s}@miniTicker/${HEARTBEAT.toLowerCase()}@miniTicker`:
      !jupiter()?`${STREAM}${stream}/${s}@miniTicker`:
      candleRoute?JUP_STREAMS[0]+stream:`wss://data-stream.binance.vision/stream?streams=${stream}/${s}@miniTicker`;
    ws = new WebSocket(url);
  } catch {
    state.ws=null;
    retryStream(id);
    return;
  }
  state.ws = ws;
  if(!jupiter() || !fresh(lastTradeAt)) setConn("", state.retry ? "Reconnecting" : "Connecting");
  lastTick=Date.now();
  ws.onmessage = (msg) => {
    const packet=JSON.parse(msg.data);
    const d=packet.data??packet;
    if (ws!==state.ws || !d || !Number.isFinite(d.E) || Math.abs(Date.now()-d.E)>12000) return;
    if (state.coin.extra && d.s===HEARTBEAT) {
      lastTick=Date.now();
      state.retry=0;
      setConn("live","Live");
      return;
    }
    if (d.s?.toLowerCase() !== s) return;
    if (d.e === "kline") {
      const k = d.k;
      if (!k || k.i!==state.interval || !Number.isFinite(+k.c) || !(+k.c>0) ||
          !Number.isFinite(k.t) || k.t>d.E || d.E-k.t>seconds[state.interval]*1000+12000 ||
          d.E<=lastExchangeEvent || d.E>Date.now()+3000 ||
          (latestBar && Math.floor(k.t/1000)+TZ<latestBar.time)) return;
      lastExchangeEvent=d.E;
      lastTick=Math.min(Date.now(),d.E);
      if(!jupiter() || !fresh(lastTradeAt)) quoteAt=lastTick;
      state.retry=0;
      setConn("live","Live");
      applyBar(toBar({ time: Math.floor(k.t / 1000), open: +k.o, high: +k.h, low: +k.l, close: +k.c, volume:+k.v }));
    } else if (d.e === "24hrMiniTicker") {
      render24h(+d.o,+d.c);
    }
  };
  ws.onclose = () => {
    if (ws!==state.ws) return;
    state.ws=null;
    retryStream(id);
  };
}

// -------------------------------------------------------------------- forecasts
function reasonList(drivers) {
  const ul = el("ul", "reasons");
  drivers.forEach((d) => {
    const li = el("li", d.pushes, d.text);
    li.dataset.arrow = d.pushes === "up" ? "▲" : "▼";
    li.title = d.pushes === "up" ? "Raises the estimated chance of an up close" :
      "Lowers the estimated chance of an up close";
    ul.append(li);
  });
  return ul;
}

const CANDLE = { "1h": "1-hour", "4h": "4-hour", "1d": "daily", "1w": "weekly" };
const HOURS = { "1h": 1, "4h": 4, "1d": 24, "1w": 168 };

// Candles close on a UTC grid; weekly candles start on Monday 00:00 UTC.
function nextClose(horizon) {
  const step = HOURS[horizon] * 3600e3;
  const monday = Date.UTC(1970, 0, 5);
  const now = Date.now();
  return new Date(monday + Math.ceil((now - monday) / step) * step);
}

function trackText(t) {
  if (!t.resolved) return "No finished forecasts yet";
  const base = `${t.right} of ${t.resolved} right (${pct(t.rate)})`;
  return t.enough ? base : `${base} · too few to judge yet`;
}

function card(h) {
  const c = el("article", "card");
  const head = el("header");
  head.append(el("h3", "", h.label));
  c.append(head);
  if (!h.available) {
    c.append(el("p", "empty", h.reason === "no model registered"
      ? "No model for this period yet."
      : `No forecast yet. One is made each time a ${CANDLE[h.horizon] || h.horizon} candle ` +
        `closes; the next is ${localTime(nextClose(h.horizon).toISOString())}, ` +
        "if forecasts are running."));
    return c;
  }
  const now=Date.now();
  if (h.stale || !(Date.parse(h.target_time)>now) || !(Date.parse(h.made_at)<=now+3000)) {
    c.append(el("p","stale","Wait: forecast expired or timing unavailable. Waiting for a fresh update."));
    return c;
  }
  if (!showProbability(h.p_up)) {
    c.append(el("p","empty","Forecast probabilities unavailable."));
    return c;
  }
  if (!h.approved) c.classList.add("experimental");
  head.append(el("span", "until", `until ${localTime(h.target_time)}`));

  // The scheduled target is strictly up; its complement includes exact flats.
  const split = el("div", "split"), pNotUp=1-h.p_up;
  const upPct=Math.round(100*h.p_up), notUpPct=100-upPct;
  const up = el("div", "u", `▲ Up ${upPct}%`);
  const down = el("div", "d", `Flat or down ${notUpPct}%`);
  up.style.flex = `${h.p_up} 1 0`;
  down.style.flex = `${pNotUp} 1 0`;
  split.append(up, down);
  split.setAttribute("aria-label", `${upPct}% chance up, ${notUpPct}% chance flat or down`);
  c.append(split);
  const notUp=h.direction === "down";
  const headline=notUp?(h.headline?.replace(/\s+(?:flat or )?down$/i," flat or down") ||
    "Leans flat or down"):h.headline;
  c.append(el("p", "headline " + h.direction, headline));
  c.append(el("p", "detail", notUp?`${notUpPct}% chance the price ends flat or down.`:h.detail));

  const facts = el("dl", "facts");
  const add = (k, v) => { facts.append(el("dt", "", k)); const dd = el("dd"); dd.append(v); facts.append(dd); };
  add("Likely range", `${money(h.range_low)} – ${money(h.range_high)}`);
  add("Price then", money(h.price_at_forecast));
  add("Typical move", `±${h.volatility_pct.toFixed(h.volatility_pct < 1 ? 2 : 1)}%`);
  if (h.drivers.length) add("Main reasons", reasonList(h.drivers));
  add("Track record", trackText(h.track_record));
  c.append(facts);

  c.append(h.approved
    ? el("p", "badge", "✓ Passed its quality checks · no proven trading edge")
    : el("p", "badge bad", "⚠ Experimental: failed its quality checks. Don't rely on it."));
  return c;
}

let scheduledUntil=Infinity;
function renderScheduled() {
  const rows=state.overview?.horizons||[], now=Date.now();
  scheduledUntil=Math.min(Infinity,...rows.map(h=>Date.parse(h.target_time)).filter(t=>t>now));
  $("cards").replaceChildren(...rows.map(card));
}
async function loadOverview() {
  if (state.coin.extra) return;
  const coin = state.coin, id=batch;
  const res = await fetch(`/api/overview/${coin.pair}`,{signal:AbortSignal.timeout(12000)});
  if (!res.ok) throw new Error(`overview ${res.status}`);
  const ov = await res.json();
  if (id!==batch || coin !== state.coin) return;
  state.overview = ov;
  renderScheduled();
  const paused = $("paused");
  if (ov.forecasts_running) {
    paused.classList.add("hidden");
  } else {
    paused.textContent = ov.last_update
      ? `Scheduled models paused · last update ${ago(ov.last_update)}. These cards are old.`
      : "Scheduled models are not running yet.";
    paused.classList.remove("hidden");
  }
  $("disclaimer").textContent = ov.disclaimer;
}

// ------------------------------------------------------------------------- news
state.newsScope = "coin";

async function loadNews() {
  const coin = state.coin;
  const id=++newsId;
  $("sources").textContent="Checking feeds…";
  // Headlines are only sorted by coin for the tested coins.
  const scope=coin.extra && state.newsScope==="coin"?"all":state.newsScope;
  const q = scope==="all" ? "?limit=30" : "?limit=20&coin="+(scope==="coin"?coin.name:"US");
  const res = await fetch(`/api/news${q}`);
  if (!res.ok) throw new Error(`news ${res.status}`);
  const data = await res.json();
  if (coin !== state.coin) return;
  if (id!==newsId) return;
  const failed=Object.entries(data.status||{}).filter(([,v])=>v!=="ok").map(([k])=>k);
  $("sources").textContent="Checked "+localTime(data.checked)+" · "+(failed.length?"Unavailable or cached · "+failed.join(", "):data.sources.length+" feeds responding");
  const list = $("news");
  if (!data.items.length) {
    list.replaceChildren(el("li", "empty", state.newsScope === "coin"
      ? `No recent headlines about ${coin.name}. Try "All crypto".`
      : "No headlines yet."));
    return;
  }
  list.replaceChildren(...data.items.map((n) => {
    const li = el("li");
    if (/^https?:\/\//.test(n.link)) {
      const a = el("a", "", n.title);
      a.href = n.link;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      li.append(a);
    } else {
      li.append(el("span", "", n.title));
    }
    const meta = el("div", "news-meta");
    meta.append(el("span", "", `${n.source} · ${localTime(n.published)} · seen ${localTime(n.first_seen)}`));
    n.coins.forEach((c) => meta.append(el("span", "chip" + (c === coin.name ? " on" : ""), c)));
    li.append(meta);
    return li;
  }));
}

// ----------------------------------------------------------------------- controls
function segment(box, values, current, onPick, label = (v) => v) {
  box.replaceChildren(...values.map((v) => {
    const b = el("button", "", label(v));
    b.type = "button";
    b.setAttribute("aria-pressed", String(v === current));
    b.onclick = () => {
      [...box.children].forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      onPick(v);
    };
    return b;
  }));
}

let observation=null, historyRows=[], period="all", method="joint", gate=.5;
function replayTable() {
  const periods=["all","365d","90d","30d","28d","7d","1d"];
  segment($("period"),periods,period,p=>{period=p; replayTable();},
    p=>p==="all"?"Full history":p);
  segment($("method"),["reference","flow","liquidity","joint"],method,
    m=>{method=m; replayTable();},m=>({reference:"Price",flow:"Trade flow",liquidity:"Liquidity proxy",joint:"Combined"})[m]);
  segment($("gate"),[.5,.55,.6],gate,g=>{gate=g; replayTable();},g=>g===.5?"All calls":pct(g)+"+");
  const recent=["1d","7d","28d"].includes(period);
  const rows=historyRows.filter(r=>r.scope===(recent?"recent":"development") &&
    r.period===period && r.model===method && +r.threshold===gate);
  $("replay-caption").textContent=!rows.length?"No comparison for this asset.":
    recent?"Recent replay through "+rows[0].through_utc+" · 744-bar warm-up limits longer periods.":
    "Development replay · "+(period==="all"?(state.coin.name==="JUP"?"January 2024 onward":"January 2021 onward"):"Trailing "+period)+" through 13 Feb 2026 UTC";
  const rate=x=>x?pct(+x,2):"—";
  $("stats").replaceChildren(...horizons.map(h=>{
    const r=rows.find(x=>x.h===h), tr=el("tr");
    const values=r?[Number(r.calls).toLocaleString(),rate(r.coverage),rate(r.accuracy),
      rate(r.always_nonup),rate(r.reversal),Number(r.longs).toLocaleString(),
      r.net20_bp?(+r.net20_bp).toFixed(2)+" bp":"—"]:Array(7).fill("—");
    tr.append(...[h,...values].map(v=>el("td","",v)));
    return tr;
  }));
}

let watchWindow="Recent test";
let edgeRows=[], edgeCost="0.20%";
function renderEdge(period){
  $("edge-test").hidden=period==="live";
  const rows=edgeRows.filter(x=>x.period===period && x.pair===state.coin?.pair);
  const cost=parseFloat(edgeCost)/100;
  const gross=r=>r.net_bp/10000+.002;
  const net=r=>r.calls?pct(gross(r)-cost,3):"—";
  let count=0;
  $("edge-rows").replaceChildren(...horizons.flatMap(h=>{
    const base=rows.find(x=>x.h===h && x.rule==="positive");
    const filtered=rows.find(x=>x.h===h && x.rule==="edge");
    if(!base || !filtered) return [];
    count+=filtered.calls;
    const tr=el("tr");
    tr.append(...[h,base.calls.toLocaleString(),base.calls?pct(gross(base),3):"—",net(base),
      String(filtered.calls),net(filtered),filtered.calls?pct(filtered.drawdown,2):"—"].map(v=>el("td","",v)));
    return [tr];
  }));
  $("edge-note").textContent=rows.length?
    (count?count+" filtered entries across horizons. ":"No entries passed the filter. ")+
    "Cost changes affect net averages only. Entry rules and drawdown stay fixed. Assumes immediate fills. Research only.":"Replay unavailable.";
}
let directionScope="All alerts";
function renderDirection(rows,period) {
  const test=directionScope==="All alerts"?"alerts":"selective";
  const values=rows?.filter(r=>r.period===period && r.scope===test) || [];
  $("direction-test").hidden=!values.length;
  const rate=x=>x===""?"—":pct(+x,2);
  $("direction-rows").replaceChildren(...horizons.map(h=>{
    const r=values.find(x=>x.h===h), tr=el("tr");
    if (!r) return tr;
    const change=r.gain===""?"—":(+r.gain>0?"+":"")+(100*r.gain).toFixed(2)+" pp";
    const cells=[h,Number(r.n).toLocaleString()+" / "+Number(r.alerts).toLocaleString(),r.flat,
      rate(r.original),rate(r.accuracy),change,rate(r.reversal),rate(r.size_side),
      r.net_bp===""?"—":pct(r.net_bp/10000,3)];
    tr.append(...cells.map(v=>el("td","",v)));
    return tr;
  }));
}
function activeEvidence(rows,h,now) {
  const call=rows?.[h];
  return Number.isFinite(call?.origin) && Number.isFinite(call.issued) &&
    call.origin<=call.issued && call.issued<=now && now<call.origin+seconds[h]?call:null;
}
function renderWatch(now=Date.now()/1000) {
  const w=observation?.watch;
  const ratio=(a,b)=>b?pct(a/b,1):"—";
  const live=watchWindow==="Live 30d";
  const scope=watchWindow==="Recent test"?"recent":"all";
  renderDirection(w?.direction,live?"live":scope);
  renderEdge(live?"live":scope);
  $("watch-rows").replaceChildren(...horizons.map(h=>{
    const current=activeEvidence(w?.current,h,now);
    const late=current && current.issued-current.origin>10;
    const status=!current?"Pending":late?"Late · excluded":current.watch===1?"Quiet":"Watch";
    const score=current?pct(current.up+current.down,1)+" / "+pct(current.threshold,1):"—";
    const row=live?w?.live[h]:w?.rows.find(x=>x.h===h && x.period===scope);
    const tr=el("tr");
    const values=[h,status,score];
    if (row && +row.n) {
      const alarms=+row.alerts, hits=alarms-row.false_alerts;
      const correct=live?+row.correct:Number(row.up_hits)+Number(row.down_hits);
      const perAlert=count=>alarms?ratio(count,alarms)+" ("+count.toLocaleString()+")":"—";
      values.push(alarms.toLocaleString()+" / "+Number(row.n).toLocaleString(),
        ratio(+row.events,+row.n),perAlert(hits),String(row.false_alerts),ratio(hits,+row.events),
        perAlert(correct));
    } else values.push(...Array(6).fill("—"));
    tr.append(...values.map((v,i)=>el("td",i===1 && status==="Watch"?"watch-on":"",v)));
    if(current) tr.title="Issued "+stamp(current.issued)+" · Target "+stamp(current.origin+seconds[h])+
      " · Experimental scores ↑ "+pct(current.up,2)+" / ↓ "+pct(current.down,2);
    return tr;
  }));
  $("watch-note").textContent=!w?"Waiting for recorder…":live?
    "Timely, settled observations since the recorder started, up to 30 days. Dashes mean there are no observations for that metric.":
    scope==="recent"?"Frozen test · 15 Nov – 14 Dec 2026 UTC after warm-up. Only live status and score update.":
    "Annual forward tests · 2022 through 13 Feb 2026 UTC, JUP from 2025. Only live status and score update.";
}
let scoreWindow="Replay", evidenceUntil=Infinity;
function renderMoves(now=Date.now()/1000){
  const details=observation?.moves;
  evidenceUntil=Infinity;
  for(const rows of [observation?.watch?.current,details?.current]) {
    for(const h of horizons) {
      const call=activeEvidence(rows,h,now);
      if(call) evidenceUntil=Math.min(evidenceUntil,call.origin+seconds[h]);
    }
  }
  renderWatch(now);
  const replay=scoreWindow==="Replay";
  $("move-metric").textContent=replay?"Balanced":"Brier loss";
  $("move-note").textContent=replay?
    "Historical scores through 13 Feb 2026 · Balanced averages detection rates for all three classes. A constant sideways call scores 33.3%. Probabilities and net mean are live.":
    "Live results · only forecasts issued within 10 seconds. Lower Brier loss is better. A dash means no settled calls.";
  $("move-rows").replaceChildren(...horizons.map(h=>{
    const a=activeEvidence(details?.current,h,now);
    const r=observation?.replay?.find(x=>x.h===h&&x.model==="blend");
    const live=details?.history.find(x=>x.h===h && x.days===parseInt(scoreWindow));
    const tr=el("tr");
    const values=a?[a.regime,pct(a.down,1),pct(a.inside,1),pct(a.up,1),
      a.break_rate==null?"—":pct(a.break_rate,1),pct(a.mean-.002,3)]:["Pending","—","—","—","—","—"];
    const scores=replay?(r?[pct(+r.accuracy,2)+" · n="+Number(r.n).toLocaleString(),pct(+r.inside_only,2),pct(+r.balanced,2)]:null):
      live?.n?[live.right+"/"+live.n,live.inside+"/"+live.n,live.brier.toFixed(4)]:null;
    tr.append(...[h,...values,...(scores||["—","—","—"])].map(x=>el("td","",x)));
    if(a) tr.title="Issued "+stamp(a.issued)+" · Reference "+money(a.price)+" · Mean before costs "+pct(a.mean,3)+
      " · Breakout range "+money(a.floor)+" – "+money(a.ceiling)+
      " · Weights by recent loss · Base "+pct(a.base_weight)+" · Regime "+pct(a.regime_weight)+
      (a.btc_weight!=null?" · BTC "+pct(a.btc_weight)+" · BTC last move "+pct(a.btc_last,2):"");
    return tr;
  }));
}
let futuresRows=[], futuresMonth="2024-03", futuresModel="All";
function futuresTable(){
  const march=futuresMonth==="2024-03";
  segment($("futures-model"),march?["All","Both","OI","Funding","Liquidations"]:["Both","OI","Funding"],futuresModel,
    v=>{futuresModel=v;futuresTable();},v=>({All:"All three",Both:"OI + funding",OI:"Open interest"})[v]||v);
  const rows=futuresRows.filter(r=>r.pair===state.coin?.pair && r.month===futuresMonth && r.model===futuresModel);
  $("futures-note").textContent=!rows.length?"No matched data for this selection. Try December 2025.":
    march?"March 2024 · BTC and SOL · USD-M open interest and settled funding, COIN-M liquidation snapshots.":"December 2025 · BTC, SOL and JUP · liquidation history unavailable.";
  $("futures-rows").replaceChildren(...rows.map(r=>{
    const tr=el("tr");
    const rate=v=>r.n?pct(v/r.n,3):"—";
    tr.append(...[r.h,r.matched+" / "+r.eligible,r.n,rate(r.original),rate(r.correct),
      (r.gain>0?"+":"")+(100*r.gain).toFixed(3)+" pp",rate(r.up),r.longs?pct(r.net_bp/10000,3):"—"].map(v=>el("td","",v)));
    return tr;
  }));
}
function futuresLive(f){
  const now=Date.now()/1000;
  const oi=f?.oi && now-f.oi.at<150?f.oi.value.toLocaleString()+" "+state.coin.name+" · "+stamp(f.oi.at):"Unavailable";
  const funding=f?.funding && now-f.funding.at<32400?pct(f.funding.value,5)+" · "+stamp(f.funding.at):"Unavailable";
  const events=f?.events?.map(e=>e.side+" "+e.n+" ("+money(e.usd)+")").join(" · ");
  $("futures-now").textContent="Open interest "+oi+" | Last settled funding "+funding+" | Liquidations "+
    (f?.connected && now-f.connected<25?"connected":"offline")+" · "+(events||"No recent snapshots");
}
async function updateEvidence() {
  if(state.coin.extra) return;
  const id=batch;
  let data;
  try {
    const r=await fetch("/api/evidence/"+state.coin.pair,{signal:AbortSignal.timeout(10000)});
    if(!r.ok) throw Error();
    data=await r.json();
  } catch { data=null; }
  if(id!==batch) return;
  observation=data;
  futuresLive(data?.futures);
  renderMoves();
  studies.markers();
  const d=data?.depth, score=data?.book_test;
  $("book-age").textContent=d?"· "+stamp(d.seen):"";
  $("depth").textContent=d?"Binance · top 20 levels · spread "+d.spread_bp.toFixed(2)+
    " bp · bid/ask imbalance "+pct(d.imbalance,1)+" · positive means more bid quantity":"Depth unavailable or stale";
  $("book-test").textContent=score?.n?"Last 24h · imbalance direction correct "+score.right+"/"+score.n+
    " on the next minute · always up "+score.up+"/"+score.n+" · exploratory only":"Waiting for resolved depth observations";
  const w=data?.walls;
  $("wall-levels").replaceChildren(...(w && Date.now()/1000-w.seen<=45 ?
    [["Largest bid",w.bid,w.bs,w.bcount],["Largest ask",w.ask,w.asize,w.acount]].map(([name,price,size,count])=>{
      const box=el("div","forecast-block");
      box.append(el("small","",name+" · "+stamp(w.seen)),el("strong",name.endsWith("bid")?"bull":"bear",money(price)),
        el("span","",pct(size,1)+" of side · largest in "+count+"/"+w.n+" samples"));
      return box;
    }):[el("span","hint","Waiting for a fresh order book")]));
  $("pressure-rows").replaceChildren(...(data?.pressure||[]).map(r=>{
    const row=el("tr");
    row.append(...[r.label,r.calls,r.flat,r.n,...[r.book,r.flow,r.reference,r.up].map(v=>r.n?pct(v/r.n,1):"—")].map(v=>el("td","",v)));
    return row;
  }));
  const items=data?.events||[];
  $("events").replaceChildren(...items.slice(0,12).map(e=>{
    const row=el("article","event");
    const a=el("a","",e.title);
    if(/^https?:\/\//.test(e.link)) {a.href=e.link; a.target="_blank"; a.rel="noopener noreferrer";}
    row.append(a,el("div","hint",e.source+" · "+e.count+" in batch · from "+stamp(e.origin)));
    const moves=el("div","moves");
    for(const h of horizons) {
      const v=e.windows[h];
      const cell=el("div","",h+"  "+(v?pct(v.move,2):"—"));
      cell.append(el("small","",v?.n?"Typical |move| "+pct(v.normal,2)+" · n="+v.n:"No comparison"));
      moves.append(cell);
    }
    row.append(moves); return row;
  }));
  if(!items.length) $("events").textContent=data?"No recent batches with timely publication timestamps.":"Observation service unavailable.";
  renderPulse();
}
async function pickCoin(coin) {
  if (state.coin===coin) return;
  state.coin = coin;
  segment($("coins"), coin.extra?[...state.coins,coin]:state.coins, coin, pickCoin, c=>c.name);
  if(typeof applyMode==="function") applyMode();
  regimeHistory();
  futuresLive(null);
  if(coin.name==="JUP" && futuresMonth==="2024-03"){futuresMonth="2025-12";futuresModel="Both";}
  futuresControls();
  $("pair").textContent = `${coin.name} / ${coin.pair.slice(coin.name.length)}`;
  $("price").textContent = "—";
  $("change").textContent = "";
  history.replaceState(null, "", `?coin=${encodeURIComponent(coin.name)}`);
  batch++;
  observation=null; historyRows=[];
  renderMoves();
  for(const k of ["depth","book-age","book-test","events","pressure-rows","wall-levels"]) $(k).textContent="";
  replayTable();
  const id=batch;
  if(!coin.extra) fetch("/api/comparisons/"+coin.pair).then(r=>r.json()).then(rows=>{
    if(id===batch && Array.isArray(rows)){historyRows=rows; replayTable();}
  }).catch(()=>{if(id===batch) $("replay-caption").textContent="Comparison unavailable";});
  updateEvidence();
  pulses={}; pending=new Set();
  state.overview=null;
  renderScheduled();
  $("news").replaceChildren();
  $("paused").classList.add("hidden");
  resetChart();
  if(coin.extra) renderPulse(); else refreshPulse();
  segment($("news-scope"), coin.extra?["all","US"]:["coin","all","US"],
    coin.extra && state.newsScope==="coin"?"all":state.newsScope, v => {
    state.newsScope=v; $("news").replaceChildren(); updateNews();
  }, v => v==="coin"?coin.name:v==="US"?"US policy":"All sources");
  updateNews();
  updateOverview();
}

function updateNews() {
  const request=loadNews(), id=newsId;
  request.catch(()=>{ if(id===newsId) $("sources").textContent="Refresh failed · any displayed headlines are cached"; });
}
function updateOverview() {
  const id=batch;
  loadOverview().catch(()=>{
    if(id!==batch) return;
    state.overview=null;
    renderScheduled();
    $("cards").textContent="Scheduled models unavailable";
  });
}

const studies=setupStudies();
const gaps=setupGaps();
function futuresControls(){
  segment($("futures-period"),["2024-03","2025-12"],futuresMonth,v=>{
    futuresMonth=v;futuresModel=v==="2024-03"?"All":"Both";futuresControls();
  },v=>v==="2024-03"?"Mar 2024":"Dec 2025");
  futuresTable();
}
async function start() {
  fetch("/static/trend_hold.json").then(r=>r.json()).then(rows=>{
    if(Array.isArray(rows)){holdingData=rows;regimeHistory();}
  }).catch(()=>{$("holding-test").hidden=true;});
  segment($("regime-period"),["Development","Recent","Futures"],regimePeriod,v=>{regimePeriod=v;regimeHistory();});
  segment($("regime-filter"),["All","Range","Uptrend","Downtrend","High volatility","Liquidation pressure"],regimeFilter,v=>{regimeFilter=v;regimeHistory();});
  fetch("/static/regime.json").then(r=>r.json()).then(rows=>{
    if(Array.isArray(rows)){regimeData=rows;regimeHistory();}
  }).catch(()=>{$("regime-description").textContent="Regime history unavailable";});
  fetch("/static/futures.json").then(r=>r.json()).then(rows=>{
    if(Array.isArray(rows)){futuresRows=rows;futuresTable();}
  }).catch(()=>{$("futures-note").textContent="Futures comparison unavailable";});
  segment($("edge-cost"),["0.10%","0.20%","0.30%"],edgeCost,v=>{
    edgeCost=v; renderWatch();
  });
  fetch("/static/edge.json").then(r=>r.json()).then(rows=>{
    if(Array.isArray(rows)){ edgeRows=rows; renderWatch(); }
  }).catch(()=>{ $("edge-note").textContent="Replay unavailable."; });
  segment($("direction-scope"),["All alerts","Selective"],directionScope,v=>{
    directionScope=v; renderWatch();
  });
  segment($("watch-window"),["Annual tests","Recent test","Live 30d"],watchWindow,v=>{
    watchWindow=v; renderWatch();
  });
  const interval=saved("interval","5m");
  if(INTERVALS.includes(interval)) state.interval=interval;
  if(horizons.includes(interval)) state.overlay=interval;
  segment($("move-window"),["Replay","1d","7d","30d","90d"],scoreWindow,v=>{
    scoreWindow=v; renderMoves();
  });
  $("latest").onclick=()=>chart?.timeScale().scrollToRealTime();
  state.coins = await (await fetch("/api/coins")).json();
  const want = new URLSearchParams(location.search).get("coin");
  const search = setupSearch(pickCoin);
  const first = state.coins.find(c => c.name === want) ||
    (want && await search.find(want).catch(()=>null)) || state.coins[0];
  segment($("intervals"), INTERVALS, state.interval, v => {
    if (v===state.interval) return;
    state.interval=v;
    remember("interval",v);
    if(horizons.includes(v)) state.overlay=v;
    renderPulse(); resetChart();
  });
  await pickCoin(first);
  setInterval(updateOverview,60000);
  setInterval(updateEvidence,15000);
  setInterval(updateNews,65000);
  setInterval(()=>{
    if(Date.now()>=scheduledUntil) renderScheduled();
    refreshPulse();
    updateDistance();
    if(observation?.walls && Date.now()/1000-observation.walls.seen>45){
      $("wall-levels").textContent="Waiting for a fresh order book";
    }
    if(Date.now()/1000>=evidenceUntil) renderMoves();
    if(state.ws && Date.now()-lastTick>12000) {
      const ws=state.ws;
      state.ws=null;
      ws.onclose=null;
      ws.close();
      retryStream(view);
    }
    watchJupiter(Date.now());
  },1000);
}
start().catch(e => { $("pulse").textContent="Service unavailable · "+e.message; });
