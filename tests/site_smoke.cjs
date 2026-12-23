// Offline browser-state test. Run with node tests/site_smoke.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const nodes = {};
function element() {
  return {
    style:{}, children: [], classList: {add(){}, remove(){}}, attrs:{}, setAttribute(k,v){this.attrs[k]=v;},
    append(...items){this.children.push(...items);},
    replaceChildren(...items){this.children=items;},
    querySelector(){return this;}
  };
}
const page = fs.readFileSync('src/wintrader/web/static/index.html','utf8');
for (const [,id] of page.matchAll(/id="([^"]+)"/g)) nodes[id]=element();
const sockets=[];
let socket, series=[], lines=new Set(), timers=[], retry, fits=0, jumps=0, replacements=0;
const chart = {
  subscribeCrosshairMove(fn){this.hover=bar=>fn({seriesData:new Map(bar?[[this,bar]]:[])});},
  addCandlestickSeries(){return this;}, setData(rows){replacements++;series=rows;},
  update(row){series.push(row);}, applyOptions(){}, timeScale(){return this;}, fitContent(){fits++;},
  scrollToRealTime(){jumps++;},
  createPriceLine(line){lines.add(line); return line;}, removePriceLine(line){lines.delete(line);}
};
const lib = {createChart:()=>chart, CrosshairMode:{Normal:0}, LineStyle:{Dashed:1}};
const ctx = {
  window:{LightweightCharts:lib}, LightweightCharts:lib,
  document:{getElementById:id=>nodes[id],createElement:element},
  WebSocket:class {constructor(url){this.url=url;socket=this;sockets.push(this);} close(){}},
  URLSearchParams, location:{search:''},history:{replaceState(){}}, AbortSignal,
  setInterval(fn){timers.push(fn);}, clearTimeout(){retry=null;}, setTimeout(fn){retry=fn;},
  async fetch(path){
    let payload;
    if(path.includes('/trend_hold.json')) payload=JSON.parse(fs.readFileSync('src/wintrader/web/static/trend_hold.json','utf8'));
    if(path.includes('/regime.json')) payload=JSON.parse(fs.readFileSync('src/wintrader/web/static/regime.json','utf8'));
    if(path.includes('/futures.json')) payload=JSON.parse(fs.readFileSync('src/wintrader/web/static/futures.json','utf8'));
    if (path.includes('/edge.json')) payload=['BTCUSDT','SOLUSDT'].flatMap(pair=>
      ['positive','edge'].map(rule=>({pair,rule,h:'1m',period:'recent',calls:rule==='edge'?0:10,net_bp:-15})));
    if (path.includes('/coins')) payload=['BTC','SOL'].map(name=>({name,pair:name+'USDT'}));
    if (path.includes('/candles')) payload=[{time:1,open:8,high:9,low:7,close:8}];
    if (path.includes('/overview')) payload={horizons:[]};
    if (path.includes('/evidence')) payload={
      walls:{seen:Date.now()/1000,bid:7,ask:9,bs:.3,asize:.4,n:3,bcount:2,acount:1},
      pressure:[{label:"All matched",calls:10,n:8,flat:2,book:4,flow:3,reference:5,up:5}],
      watch:{
      current:{"1m":{origin:Date.now()/1000-3,issued:Date.now()/1000,watch:2,up:.3,down:.2,threshold:.4}},
      rows:[{h:"1m",period:"recent",n:100,events:20,alerts:10,false_alerts:4,up_hits:2,down_hits:1}],
      direction:[{h:"1m",period:"recent",scope:"alerts",n:10,alerts:10,flat:0,accuracy:.6,
        original:.5,gain:.1,reversal:.5,size_side:.3,net_bp:-20}],
      live:{}
    }};
    if (path.includes('/news')) payload={items:[],sources:[]};
    if (path.includes('/pulse')) payload={p:0.51,target:Date.now()/1000+60,origin:Date.now()/1000-1,
      regime:{name:"Uptrend",ratio:1.2,efficiency:.45},
      projection:{point:8.1,lower:7.5,upper:8.5,error:.002,baseline:.001,version:2,covered:76,correct:49,directional:95,reversal:50,model_directional:97,model_correct:51},
      price:8,low:7,mid:8,high:9,issued:1};
    return {ok:true,json:async()=>payload};
  }
};
const tick=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  vm.runInNewContext(fs.readFileSync('src/wintrader/web/static/studies.js','utf8'),ctx);
  vm.runInNewContext(fs.readFileSync('src/wintrader/web/static/gaps.js','utf8'),ctx);
  const pattern=[[8,10,9],[9,13,12],[12,14,13],[11,13,12],[9,12,9]].map(([low,high,close],time)=>({low,high,close,time}));
  assert.equal(ctx.fairGaps(pattern,1,2).length,0);
  assert.equal(ctx.fairGaps(pattern,1,3)[0].status,"Fresh");
  assert.equal(ctx.fairGaps(pattern,1,4)[0].depth,.5);
  assert.equal(ctx.fairGaps(pattern,1,5)[0].status,"Invalidated");
  const mirror=pattern.map(b=>({...b,low:-b.high,high:-b.low,close:-b.close}));
  assert.equal(ctx.fairGaps(mirror,1,4)[0].side,-1);
  assert.equal(ctx.fairGaps(mirror,1,4)[0].depth,.5);
  const sample = Array.from({length:40},(_,i)=>({time:i,open:i+1,high:i+1,low:i+1,close:i+1,volume:1}));
  const study = ctx.indicators(sample);
  assert.equal(study[19].vwap,10.5);
  assert.equal(study[20].support,1);
  assert.equal(study[20].resistance,20);
  assert.equal(study[20].rsi,100);
  assert.equal(study[39].macd>0,true);
  assert.equal(study[18].upper,undefined);
  vm.runInNewContext(fs.readFileSync('src/wintrader/web/static/search.js','utf8'),ctx);
  vm.runInNewContext(fs.readFileSync('src/wintrader/web/static/app.js','utf8'),ctx);
  await tick();
  assert.equal(nodes.pulse.children.length,5);
  assert.equal(nodes["regime-live"].children[0].children[1].textContent,"Uptrend");
  nodes["regime-period"].children[1].onclick();
  assert.equal(nodes["regime-rows"].children[0].children.length,9);
  assert.equal(nodes["holding-rows"].children.length,5);
  nodes["regime-filter"].children[5].onclick();
  assert.match(nodes["regime-description"].textContent,/No matching/);
  nodes["regime-filter"].children[0].onclick();
  assert.equal(nodes['futures-rows'].children.length,5);
  nodes['futures-period'].children[1].onclick();
  assert.equal(nodes['futures-model'].children.length,3);
  assert.equal(nodes['futures-rows'].children.length,5);
  assert.equal(nodes["wall-levels"].children.length,2);
  assert.equal(nodes["pressure-rows"].children[0].children[4].textContent,"50.0%");
  const offset=vm.runInContext('TZ',ctx);
  const bars=Array.from({length:46},(_,i)=>({time:offset+i*60,low:99,high:101,close:100}));
  Object.assign(bars[43],{low:100,high:105,close:104});
  Object.assign(bars[44],{low:102,high:106,close:105});
  Object.assign(bars[45],{low:98,high:105,close:101});
  const signal=ctx.retest(bars,60,300,offset+46*60);
  assert.ok(signal.sweep && signal.structure && signal.higher && signal.side===1);
  assert.equal(nodes['move-rows'].children.length,5);
  const edgeCells=()=>nodes['edge-rows'].children[0].children.map(c=>c.textContent);
  assert.equal(edgeCells()[3],'-0.150%');
  assert.equal(edgeCells()[5],'—');
  nodes['edge-cost'].children[2].onclick();
  assert.equal(edgeCells()[3],'-0.250%');
  const watchCells=()=>nodes['watch-rows'].children[0].children.map(c=>c.textContent);
  assert.equal(watchCells()[1],"Watch");
  assert.match(watchCells()[5],/60.*% \(6\)/);
  assert.match(watchCells()[8],/30.*% \(3\)/);
  assert.equal(nodes['direction-rows'].children[0].children[5].textContent,"+10.00 pp");
  nodes['direction-scope'].children[1].onclick();
  assert.equal(nodes['direction-test'].hidden,true);
  nodes['direction-scope'].children[0].onclick();
  nodes['watch-window'].children[2].onclick();
  assert.equal(nodes['direction-test'].hidden,true);
  assert.equal(watchCells()[5],"—");
  nodes['watch-window'].children[1].onclick();
  assert.equal(lines.size,3);
  nodes.strip.children[4].onclick();
  const cardText=()=>nodes.pulse.children[4].children.map(e=>e.textContent).filter(Boolean);
  assert.equal(nodes.pointer.textContent,"4h $8.100");
  assert.doesNotMatch(nodes.strip.children[4].textContent,/[↗↘]/);
  assert.equal(cardText()[1],"Wait · edge unproven");
  assert.ok(cardText().includes("Uncalibrated price-only estimate: 51.0% up / 49.0% flat or down"));
  assert.ok(cardText().includes("Experimental estimate · no clear edge"));
  assert.equal(nodes.outlook.children[2].children[1].textContent,"No clear edge");
  assert.match(nodes.outlook.children[2].children[2].textContent,/Did not beat unchanged/);
  vm.runInContext('Object.assign(pulses["4h"].projection,{error:.001,baseline:.002});renderPulse()',ctx);
  assert.match(nodes.pointer.textContent,/4h ↗/);
  assert.match(nodes.strip.children[4].textContent,/4h ↗/);
  assert.equal(nodes.outlook.children[2].children[1].textContent,"Estimate leans up");
  assert.ok(cardText().includes("Wait · edge unproven"));
  vm.runInContext('pulses["4h"].projection.point=8.001;renderPulse()',ctx);
  assert.doesNotMatch(nodes.strip.children[4].textContent,/[↗↘]/);
  assert.match(nodes.outlook.children[2].children[2].textContent,/Estimated move is within recent error/);
  vm.runInContext('Object.assign(pulses["4h"].projection,{point:8.1,error:null});renderPulse()',ctx);
  assert.doesNotMatch(nodes.strip.children[4].textContent,/[↗↘]/);
  assert.match(nodes.outlook.children[2].children[2].textContent,/Recent error comparison unavailable/);
  vm.runInContext('Object.assign(pulses["4h"].projection,{error:.002,baseline:.001});renderPulse()',ctx);
  assert.equal(nodes.outlook.children[3].children[1].textContent,"49 / 95 correct");
  assert.match(nodes.outlook.children[3].children[2].textContent,/Reversal 50 \/ 95/);
  vm.runInContext('Object.assign(pulses["4h"].projection,{directional:0,correct:0,reversal:0});drawRange()',ctx);
  assert.equal(nodes.outlook.children[3].children[1].textContent,"No paired moves");
  assert.equal(nodes.outlook.children[3].children[2].textContent,"No reversal comparison");
  assert.ok([...lines].some(l=>l.price===8.1));
  assert.match(nodes['chart-hint'].textContent,/4h/);
  vm.runInContext('pulses["4h"].target=Date.now()/1000;renderPulse()',ctx);
  assert.equal(nodes.strip.children[4].textContent,"4h · Pending");
  assert.deepEqual(cardText(),["4h · Next close","Wait","Waiting for a fresh forecast…"]);
  assert.equal(lines.size,0);
  const old=socket;
  nodes.coins.children[1].onclick();
  await tick();
  assert.match(nodes.pair.textContent,/SOL/);
  assert.match(nodes['bar-change'].textContent,/\(0.00%\)/);
  chart.hover({time:45,open:100,high:101,low:94,close:95});
  assert.equal(nodes['bar-change'].textContent,'−5.000 (−5.00%)');
  const send=(ws,s,E)=>ws.onmessage({data:JSON.stringify({data:{s,E,e:'kline',k:{i:'5m',o:8,h:11,l:7,c:10,t:E}}})});
  send(old,'BTCUSDT',Date.now());
  send(socket,'SOLUSDT',Date.now()-60000);
  assert.equal(series.length,1);
  send(socket,'SOLUSDT',Date.now());
  assert.equal(series.length,2);
  assert.equal(nodes['bar-close'].textContent,'95.000');
  chart.hover(null);
  assert.equal(nodes['bar-change'].textContent,'+2.000 (+25.00%)');
  assert.equal(nodes.conn.textContent,'Live');
  assert.equal(lines.size,3);
  const before = {series,fits,replacements};
  const closed=socket;
  closed.onclose();
  assert.equal(nodes.price.textContent,'$10.000');
  await retry();
  assert.notEqual(socket,closed);
  send(socket,'SOLUSDT',Date.now());
  nodes.intervals.children[1].onclick();
  assert.equal(series,before.series);
  assert.equal(fits,before.fits);
  assert.equal(replacements,before.replacements);
  assert.equal(jumps,0);
  nodes.latest.onclick();
  assert.equal(jumps,1);
  // Simulate a stale connection spanning more than one candle.
  const now=Math.floor(Date.now()/1000);
  vm.runInNewContext('lastTick=0;latestBar.time-=900',ctx);
  const previous=ctx.fetch;
  ctx.fetch=async path=>path.includes('/candles')?{ok:true,json:async()=>[
    {time:now-600,open:10,high:12,low:10,close:11},
    {time:now-300,open:11,high:13,low:10,close:12},
    {time:now,open:12,high:14,low:11,close:13}
  ]}:previous(path);
  timers.at(-1)();
  await retry();
  assert.equal(series.at(-1).close,12);
  assert.equal(fits,before.fits);
  assert.equal(replacements,before.replacements);
  socket.onclose();
  const delayed=retry;
  nodes.coins.children[0].onclick();
  await tick();
  const btc=socket;
  await delayed();
  assert.equal(socket,btc);
  // Replay a late packet and a newer timestamp on a superseded candle.
  const open=(Math.floor(Date.now()/300000)+1)*300000;
  let clock=open+11500;
  ctx.Date=class extends Date {static now(){return clock;}};
  const quote=(lag,c,t=open)=>socket.onmessage({data:JSON.stringify({data:{
    s:'BTCUSDT',E:clock-lag,e:'kline',k:{i:'5m',o:8,h:14,l:7,c,t,v:3}
  }})});
  quote(11000,12);
  assert.equal(vm.runInContext('quoteAt',ctx),clock-11000);
  quote(100,13);
  quote(11000,8);
  quote(10,7,open-300000);
  assert.equal(vm.runInContext('state.lastPrice',ctx),13);
  assert.equal(vm.runInContext('lastTick',ctx),clock-100);
  // Expire a scheduled forecast on the target second, even between polls.
  const hourly={horizon:'1h',label:'Hourly',available:true,approved:true,stale:false,
    p_up:.67,p_down:.33,headline:'Strong lean up',volatility_pct:1,drivers:[],
    track_record:{resolved:0},made_at:new Date(clock-3599000).toISOString(),
    target_time:new Date(clock+1000).toISOString()};
  ctx.fetch=async path=>path.includes('/overview')?
    {ok:true,json:async()=>({horizons:[hourly],forecasts_running:true})}:previous(path);
  await ctx.loadOverview();
  assert.equal(nodes.cards.children[0].children[2].textContent,hourly.headline);
  // Older API payloads may label the complement "down"; the strict target includes flats.
  const rawDown={...hourly,p_up:.45,p_down:.89,direction:'down',
    headline:'Leans down',detail:'55% chance the price ends down.'};
  const scheduled=ctx.card(rawDown), split=scheduled.children[1];
  assert.equal(split.children[1].textContent,'Flat or down 55%');
  assert.equal(split.attrs['aria-label'],'45% chance up, 55% chance flat or down');
  assert.equal(scheduled.children[2].textContent,'Leans flat or down');
  assert.equal(scheduled.children[3].textContent,'55% chance the price ends flat or down.');
  assert.equal(ctx.card({...rawDown,headline:'Leans flat or down'}).children[2].textContent,
    'Leans flat or down');
  const invalid=ctx.card({...hourly,p_up:null});
  assert.equal(invalid.children[1].textContent,'Forecast probabilities unavailable.');
  assert.equal(ctx.card({...hourly,stale:true}).children[1].className,'stale');
  assert.equal(ctx.card({...hourly,target_time:'invalid'}).children[1].className,'stale');
  clock+=1000;
  timers.at(-1)();
  assert.equal(nodes.cards.children[0].children.length,2);
  assert.equal(nodes.cards.children[0].children[1].className,'stale');
  socket.onclose();
  assert.equal(vm.runInContext('quoteAt',ctx),0);
  // An interrupted/throttled timer can miss the first second of the minute.
  clock=open+30000;
  const start=clock/1000-55, issued=start+2;
  ctx.qaEvidence={
    watch:{current:{'1m':{origin:start,issued,watch:2,up:.3,down:.2,threshold:.4}},rows:[],live:{}},
    moves:{current:{'1m':{origin:start,issued,regime:'Rising',down:.2,inside:.4,up:.4,mean:.003}},
           history:[]},
  };
  ctx.qaEvidence.watch.current['5m']={...ctx.qaEvidence.watch.current['1m']};
  ctx.qaEvidence.moves.current['5m']={...ctx.qaEvidence.moves.current['1m']};
  const currentWatch=()=>nodes['watch-rows'].children[0].children[1].textContent;
  const currentMove=()=>nodes['move-rows'].children[0].children[1].textContent;
  vm.runInContext('observation=qaEvidence;renderMoves()',ctx);
  assert.equal(currentWatch(),'Watch');
  assert.equal(currentMove(),'Rising');
  clock+=6000;
  timers.at(-1)();
  assert.equal(currentWatch(),'Pending');
  assert.equal(currentMove(),'Pending');
  assert.equal(nodes['watch-rows'].children[1].children[1].textContent,'Watch');
  assert.equal(nodes['move-rows'].children[1].children[1].textContent,'Rising');
  // A future-issue marker is not a forecast that is available now.
  ctx.qaEvidence.watch.current['1m'].origin=ctx.qaEvidence.moves.current['1m'].origin=clock/1000-2;
  ctx.qaEvidence.watch.current['1m'].issued=ctx.qaEvidence.moves.current['1m'].issued=clock/1000+1;
  vm.runInContext('renderMoves()',ctx);
  assert.equal(currentWatch(),'Pending');
  assert.equal(currentMove(),'Pending');
  // Simulate Jupiter trade ticks, loss of its candle feed, and standalone fallback.
  clock=open+30000;
  await ctx.pickCoin({name:"JUP",pair:"JUPUSDT"});
  await tick();
  const [jupCandle,jupTrade]=sockets.slice(-2);
  assert.match(jupCandle.url,/data-stream\.binance\.vision\/stream/);
  assert.match(jupTrade.url,/jupusdt@trade$/);
  const trade=(ws,t,T,p)=>ws.onmessage({data:JSON.stringify({e:"trade",s:"JUPUSDT",t,T,p})});
  const candle=(ws,c,wrapped=true)=>{
    const d={e:"kline",s:"JUPUSDT",E:clock,k:{i:"5m",o:8,h:17,l:7,c,t:open,v:3}};
    ws.onmessage({data:JSON.stringify(wrapped?{data:d}:d)});
  };
  candle(jupCandle,12);
  trade(jupTrade,1,clock,14);
  assert.equal(vm.runInContext('state.lastPrice',ctx),14);
  clock+=100;
  trade(jupTrade,2,clock,15);
  candle(jupCandle,12);
  assert.equal(vm.runInContext('state.lastPrice',ctx),15);
  trade(jupTrade,1,clock,8);
  assert.equal(vm.runInContext('state.lastPrice',ctx),15);
  jupCandle.onclose();
  clock+=12500;
  trade(jupTrade,3,clock,16);
  timers.at(-1)();
  assert.equal(nodes.conn.textContent,'Live price · chart reconnecting');
  await retry();
  const rawCandle=socket;
  assert.match(rawCandle.url,/\/ws\/jupusdt@kline_5m$/);
  candle(rawCandle,13,false);
  assert.equal(nodes.conn.textContent,'Live');
  assert.equal(vm.runInContext('state.lastPrice',ctx),16);
  clock+=13000;
  timers.at(-1)();
  assert.match(nodes.conn.textContent,/^Stale/);
  assert.equal(vm.runInContext('quoteAt',ctx),0);
  nodes.coins.children[0].onclick();
  await tick();
  trade(jupTrade,4,clock,17);
  assert.notEqual(vm.runInContext('state.lastPrice',ctx),17);
  // A searched coin: live candles only, no estimates, and a quiet market is not an outage.
  const asked=[], mocked=ctx.fetch;
  ctx.fetch=path=>{asked.push(path);return mocked(path);};
  await ctx.pickCoin({name:'DOGE',pair:'DOGEUSDT',extra:true});
  await tick();
  assert.deepEqual(nodes.coins.children.map(b=>b.textContent),['BTC','SOL','DOGE']);
  assert.ok(!asked.some(p=>/pulse|evidence|overview|comparisons|coin=DOGE/.test(p)),asked.join());
  assert.equal(lines.size,0);
  assert.match(nodes['chart-hint'].textContent,/No likely price range to draw/);
  assert.match(socket.url,/dogeusdt@kline_5m\/dogeusdt@miniTicker\/btcusdt@miniTicker$/);
  const quiet=socket, shownPrice=vm.runInContext('state.lastPrice',ctx);
  for(let i=0;i<4;i++){
    clock+=5000;
    quiet.onmessage({data:JSON.stringify({data:{e:'24hrMiniTicker',s:'BTCUSDT',E:clock,o:'1',c:'2'}})});
    timers.at(-1)();
  }
  assert.equal(socket,quiet);
  assert.equal(nodes.conn.textContent,'Live');
  assert.equal(vm.runInContext('state.lastPrice',ctx),shownPrice);
  clock+=13000;
  timers.at(-1)();
  assert.match(nodes.conn.textContent,/^Stale/);
  assert.equal(ctx.money(0.00000401),'$0.00000401');
  assert.equal(ctx.money(0.1964),'$0.1964');
  nodes.coins.children[0].onclick();
  await tick();
  assert.equal(nodes.coins.children.length,2);
  console.log('Searched coin: live only, nothing estimated, quiet market stays live passed');
  console.log('Jupiter trade updates, candle fallback, stale guard and coin switch passed');
  console.log('Live evidence expires even if the minute-boundary callback is missed');
  console.log('Quote ordering, quote age, and scheduled forecast expiry passed');
  console.log('Hover, reconnect, timeout, missed candles, zoom and symbol switch passed');
})();
