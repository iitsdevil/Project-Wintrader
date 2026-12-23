// Deterministic browser-state test exercising the production chart controls.
const assert=require("node:assert/strict"), fs=require("node:fs"), vm=require("node:vm");
const base="src/wintrader/web/static/";
const nodes=new Map();
const el=(tag,cls,textContent)=>({textContent,children:[],style:{},setAttribute(){},
  replaceChildren(...items){this.children=items;},append(...items){this.children.push(...items);}});
for(const [,id] of fs.readFileSync(base+"index.html","utf8").matchAll(/id="([^"]+)"/g)) nodes.set(id,el());
const chart={priceScale:()=>({applyOptions(){}}),removeSeries(){},
  addLineSeries(){return {setData(){},update(){},priceScale:chart.priceScale};},
  addHistogramSeries(){return this.addLineSeries();},timeScale:()=>({fitContent(){}})};
const state={coin:{pair:"JUPUSDT"},interval:"1h"};
const ctx=vm.createContext({chart,state,candles:{setMarkers(){}},document:{},el,$:id=>nodes.get(id),
  decimals:p=>p>=1000?2:p>=1?3:p>=.01?4:6,TZ:0,seconds:{"1h":3600,"15m":900},
  observation:null,hoveredBar:null,latestBar:null});
vm.runInContext(fs.readFileSync(base+"studies.js","utf8"),ctx);
const studies=ctx.setupStudies(), row=nodes.get("study-latest"), detail=nodes.get("study-info");
const select=name=>nodes.get("studies").children.find(b=>b.textContent===name).onclick();
const value=name=>row.children.find(c=>c.children[0]?.textContent===name)?.children[1]?.textContent;
select("RSI");
assert.equal(value("RSI 14"),"—");
const bars=Array.from({length:40},(_,i)=>({time:i+1,close:i+1,high:i+1,low:i+1,volume:1}));
studies.load(bars);
const fmt=(n,d=0)=>n.toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d});
assert.equal(value("RSI 14"),fmt(100,1));
studies.describe(bars[20]);
assert.match(detail.textContent,/Hovered candle.*RSI 14/);
const live={...bars.at(-1),close:20};
studies.update(live);
const expected=ctx.indicators(bars).at(-1).rsi.toLocaleString(undefined,{minimumFractionDigits:1,maximumFractionDigits:1});
assert.equal(value("RSI 14"),expected);
assert.notEqual(expected,fmt(100,1));
select("MACD");
assert.equal(value("RSI 14"),undefined);
for(const name of ["MACD 12/26","Signal 9","MACD hist."]) assert.notEqual(value(name),"—");
select("VWAP 20"); select("Bands"); select("Levels");
for(const name of ["VWAP 20","Upper band","SMA 20","Lower band","Support 20","Resistance 20"])
  assert.ok(value(name) && value(name)!=="—",name);
select("Volume");
assert.equal(value("Volume"),"1");
studyReset();
function studyReset(){
  state.coin={pair:"SOLUSDT"}; state.interval="15m";
  studies.reset();
  assert.equal(value("Volume"),"—");
  assert.equal(value("SMA 20"),"—");
  studies.load([{time:500,close:5,high:5,low:5,volume:0}]);
  assert.equal(value("Volume"),"0");
  select("Volume"); select("VWAP 20"); select("Bands"); select("Levels");
  assert.equal(row.hidden,true);
}
console.log("Current indicator readout checks passed.");
