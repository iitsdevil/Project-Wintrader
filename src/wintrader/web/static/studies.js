"use strict";
// Chart state stays local to this browser. All indicators are trailing.
function saved(key, fallback) {
  try { return JSON.parse(localStorage.getItem("wintrader."+key)) ?? fallback; }
  catch { return fallback; }
}
function remember(key, value) {
  try { localStorage.setItem("wintrader."+key, JSON.stringify(value)); } catch {}
}

function indicators(bars) {
  let fast, slow, signal, gain=0, loss=0;
  const ema=(prev,v,n)=>prev===undefined?v:prev+2*(v-prev)/(n+1);
  return bars.map((bar,i)=>{
    const c=bar.close, change=i?c-bars[i-1].close:0;
    fast=ema(fast,c,12); slow=ema(slow,c,26);
    const macd=fast-slow;
    signal=ema(signal,macd,9);
    gain=gain*(i<=14?1:13/14)+Math.max(change,0)/14;
    loss=loss*(i<=14?1:13/14)+Math.max(-change,0)/14;
    const point={time:bar.time,volume:bar.volume};
    if(i>=14) point.rsi=gain+loss?100*gain/(gain+loss):50;
    if(i>=33) Object.assign(point,{macd,signal});
    if(i>=19) {
      const block=bars.slice(i-19,i+1);
      const mean=block.reduce((s,b)=>s+b.close,0)/20;
      const sd=Math.sqrt(block.reduce((s,b)=>s+(b.close-mean)**2,0)/20);
      const volume=block.reduce((s,b)=>s+b.volume,0);
      if(volume) point.vwap=block.reduce((s,b)=>s+b.volume*(b.high+b.low+b.close)/3,0)/volume;
      Object.assign(point,{upper:mean+2*sd,lower:mean-2*sd,mean});
    }
    if(i>=20) {
      const prior=bars.slice(i-20,i);
      point.support=Math.min(...prior.map(b=>b.low));
      point.resistance=Math.max(...prior.map(b=>b.high));
    }
    return point;
  });
}

// The simple view hides saved indicators without forgetting them.
const plainView=()=>Boolean(document.body?.classList.contains("simple"));

const OPENING_VIEW = 400; // candles shown at first; scroll left or zoom out for the rest
function setupStudies() {
  const modes=["Volume","RSI","MACD"];
  const names=[...modes,"VWAP 20","Bands","Levels","News","Calls"];
  const selected=new Set(saved("studies",[]));
  const series=new Map();
  let bars=[], points=[], cacheKey="";
  const key=()=>state.coin.pair+"."+state.interval;
  const panel=$("chart-panel");
  $("expand").onclick=()=>{
    const active=panel.classList.toggle("expanded");
    $("expand").textContent=active?"Exit full screen":"Full screen";
  };
  document.addEventListener?.("keydown",e=>{
    if(e.key==="Escape" && panel.classList.contains("expanded")) $("expand").onclick();
  });
  if(!chart) return {reset(){},load(){},update(){},markers(){},describe(){}};

  function controls(){
    $("studies").replaceChildren(...names.map(name=>{
      const b=el("button","",name);
      b.type="button";
      b.setAttribute("aria-pressed",String(selected.has(name)));
      b.onclick=()=>{
        if(selected.has(name)) selected.delete(name);
        else {
          if(modes.includes(name)) modes.forEach(m=>selected.delete(m));
          selected.add(name);
        }
        remember("studies",[...selected]);
        controls(); rebuild();
      };
      return b;
    }));
  }
  function rebuild() {
    for(const s of series.values()) chart.removeSeries(s);
    series.clear();
    const bottom=modes.some(n=>selected.has(n));
    chart.priceScale("right").applyOptions({scaleMargins:{top:.08,bottom:bottom&&!plainView()?.28:.10}});
    const add=(name,color,pane=false)=>{
      const options={priceScaleId:pane?"study":"right",color,lineWidth:1,
        lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false};
      const s=name==="volume"?chart.addHistogramSeries(options):chart.addLineSeries(options);
      if(pane) s.priceScale().applyOptions({scaleMargins:{top:.8,bottom:.02}});
      series.set(name,s);
    };
    if(selected.has("Volume")) add("volume","#5992ad",true);
    if(selected.has("RSI")) add("rsi","#c6a3ff",true);
    if(selected.has("MACD")) {add("macd","#65cfff",true);add("signal","#f6bd60",true);}
    if(selected.has("VWAP 20")) add("vwap","#ffcb77");
    if(selected.has("Bands")) {add("upper","#829ddd");add("mean","#bbcdfc");add("lower","#829ddd");}
    if(selected.has("Levels")) {add("support","#31c5a6");add("resistance","#fd8e88");}
    for(const s of series.values()) s.applyOptions?.({visible:!plainView()});
    cacheKey="";
    refresh(false); markers();
  }
  const readings = {
    volume:["Volume","#5992ad"],rsi:["RSI 14","#c6a3ff"],
    macd:["MACD 12/26","#65cfff"],signal:["Signal 9","#f6bd60"],
    histogram:["MACD hist.","#65cfff"],vwap:["VWAP 20","#ffcb77"],
    upper:["Upper band","#829ddd"],mean:["SMA 20","#bbcdfc"],lower:["Lower band","#829ddd"],
    support:["Support 20","#31c5a6"],resistance:["Resistance 20","#fd8e88"]
  };
  let latestLegend="";
  function valuesAt(point, bar) {
    const keys=[...series.keys()];
    if(selected.has("MACD")) keys.splice(keys.indexOf("signal")+1,0,"histogram");
    return keys.map(k=>{
      const v=k==="histogram"?point?.macd-point?.signal:point?.[k];
      const max=k==="rsi"?1:k==="volume"?2:decimals(Math.abs(bar?.close||0))+(["macd","signal","histogram"].includes(k)?2:1);
      const value=Number.isFinite(v)?v.toLocaleString(undefined,
        {minimumFractionDigits:k==="rsi"?1:0,maximumFractionDigits:max}):"—";
      return [...readings[k],value];
    });
  }
  function describe(bar) {
    const detail=$("study-info");
    const words=[];
    if(bar && bar.time!==bars.at(-1)?.time && series.size) {
      const p=points.find(v=>v.time===bar.time);
      words.push("Hovered candle: "+valuesAt(p,bar).map(([name,,v])=>name+" "+v).join(" · "));
    }
    if(selected.has("News")) words.push("N · observed news batch");
    if(selected.has("Calls")) words.push(state.interval==="1d"?"No daily calls":"↑ up / ↓ flat or down · green correct, red missed");
    detail.textContent=words.join("   ·   ");
    detail.hidden=!words.length;
  }
  function renderLatest() {
    const row=$("study-latest"), bar=bars.at(-1);
    const values=valuesAt(points.at(-1),bar);
    const signature=JSON.stringify(values);
    if(signature===latestLegend) return;
    latestLegend=signature;
    row.hidden=!values.length;
    row.replaceChildren(...(values.length?[el("span","study-current","Latest candle")]:[]),
      ...values.map(([name,color,value])=>{
        const chip=el("span","study-reading");
        const label=el("span","",name);
        label.style.color=color;
        chip.append(label,el("b","",value));
        return chip;
      }));
  }
  function refresh(single) {
    points=series.size?indicators(bars):[];
    for(const [k,s] of series) {
      const values=(single?points.slice(-1):points).filter(p=>Number.isFinite(p[k]))
        .map(p=>({time:p.time,value:p[k]}));
      if(!single) s.setData(values);
      else if(values.length) s.update(values[0]);
    }
    renderLatest();
    describe(hoveredBar||latestBar);
  }
  function markers(){
    if(!candles.setMarkers) return;
    if(plainView()) {candles.setMarkers([]);cacheKey="";return;}
    const marks=[],step=seconds[state.interval];
    const times=new Set(bars.map(b=>b.time));
    if(selected.has("News")) {
      const placed=new Set();
      for(const e of observation?.events||[]) {
        const time=Math.floor(e.origin/step)*step+TZ;
        if(times.has(time)&&!placed.has(time)) marks.push({time,position:"aboveBar",shape:"circle",color:"#f6bd60",text:"N"});
        placed.add(time);
      }
    }
    if(selected.has("Calls")) for(const m of observation?.markers?.[state.interval]||[]) {
      const time=m.origin+TZ;
      if(times.has(time)) marks.push({time,position:"belowBar",shape:m.p>.5?"arrowUp":"arrowDown",
        color:m.correct?"#42dca9":"#ff8187"});
    }
    const next=JSON.stringify(marks);
    if(next!==cacheKey) candles.setMarkers(marks.sort((a,b)=>a.time-b.time));
    cacheKey=next;
  }
  const scale=chart.timeScale();
  scale.subscribeVisibleLogicalRangeChange?.(range=>{
    if(!bars.length||!range||range.to<=range.from) return;
    remember(key(),{width:range.to-range.from,end:bars.at(-1).time-TZ,offset:range.to-bars.length+1});
  });
  controls();
  return {
    reset(){bars=[];points=[];cacheKey="";candles.setMarkers?.([]);for(const s of series.values()) s.setData([]);renderLatest();describe(null);},
    load(data){
      const prefs=saved(key(),null);
      bars=data;
      if(chart.priceScale) rebuild();
      let to=bars.length-1;
      if(prefs) {
        to+=prefs.offset;
        if(prefs.offset< -1) to-=(bars.at(-1).time-TZ-prefs.end)/seconds[state.interval];
      }
      if(prefs && to>0 && prefs.width>0) scale.setVisibleLogicalRange({from:to-prefs.width,to});
      else if(bars.length>OPENING_VIEW) scale.setVisibleLogicalRange({from:to-OPENING_VIEW,to:to+5});
      else scale.fitContent();
    },
    update(bar){
      if(bars.at(-1)?.time===bar.time) bars[bars.length-1]=bar;
      else bars.push(bar);
      if(series.size) refresh(true);
    },
    markers,describe,rebuild
  };
}
