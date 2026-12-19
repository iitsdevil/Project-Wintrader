"use strict";
// Confirm only after C closes. Resolve on later closed candles, never on C.
function fairGaps(bars,step,cutoff) {
  const zones=[];
  let open=[];
  for(let i=0;i<bars.length;i++){
    const c=bars[i];
    if(c.time+step>cutoff) break;
    if(i && c.time-bars[i-1].time!==step){open=[];zones.length=0;}
    open=open.filter(z=>{
      const wick=z.side===1?c.low:c.high;
      z.depth=Math.max(z.depth,Math.min(1,(z.near-wick)/(z.near-z.far)));
      const broken=(c.close-z.far)*z.side<0;
      if(broken || z.depth>=1 || wick===z.far){
        z.status=broken?"Invalidated":"Filled";z.depth=1;z.end=c.time+step;
        return false;
      }
      if(z.depth>0 || wick===z.near) z.status="Partial";
      return true;
    });
    if(i<2 || bars[i-1].time-bars[i-2].time!==step || c.time-bars[i-1].time!==step) continue;
    const a=bars[i-2],side=c.low>a.high?1:c.high<a.low?-1:0;
    if(!side) continue;
    const near=side===1?c.low:c.high,far=side===1?a.high:a.low;
    const z={near,far,mid:(near+far)/2,side,start:c.time+step,status:"Fresh",depth:0};
    open.push(z);zones.push(z);
  }
  return zones;
}

const gapParents={"1m":"5m","5m":"15m","15m":"1h","1h":"4h","4h":"1d"};
function retest(bars,step,parent,now){
  const b=bars.filter(c=>c.time+step<=now).slice(-41);
  const c=b.at(-1);
  if(!parent || b.length<41 || c.time+2*step<=now || b.some((bar,i)=>bar.time!==b[0].time+i*step))return null;
  const end=Math.floor((c.time+step-TZ)/parent)*parent+TZ;
  const index=40-(c.time+step-end)/step;
  const move=b[index].close-b[index-3*parent/step].close;
  const high=(i,n)=>Math.max(...b.slice(i-n,i).map(x=>x.high));
  const low=(i,n)=>Math.min(...b.slice(i-n,i).map(x=>x.low));
  let bos=0;
  for(let i=21;i<=40;i++){
    if(b[i].close>high(i,20))bos=1;
    else if(b[i].close<low(i,20))bos=-1;
  }
  for(let i=39;i>=20;i--){
    const side=b[i].low>b[i-2].high?1:b[i].high<b[i-2].low?-1:0;
    if(!side)continue;
    const hit=x=>side===1?x.low<=b[i].low:x.high>=b[i].high;
    if(!hit(c)||b.slice(i+1,40).some(hit)) break;
    const sweep=side===1?c.low<low(40,5)&&c.close>low(40,5):c.high>high(40,5)&&c.close<high(40,5);
    return {side,sweep,structure:bos===side,higher:move*side>0,age:40-i};
  }
  return {};
}
function setupGaps(){
  let checks=[],period="Development";
  function retestPanel(){
    const parent=gapParents[state.interval];
    const r=retest(data.slice(-42),seconds[state.interval],seconds[parent],Date.now()/1000+TZ);
    $("retest-live").textContent=!parent?"Choose 1m through 4h for retest analysis":!r?"Waiting for complete candles":!r.side?
      "No qualifying first touch at the last close":(r.side===1?"Bullish":"Bearish")+" gap · "+r.age+" bars old · "+
      [["Sweep",r.sweep],["Structure",r.structure],[parent+" trend",r.higher]].map(([k,v])=>k+(v?" ✓":" ×")).join(" · ");
    const rows=checks.filter(x=>x.h===state.interval && x.pair===state.coin?.pair && x.period===(period==="Development"?"all":"recent"));
    $("retest-context").textContent=rows.length?state.interval+" with "+parent+" confirmation · "+
      (period==="Development"?"Annual tests through 13 Feb 2026":"15 Nov – 14 Dec 2026 UTC · frozen replay"):"Comparison unavailable";
    const rate=(n,d)=>d?pct(n/d,2):"—";
    $("retest-rows").replaceChildren(...rows.map(x=>{
      const tr=el("tr");
      tr.append(...[x.rule,x.calls.toLocaleString(),rate(x.calls,x.eligible),x.flat,x.correct+" / "+x.n,
        rate(x.correct,x.n),rate(x.old,x.n),rate(x.reverse,x.n),x.longs?pct(x.net_bp/10000,3):"—"].map(v=>el("td","",v)));
      return tr;
    }));
  }
  segment($("retest-window"),["Development","Recent"],period,v=>{period=v;retestPanel();});
  let data=[],stats=[],zones=[],selected=[],enabled=saved("fvg",true),history=false,cache="",pin=null;
  const button=$("fvg-toggle"), layer=$("gap-layer");
  const distance=z=>Math.max(0,(state.lastPrice-z.near)*z.side,(z.far-state.lastPrice)*z.side);
  function draw(){
    if(!enabled || !chart || !candles.priceToCoordinate || !data.length || !selected.length){
      layer.replaceChildren();cache="";return;
    }
    const scale=chart.timeScale(), width=scale.width(),height=$("chart").clientHeight;
    const x=t=>scale.logicalToCoordinate(data.length-1+(t-data.at(-1).time)/seconds[state.interval]);
    const boxes=[];
    for(const z of selected){
      const left=Math.max(0,x(z.start)),right=z.end?Math.min(width,x(z.end)):width;
      const y=candles.priceToCoordinate(z.near),v=candles.priceToCoordinate(z.far);
      if(y==null || v==null || left>=right || Math.min(y,v)>height || Math.max(y,v)<0) continue;
      boxes.push([left,right,Math.min(y,v),Math.abs(y-v),z.side,z.end,z===pin,z.status]);
    }
    const id=JSON.stringify(boxes);
    if(id===cache)return;
    cache=id;
    layer.replaceChildren(...boxes.map(([left,right,top,size,side,end,focus,status])=>{
      const box=el("div","gap-box "+(side===1?"bull":"bear")+(end?" done":"")+(focus?" focus":""));
      Object.assign(box.style,{left:left+"px",top:top+"px",width:(right-left)+"px",height:Math.max(2,size)+"px"});
      if((focus || size>=15) && right-left>100) box.append(el("span","",end?status:side===1?"Bull FVG":"Bear FVG"));
      return box;
    }));
  }
  function table(){
    const current=zones.filter(z=>!z.end).sort((a,b)=>distance(a)-distance(b));
    const shown=[1,-1].flatMap(side=>current.filter(z=>z.side===side).slice(0,3));
    if(history) shown.push(...zones.filter(z=>z.end).slice(-5).reverse());
    selected=shown;
    $("gap-title").textContent=state.coin.name+" · "+state.interval+" · "+current.length+" open";
    $("gap-rows").replaceChildren(...shown.map(z=>{
      const tr=el("tr",z===pin?"pinned":"");
      const b=el("button",z.side===1?"bull":"bear",z.side===1?"Bullish":"Bearish");
      b.onclick=()=>{pin=pin===z?null:z;table();};
      const td=el("td");td.append(b);tr.append(td);
      const gap=z.end?"—":distance(z)===0?"Inside":pct(distance(z)/state.lastPrice,2);
      tr.append(...[localTime((z.start-TZ)*1000),money(z.near),money(z.mid),money(z.far),gap,pct(z.depth,1),z.status].map(s=>el("td","",s)));
      return tr;
    }));
    $("gap-empty").textContent=shown.length?"":data.length?"No matching zones in loaded candles.":"Waiting for candle history…";
    draw();
  }
  function summary(){
    retestPanel();
    const rows=stats.filter(r=>r.h===state.interval && r.pair===state.coin?.pair);
    const rate=(n,d)=>d?pct(n/d,1):"—";
    $("gap-stats").replaceChildren(...rows.map(r=>{
      const tr=el("tr");
      tr.append(...[(r.side===1?"Bull":"Bear")+(r.kind==="gap"?" FVG":" control"),r.n.toLocaleString(),
        rate(r.touch,r.n),rate(r.half,r.n),rate(r.filled,r.n),rate(r.broken,r.n),rate(r.bounce,r.touch),
        r.touch?(r.wait/r.touch).toFixed(1):"—"].map(s=>el("td","",s)));
      return tr;
    }));
    $("gap-period").textContent=rows.length?"Development replay through 13 Feb 2026 UTC · "+state.coin.name+" "+state.interval:"Replay unavailable for this interval.";
  }
  function compute(){
    retestPanel();
    const step=seconds[state.interval];
    zones=fairGaps(data.slice(-400),step,Date.now()/1000+TZ);
    pin=zones.find(z=>z.start===pin?.start);
    table();
  }
  function toggle(){
    button.setAttribute("aria-pressed",String(enabled));
    $("gap-panel").hidden=!enabled;
    draw();
  }
  button.onclick=()=>{enabled=!enabled;remember("fvg",enabled);toggle();};
  $("gap-past").onclick=()=>{history=!history;$("gap-past").setAttribute("aria-pressed",String(history));table();};
  toggle();
  setInterval(()=>{
    if(enabled && data.length && data.at(-1).time+seconds[state.interval]<=Date.now()/1000+TZ)
      $("retest-live").textContent="Waiting for the next candle update";
  },1000);
  fetch("/static/confluence.json").then(r=>r.json()).then(rows=>{if(Array.isArray(rows)){checks=rows;retestPanel();}}).catch(()=>retestPanel());
  chart?.timeScale().subscribeVisibleLogicalRangeChange?.(draw);
  if(candles?.priceToCoordinate)setInterval(draw,180);
  fetch("/static/gaps.json").then(r=>r.json()).then(rows=>{if(Array.isArray(rows)){stats=rows;summary();}}).catch(()=>summary());
  return {
    reset(){data=[];pin=null;zones=[];table();summary();},
    load(bars){data=bars.slice();compute();summary();},
    update(bar){
      if(data.at(-1)?.time===bar.time){data[data.length-1]=bar;table();}
      else{data.push(bar);compute();}
    }
  };
}
