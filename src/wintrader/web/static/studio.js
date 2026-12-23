"use strict";
const $=id=>document.getElementById(id), num=(v,d=2)=>v==null||!Number.isFinite(v)?"—":v.toLocaleString(undefined,{maximumFractionDigits:d}),
 pct=v=>v==null?"—":num(v*100)+"%", time=t=>t?new Date(t*1000).toLocaleString():"—",
 text=(id,s)=>$(id).textContent=s, raw=id=>$(id).valueAsNumber, price=v=>num(v,6);
const inside=new URLSearchParams(location.search).has("inside");
if(inside)document.documentElement.classList.add("inside");
let report,active,seq=0,prev="",lastState="",exportURL,newsTime=0;
function metric(title,value,note){
 const box=document.createElement("div");box.className="tile";
 for(const [tag,s] of [["span",title],["b",value],["span",note]]){
  const el=document.createElement(tag);el.textContent=s;box.append(el);
 }return box;
}
function explain(topic){
 const {score:s,band:b,current:c,shadow:a,timely,expected}=active;
 if(topic==="book")return $("levels").textContent+" Spread "+num(active.depth?.spread_bp)+" bp. Book tilt "+pct(active.depth?.imbalance)+".";
 if(topic==="compare"){
  const btc=report.cards.find(r=>r.pair==="BTCUSDT");
  if(!btc||active===btc)return "Select SOL or JUP for a comparison against BTC.";
  const base=new Map(btc.history.map(r=>[r.origin,r.outcome/r.price]));
  const paired=active.history.filter(r=>base.has(r.origin));
  return paired.length?active.pair+" beat BTC in "+pct(paired.filter(r=>r.outcome/r.price>base.get(r.origin)).length/paired.length)+" of "+paired.length+" matching candles. Historical comparison only.":"No synchronized calls.";
 }
 if(/risk|touch|loss|low|dip/.test(topic))return "The close fell below the lower band "+pct(b.below)+" of the time. The low touched it "+pct(b.touch)+" of the time across "+b.paths+" candles with complete high/low data. The paths and closes can have different sample sizes.";
 if(/regime|trend|state|volatil/.test(topic))return c?.exp?"Current state: "+c.exp.regime+". Average absolute move over eight bars was "+pct(c.exp.vol)+". Volume was "+num(c.exp.volume)+"× its prior 48-bar average. "+Object.entries(a.states).map(([k,[n,v]])=>k+" "+pct(v)+" correct ("+n+")").join(" · "):"Waiting for a complete shadow forecast.";
 if(/range|band|wide/.test(topic))return "The published range rescales historical moves using average absolute returns over 8, 48 and 192 bars. "+b.n+" settled ranges covered "+pct(b.inside)+" of closes. "+pct(b.above)+" were above and "+pct(b.below)+" below.";
 if(/late|data|available|availability|miss/.test(topic))return timely+" of "+expected+" elapsed slots had calls within ten seconds. "+s.n+" have settled. The window may include time before recording started.";
 if(/accura|reliab|probab|predict|right|skill|flat|baseline/.test(topic))return s.n?s.n+" calls scored "+pct(s.accuracy)+" correct against "+pct(s.nonup)+" always non-up. "+pct(s.flat)+" closed unchanged. Excluding flats leaves "+pct(s.changed)+" correct. "+(s.brier<s.base_loss?"Probability error was lower than the expanding baseline.":"Probability error did not beat the expanding baseline."):"No settled calls.";
 return "Try “How accurate?”, “How wide is the range?”, “What is the risk?” or “Which regime?”";
}
function replay(){
 const records=active.history,i=+$("replay").value,r=records[i];
 if(!r){text("point","No settled calls");$("plot").replaceChildren();return}
 const rows=records.slice(Math.max(0,i-79),i+1),vals=rows.flatMap(x=>[x.outcome,x.price,x.lo,x.hi]).filter(Number.isFinite);
 const top=Math.max(...vals),bottom=Math.min(...vals),y=p=>195-172*(p-bottom)/(top-bottom||1);
 const dx=790/Math.max(8,rows.length),x=j=>10+j*dx;
 let svg="";
 for(let k=0;k<=4;k++){
  const p=bottom+(top-bottom)*k/4;
  svg+='<path d="M0 '+y(p)+'H803" stroke="#284052"/><text x="810" y="'+(y(p)+4)+'" fill="#a5bbd2" font-size="13">'+price(p)+'</text>';
 }
 rows.forEach((a,j)=>{
  if((report.events||[]).some(n=>n.at>a.origin&&n.at<=a.target))
   svg+='<circle cx="'+x(j)+'" cy="208" r="3" fill="#d5adff"/>';
  if(a.lo!=null)svg+='<rect x="'+x(j)+'" y="'+y(a.hi)+'" width="'+dx+'" height="'+Math.max(1,y(a.lo)-y(a.hi))+'" fill="#49d9b9" opacity=".28"/>';
  if(j&&a.origin===rows[j-1].target)svg+='<path d="M'+x(j-1)+' '+y(rows[j-1].outcome)+' L'+x(j)+' '+y(a.outcome)+'" stroke="#e0ecff"/>';
  svg+='<circle cx="'+x(j)+'" cy="'+y(a.outcome)+'" r="3" fill="'+(a.lo!=null&&(a.outcome<a.lo||a.outcome>a.hi)?"#ffa765":"white")+'"><title>'+time(a.target)+' · '+price(a.outcome)+'</title></circle>';
 });
 $("plot").innerHTML=svg;
 const events=(report.events||[]).filter(n=>n.at>r.origin&&n.at<=r.target);
 text("point",time(r.target)+" · P(up) "+pct(r.p)+" · "+(r.lo==null?"No adaptive band":price(r.lo)+" – "+price(r.hi))+" · Closed "+price(r.outcome)+" · Settled calls only, gaps omitted. Purple dots mark recent headlines first available in each candle. "+events.slice(0,3).map(n=>n.title).join(" / "));
}
function portfolio(){
 const cards=report.cards.map(c=>[c,raw(c.pair)]),h=raw("hold"),cost=raw("fee")/10000;
 if(!Number.isInteger(h)||h<1||h>48||!(cost>=0&&cost<=.1)||cards.some(([,v])=>!(v>=0&&v<=1e10)))return text("risk","Check amounts, cost (0–1,000 bp) and hold (1–48 candles).");
 const used=cards.filter(([,v])=>v>0),maps=used.map(([c])=>new Map(c.history.map(r=>[r.origin,r]))),out=[];
 for(const start of maps[0]?.keys()||[]){
  let sum=0;
  for(let j=0;j<used.length;j++){
   let r=maps[j].get(start);
   for(let k=1;k<h&&r;k++)r=maps[j].get(r.target);
   if(!r){sum=NaN;break}
   sum+=used[j][1]*(r.outcome/maps[j].get(start).price-1-cost);
  }if(Number.isFinite(sum))out.push(sum);
 }
 if(!out.length)return text("risk","Enter a holding with synchronized history. Missing candles are skipped.");
 out.sort((a,b)=>a-b);
 const q=p=>num(out[Math.floor((out.length-1)*p)]),target=raw("target"),ref=active.current?.price;
 let extra="";
 if(target>0&&ref){
  const paths=active.history.filter(r=>r.min!=null);
  extra=paths.length?" One-candle target touch frequency at the same relative distance: "+pct(paths.filter(r=>target>=ref?r.max/r.price>=target/ref:r.min/r.price<=target/ref).length/paths.length)+" ("+paths.length+" paths).":" Waiting for high/low observations.";
 }
 text("risk",out.length+" historical windows · Net P&L in USDT · Worst "+q(0)+" · P10 "+q(.1)+" · Median "+q(.5)+" · P90 "+q(.9)+" · Loss frequency "+pct(out.filter(x=>x<0).length/out.length)+". Up to 720 calls per asset. Windows can overlap."+extra);
}
function rowValues(c){
 const x=c.current?.exp,btc=report.cards.find(r=>r.pair==="BTCUSDT")?.current?.exp;
 return {vol:x?.vol,volume:x?.volume,trend:x&&btc?x.trend-btc.trend:null,risk:c.current?.lo!=null?1-c.current.lo/c.current.price:null,skill:c.score.n?c.score.base_loss-c.score.brier:null,liq:c.futures.events?.reduce((a,b)=>a+b.usd,0)};
}
function scanner(){
 const rank=$("rank").value,rows=report.cards.map(c=>[c,rowValues(c)]).sort((a,b)=>(b[1][rank]??-Infinity)-(a[1][rank]??-Infinity));
 $("scan").replaceChildren();
 for(const [c,v] of rows){
  const tr=document.createElement("tr"),b=document.createElement("button");b.textContent=c.pair.replace("USDT","");b.onclick=()=>{$("coin").value=c.pair;render();window.scrollTo(0,0)};
  tr.insertCell().append(b);
  for(const s of [c.current?.exp?.regime||"—",pct(v.vol),num(v.volume),pct(v.risk==null?null:-v.risk),pct(v.trend),pct(c.depth?.imbalance),pct(c.oi_change),num(v.liq,0),num(v.skill,5)])tr.insertCell().textContent=s;
  $("scan").append(tr);
 }
 const live=rows.filter(([c])=>c.current?.exp);
 text("breadth",live.filter(([c])=>c.current.exp.trend>0).length+" of "+live.length+" tracked assets have positive 24-bar summed returns. Missing feeds show —.");
}
function alerts(){
 const c=active,v=rowValues(c),r=c.history.at(-1),list=[],state=c.current?.exp?.regime;
 if(!c.current)list.push("Missing current call");
 if(!c.depth)list.push("Order book stale");
 if(v.vol!=null&&v.vol*100>=raw("volatile"))list.push("Elevated volatility");
 if(v.volume!=null&&v.volume>=raw("surge"))list.push("Volume spike");
 if(v.liq>=raw("liq"))list.push("Liquidation threshold");
 if(r?.lo!=null&&(r.outcome<r.lo||r.outcome>r.hi))list.push("Last close outside range");
 if(c.score.n>=100&&c.score.brier>c.score.base_loss+.002)list.push("Brier worse than baseline");
 if(lastState&&state&&lastState!==state)list.push("Regime changed to "+state);
 const news=(report.events||[]).filter(n=>n.coins.includes(c.pair.replace("USDT",""))&&n.at>newsTime&&n.at<=report.at);
 if(newsTime&&news.length)list.push("New headline: "+news[0].title);
 newsTime=report.at;
 lastState=state;
 const message=list.join(" · ");
 text("alerts",message||"No active conditions");
 if(!report.preview&&message&&prev!==message&&$("notify").checked&&Notification.permission==="granted")new Notification(c.pair+" · "+report.horizon,{body:message});
 prev=message;
}

function context(){
 const {frames,walls}=active;
 const label=(x,y,s)=>'<text x="'+x+'" y="'+y+'" font-size="13" fill="#cddef2">'+s+'</text>';
 const l=Math.min(...frames.map(r=>r.low)),u=Math.max(...frames.map(r=>r.high));
 const px=v=>65+360*(v-l)/(u-l||1);
 $("cone").innerHTML=frames.length?frames.map((r,i)=>{
  const y=17+i*46;
  return label(4,y+4,r.horizon.replace(/[^0-9mh]/g,""))+'<path d="M'+px(r.low)+' '+y+'H'+px(r.high)+'" stroke="#56ccb8" stroke-width="9" stroke-linecap="round"/>';
 }).join(""):label(4,68,"Waiting for the next adaptive range");
 text("frameNote",frames.map(r=>r.horizon+" · "+price(r.low)+" – "+price(r.high)+" by "+new Date(r.target*1000).toLocaleTimeString()).join(" / "));
 const top=Math.max(...walls.map(r=>r[3])),bottom=Math.min(...walls.map(r=>r[1]));
 const y=v=>8+126*(top-v)/(top-bottom||1);
 $("heat").innerHTML=walls.length?walls.map(([t,b,bs,a,as])=>[[b,bs,"#5df0cd"],[a,as,"#ff9577"]].map(([p,s,color])=>
  '<rect x="'+((t-report.at+1800)*.19)+'" y="'+y(p)+'" width="5" height="8" fill="'+color+'" opacity="'+Math.min(1,.2+s*2)+'"><title>'+time(t)+' · '+price(p)+' · '+pct(s)+'</title></rect>').join("")).join("")+label(350,17,price(top))+label(350,140,price(bottom)):label(4,68,"No recent depth observations");
 const last=walls.at(-1);
 text("levels",last&&report.at-last[0]<90?"Largest bid "+price(last[1])+" · ask "+price(last[3])+". Brightness shows share of top 20 levels, sampled every 30s. Orders may disappear.":"Latest book unavailable.");
}
function render(){
 const old=active;active=report.cards.find(c=>c.pair===$("coin").value)||report.cards[0];
 if(!active){$("desk").hidden=true;text("warning","Recorder has no forecasts yet.");return}
 const changed=old?.pair!==active.pair||old?.current?.horizon!==report.horizon;
 if(changed){prev="";lastState="";$("target").value="";text("answer","")}
 $("desk").hidden=false;
 const {current:c,score:s,band:b,shadow:a,history}=active,x=c?.exp;
 text("stamp",active.pair+" · "+report.horizon+" · "+(c?"Issued "+time(c.issued)+" · Expires "+time(c.target)+" · Reference "+price(c.price):"Last issue "+time(active.last)));
 text("warning",!c?"Current forecast unavailable. Showing settled history only.":c.issued-c.origin>10?"Late forecast, excluded from scoring.":s.n<100?"Small sample. Treat estimates as provisional.":"");
 $("summary").replaceChildren(metric("P(up) · next close",pct(c?.p),"Flat counts as non-up"),
 metric("Correct · "+num(s.n)+" calls",pct(s.accuracy),"Always non-up "+pct(s.nonup)),
 metric("Range coverage",pct(b.inside),b.n+" settled ranges"),
 metric("On-time recording",pct(active.expected?active.timely/active.expected:null),active.timely+" / "+active.expected+" elapsed slots"));
 const atEnd=changed||$("replay").value===$("replay").max;
 $("replay").max=Math.max(0,history.length-1);if(atEnd)$("replay").value=$("replay").max;
 replay();
 const details=[explain("accuracy"),explain("availability"),explain("risk"),
 "Up calls "+num(s.up_calls)+" · Expanding base accuracy "+pct(s.base)+" · Paired accuracy difference, 95% day bootstrap "+(s.ci?s.ci.map(pct).join(" to "):"requires 14 days")+" · Reversal "+pct(s.reversal)+" vs model "+pct(s.paired)+" on "+num(s.pairs)+" matched calls.",
 "Brier (lower is better) "+num(s.brier,5)+" vs expanding base "+num(s.base_loss,5)+" · Calibration error "+pct(s.ece)+" · Mean absolute band midpoint error "+pct(b.mae),
 "Predicted → observed up rate by bin: "+(s.reliability||[]).map(([n,p,y])=>pct(p)+" → "+pct(y)+" ("+n+")").join(" · ")];
 $("detail").replaceChildren(...details.map(s=>{const p=document.createElement("p");p.textContent=s;return p}));
 const lab=$("lab");lab.replaceChildren();
 const add=s=>{const p=document.createElement("p");p.textContent=s;lab.append(p)};
 if(x){
  add(x.regime+" · Empirical frequencies over 721 returns. Cutoffs ±"+pct(x.scale)+" and ±"+pct(2*x.scale)+". The middle includes small changes.");
  const line=document.createElement("div");line.className="bar";
  x.probs.forEach((v,i)=>{const z=document.createElement("i");z.style.width=pct(v);z.style.background=["#ed7964","#efb182","#64788f","#6abbae","#59e4bc"][i];line.append(z)});lab.append(line);
  add(["Large fall","Fall","Inside","Rise","Large rise"].map((k,i)=>k+" "+pct(x.probs[i])).join(" · "));
  if(c.lo!=null){
   add("Published "+price(c.lo)+" – "+price(c.hi)+" · Challenger "+price(x.v2[0])+" – "+price(x.v2[1])+(x.samples<60?" · Warm-up "+x.samples+"/60":" · "+x.samples+" settled errors"));
   add("Prior candles touching these relative distances · Lower "+pct(x.down_touch)+" · Upper "+pct(x.up_touch));
  }
  if(c.delay>10)add("Late shadow estimate excluded from scores.");
 }else add(report.preview?"This snapshot predates the shadow recorder. No forecasts were backfilled.":"Waiting for the next complete candle. No shadow forecasts are backfilled.");
 add("Paired interval loss · Published "+num(a.v1.loss,6)+" · Challenger "+num(a.v2.loss,6)+" ("+a.v2.n+" pairs). Lower is better.");
 add("Five-class Brier "+num(a.movement,5)+" ("+a.n+") · Lower touch Brier "+num(a.touch_loss,5)+" · Up precision/recall "+pct(a.tails.up.precision)+" / "+pct(a.tails.up.recall)+" · Down "+pct(a.tails.down.precision)+" / "+pct(a.tails.down.recall));
 text("versions",report.version+" / "+report.pulse+" / "+report.range+" · Binance spot · Wait · Research only. No trading edge demonstrated.");
 if(exportURL)URL.revokeObjectURL(exportURL);
 exportURL=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:"application/json"}));$("export").href=exportURL;
 scanner();portfolio();alerts();context();
 document.dispatchEvent(new Event("studio-update"));
 if($("question").value&&$("question").dataset.topic)text("answer",explain($("question").dataset.topic));
}
async function refresh(){
 const id=++seq;
 try{
  const res=await fetch("/api/studio/"+$("frame").value+"?days="+$("days").value,{cache:"no-store",signal:AbortSignal.timeout(15000)});
  if(!res.ok)throw Error("Data unavailable");
  const data=await res.json();if(id!==seq)return;
  report=data;
  if(!$("coin").options.length){
   for(const c of report.cards){
    const name=c.pair.replace("USDT","");
    $("coin").add(new Option(name,c.pair));
    const l=document.createElement("label"),v=document.createElement("input");l.textContent=name;v.type="number";v.min="0";v.id=c.pair;v.value=c===report.cards[0]?1000:0;v.oninput=portfolio;l.append(v);$("weights").append(l);
   }
  }
  text("sync",(data.preview?"Snapshot · ":"Checked · ")+time(data.at));
  if(data.preview){
   $("notify").disabled=true;
   document.querySelector("header a").textContent="Wintrader / Offline preview";
   document.querySelector("header a").removeAttribute("href");
  }
  render();
 }catch(e){if(id===seq){$("desk").hidden=true;text("sync","Disconnected");text("warning","Unable to refresh the scorecard. Retrying automatically.");console.error(e)}}
}
$("replay").oninput=replay;$("rank").onchange=scanner;$("coin").onchange=render;
for(const id of ["frame","days"])$(id).onchange=()=>{$("desk").hidden=true;refresh()};
for(const id of ["fee","target","hold"])$(id).oninput=portfolio;
for(const id of ["volatile","surge","liq"]){
 const el=$(id);try{el.value=localStorage.getItem("studio."+id)??el.value}catch{}
 el.onchange=()=>{alerts();try{localStorage.setItem("studio."+id,el.value)}catch{}};
}
$("notify").onchange=async()=>{if($("notify").checked&&(!("Notification" in window)||await Notification.requestPermission()!=="granted")){$("notify").checked=false;text("alerts","Browser notifications unavailable. On-page alerts remain active.")}};
$("question").oninput=()=>{delete $("question").dataset.topic;text("answer","")};
$("ask").onsubmit=async e=>{
 e.preventDefault();
 const q=$("question"),question=q.value;
 text("answer","Checking scorecard…");
 let topic=question.toLowerCase();
 try{
  const result=await fetch("/api/studio/topic",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question})});
  if(result.ok)topic=(await result.json()).topic;
 }catch{}
 if(q.value===question){q.dataset.topic=topic;text("answer",explain(topic))}
};
refresh();setInterval(refresh,30000);
