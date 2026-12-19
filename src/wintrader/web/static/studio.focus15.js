// Fixed 15m development replay, never a current call.
(() => {
  if (location.port==="8796") {
    fetch("/forward-15m",{method:"HEAD",cache:"no-store"}).then(response=>{
      $("forward-15m").hidden=!response.ok;
    }).catch(()=>{});
  }
  const names={surge:"Surge-1",blend:"Previous blend",boost:"Intrabar",focus:"Focused",
    tree:"New tree",even:"Even odds",reverse:"Reversal",pulse:"Pulse",move_side:"Moves-2",
    surge_side:"Surge-1",side:"Previous direction",symmetric:"Symmetric",multi:"Multiple widths"};
  let data;
  function row(id,values){
    const tr=$(id).insertRow();
    for(const v of values) tr.insertCell().textContent=v;
  }
  function example(){
    text("focus-example","");
    if(!active || !data || report.horizon!=="15m") return;
    const a=data.sample[active.pair], i=+$("past-move").value;
    if(!a.times[i])return;
    const tier=(standard,wide)=>standard[i]?"Standard":wide[i]?"Watch":"No alert";
    const side=p=>p===.5?"even":(p>.5?"upper ":"lower ")+pct(Math.max(p,1-p));
    text("focus-example","Focused 15m · "+pct(a.focus[i])+" movement probability · Per coin "+
      tier(a.per_coin,a.per_coin_wide)+" · Shared cutoff "+tier(a.focus_standard,a.focus_wide)+
      ". If outside, symmetric model "+side(a.symmetric[i])+" and multiple widths "+side(a.multi[i])+
      ". Selective direction "+(a.confident[i]?"issued.":"withheld."));
  }
  function show(){
    if(!active)return;
    $("focus-panel").hidden=report.horizon!=="15m";
    example();
    if(!data || report.horizon!=="15m")return;
    const pair=$("scope").value==="all"?"all":active.pair;
    const alerts=data.alerts.filter(r=>r.pair===pair);
    const find=(model,policy)=>alerts.find(r=>r.model===model&&r.policy===policy);
    const policy=$("focus-policy").value;
    const wide=policy==="wide", prior=wide?"blend":"surge";
    const actual=["wide","standard"].includes(policy);
    const old=find(prior,wide?"watches":"original"), fresh=find("focus",policy);
    $("focus-results").replaceChildren();
    function add(label,r){row("focus-results",[label,num(r.alerts),num(r.hits),num(r.false_alerts),
        num(r.missed),pct(r.precision),pct(r.recall),num(r.brier,5)]);}
    if(actual){
      add(wide?"Earlier watches":"Earlier standard",old);
      add(names[prior]+" · shared cutoff",find(prior,policy));
      add("Focused · shared cutoff",fresh);
      add("Focused · per coin (exploratory)",find("focus",wide?"per_coin_wide":"per_coin"));
    }else for(const m of ["surge","blend","boost","tree","focus"])add(names[m],find(m,policy));
    const delta=(x,label)=>num(Math.abs(x))+(x<0?" fewer ":x>0?" more ":" change in ")+label;
    text("focus-caption",(pair==="all"?"All coins":pair)+" · "+num(fresh.events)+" significant moves. "+
      (actual?"Focused vs earlier · "+delta(fresh.hits-old.hits,"hits")+" · "+
        delta(fresh.false_alerts-old.false_alerts,"false alarms")+
        ". Each shared cutoff targets the earlier hit count across all coins in the prior two months. This shifted alerts from BTC and SOL to JUP. The per-coin comparison keeps the old alert rules and changes only the score.":
        "Same retrospective volume per coin and year. Ties share credit. These ranks cannot trigger alerts in real time."));
    const dir=data.direction.filter(r=>r.pair===pair&&r.policy===$("focus-group").value);
    const m=dir.find(r=>r.model==="multi");
    const base=data.direction.find(r=>r.pair===pair&&r.model==="multi"&&r.policy==="standard");
    text("focus-side-caption",num(m.issued)+" of "+num(base.issued)+" standard range alerts selected. "+
        num(m.breaks)+" actual breaks. Every method below uses the same selected alerts. "+
        "The selective rule uses the median confidence of the multiple-width model on past standard range alerts.");
    $("focus-sides").replaceChildren();
    for(const r of dir) row("focus-sides",[names[r.model],num(r.correct),pct(r.accuracy),pct(r.joint),num(r.brier,5)]);
  }
  for (const id of ["scope","focus-policy","focus-group"])$(id).addEventListener("change",show);
  document.addEventListener("studio-update",show);
  document.addEventListener("studio-example",example);
  fetch("/static/studio.focus15.json").then(r=>r.json()).then(d=>{data=d;show()})
    .catch(()=>text("focus-caption","15m historical results unavailable."));
})();
