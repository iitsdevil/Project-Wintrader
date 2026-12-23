// Read-only desktop replay. All dates and probabilities come from scored test folds.
(() => {
  let data;
  const labels = {surge:"Surge-1",breakout:"Breakout",boost:"Intrabar",blend:"Blend",
    even:"Even odds",reverse:"Reversal",pulse:"Pulse",move_side:"Moves-2",surge_side:"Surge-1",side:"Breakout direction"};
  function row(id, values) {
    const tr=$(id).insertRow();
    for (const value of values) tr.insertCell().textContent=value;
  }
  function inspect(){
    if (!data || !active) return;
    const a=data.examples[report.horizon][active.pair];
    const i=+$("past-move").value;
    if (!a.times[i]) return;
    const tier=prefix=>a[prefix+"standard"][i]?"Standard":a[prefix+"expanded"][i]?"Watch":"No alert";
    text("watch-example","Move blend "+pct(a.blend[i])+" · "+tier("")+
      (a.side?" / Range "+tier("b_")+" · Lower "+pct(a.lower[i])+" · Inside "+pct(a.inside[i])+
      " · Upper "+pct(a.higher[i])+". If outside, "+pct(a.side[i])+" upper. Actual close "+
      (a.breach[i]?(a.upper[i]?"above":"below"):"inside")+" the range.":""));
  }
  function show(){
    if (!data || !active) return;
    const h=report.horizon, pair=$("scope").value==="all"?"all":active.pair;
    const match=r=>r.h===h && r.pair===pair;
    const ranged=!!data.examples[h][active.pair].side;
    $("watch-target").options[1].disabled=!ranged;
    if(!ranged) $("watch-target").value="event";
    const target=$("watch-target").value, ref=target==="event"?"surge":"breakout";
    const alerts=data.alerts.filter(r=>match(r)&&r.target===target);
    const get=(model,policy)=>alerts.find(r=>r.model===model&&r.policy===policy);
    const base=get(ref,"p90"), wide=get("blend","expanded");
    text("watch-summary",(pair==="all"?"All coins":pair)+" · "+h+" · Adding watches caught "+
      num(wide.hits-base.hits)+" more of "+num(base.events)+" events and added "+
      num(wide.false_alerts-base.false_alerts)+" false alarms.");
    const budget=$("watch-budget").value;
    $("watch-results").replaceChildren();
    const rows=budget==="actual"?[["Standard",base],["Standard + old score watches",get(ref,"control")],
        ["Standard + blend watches",wide]]:
        [ref,"boost","blend"].map(model=>[labels[model],get(model,budget)]);
    for (const [label,r] of rows) row("watch-results",[label,num(r.alerts),num(r.hits),num(r.false_alerts),
        pct(r.precision),pct(r.recall),num(r.brier,6)]);
    text("watch-rule",budget==="actual"?
      "Standard uses the prior calibration window’s 90th percentile. Watches use the previous scores’ 80th percentile. The blend gives equal weight to the old and intrabar models. Brier measures probability error across all candles.":
      "Retrospective ranking per coin and year. Ties split credit. The summary above uses the actual watch rule.");
    $("side-panel").hidden=!ranged;
    $("side-results").replaceChildren();
    if(ranged){
      const list=data.direction.filter(r=>match(r)&&r.policy===$("side-group").value);
      const s=list.find(r=>r.model==="side");
      text("side-summary",num(s.outside)+" of "+num(s.issued)+" selected candles closed outside adaptive-1. "+
        "The model picked the correct side on "+pct(s.accuracy)+" of these breaks. "+
        "A break on the predicted side occurred on "+pct(s.joint_hit_rate)+" of all selected candles.");
      for (const r of list) row("side-results",[labels[r.model],num(r.correct),pct(r.accuracy),
        pct(r.joint_hit_rate),num(r.brier,6)]);
    }
    inspect();
  }
  for(const id of ["scope","watch-target","watch-budget","side-group"]) $(id).addEventListener("change",show);
  $("past-move").addEventListener("input",inspect);
  document.addEventListener("studio-update",show);
  document.addEventListener("studio-example",inspect);
  fetch("/static/studio.breakout.json").then(r=>r.json()).then(d=>{data=d;show()})
    .catch(()=>text("watch-summary","Historical watch results unavailable."));
})();
