// Historical evidence only. Keep the replay separate from current forecasts.
(() => {
  const names = {surge:"Surge-1", moves:"Moves-2", studio:"Studio frequency",
    regime:"Regime frequency", volatility:"Volatility", flow:"Trade flow",
    peers:"Cross-asset", combined:"Combined", breakout:"Outside range"};
  let stats, sample, loaded, pending;
  function cells(table, items) {
    const tr = table.insertRow();
    for (const value of items) tr.insertCell().textContent = value;
  }
  function inspect() {
    if (!active || !sample || loaded !== report.horizon) return;
    const a = sample[active.pair];
    if (!a) return;
    const i = +$("past-move").value;
    const next = a.times[i] + { "1m":60, "5m":300, "15m":900, "1h":3600, "4h":14400 }[loaded];
    const outside = a.outside.length ? (a.outside[i] ? " · Outside adaptive-1" : " · Inside adaptive-1") : "";
    text("origin", active.pair+" · "+time(a.times[i])+" → "+time(next)+" · Absolute move "+
      num(a.outcomes[i]*100,4)+"%"+(Math.round(a.outcomes[i]*1e12)>=5e9?" · Significant":" · Below 0.5%")+outside+
      ". Last 120 test candles for the selected coin. The outside-range row predicts a separate event.");
    $("past-scores").replaceChildren();
    for (const [id, series] of Object.entries(a.scores)) {
      const alerts = a.thresholds[id].map(t=>series[i]>t?"Yes":"—");
      cells($("past-scores"),[names[id], pct(series[i]), ...alerts]);
    }
    document.dispatchEvent(new Event("studio-example"));
  }
  async function show() {
    if (!stats || !active) return;
    const h = report.horizon, policy = $("policy").value;
    const pair = $("scope").value==="all" ? "all" : active.pair;
    const match = r=>r.h===h && r.pair===pair;
    const rows = stats.event_scores.filter(match);
    if (!rows.length) return;
    const a = rows[0];
    text("sample",(pair==="all"?"BTC, SOL and JUP":pair)+" · "+h+" · "+
      num(a.events)+" of "+num(a.n)+" next closes moved at least 0.5% in either direction ("+
      pct(a.rate)+"). Fixed test period, independent of the score window above.");
    $("significant").replaceChildren();
    for (const r of rows) {
      const b = stats.event_alerts.find(x=>match(x)&&x.model===r.model&&x.policy===policy);
      cells($("significant"),[names[r.model],num(b.alerts),num(b.false_alerts),num(r.events-b.hits),
        pct(b.precision),pct(b.recall),pct(r.ap),num(r.brier,6)]);
    }
    text("rule",(policy==="top10"?"Retrospective top 10% per coin and year. Tied scores split credit. This cannot be used as a live cutoff.":
      "Scores above the prior calibration window’s "+(policy==="p90"?"90th":"97.5th")+" percentile. Alert frequency varies.")+
      " Precision measures how often alerts were correct. Recall measures the share of moves caught. Lower Brier is better.");
    const rank = stats.ranking.filter(r=>r.h===h);
    text("rank-summary","Largest absolute move among all three coins · Top pick hit rate with ties split. "+
      rank.map(r=>names[r.model]+" "+pct(r.largest)).join(" / "));
    const band = stats.breach_scores.filter(match);
    const alert = stats.breach_alerts.find(r=>match(r)&&r.model==="breakout"&&r.policy===policy);
    text("breach-summary",band.length?"Close outside adaptive-1 · Brier loss · "+
      band.map(r=>({rolling:"Rolling",nominal:"Constant 20%",breakout:"Breakout"}[r.model])+" "+num(r.brier,5)).join(" / ")+
      ". Breakout alerts caught "+num(alert.hits)+" of "+num(band[0].events)+" outside closes, with "+
      num(alert.false_alerts)+" false alarms. Precision "+pct(alert.precision)+" · Recall "+pct(alert.recall)+"."
      :"Adaptive-1 is available on 15m, 1h and 4h.");
    const book = stats.depth.filter(match);
    text("book-summary",book.length?"Separate December 14–19 snapshot · "+num(book[0].n)+
      " matched calls. Book overlay vs Surge Brier loss · "+num(book.find(r=>r.model==="book").brier,6)+
      " vs "+num(book.find(r=>r.model==="surge").brier,6)+". Short sample.":"No paired depth observations.");
    if (loaded===h) {inspect();return}
    if (pending===h) return;
    pending=h;
    $("past-scores").replaceChildren();
    $("past-move").disabled=true;
    text("origin","Loading historical examples…");
    try {
      const response=await fetch("/static/studio."+h+".json");
      if(!response.ok)throw Error();
      const values=await response.json();
      if (h!==report.horizon) return;
      sample=values;loaded=h;
      const slider=$("past-move");
      slider.max=sample[active.pair].times.length-1;
      slider.value=slider.max;
      slider.disabled=false;
      inspect();
    } catch {text("origin","No example file for this interval.")}
    finally {if(pending===h)pending=null}
  }
  $("scope").onchange=show;
  $("policy").onchange=show;
  $("past-move").oninput=inspect;
  document.addEventListener("studio-update",show);
  fetch("/static/studio.moves.json").then(response=>response.json()).then(d=>{
    stats=d; return show();
  }).catch(()=>text("sample","Historical results unavailable."));
})();
