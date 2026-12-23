"use strict";
// Shows what the watcher found: a stopped trial, a silent recorder or too little memory.
async function loadProblems() {
  const box = document.getElementById("problems");
  try {
    const r = await fetch("/api/problems", {signal: AbortSignal.timeout(5000)});
    if (r.status === 404) return;
    if (!r.ok) throw Error();
    const found = await r.json();
    box.textContent = found.join(" ");
    box.hidden = !found.length;
  } catch {
    box.textContent = "Wintrader's background program is not answering. It normally comes back within 15 minutes.";
    box.hidden = false;
  }
}
loadProblems();
setInterval(loadProblems, 60000);
