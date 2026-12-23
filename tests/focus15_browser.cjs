// Requires the desktop-only preview and a registered trial. Never starts a recorder.
const { chromium }=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,timeout:240000});
 try{
   const page=await browser.newPage({viewport:{width:1280,height:900}});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto("http://127.0.0.1:8796/studio");
   await page.click("#forward-15m");
   await page.waitForSelector("#standard tr");
   assert.equal(await page.locator("#standard tr").count(),8);
   assert.equal(await page.locator("#wide tr").count(),2);
   assert.match(await page.innerText("#status"),/Monitoring|Retrying|Stopped|Complete|Update overdue/);
   const snapshot=await page.evaluate(()=>JSON.parse(document.querySelector("script").textContent.split("const data=")[1].split(";\n")[0]));
   for(const width of [1280,390]){
     await page.setViewportSize({width,height:900});
     for(const coin of ["BTCUSDT","SOLUSDT","JUPUSDT","all"]){
       await page.selectOption("#scope",coin);
       const count=coin==="all"?3:1;
       assert.equal(await page.locator("#latest tr").count(),snapshot.info.issued?count:0);
       const text=await page.innerText("main");
       assert.doesNotMatch(text,/undefined|NaN/);
       assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
       if(!snapshot.info.settled)assert.match(text,/Waiting for the first settled forecast/);
       if(snapshot.info.settled){
         const row=snapshot.metrics.find(x=>x.pair===coin&&x.model==="focus");
         const cells=await page.locator("#standard tr").first().locator("td").allTextContents();
         assert.equal(cells[3],row.false_alerts.toLocaleString("en-US"));
         assert.equal(cells[5],(row.accuracy*100).toFixed(2)+"%");
       }
     }
     console.log(width,await page.innerText("#status"),await page.innerText("#delta"));
     await page.screenshot({path:"reports/focus15-forward/screen-"+width+".png",fullPage:true});
   }
   await page.click("#daily");
   await page.waitForSelector("#day option",{state:"attached"});
   const date=await page.inputValue("#day");
   const file=await page.request.get(new URL(date+".csv",page.url()).href);
   assert.ok(file.ok());
   const rows=(await file.text()).trim().split(/\r?\n/).slice(1).map(r=>r.split(","));
   assert.equal(rows.length,40);
   for (const width of [1280,390]){
     await page.setViewportSize({width,height:900});
     for (const coin of ["BTCUSDT","SOLUSDT","JUPUSDT","all"]){
       await page.selectOption("#coin",coin);
       const ref=rows.find(r=>r[1]===coin&&r[2]==="focus");
       const first=await page.locator("#standard tbody tr").first().locator("td").allTextContents();
       assert.equal(first[1],ref[12]===""?"—":(100*Number(ref[12])).toFixed(2)+"%");
       assert.equal(first[2],Number(ref[10]).toLocaleString("en-US"));
       assert.equal(await page.locator("#wide tbody tr").count(),2);
       assert.doesNotMatch(await page.innerText("main"),/undefined|NaN/);
       assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
     }
     console.log(width,date,await page.innerText("#summary"));
     await page.screenshot({path:"reports/focus15-forward/day-"+width+".png",fullPage:true});
   }
   await page.goto(new URL(date+".html",page.url()).href);
   assert.equal(await page.inputValue("#day"),date);
   await page.click("#home");
   await page.waitForSelector("#scope");
   assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
