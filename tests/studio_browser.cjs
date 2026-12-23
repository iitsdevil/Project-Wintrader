// Run with Playwright and Chrome against a loopback site containing settled calls.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true,timeout:240000});
 try {
  for(const width of [1280,390]){
   const page=await browser.newPage({viewport:{width,height:900}});
   const errors=[];
   page.on("pageerror",err=>errors.push(err.message));
   await page.goto("http://127.0.0.1:"+(process.env.STUDIO_PORT||8792)+"/studio");
   await page.waitForSelector("#plot circle",{state:"attached"});
   await page.waitForSelector("#significant tr");
   assert.equal(await page.locator("#significant tr").count(),8);
   await page.locator("#magnitude summary").first().click();
   await page.waitForSelector("#past-scores tr");
   assert.equal(await page.locator("#past-scores tr").count(),9);
   await page.locator("#past-move").press("Home");
   await page.waitForSelector("#focus-results tr");
   assert.equal(await page.locator("#focus-results tr").count(),4);
   assert.match(await page.innerText("#focus-example"),/Focused 15m.*Per coin.*Shared cutoff/);
   await page.selectOption("#focus-policy","wide");
   assert.match(await page.innerText("#focus-results"),/Earlier watches/);
   await page.selectOption("#focus-policy","top20");
   assert.equal(await page.locator("#focus-results tr").count(),5);
   await page.selectOption("#focus-group","confident");
   assert.equal(await page.locator("#focus-sides tr").count(),8);
   await page.waitForSelector("#watch-results tr");
   assert.match(await page.innerText("#watch-example"),/If outside/);
   assert.equal(await page.locator("#side-results tr").count(),6);
   await page.selectOption("#watch-target","breach");
   await page.selectOption("#watch-budget","top20");
   assert.match(await page.innerText("#watch-results"),/Breakout/);
   await page.selectOption("#side-group","expanded");
   assert.match(await page.innerText("#side-summary"),/predicted side/);
   await page.selectOption("#policy","p975");
   assert.match(await page.innerText("#rule"),/97.5th/);
   await page.selectOption("#scope","selected");
   await page.screenshot({path:"reports/forecast-"+width+".png",fullPage:true});
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
   await page.fill("#question","How accurate?");
   await page.click("#ask button");
   await page.waitForFunction(()=>document.getElementById("answer").textContent.includes("always non-up"));
   await page.fill("#hold","2");
   assert.match(await page.innerText("#risk"),/windows/);
   await page.selectOption("#coin","SOLUSDT");
   assert.match(await page.innerText("#sample"),/SOLUSDT/);
   assert.match(await page.innerText("#watch-summary"),/SOLUSDT/);
   assert.match(await page.innerText("#stamp"),/SOLUSDT/);
   await page.selectOption("#frame","1m");
   await page.waitForFunction(()=>document.getElementById('stamp').textContent.includes('1m'));
   await page.waitForFunction(()=>document.querySelectorAll("#past-scores tr").length===8);
   assert.equal(await page.isVisible("#focus-panel"),false);
   assert.equal(await page.isVisible("#side-panel"),false);
   assert.equal(await page.inputValue("#watch-target"),"event");
   assert.doesNotMatch(await page.innerText("#watch-example"),/If outside/);
   await page.selectOption("#policy","top10");
   assert.match(await page.innerText("#rule"),/Retrospective/);
   await page.locator("#replay").press("Home");
   await page.selectOption("#rank","risk");
   assert.equal(await page.locator("#scan tr").count(),3);
   await page.screenshot({path:"reports/studio-"+width+".png",fullPage:true});
   assert.deepEqual(errors,[]);
   console.log(width,"passed",await page.innerText("#summary"));
   await page.close();
  }
 } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
