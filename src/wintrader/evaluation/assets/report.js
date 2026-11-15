(function(){
const NS='http://www.w3.org/2000/svg';
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e;}
const axisFmt={x:v=>(v<0.01?v.toExponential(0):v<10?+v.toFixed(2):+v.toFixed(0))+'×',pct:v=>+(v*100).toFixed(1)+'%',num:v=>v.toFixed(2)};
const tipFmt={x:v=>v.toFixed(3)+'×',pct:v=>(v*100).toFixed(1)+'%',num:v=>v.toFixed(3)};
function nice(lo,hi,n){const span=hi-lo||1,mag=Math.pow(10,Math.floor(Math.log10(span/n)));
 const step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>span/s<=n)||mag*10;const t=[];
 for(let v=Math.ceil(lo/step-1e-9)*step;v<=hi+1e-9;v+=step)t.push(+v.toFixed(10));return t;}
function draw(host,c){
 const many=c.series.length>1,W=720,H=c.h||250,m={l:54,r:many?132:16,t:10,b:26};
 if(many){const lg=document.createElement('div');lg.className='legend';
  c.series.forEach(s=>{const i=document.createElement('span');
   i.innerHTML='<span class="sw" style="background:var(--s'+s.slot+')"></span>';
   i.appendChild(document.createTextNode(s.name));lg.appendChild(i);});host.appendChild(lg);}
 const svg=el('svg',{viewBox:'0 0 '+W+' '+H,role:'img','aria-label':c.title},host);
 const log=c.yScale==='log',T=v=>log?Math.log(v):v;
 let lo=Infinity,hi=-Infinity;
 c.series.forEach(s=>s.y.forEach(v=>{if(v!=null){lo=Math.min(lo,v);hi=Math.max(hi,v);}}));
 if(c.yZero){lo=Math.min(lo,0);hi=Math.max(hi,0);} if(lo===hi)hi=lo+1e-6;
 const pad=(T(hi)-T(lo))*0.06,y0=T(lo)-pad,y1=T(hi)+pad,x0=c.x[0],x1=c.x[c.x.length-1];
 const X=v=>m.l+(v-x0)/((x1-x0)||1)*(W-m.l-m.r),Y=v=>H-m.b-(T(v)-y0)/(y1-y0)*(H-m.t-m.b);
 let cand=[.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100];
 if(log&&y1-y0>Math.log(2000)){cand=[];for(let e=-9;e<=6;e++)cand.push(Math.pow(10,e));}
 let yt=log?cand.filter(v=>T(v)>=y0&&T(v)<=y1):[];
 if(yt.length<3)yt=nice(lo,hi,5);
 yt.forEach(v=>{el('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),class:v===c.base?'axis':'grid'},svg);
  el('text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end',class:'tick'},svg).textContent=axisFmt[c.yFmt](v);});
 const xl=v=>c.xType==='time'?new Date(v*1000).toLocaleDateString('en',{month:'short',year:'numeric',timeZone:'UTC'}):axisFmt[c.xFmt||'num'](v);
 for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;
  el('text',{x:X(v),y:H-8,'text-anchor':i===0?'start':i===4?'end':'middle',class:'tick'},svg).textContent=xl(v);}
 const ends=[];
 c.series.forEach(s=>{let d='',last=null;
  s.y.forEach((v,i)=>{if(v==null)return;d+=(d?'L':'M')+X(c.x[i]).toFixed(1)+' '+Y(v).toFixed(1);last=v;});
  const a={d:d,fill:'none',stroke:'var(--s'+s.slot+')','stroke-width':2,'stroke-linejoin':'round'};
  if(s.dash)a['stroke-dasharray']='4 4';el('path',a,svg);
  if(c.markers&&!s.dash)s.y.forEach((v,i)=>el('circle',{cx:X(c.x[i]),cy:Y(v),r:4,fill:'var(--s'+s.slot+')',stroke:'var(--surface)','stroke-width':2},svg));
  if(many&&last!=null)ends.push({name:s.name,y:Y(last)});});
 ends.sort((a,b)=>a.y-b.y);
 for(let i=1;i<ends.length;i++)if(ends[i].y-ends[i-1].y<13)ends[i].y=ends[i-1].y+13;
 const over=ends.length?ends[ends.length-1].y-(H-m.b):0;
 ends.forEach(e=>{el('text',{x:W-m.r+6,y:e.y-(over>0?over:0)+4,class:'endlab'},svg).textContent=e.name;});
 const cross=el('line',{y1:m.t,y2:H-m.b,class:'cross',visibility:'hidden'},svg);
 const dots=c.series.map(s=>el('circle',{r:4,fill:'var(--s'+s.slot+')',stroke:'var(--surface)','stroke-width':2,visibility:'hidden'},svg));
 const tip=document.createElement('div');tip.className='tip';host.appendChild(tip);
 const hit=el('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'transparent'},svg);
 hit.addEventListener('pointermove',ev=>{
  const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*W;
  let k=0,best=Infinity;c.x.forEach((v,i)=>{const dd=Math.abs(X(v)-px);if(dd<best){best=dd;k=i;}});
  const cx=X(c.x[k]);cross.setAttribute('x1',cx);cross.setAttribute('x2',cx);cross.setAttribute('visibility','visible');
  let rows='<b>'+xl(c.x[k])+'</b>';
  c.series.forEach((s,i)=>{const v=s.y[k];if(v==null){dots[i].setAttribute('visibility','hidden');return;}
   dots[i].setAttribute('cx',cx);dots[i].setAttribute('cy',Y(v));dots[i].setAttribute('visibility','visible');
   rows+='<div><span class="sw" style="background:var(--s'+s.slot+')"></span>'+s.name+'<span class="v">'+tipFmt[c.yFmt](v)+'</span></div>';});
  tip.innerHTML=rows;tip.style.display='block';
  const hr=host.getBoundingClientRect(),left=cx/W*r.width+(r.left-hr.left);
  tip.style.top=(r.top-hr.top+8)+'px';
  if(left>hr.width/2){tip.style.left='';tip.style.right=(hr.width-left+12)+'px';}
  else{tip.style.right='';tip.style.left=(left+12)+'px';}});
 hit.addEventListener('pointerleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden');dots.forEach(d=>d.setAttribute('visibility','hidden'));});
}
const specs=JSON.parse(document.getElementById('chart-data').textContent);
const pending=new Set(document.querySelectorAll('[data-chart]'));
function tryDraw(){pending.forEach(h=>{if(h.offsetParent!==null){draw(h,specs[+h.dataset.chart]);pending.delete(h);}});}
tryDraw();document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',tryDraw));
})();
