"use strict";
const MAE_VERSION="v20261229-mae12", GUARD2_VERSION="v20261231-guard2";
const XGB_VERSION="v20261225_0929-xgb12";
const $=id=>document.getElementById(id);
const nf=new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",minimumFractionDigits:2,maximumFractionDigits:2});
const formats=new Map();
function decimal(v,min,max=min){
 if(!Number.isFinite(v))return "—";
 const k=min*100+max;
 if(!formats.has(k))formats.set(k,new Intl.NumberFormat("en-US",{minimumFractionDigits:min,maximumFractionDigits:max}));
 return formats.get(k).format(v);
}
const fmt=(v,d=2)=>decimal(v,d);
const money=v=>Number.isFinite(v)?nf.format(v):"—";
const plus=(v,d=2,s="")=>Number.isFinite(v)?(v>0?"+":"")+fmt(v,d)+s:"—";
function price(v){
 if(!Number.isFinite(v))return "—";
 if(v>0&&v<.01){
  const digits=Math.max(6,4-Math.floor(Math.log10(v)));
  return digits<=12?decimal(v,5,digits):v.toExponential(4);
 }
 return decimal(v,v<1?5:v<10?4:2,v<1?6:v<10?5:3);
}
const briefClock=new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",day:"2-digit",month:"short",hour:"2-digit",minute:"2-digit",hourCycle:"h23"});
const time=v=>Number.isFinite(v)?briefClock.format(new Date(v*1000)):"—";
const detailClock=new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",day:"2-digit",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"});
const dtime=v=>Number.isFinite(v)?detailClock.format(new Date(v*1000))+" IST":"—";
const esc=v=>String(v??"").replace(/[&<>"']/g,x=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
const cls=v=>v>0?"green":v<0?"red":"neutral";
let ledgerView=null,openRows=[],historyIndex=[];
let lastSnapshot="",lastChartMinute=0,data=null,range="all",filter="all",search="",fetching=false,loadError=false,dialogId=null,quotes=new Map(),socket=null,wsKey="",wsState="standby",backoff=1000,reconnect=null,wsHeartbeat=null,lastWsMsg=0,previousIds=new Set(),nextRefreshAt=0;
function targetWin(r){
 return !!r.filled&&(r.status==="WIN1"||r.status==="WIN2"||!!(r.partial&&r.tp1At&&r.tp1At>=r.filledAt&&(r.status==="OPEN"||r.tp1At<=r.resolvedAt)));
}
function bookedR(r){
 if(!r.filled)return null;
 if(r.status!=="OPEN")return r.netR;
 if(!targetWin(r))return null;
 const v=.5*Math.abs(r.tp1-r.entry)/Math.abs(r.entry-r.stop);
 return Number.isFinite(v)&&v>0?v:null;
}
function outcomes(rows){
 let wins=0,n=0,gains=0,losses=0;
 for(const r of rows){
  const v=bookedR(r);if(!Number.isFinite(v))continue;
  n++;if(targetWin(r))wins++;
  if(v>0)gains+=v;else losses-=v;
 }
 const sum=gains-losses;
 return {wins,n,misses:n-wins,rate:n?100*wins/n:null,sum,mean:n?sum/n:null,pf:losses?gains/losses:gains?Infinity:null};
}
function resultText(r){
 const v=bookedR(r);
 return Number.isFinite(v)?plus(v,3,"R")+(r.status==="OPEN"?" est.":""):"—";
}
const status=r=>targetWin(r)?[r.status==="WIN2"?"TP2 WIN":r.status==="OPEN"?"TP1 WIN · OPEN":"TP1 WIN · CLOSED","green"]:r.status==="OPEN"?(r.filled?["POSITION OPEN","blue"]:["LIMIT PENDING","amber"]):!r.filled?["UNFILLED","neutral"]:r.status==="LOSS"?["STOPPED","red"]:r.status==="EXPIRED"?["EXPIRED","neutral"]:["INVALIDATED","neutral"];
const tag=(t,c="neutral")=>'<span class="tag '+c+'">'+esc(t)+'</span>';
const symbol=r=>r.symbol.replace(/USDT$/i,"")||r.symbol;
// Public fixtures use monograms without production artwork or network requests.
const coin=r=>'<span class="coin" aria-hidden="true"><span class="coin-fallback">'+esc(symbol(r).slice(0,2))+'</span></span>';
function writeText(el,value){if(el.textContent!==String(value))el.textContent=value}
function writeClass(el,value){if(el.className!==value)el.className=value}
function put(id,value,tone){const e=$(id);if(!e)return;writeText(e,value);if(tone!==undefined){e.classList.remove("green","red","neutral","amber-text");if(tone)e.classList.add(tone)}}
function age(ms){if(!Number.isFinite(ms))return"Unavailable";const s=Math.max(0,Math.floor((Date.now()-ms)/1000));return s<60?s+"s ago":s<3600?Math.floor(s/60)+"m ago":Math.floor(s/3600)+"h "+Math.floor(s%3600/60)+"m ago"}
function toast(s){$("toast").textContent=s;$("toast").classList.remove("hidden");setTimeout(()=>$("toast").classList.add("hidden"),3200)}
function getRow(id){return data?.trades.find(r=>r.id===id)}
const clockFormat=new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"});
function updateClock(){
 if(document.hidden)return;
 const now=new Date();
 put("clock",clockFormat.format(now));
 const next=(Math.floor(now.getTime()/1800000)+1)*1800000;
 const sec=Math.floor((next-now.getTime())/1000);put("nextScan",String(Math.floor(sec/60)).padStart(2,"0")+":"+String(sec%60).padStart(2,"0"));
 updateFeedStatus();updateQuotes();
}
function updateFeedStatus(){
 const feed=data?.feed||{};
 if(loadError){put("sourceState","Ledger refresh failed");writeClass($("feedDot"),"dot amber");put("syncAge",feed.lastSuccess?"Last good "+age(feed.lastSuccess):"No verified data");return}
 if(!data){put("sourceState","Connecting ledger");writeClass($("feedDot"),"dot amber");return}
 const fresh=Number.isFinite(feed.lastSuccess)&&Date.now()-feed.lastSuccess<45*60000;
 put("sourceState",feed.status==="ok"&&fresh?"Demo synchronized":feed.lastSuccess?"Last verified snapshot":"Awaiting first synchronization");writeClass($("feedDot"),"dot "+(feed.status==="ok"&&fresh?"":"amber"));
 put("syncAge",feed.lastSuccess?"Synced "+age(feed.lastSuccess):"No successful sync");
}
async function refresh(manual=false){
 if(fetching)return;if(Date.now()<nextRefreshAt){if(manual)toast("Traffic protection is active. Please wait a moment.");return}fetching=true;$("refresh").disabled=true;
 try{
  const opts={cache:"no-store",credentials:"same-origin",signal:AbortSignal.timeout(15000)};
  let res=await fetch("/api/snapshot",opts);
  if(res.status===401){
   // Renew the anonymous cookie without a page reload or human challenge.
   const root=await fetch("/",{cache:"no-store",credentials:"same-origin",signal:AbortSignal.timeout(10000)});
   if(root.ok){if(root.body)await root.body.cancel();res=await fetch("/api/snapshot",{...opts,signal:AbortSignal.timeout(15000)})}
  }
  if(res.status===429){nextRefreshAt=Date.now()+Math.max(60000,Math.min(300000,(Number(res.headers.get("Retry-After"))||60)*1000));throw Error("Rate limited")}
  const next=await res.json();
  if(Number.isFinite(next?.feed?.lastSuccess)&&next.feed.lastSuccess<data?.feed?.lastSuccess){if(manual)toast("Keeping the newer ledger already loaded.");return}
  if(!res.ok||!next.account||!Array.isArray(next.trades))throw Error("Ledger unavailable");
  const isFirst=data===null;
  const signature=JSON.stringify([next.account,next.trades,next.arena,next.archiveTotal]);
  const changed=signature!==lastSnapshot;
  data=next;put("dataDetails","Archive: "+data.archiveTotal+" delivered setups. Current source retains "+(data.feed?.deliveredRows??"—")+" validated setups. Synchronized "+(data.feed?.lastSuccess?dtime(data.feed.lastSuccess/1000):"—")+".");renderScan(next.scan);loadError=false;updateFeedStatus();if(changed)renderArena();
  if(changed){
   const newIds=next.trades.filter(x=>!previousIds.has(x.id));
   ledgerView=bookedAccount(data);
   openRows=next.trades.filter(r=>r.status==="OPEN");
   historyIndex=next.trades.map(r=>[r,[r.symbol,r.side,r.setup,r.tf,r.status,status(r)[0]].join(" ").toLowerCase()]);
   render();lastSnapshot=signature;previousIds=new Set(next.trades.map(x=>x.id));if(!isFirst&&newIds.length)toast(newIds.length+" new example setup"+(newIds.length===1?"":"s"))}else if(Math.floor(Date.now()/60000)!==lastChartMinute)renderChart();
  if(!data.feed?.lastSuccess||data.feed?.status!=="ok"||Date.now()-data.feed.lastSuccess>=2700000){
   $("warning").textContent=data.feed?.lastSuccess?"Ledger updates are delayed. Showing the last verified snapshot.":"The first verified synchronization is pending. No trades will be displayed until the source is validated.";
   $("warning").classList.remove("hidden");
  }else if(data.archiveTotal>data.windowLimit){$("warning").textContent="Showing the most recent "+data.windowLimit+" archived delivered setups. Older archived rows are retained; portfolio statistics use this display window."; $("warning").classList.remove("hidden")}
  else if(data.feed?.rejected){$("warning").textContent=data.feed.rejected+" delivery-marked row(s) lacked valid lifecycle data, so they were excluded. No missing fills are inferred.";$("warning").classList.remove("hidden")}
  else $("warning").classList.add("hidden");
  if(manual)toast(next.feed?.status==="ok"&&Date.now()-next.feed.lastSuccess<2700000?"Latest published ledger loaded.":"Showing the last available snapshot.");
 }catch(e){loadError=true;updateFeedStatus();$("warning").textContent=data?"Refresh unavailable. Showing the last successfully loaded ledger.":"The public ledger is temporarily unavailable. No fixture is loaded."; $("warning").classList.remove("hidden");if(manual)toast("Could not refresh ledger.")}
 finally{fetching=false;$("refresh").disabled=false}
}
function renderScan(s){
 const panel=$("scanPanel");
 if(!panel)return;
 panel.hidden=!s;
 if(!s)return;
 put("scanTitle",s.degraded?"Limited market data":s.sent?"Signals delivered":s.risk>0?"Portfolio limits applied":!s.checked?"No eligible candles":!s.setups?"No qualifying pattern":"No new signals");
 put("scanChecked",s.checked);put("scanSetups",s.setups);put("scanSent",s.sent);
 put("scanDate",time(s.at)+" IST"+(Date.now()/1000-s.at>4500?" · Delayed":""));
 const reasons=[[s.noPattern,"no trigger"],[s.score,"score or direction"],[s.checked-s.noPattern-s.score-s.setups,"other setup checks"],[s.model,"model filter"],[s.risk,"portfolio limits"],[s.setups-s.sent-s.model-s.risk,"other entry checks or merged setups"]];
 const parts=reasons.filter(([n])=>n>0).map(([n,label])=>n+" "+label);
 put("scanWhy",parts.length?"Filtered or combined · "+parts.join(" · "):s.checked?"All checked setups were delivered.":"No completed checks were recorded for this scan.");
}
function bookedAccount({account:a,trades}){
 if(!Number.isFinite(a.equity)||!a.points?.length)return {...a,partials:[]};
 const events=a.points.slice(1).map((p,i)=>({...p,change:p.value-a.points[i].value}));
 const exits=new Map(events.map(e=>[e.id,e])),partials=[];
 for(const r of trades){
  if(!targetWin(r)||!r.tp1At||r.tp1At<r.filledAt)continue;
  const exit=exits.get(r.id);
  if(r.status!=="OPEN"&&(!exit||exit.time<r.tp1At))continue;
  const change=equityAt(r.sentAt)*r.riskPct/100*.5*Math.abs(r.tp1-r.entry)/Math.abs(r.entry-r.stop);
  if(!Number.isFinite(change)||change<=0)continue;
  const hit={id:r.id,time:r.tp1At,change,label:"TP1",hit:true};
  events.push(hit);
  if(exit){exit.change-=change;exit.label="Settlement"}else partials.push(hit);
 }
 let value=a.starting;
 const points=[a.points[0]];
 for(const e of events.sort((x,y)=>x.time-y.time||Number(!!y.hit)-Number(!!x.hit))){
  value+=e.change;points.push({...e,value});
 }
 const equity=a.equity+partials.reduce((s,p)=>s+p.change,0);
 return {...a,partials,equity,points,returnPct:100*(equity/a.starting-1)};
}
function render(){
 if(!data)return;const a=ledgerView,rows=data.trades,latest=rows[0];
 const m=outcomes(rows);
 put("balance",money(a.equity));put("returnPct",plus(a.returnPct,2,"%"),cls(a.returnPct));put("dollars",Number.isFinite(a.equity)?plus(a.equity-a.starting,2," USD")+" from "+money(a.starting)+" start":"Illustrative $10,000 starting equity");put("netR",plus(m.sum,3,"R"),cls(m.sum));
 put("netRSub",a.closed+" closed · "+a.partials.length+" partial");
 put("winRate",m.n?fmt(m.rate,2)+"%":"—",m.n?"":"neutral");
 put("winRateSub",m.wins+(m.wins===1?" win":" wins")+" · "+m.misses+(m.misses===1?" miss":" misses"));
 put("pf",m.pf===Infinity?"∞":fmt(m.pf,3),m.pf===null?"neutral":m.pf>=1?"green":"red");
 put("expectancy",plus(m.mean,4,"R"),cls(m.mean));put("activeCount",a.open+" / "+a.pending);put("activeSub",a.open+(a.open===1?" position":" positions")+" · "+a.pending+(a.pending===1?" limit order":" limit orders"));
 put("deliveredCount",String(a.total));put("deliverySub",a.unfilled+" unfilled or cancelled");
 put("drawdown",fmt(a.dd,3)+(a.dd===null?"":"%"),Number.isFinite(a.dd)&&a.dd>12?"red":"");$("drawbar").style.width=Number.isFinite(a.dd)?Math.min(100,Math.max(0,a.dd/12*100))+"%":"0%";
 put("reservedRisk",fmt(a.reservedRisk,2)+"%");
 const policy=data.arena?.policy, v2=policy==="mae-12-v2", mae=v2||policy==="mae-12-v1", xgb=policy==="xgb-12-v1", registered=policy==="registered";
 const current=mae?rows.find(r=>r.version===(v2?GUARD2_VERSION:MAE_VERSION)):xgb?rows.find(r=>r.version===XGB_VERSION):registered?rows.find(r=>r.model==="LGB+XGB"):latest;
 const model=v2?"VECTOR Guard 2.0":mae?"VECTOR Guard":xgb?"VECTOR Edge":registered||current?.model==="LGB+XGB"?"LightGBM + XGBoost":current?.model||"—";
 put("modelLabel",model);
 put("engineModel",xgb?"VECTOR Edge · 1.2R":model);
 put("modelVersion",v2?GUARD2_VERSION:mae?MAE_VERSION:xgb?XGB_VERSION:current?.version||"No model evidence");
 put("forecast",plus(latest?.expectedR,3,"R"),cls(latest?.expectedR));
 put("scoreLabel",latest?"Last delivered · "+symbol(latest):"Last delivered score");
 put("policyNote",mae?model+" requires an estimated adverse move below 0.75R for breakouts and first retests. Targets remain 1.2R and 2.5R. Portfolio totals include earlier models.":xgb?"B or better · 50% at 1.2R and 50% at 2.5R. The score ranks entries. Portfolio totals include earlier models.":"New signals require A+, A, B+ or B. Earlier grades remain in history.");
 put("engineMessage",a.open?"Monitoring "+a.open+" open modeled position"+(a.open===1?"":"s"):a.pending?"Waiting for limit entry":"Awaiting next delivered signal");
 put("positionCount",String(a.open+a.pending));put("cAll",String(a.total));put("cOpen",String(a.open+a.pending));put("cClosed",String(a.closed));put("cUnfilled",String(a.unfilled));
 renderChart();renderPositions();renderActivity();renderHistory();configureMarket();
 if(dialogId){const currentTrade=getRow(dialogId);if(currentTrade)renderDialog(currentTrade);else $("tradeDialog").close()}
}
function renderChart(){
 lastChartMinute=Math.floor(Date.now()/60000);
 if(!ledgerView)return;const a=ledgerView;
 let all=a.points||[];if(!all.length||!all[0]?.time){$("equityChart").innerHTML='<div class="empty-graph">Waiting for a TP1 or final exit.</div>';put("rangeChange","Booked P&L","neutral");put("chartCount",String(a.closed)+" closed fills");put("equityFrom","—");put("equityTo","—");return}
 const end=Date.now()/1000,first=all[0].time,begin=Math.max(first,range==="24h"?end-86400:range==="7d"?end-604800:first);
 const prev=all.filter(x=>x.time<begin).at(-1);let p=all.filter(x=>x.time>=begin);
 if(prev)p.unshift({time:begin,value:prev.value,dd:prev.dd});
 else if(p.length&&p[0].time>begin)p.unshift({time:begin,value:a.starting,dd:0});
 if(!p.length)p=[{time:begin,value:a.equity,dd:a.currentDD}];
 if(p.at(-1).time<end)p.push({time:end,value:p.at(-1).value,dd:p.at(-1).dd});
 const W=Math.max(240,$("equityChart").clientWidth),H=Math.max(180,$("equityChart").clientHeight), L=64,R=12,T=13,B=20,chartW=W-L-R,chartH=H-T-B;
 const vals=p.map(x=>x.value),lo0=Math.min(...vals),hi0=Math.max(...vals),pad=Math.max((hi0-lo0)*.15,a.starting*.001),lo=lo0-pad,hi=hi0+pad;
 const from=p[0].time,to=Math.max(p.at(-1).time,from+1);
 const X=t=>L+(t-from)/(to-from)*chartW,Y=v=>T+(hi-v)/(hi-lo)*chartH;
 let d="M "+X(p[0].time).toFixed(2)+" "+Y(p[0].value).toFixed(2);
 for(let i=1;i<p.length;i++)d+=" H "+X(p[i].time).toFixed(2)+" V "+Y(p[i].value).toFixed(2);
 let grid="";for(let i=0;i<5;i++){const val=hi-(hi-lo)*i/4,y=Y(val);grid+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y+'" y2="'+y+'" stroke="#263747" stroke-width="1" stroke-dasharray="3 5"/><text x="0" y="'+(y+3)+'" class="axistext">$'+Math.round(val).toLocaleString("en-US")+'</text>';}
 const area=d+" L "+X(p.at(-1).time).toFixed(2)+" "+(H-B)+" L "+L+" "+(H-B)+" Z";
 let markers="",steps="";
 for(const [i,point] of p.entries()){
  if(!point.id)continue;
  const x=X(point.time),y=Y(point.value),c=point.change>0?"#53e6b4":point.change<0?"#fb7889":"#9aabbc";
  if(i)steps+='<path d="M '+x+' '+Y(p[i-1].value)+' V '+y+'" stroke="'+c+'" stroke-width="3"/>';
  markers+='<circle cx="'+x+'" cy="'+y+'" r="'+(point.hit?4.5:3.2)+'" fill="'+c+'" stroke="#101923" stroke-width="1.4"><title>'+esc((point.label||"Exit")+" · "+dtime(point.time)+" · "+money(point.change))+'</title></circle>';
 }
 const color=p.at(-1).value<p[0].value?"#fb9a9f":"#53e6b4";
 $("equityChart").innerHTML='<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" aria-label="Modeled equity including TP1 payouts"><defs><linearGradient id="chartFade" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="'+color+'" stop-opacity=".25"/><stop offset="100%" stop-color="'+color+'" stop-opacity=".015"/></linearGradient></defs>'+grid+'<path d="'+area+'" fill="url(#chartFade)"/><path d="'+d+'" fill="none" stroke="#8298ad" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>'+steps+markers+'<circle cx="'+X(p.at(-1).time)+'" cy="'+Y(p.at(-1).value)+'" r="5" fill="'+color+'" stroke="#111e28" stroke-width="2"/></svg>';
 $("equityChart").setAttribute("aria-label","Modeled equity from "+money(p[0].value)+" to "+money(p.at(-1).value)+" · "+time(from)+" to "+time(to)+" IST");
 const change=p.at(-1).value-p[0].value;
 const period=range==="all"?"All time":begin===first?"Since start":range.toUpperCase();
 put("rangeChange",range==="all"?"Booked P&L":period+" · "+(change>0?"+":"")+money(change),range==="all"?"neutral":cls(change));
 const hits=p.filter(x=>x.hit).length,exits=p.filter(x=>x.id&&!x.hit).length;
 put("chartCount",hits+" TP1 · "+exits+(exits===1?" exit":" exits"));put("equityFrom",time(from));put("equityTo",time(to));
}
function equityAt(t){
 const a=data.account,p=a.points||[];
 if(!p.length)return Number.isFinite(a.equity)?a.starting:NaN;
 let lo=0,hi=p.length;
 while(lo+1<hi){const mid=(lo+hi)>>1;if(p[mid].time<=t)lo=mid;else hi=mid}
 return p[lo].value;
}
function viewMark(r){const q=quotes.get(r.symbol);return q&&Date.now()-q.ts<=30000?q:null}
function entryCapital(r){
 if(!r.filled)return 0;
 const distance=Math.abs(r.entry-r.stop);
 const capital=equityAt(r.sentAt)*r.riskPct/100/distance*r.entry;
 return Number.isFinite(capital)&&capital>0&&r.stop>0?capital:null;
}
function gross(r,current){
 if(!r.filled||!Number.isFinite(current))return null;
 const dir=r.side==="LONG"?1:-1,dist=Math.abs(r.entry-r.stop);
 if(!(dist>0))return null;
 const markR=(current-r.entry)*dir/dist;
 const base=targetWin(r)?bookedR(r)+.5*markR:markR;
 const riskUsd=equityAt(r.sentAt)*r.riskPct/100;
 const capital=entryCapital(r),usd=base*riskUsd;
 return capital&&Number.isFinite(usd)?{r:base,usd,pct:100*usd/capital}:null;
}
function renderPositions(){
 const focusId=document.activeElement?.dataset.position;
 const active=openRows;
 if(!active.length){$("livePositions").innerHTML='<div class="empty"><b>No active positions or limit orders</b><p>No active examples in this fixture.</p></div>';return}
 $("livePositions").innerHTML=active.map(r=>{const st=status(r);return '<article class="position-card" role="button" aria-haspopup="dialog" tabindex="0" data-position="'+esc(r.id)+'" aria-label="Details for '+esc(symbol(r))+'"><div class="position-head"><div class="asset-group">'+coin(r)+'<div><div class="asset-name">'+esc(symbol(r))+' '+tag(r.side,r.side.toLowerCase())+'</div><small>'+esc(r.setup+' · '+r.tf.toUpperCase())+' · '+tag(st[0],st[1])+'</small></div></div><div class="position-quote"><b id="mark-'+esc(r.id)+'">—</b><small>Live OKX spot reference</small></div></div><div class="position-values"><div><small>LIMIT ENTRY</small><strong>'+price(r.entry)+'</strong></div><div><small>'+(targetWin(r)?'ORIGINAL STOP':'STOP LOSS')+'</small><strong class="red">'+price(r.stop)+'</strong></div><div><small>TP1 · 50%</small><strong class="green">'+price(r.tp1)+'</strong></div><div><small>TP2 · 50%</small><strong class="green">'+price(r.tp2)+'</strong></div></div><div class="level-shell" style="--entry-x:'+(100*(r.entry-r.stop)/(r.tp2-r.stop))+'%"><div class="levels"><div class="left"></div><div class="right"></div></div><span id="marker-'+esc(r.id)+'" class="marker hidden"></span></div><div class="progress-labels" style="--entry-x:'+(100*(r.entry-r.stop)/(r.tp2-r.stop))+'%"><span>Stop</span><span>Entry</span><span>TP2</span></div><div class="position-values" style="grid-template-columns:repeat(2,minmax(0,1fr))"><div><small>Deployed capital</small><strong>'+money(entryCapital(r))+'</strong></div><div><small>Gross return</small><strong id="return-'+esc(r.id)+'">—</strong></div></div><div class="position-footer"><span>Entry score <strong class="green">'+plus(r.expectedR,3,"R")+'</strong> · Risk <strong>'+fmt(r.riskPct,2)+'%</strong></span><span>'+(targetWin(r)?'Gross incl. TP1':'Gross indicative P&L')+' <strong id="pnl-'+esc(r.id)+'">—</strong></span></div><div class="position-alert" id="alert-'+esc(r.id)+'">'+(r.filled?"Awaiting live reference quote; exit confirmed only by scanner ledger.":"Awaiting modeled limit fill; live marks cannot confirm entry.")+'</div></article>'}).join("");
 if(focusId)[...$("livePositions").children].find(el=>el.dataset.position===focusId)?.focus({preventScroll:true});
 updateQuotes();
}
function updateQuotes(){
 const active=openRows;
 for(const r of active){
  const q=viewMark(r),e=$("mark-"+r.id),p=$("pnl-"+r.id),alert=$("alert-"+r.id),marker=$("marker-"+r.id);if(!e)continue;
  const ret=$("return-"+r.id),pnl=q&&gross(r,q.price);
  writeText(ret,pnl?plus(pnl.pct,2,"%"):"—");writeClass(ret,pnl?cls(pnl.pct):"neutral");
  if(q){writeText(e,price(q.price));e.classList.remove("quote-stale");writeText(p,pnl?plus(pnl.r,3,"R")+" · "+(pnl.usd>=0?"+":"")+money(pnl.usd):"—");writeClass(p,pnl?cls(pnl.r):"neutral");const dir=r.side==="LONG"?1:-1;const frac=(q.price-r.stop)*dir/((r.tp2-r.stop)*dir);const left=(Math.max(0,Math.min(1,frac))*100).toFixed(3)+"%";if(marker.dataset.left!==left){marker.dataset.left=left;marker.style.left=left}marker.classList.remove("hidden");
   let msg=r.filled?"Indicative mark only · awaiting scanner settlement":"Modeled limit pending · scanner confirms completed minute";
   if(r.filled&&((r.side==="LONG"&&q.price<=r.stop)||(r.side==="SHORT"&&q.price>=r.stop)))msg="Reference mark crossed original stop · awaiting scanner verification";
   else if(r.filled&&((r.side==="LONG"&&q.price>=r.tp2)||(r.side==="SHORT"&&q.price<=r.tp2)))msg="Reference mark reached TP2 · awaiting scanner verification";
   else if(!r.filled&&((r.side==="LONG"&&q.price<=r.entry)||(r.side==="SHORT"&&q.price>=r.entry)))msg="Reference mark touched limit · fill not confirmed";
   else if(r.partial)msg="TP1 confirmed · remainder tracked by scanner";
   writeText(alert,msg);
  }else{writeText(e,"—");e.classList.add("quote-stale");writeText(p,"—");writeClass(p,"neutral");marker.classList.add("hidden");writeText(alert,"Live reference quote unavailable or stale · no execution inferred.")}
 }
 const fresh=active.filter(r=>viewMark(r)).length,hasFresh=fresh>0;writeClass($("marketDot"),"dot "+(hasFresh?"pulse":wsState==="connecting"?"amber":"off"));
 put("marketStatus",hasFresh?(fresh===active.length?"OKX reference live":"OKX live · "+fresh+"/"+active.length+" positions"):active.length?(wsState==="connecting"?"Connecting mark feed":"Mark feed unavailable"):"Mark feed standby");
}
function configureMarket(){
 const syms=[...new Set(openRows.map(r=>r.symbol))].sort(),key=syms.join(",");
 if(key!==wsKey){wsKey=key;stopMarket();if(syms.length&&!document.hidden)connectMarket()}
 else if(syms.length&&!socket&&!reconnect&&!document.hidden)connectMarket();
}
function stopMarket(){
 clearTimeout(reconnect);reconnect=null;clearInterval(wsHeartbeat);wsHeartbeat=null;if(socket){socket.onclose=null;socket.onerror=null;socket.close();socket=null}quotes.clear();wsState="standby";updateQuotes();
}
function connectMarket(){
 if(!wsKey||document.hidden||socket)return;wsState="connecting";updateQuotes();
 try{const ws=new WebSocket("wss://ws.okx.com/ws/v5/public");socket=ws;const opening=setTimeout(()=>{if(socket===ws&&ws.readyState===0)ws.close()},15000);
 ws.onopen=()=>{clearTimeout(opening);if(socket!==ws)return;lastWsMsg=Date.now();ws.send(JSON.stringify({op:"subscribe",args:wsKey.split(",").map(s=>({channel:"tickers",instId:s.slice(0,-4)+"-USDT"}))}));wsHeartbeat=setInterval(()=>{if(socket!==ws||ws.readyState!==1)return;if(Date.now()-lastWsMsg>30000){ws.close();return}if(Date.now()-lastWsMsg>20000)ws.send("ping")},5000)};
 ws.onmessage=ev=>{if(socket!==ws)return;lastWsMsg=Date.now();if(ev.data==="pong")return;try{const j=JSON.parse(ev.data);if(j.arg?.channel!=="tickers")return;for(const item of j.data||[]){const s=String(item.instId).replace("-USDT","USDT"),p=Number(item.last),t=Number(item.ts);if(wsKey.split(",").includes(s)&&Number.isFinite(p)&&p>0&&t>=(quotes.get(s)?.ts??0)&&Number.isFinite(t)&&t<=Date.now()+10000&&Date.now()-t<30000){backoff=1000;quotes.set(s,{price:p,ts:t});wsState="live"}}}catch{}};
 ws.onerror=()=>{if(socket===ws){wsState="unavailable";updateQuotes();ws.close()}};
 ws.onclose=()=>{clearTimeout(opening);if(socket!==ws)return;socket=null;clearInterval(wsHeartbeat);wsHeartbeat=null;wsState="unavailable";updateQuotes();if(!document.hidden&&wsKey){clearTimeout(reconnect);reconnect=setTimeout(()=>{reconnect=null;connectMarket()},backoff);backoff=Math.min(backoff*2,60000)}};
 }catch{wsState="unavailable";updateQuotes();reconnect=setTimeout(()=>{reconnect=null;connectMarket()},backoff);backoff=Math.min(backoff*2,60000)}
}
function eventRows(rows=data.trades){
 const ev=[];for(const r of rows){
 ev.push({r,time:r.sentAt,title:"Signal delivered",text:r.tf.toUpperCase()+" · "+r.side+" · limit "+price(r.entry),icon:"S",tone:"blue"});
 if(r.filledAt)ev.push({r,time:r.filledAt,title:"Modeled limit filled",text:"Entry "+price(r.entry),icon:"✓",tone:"green"});
 if(targetWin(r)&&r.tp1At)ev.push({r,time:r.tp1At,title:"TP1 win · 50% taken",text:"50% at "+price(r.tp1),icon:"½",tone:"green"});
 if(r.resolvedAt&&r.status!=="OPEN")ev.push({r,time:r.resolvedAt,title:r.filled?(targetWin(r)?"Target win · final net":"Modeled position closed"):"Limit expired / cancelled",text:r.filled?plus(r.netR,3,"R")+(r.exitPrice?" · "+price(r.exitPrice):""):"No position opened",icon:r.filled?"↳":"×",tone:r.filled?cls(r.netR):"amber-text"});
 }return ev.sort((a,b)=>b.time-a.time);
}
function renderActivity(){
 const ev=eventRows().slice(0,9);$("activity").innerHTML=ev.length?ev.map(e=>'<div class="event"><div class="event-icon '+esc(e.tone)+'">'+esc(e.icon)+'</div><div class="event-content"><b>'+esc(symbol(e.r)+" · "+e.title)+'</b><span>'+esc(e.text)+'</span></div><time>'+esc(time(e.time))+'</time></div>').join(""):'<div class="empty">No recorded execution events.</div>';
}
function visibleRows(){
 const words=search.toLowerCase().replace(/\s*[-/]\s*usdt\b/g,"usdt").split(/\s+/).filter(Boolean);
 return historyIndex.filter(([r,text])=>{
  const group=r.status==="OPEN"?"open":r.filled?"closed":"unfilled";
  return (filter==="all"||filter===group)&&words.every(word=>text.includes(word));
 }).map(([r])=>r);
}
let shown=12;
$("moreTrades").addEventListener("click",()=>{
 const before=shown;shown+=24;renderHistory();
 const first=$("tradeRows").children[before];
 if(first){first.focus({preventScroll:true});first.scrollIntoView({block:"nearest"})}
});
function renderHistory(){
 const matches=visibleRows(),rows=matches.slice(0,shown);
 const focus=document.activeElement?.closest("#tradeRows tr[data-id]"),button=document.activeElement?.matches(".detail-btn");
 $("resetHistory").hidden=!search&&filter==="all";
 $("moreTrades").hidden=matches.length<=shown;
 $("moreTrades").textContent="Show "+Math.min(24,Math.max(0,matches.length-shown))+" more";$("tradeRows").innerHTML=rows.length?rows.map(r=>{const st=status(r);return '<tr role="row" tabindex="0" data-id="'+esc(r.id)+'"><td role="cell" data-label="Asset / setup"><div class="row-asset">'+coin(r)+'<div><strong>'+esc(symbol(r))+'</strong><small>'+esc(r.setup+" · "+r.tf.toUpperCase())+'</small></div></div></td><td role="cell" data-label="Direction">'+tag(r.side,r.side.toLowerCase())+'</td><td role="cell" data-label="Entry">'+price(r.entry)+'</td><td role="cell" data-label="Stop loss" class="red">'+price(r.stop)+'</td><td role="cell" data-label="TP1">'+price(r.tp1)+'</td><td role="cell" data-label="TP2">'+price(r.tp2)+'</td><td role="cell" data-label="Status">'+tag(st[0],st[1])+'</td><td role="cell" data-label="Booked R" class="'+cls(bookedR(r))+'">'+resultText(r)+'</td><td role="cell" data-label="Risk">'+fmt(r.riskPct,2)+'%</td><td role="cell" data-label="Delivered (IST)">'+esc(time(r.sentAt))+'</td><td role="cell" data-label="Details"><button class="detail-btn" type="button" aria-label="View '+esc(symbol(r))+' trade details">Details</button></td></tr>'}).join(""):'<tr><td colspan="11" class="empty">No matches. Try another symbol or reset the filters.</td></tr>';
 if(focus){const row=[...$("tradeRows").children].find(x=>x.dataset.id===focus.dataset.id);(button?row?.querySelector("button"):row)?.focus({preventScroll:true})}
 put("tableCount","Showing "+rows.length+" of "+matches.length+(search||filter!=="all"?" matching setups":" delivered setups"));
}
function renderDialog(r){
 const st=status(r);put("dialogTitle",symbol(r)+" · "+r.tf.toUpperCase());const risk=equityAt(r.sentAt)*r.riskPct/100,qty=risk/Math.abs(r.entry-r.stop),events=eventRows([r]).sort((a,b)=>a.time-b.time);
 const facts=[["Recorded status",st[0]],["Signal model",r.version===GUARD2_VERSION?"VECTOR Guard 2.0 · 1.2R":r.version===MAE_VERSION?"VECTOR Guard · 1.2R":r.version===XGB_VERSION?"VECTOR Edge · 1.2R":r.model||"—"],["Entry score",plus(r.expectedR,3,"R")],[targetWin(r)&&r.status==="OPEN"?"TP1 booked before costs":"Final net result",resultText(r)],["Limit entry",price(r.entry)],["Original stop",price(r.stop)],["Target 1 · 50%",price(r.tp1)],["Target 2 · 50%",price(r.tp2)],["Modeled risk",fmt(r.riskPct,2)+"%"],["Modeled risk allocation",money(risk)],["Deployed capital at entry (modeled)",money(entryCapital(r))],["Illustrative position size",fmt(qty,4)+" "+symbol(r)],...(r.status==="OPEN"&&r.expiry?[["Estimated expiry",dtime(r.sentAt+r.expiry)]]:[]),...(r.filled&&r.status!=="OPEN"&&Number.isFinite(r.netR)?[["Net P&L",money(risk*r.netR)],["Net return on entry value",plus(100*r.netR*Math.abs(r.entry-r.stop)/r.entry,2,"%")]]:[]),["Final modeled exit price",price(r.exitPrice)]];
 $("dialogContent").innerHTML='<div>'+tag(st[0],st[1])+' '+tag(r.side,r.side.toLowerCase())+' '+tag(r.grade||"Grade unknown")+'</div><div class="dialog-grid">'+facts.map(([l,v])=>'<div><small>'+esc(l)+'</small><b>'+esc(v)+'</b></div>').join("")+'</div><h3>Trade timeline</h3><div class="life">'+events.map(e=>'<div><b>'+esc(e.title)+'</b><small>'+esc(dtime(e.time)+" · "+e.text)+'</small></div>').join("")+'</div><div class="detail-note"><b>Model:</b> '+esc(r.model+" · "+r.version)+' · '+esc(r.setup)+'</div><p class="detail-note">This is a modeled setup from the Telegram-delivery ledger. Illustrative quantity assumes the virtual equity at delivery; it is not an actual exchange order. Live reference prices cannot verify fills, slippage, or funding.</p>';
}
function openTrade(id){const r=getRow(id);if(!r)return;dialogId=id;renderDialog(r);$("tradeDialog").showModal();$("tradeDialog").scrollTop=0}
document.querySelectorAll("[data-range]").forEach(b=>b.addEventListener("click",()=>{range=b.dataset.range;document.querySelectorAll("[data-range]").forEach(x=>{x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b))});renderChart()}));
document.querySelectorAll("[data-filter]").forEach(b=>b.addEventListener("click",()=>{shown=12;filter=b.dataset.filter;document.querySelectorAll("[data-filter]").forEach(x=>{x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b))});renderHistory()}));
$("resetHistory").addEventListener("click",()=>{
 $("search").value=search="";
 document.querySelector('[data-filter="all"]').click();
 $("search").focus({preventScroll:true});
});
$("search").addEventListener("input",ev=>{shown=12;search=ev.target.value.trim();renderHistory()});
$("refresh").addEventListener("click",()=>refresh(true));
$("tradeRows").addEventListener("click",e=>{const tr=e.target.closest("[data-id]");if(tr)openTrade(tr.dataset.id)});$("tradeRows").addEventListener("keydown",e=>{if((e.key==="Enter"||e.key===" ")&&e.target.matches("tr[data-id]")){e.preventDefault();openTrade(e.target.dataset.id)}});
$("livePositions").addEventListener("click",e=>{const el=e.target.closest("[data-position]");if(el)openTrade(el.dataset.position)});$("livePositions").addEventListener("keydown",e=>{if((e.key==="Enter"||e.key===" ")&&e.target.matches("[data-position]")){e.preventDefault();openTrade(e.target.dataset.position)}});
$("closeDialog").addEventListener("click",()=>$("tradeDialog").close());$("tradeDialog").addEventListener("close",()=>{dialogId=null;});$("tradeDialog").addEventListener("click",e=>{if(e.target===$("tradeDialog")){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close()}});
function selectNav(){const hash=location.hash||"#overview";document.querySelectorAll("nav a").forEach(x=>{const selected=x.getAttribute("href")===hash;x.classList.toggle("selected",selected);if(selected)x.setAttribute("aria-current","location");else x.removeAttribute("aria-current")})}window.addEventListener("hashchange",selectNav);selectNav();
document.addEventListener("visibilitychange",()=>{if(document.hidden)stopMarket();else{updateClock();refresh();configureMarket()}});
if("ResizeObserver" in window){let chartWidth=0;new ResizeObserver(()=>{const w=$("equityChart").clientWidth;if(w!==chartWidth){chartWidth=w;renderChart()}}).observe($("equityChart"))}else window.addEventListener("resize",renderChart);
refresh();updateClock();setInterval(updateClock,1000);setInterval(()=>{if(!document.hidden)refresh()},15000);

const modelNames={guard1:"VECTOR Guard 1.0",guard2:"VECTOR Guard 2.0",xgb:"VECTOR Edge",ensemble:"LGB + XGB",lgbm:"LightGBM",linear:"Linear",ridge_refit:"Ridge",mlp:"MLP",tcn:"TCN"};
function renderArena(){
 const a=data?.arena, pick=$("opponent"), keys=Object.keys(modelNames).filter(k=>a?.pairs?.[k]);
 const v2=a?.policy==="mae-12-v2", mae=v2||a?.policy==="mae-12-v1", active=mae||a?.policy==="xgb-12-v1";
 $("policyStats").classList.toggle("hidden",!active);
 if(active){
  const m=outcomes(data.trades.filter(r=>r.version===(v2?GUARD2_VERSION:mae?MAE_VERSION:XGB_VERSION)));
  const summary=m.n?m.wins+"/"+m.n+" TP1+ wins · "+fmt(m.rate,1)+"% · "+plus(m.sum,3,"R")+" booked":"Waiting for TP1 or a final exit";
  put("policyStats",(v2?"VECTOR Guard 2.0 · Delivered signals · ":mae?"VECTOR Guard · Delivered signals · ":"VECTOR Edge · Delivered signals · ")+summary+(data.archiveTotal>data.trades.length?" (latest 1,000 setups)":""));
 }
 const previous=pick.dataset.policy===a?.policy?pick.value:"";
 pick.dataset.policy=a?.policy||"";
 if(pick.dataset.keys!==keys.join()){
  pick.dataset.keys=keys.join();
  pick.replaceChildren(...keys.map(k=>new Option(modelNames[k],k)));
  if(!keys.length)pick.add(new Option("Awaiting results",""));
  if(keys.includes(previous))pick.value=previous;
 }
 pick.disabled=!keys.length;
 $("match").classList.toggle("hidden",!keys.length);
 $("arenaWait").classList.toggle("hidden",!!keys.length);
 if(!keys.length)return;
 const pair=a.pairs[pick.value];
 const xgb=a.policy==="xgb-12-v1";
 put("incumbent",v2?"VECTOR Guard 2.0":mae?"VECTOR Guard":xgb?"VECTOR Edge · 1.2R":"Active model");
 put("contender",modelNames[pick.value]);
 function stats(id,s){
  const items=[["Fills",fmt(s.fills,0)],["Net wins",s.fills?fmt(100*s.wins/s.fills,1)+"%":"—"],["Mean net R",plus(s.mean,3,"R")]];
  $(id).replaceChildren(...items.map(([label,value],i)=>{
    const box=document.createElement("div"),title=document.createElement("small"),n=document.createElement("b");
    title.textContent=label;n.textContent=value;if(i===2)n.className=cls(s.mean);
    box.append(title,n);return box;
  }));
 }
 stats("baseStats",pair.live);stats("rivalStats",pair.candidate);
 const n=Math.min(pair.live.fills,pair.candidate.fills);
 $("reviewProgress").value=Math.min(20,n);
 put("reviewStatus",n<20?"Collecting evidence · "+n+" / 20 fills on the smaller side":"Both models have 20+ fills · further checks required");
 put("learning",pick.value==="guard1"?"Guard 2.0 was selected before 20 matched outcomes. The December 29 Guard scores the same breakouts and first retests for comparison only.":pick.value==="guard2"?"Shadow evaluation · Only matched, filled breakouts and first retests. Guard 2.0 has no control over alerts or position sizing.":Number.isInteger(a.matured)?"VECTOR Context study · "+a.matured+" resolved fills. Forecasts require at least 60 fills with enough comparable outcomes.":"");
}
$("opponent").addEventListener("change",renderArena);

/* Progressive enhancement; never hide content while waiting for JS or a reveal. */
(function initVectorMotion(){
 const intro=document.querySelector('.intro'), topBar=document.querySelector('.top');
 const reduced=matchMedia('(max-width: 1000px), (hover: none), (pointer: coarse), (prefers-reduced-motion: reduce)');

 const nav=[...document.querySelectorAll('nav a')];
 if(window.ResizeObserver)new ResizeObserver(()=>{
  document.documentElement.style.scrollPaddingTop=(Math.ceil(topBar.offsetHeight)+12)+'px';
 }).observe(topBar);
 const sections=nav.map(a=>document.querySelector(a.hash));

 // Two ribbons of contour lines behind the headline. No chart or price data.
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 svg.setAttribute('viewBox','0 0 800 240');
 svg.setAttribute('preserveAspectRatio','none');
 svg.setAttribute('aria-hidden','true');
 svg.classList.add('contours');
 for(let i=0;i<12;i++){
  const path=document.createElementNS(svg.namespaceURI,'path');
  const n=i*2;
  path.setAttribute('d',`M-5 ${160+n*3} C160 ${250-n*7} 205 ${-105+n*10} 380 ${90+n*4} S605 ${235-n*13} 820 ${-20+n*7}`);
  path.setAttribute('stroke',n<13?'#60ffd2':'#75b1ff');
  path.setAttribute('opacity',String(.68-n*.014));
  svg.append(path);
 }
 intro.append(svg);
 if(!reduced.matches&&scrollY<10&&!location.hash){
  intro.classList.add('motion-hero');
  setTimeout(()=>intro.classList.remove('motion-hero'),900);
 }

 if(!window.IntersectionObserver)return;
 function startEffects(){
 const header=Math.ceil(topBar.getBoundingClientRect().bottom);
 const seen=new WeakSet(), running=new Map();
 const reveal=new IntersectionObserver(entries=>{
  for(const {target:el,isIntersecting,boundingClientRect:box,rootBounds} of entries){
   if(!isIntersecting){running.get(el)?.cancel();running.delete(el);continue}
   if(!el.isConnected||reduced.matches||document.hidden||el.matches(':focus-within')||!el.animate||running.has(el))continue;
   reveal.unobserve(el);
   const back=box.top<=(rootBounds?.top??header)+1;
   const effect=el.animate([
    {opacity:.74,transform:'translateY('+(back?-8:8)+'px)'},
    {opacity:1,transform:'translateY(0)'}
   ],{duration:240,easing:'ease-out'});
   running.set(el,effect);
   effect.oncancel=effect.onfinish=()=>{if(running.get(el)===effect)running.delete(el)};
  }
 },{rootMargin:'-'+Math.max(0,header)+'px 0px -12px 0px'});
 function track(root){
  root.querySelectorAll('.equity-panel,.engine-panel,.scan-panel,.kpis>div,.section-header,.position-card,.arena-head,.duel,.flow>div,.about>h2,.events-panel .activity,footer').forEach(el=>{
   if(!seen.has(el)){seen.add(el);reveal.observe(el)}
  });
 }
 track(document);
 const updates=new MutationObserver(records=>{
  const roots=new Set();for(const rec of records){
   for(const old of rec.removedNodes){if(old.nodeType===1)reveal.unobserve(old);running.get(old)?.cancel()}
   roots.add(rec.target);
  }
  roots.forEach(track);
 });
 updates.observe($('livePositions'),{childList:true});
 const focus=ev=>{for(const [el,a] of running)if(el.contains(ev.target))a.cancel()};
 document.addEventListener('focusin',focus);
 let stopBar=()=>{};
 if(!CSS.supports('animation-timeline:scroll(root block)')){
  const bar=document.querySelector('.scroll-progress');
  let frame=0;
  function measure(){
   frame=0;const max=document.documentElement.scrollHeight-innerHeight;
   bar.style.transform='scaleX('+Math.max(0,Math.min(1,scrollY/Math.max(1,max)))+')';
  }
  function queue(){if(!frame&&!reduced.matches)frame=requestAnimationFrame(measure)}
  addEventListener('scroll',queue,{passive:true});addEventListener('resize',queue);
  const size=window.ResizeObserver?new ResizeObserver(queue):null;
  size?.observe(document.body);
  queue();
  stopBar=()=>{size?.disconnect();removeEventListener('scroll',queue);removeEventListener('resize',queue);cancelAnimationFrame(frame);bar.style.removeProperty('transform')};
 }
 return ()=>{reveal.disconnect();updates.disconnect();running.forEach(a=>a.cancel());running.clear();document.removeEventListener('focusin',focus);stopBar()};
 }
 let stopEffects;
 function syncEffects(){
  stopEffects?.();
  stopEffects=reduced.matches?null:startEffects();
  if(reduced.matches)intro.classList.remove('motion-hero');
 }
 syncEffects();
 reduced.addEventListener?.('change',syncEffects);
 const footer=document.querySelector('main footer');
 function selectSection(){
  const line=topBar.offsetHeight+innerHeight*.16;
  let index=0;
  for(let i=1;i<sections.length;i++){
   if(sections[i]?.getBoundingClientRect().top<=line+1)index=i;
  }
  if(footer&&footer.getBoundingClientRect().bottom<=innerHeight+1)index=nav.length-1;
  nav.forEach((a,i)=>{
   if(a.classList.contains('selected')===(i===index))return;
   a.classList.toggle('selected',i===index);
   if(i===index)a.setAttribute('aria-current','location');
   else a.removeAttribute('aria-current');
  });
 }
 let observer,previousLine;
 function observe(){
  const inset=Math.max(0,Math.round(innerHeight*.84-topBar.offsetHeight));
  if(inset===previousLine)return;
  previousLine=inset;
  observer?.disconnect();
  observer=new IntersectionObserver(selectSection,{rootMargin:'100000px 0px -'+inset+'px 0px'});
  sections.slice(1).forEach(el=>el&&observer.observe(el));
 }
 observe();
 if(footer)new IntersectionObserver(selectSection,{threshold:1}).observe(footer);
 let resizeTimer;
 addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(observe,150)});
 addEventListener('pageshow',selectSection);
})();
