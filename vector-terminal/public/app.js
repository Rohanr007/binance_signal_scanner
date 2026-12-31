"use strict";
const MAE_VERSION="v20261229-mae12", GUARD2_VERSION="v20261231-guard2";
const XGB_VERSION="v20261225_0929-xgb12";
const $=id=>document.getElementById(id);
const nf=new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",minimumFractionDigits:2,maximumFractionDigits:2});
const fmt=(v,d=2)=>v===null||v===undefined||!Number.isFinite(v)?"—":Number(v).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const money=v=>Number.isFinite(v)?nf.format(v):"—";
const plus=(v,d=2,s="")=>Number.isFinite(v)?(v>0?"+":"")+fmt(v,d)+s:"—";
const price=v=>Number.isFinite(v)?Number(v).toLocaleString("en-US",{minimumFractionDigits:v<1?5:v<10?4:2,maximumFractionDigits:v<1?6:v<10?5:3}):"—";
const briefClock=new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",day:"2-digit",month:"short",hour:"2-digit",minute:"2-digit",hourCycle:"h23"});
const time=v=>Number.isFinite(v)?briefClock.format(new Date(v*1000)):"—";
const detailClock=new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",day:"2-digit",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"});
const dtime=v=>Number.isFinite(v)?detailClock.format(new Date(v*1000))+" IST":"—";
const esc=v=>String(v??"").replace(/[&<>"']/g,x=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
const cls=v=>v>0?"green":v<0?"red":"neutral";
let data=null,range="all",filter="all",search="",fetching=false,loadError=false,dialogId=null,quotes=new Map(),socket=null,wsKey="",wsState="standby",backoff=1000,reconnect=null,wsHeartbeat=null,lastWsMsg=0,previousIds=new Set(),nextRefreshAt=0;
const status=(r)=>r.status==="OPEN"?(r.filled?(r.partial?["TP1 TAKEN","green"]:["POSITION OPEN","blue"]):["LIMIT PENDING","amber"]):r.status==="UNFILLED"?["UNFILLED","neutral"]:r.status==="WIN2"?["TP2 EXIT","green"]:r.status==="WIN1"?["TP1 / EXIT","green"]:r.status==="LOSS"?["STOPPED","red"]:r.status==="EXPIRED"?["EXPIRED","neutral"]:["INVALIDATED","neutral"];
const tag=(t,c="neutral")=>'<span class="tag '+c+'">'+esc(t)+'</span>';
const symbol=r=>r.symbol.replace(/USDT$/i,"")||r.symbol;
const COIN_SYMBOLS=new Set(["AAVE","ADA","ALGO","APT","ARB","ATOM","AVAX","BCH","BNB","BTC","DOGE","DOT","ETH","FET","FIL","HBAR","ICP","INJ","LINK","LTC","NEAR","OP","RENDER","SOL","SUI","TIA","TRX","UNI","XLM","XRP"]);
const coin=r=>{const ticker=symbol(r).toUpperCase(),known=COIN_SYMBOLS.has(ticker),fallback='<span class="coin-fallback">'+esc(ticker.slice(0,2))+'</span>';return '<span class="coin'+(known?' has-icon':'')+'" aria-hidden="true">'+fallback+(known?'<img src="/coin-icons/'+ticker+'.svg?v=1" alt="" width="36" height="36" loading="lazy" decoding="async">':'')+'</span>'};
document.addEventListener("error",event=>{const img=event.target;if(img instanceof HTMLImageElement&&img.parentElement?.classList.contains("coin")){img.parentElement.classList.remove("has-icon");img.remove()}},true);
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
 put("sourceState",feed.status==="ok"&&fresh?"Ledger synchronized":feed.lastSuccess?"Last verified snapshot":"Awaiting first synchronization");writeClass($("feedDot"),"dot "+(feed.status==="ok"&&fresh?"":"amber"));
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
  if(!res.ok||!next.account||!Array.isArray(next.trades))throw Error("Ledger unavailable");
  const isFirst=data===null,newIds=next.trades.filter(x=>!previousIds.has(x.id));previousIds=new Set(next.trades.map(x=>x.id));
  const oldSignature=data?JSON.stringify([data.account,data.trades,data.arena]):"";
  data=next;renderScan(next.scan);loadError=false;updateFeedStatus();renderArena();
  if(oldSignature!==JSON.stringify([data.account,data.trades,data.arena])){render();if(!isFirst&&newIds.length)toast(newIds.length+" new Telegram-confirmed setup"+(newIds.length===1?"":"s"))}
  if(!data.feed?.lastSuccess||data.feed?.status==="degraded"){
   $("warning").textContent=data.feed?.lastSuccess?"The source could not be refreshed. The last verified ledger remains visible; outcomes may be delayed.":"The first verified synchronization is pending. No trades will be displayed until the source is validated.";
   $("warning").classList.remove("hidden");
  }else if(data.archiveTotal>data.windowLimit){$("warning").textContent="Showing the most recent "+data.windowLimit+" archived delivered setups. Older archived rows are retained; portfolio statistics use this display window."; $("warning").classList.remove("hidden")}
  else if(data.feed?.rejected){$("warning").textContent=data.feed.rejected+" delivery-marked row(s) lacked valid lifecycle data, so they were excluded. No missing fills are inferred.";$("warning").classList.remove("hidden")}
  else $("warning").classList.add("hidden");
  if(manual)toast("Latest published ledger loaded.");
 }catch(e){loadError=true;updateFeedStatus();$("warning").textContent=data?"Refresh unavailable. Showing the last successfully loaded ledger.":"The public ledger is temporarily unavailable. No demo trades are shown."; $("warning").classList.remove("hidden");if(manual)toast("Could not refresh ledger.")}
 finally{fetching=false;$("refresh").disabled=false}
}
function renderScan(s){
 const panel=$("scanPanel");
 if(!panel)return;
 panel.hidden=!s;
 if(!s)return;
 put("scanTitle",s.degraded?"Limited market data":s.sent?"Signals delivered":!s.checked?"No eligible candles":!s.setups?"No qualifying pattern":"No new signals");
 put("scanChecked",s.checked);put("scanSetups",s.setups);put("scanSent",s.sent);
 put("scanDate",time(s.at)+" IST"+(Date.now()/1000-s.at>4500?" · Delayed":""));
 const reasons=[[s.noPattern,"no trigger"],[s.score,"score or direction"],[s.checked-s.noPattern-s.score-s.setups,"other setup checks"],[s.model,"model filter"],[s.risk,"portfolio limits"],[s.setups-s.sent-s.model-s.risk,"other entry checks or merged setups"]];
 const parts=reasons.filter(([n])=>n>0).map(([n,label])=>n+" "+label);
 put("scanWhy",parts.length?"Checks that did not result in a separate alert · "+parts.join(" · "):s.checked?"All checked setups were delivered.":"No completed checks were recorded for this scan.");
}
function render(){
 if(!data)return;const a=data.account,rows=data.trades,latest=rows[0];
 put("balance",money(a.equity));put("returnPct",plus(a.returnPct,2,"%"),cls(a.returnPct));put("dollars",Number.isFinite(a.equity)?plus(a.equity-a.starting,2," USD")+" from $10,000 virtual start":"Illustrative $10,000 starting equity");put("netR",plus(a.netR,3,"R"),cls(a.netR));
 put("netRSub",a.closed+(a.closed===1?" closed filled trade":" closed filled trades"));put("winRate",fmt(a.winRate,2)+(a.winRate===null?"":"%"),a.winRate===null?"neutral":"");put("winRateSub",a.wins+(a.wins===1?" win":" wins")+" · "+a.losses+(a.losses===1?" loss":" losses")+(a.breakeven?" · "+a.breakeven+" flat":""));
 put("pf",a.pfUnbounded?"∞":fmt(a.pf,3)+"",a.pf===null?"neutral":a.pf>=1?"green":"red");put("expectancy",plus(a.expectancy,4,"R"),cls(a.expectancy));put("activeCount",a.open+" / "+a.pending);put("activeSub",a.open+" modeled positions · "+a.pending+" limit orders");
 put("deliveredCount",String(a.total));put("deliverySub",a.unfilled+" unfilled or cancelled");
 put("drawdown",fmt(a.dd,3)+(a.dd===null?"":"%"),Number.isFinite(a.dd)&&a.dd>12?"red":"");$("drawbar").style.width=Number.isFinite(a.dd)?Math.min(100,Math.max(0,a.dd/12*100))+"%":"0%";
 put("reservedRisk",fmt(a.reservedRisk,2)+"%");
 const policy=data.arena?.policy, v2=policy==="mae-12-v2", mae=v2||policy==="mae-12-v1", xgb=policy==="xgb-12-v1", registered=policy==="registered";
 const current=mae?rows.find(r=>r.version===(v2?GUARD2_VERSION:MAE_VERSION)):xgb?rows.find(r=>r.version===XGB_VERSION):registered?rows.find(r=>r.model==="LGB+XGB"):latest;
 const model=v2?"VECTOR Guard 2.0":mae?"VECTOR Guard":xgb?"VECTOR Edge":registered||current?.model==="LGB+XGB"?"LightGBM + XGBoost":current?.model||"—";
 put("modelLabel",model);
 put("engineModel",xgb?"VECTOR Edge · 1.2R":model);
 put("modelVersion",v2?GUARD2_VERSION:mae?MAE_VERSION:xgb?XGB_VERSION:current?.version||"No model evidence");
 put("forecast",plus(current?.expectedR,3,"R"),cls(current?.expectedR));
 put("policyNote",mae?model+" requires an estimated adverse move below 0.75R for breakouts and first retests. Targets remain 1.2R and 2.5R. Portfolio totals include earlier models.":xgb?"B or better · 50% at 1.2R and 50% at 2.5R. The score ranks entries. Portfolio totals include earlier models.":"New signals require A+, A, B+ or B. Earlier grades remain in history.");
 put("engineMessage",a.open?"Monitoring "+a.open+" open modeled position"+(a.open===1?"":"s"):a.pending?"Waiting for limit entry":"Awaiting next delivered signal");
 put("positionCount",String(a.open+a.pending));put("cAll",String(a.total));put("cOpen",String(a.open+a.pending));put("cClosed",String(a.closed));put("cUnfilled",String(a.unfilled));put("dataDetails","Archive: "+data.archiveTotal+" delivered setups. Current source retains "+(data.feed?.deliveredRows??"—")+" validated setups. Synchronized "+(data.feed?.lastSuccess?dtime(data.feed.lastSuccess/1000):"—")+".");
 renderChart();renderPositions();renderActivity();renderHistory();configureMarket();
 if(dialogId&&getRow(dialogId))renderDialog(getRow(dialogId));
}
function renderChart(){
 const a=data?.account;if(!a)return;
 let all=a.points||[];if(!all.length||!all[0]?.time){$("equityChart").innerHTML='<div class="empty-graph">No closed-fill equity history yet.</div>';put("chartCount",String(a.closed)+" closed fills");return}
 const end=Date.now()/1000,first=all[0].time,begin=range==="24h"?end-86400:range==="7d"?end-604800:first;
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
 let markers="";for(const point of p.slice(0,-1).filter(v=>v.id))markers+='<circle cx="'+X(point.time).toFixed(2)+'" cy="'+Y(point.value).toFixed(2)+'" r="3.2" fill="#53e6b4" stroke="#101923" stroke-width="1.5"><title>'+esc(dtime(point.time)+" · "+money(point.value))+'</title></circle>';
 const color=a.returnPct<0?"#fb9a9f":"#53e6b4";
 $("equityChart").innerHTML='<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" aria-label="Step chart of closed modeled equity"><defs><linearGradient id="chartFade" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="'+color+'" stop-opacity=".25"/><stop offset="100%" stop-color="'+color+'" stop-opacity=".015"/></linearGradient></defs>'+grid+'<path d="'+area+'" fill="url(#chartFade)"/><path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>'+markers+'<circle cx="'+X(p.at(-1).time)+'" cy="'+Y(p.at(-1).value)+'" r="5" fill="'+color+'" stroke="#111e28" stroke-width="2"/></svg>';
 put("chartCount",a.closed+" closed fills · "+money(a.starting)+" start");put("equityFrom",time(from));put("equityTo",time(to));
}
function equityAt(t){const a=data.account,p=(a.points||[]).filter(x=>Number.isFinite(x.time)&&x.time<=t);return p.at(-1)?.value??a.starting}
function viewMark(r){const q=quotes.get(r.symbol);return q&&Date.now()-q.ts<=30000?q:null}
function gross(r,current){
 if(!r.filled||!Number.isFinite(current))return null;
 const dir=r.side==="LONG"?1:-1,dist=Math.abs(r.entry-r.stop);
 if(!(dist>0))return null;
 const markR=(current-r.entry)*dir/dist;
 const base=r.partial?.5*((r.tp1-r.entry)*dir/dist)+.5*markR:markR;
 const riskUsd=equityAt(r.sentAt)*r.riskPct/100;
 return {r:base,usd:base*riskUsd};
}
function renderPositions(){
 const active=data.trades.filter(r=>r.status==="OPEN");
 if(!active.length){$("livePositions").innerHTML='<div class="empty"><b>No active positions or limit orders</b><p>VECTOR is waiting for the next real Telegram-delivered setup.</p></div>';return}
 $("livePositions").innerHTML=active.map(r=>{const st=status(r);return '<article class="position-card" tabindex="0" data-position="'+esc(r.id)+'" aria-label="Details for '+esc(symbol(r))+'"><div class="position-head"><div class="asset-group">'+coin(r)+'<div><div class="asset-name">'+esc(symbol(r))+' '+tag(r.side,r.side.toLowerCase())+'</div><small>'+esc(r.setup+' · '+r.tf.toUpperCase())+' · '+tag(st[0],st[1])+'</small></div></div><div class="position-quote"><b id="mark-'+esc(r.id)+'">—</b><small>Live OKX spot reference</small></div></div><div class="position-values"><div><small>LIMIT ENTRY</small><strong>'+price(r.entry)+'</strong></div><div><small>STOP LOSS</small><strong class="red">'+price(r.stop)+'</strong></div><div><small>TP1 · 50%</small><strong class="green">'+price(r.tp1)+'</strong></div><div><small>TP2 · 50%</small><strong class="green">'+price(r.tp2)+'</strong></div></div><div class="level-shell"><div class="levels"><div class="left"></div><div class="right"></div></div><span id="marker-'+esc(r.id)+'" class="marker hidden"></span></div><div class="progress-labels"><span>Stop</span><span>Entry</span><span>TP2</span></div><div class="position-footer"><span>Entry score <strong class="green">'+plus(r.expectedR,3,"R")+'</strong> · Risk <strong>'+fmt(r.riskPct,2)+'%</strong></span><span>Gross indicative P&L <strong id="pnl-'+esc(r.id)+'">—</strong></span></div><div class="position-alert" id="alert-'+esc(r.id)+'">'+(r.filled?"Awaiting live reference quote; exit confirmed only by scanner ledger.":"Awaiting modeled limit fill; live marks cannot confirm entry.")+'</div></article>'}).join("");
 updateQuotes();
}
function updateQuotes(){
 const active=data?.trades.filter(r=>r.status==="OPEN")||[];
 for(const r of active){
  const q=viewMark(r),e=$("mark-"+r.id),p=$("pnl-"+r.id),alert=$("alert-"+r.id),marker=$("marker-"+r.id);if(!e)continue;
  if(q){writeText(e,price(q.price));e.classList.remove("quote-stale");const pnl=gross(r,q.price);writeText(p,pnl?plus(pnl.r,3,"R")+" · "+(pnl.usd>=0?"+":"")+money(pnl.usd):"—");writeClass(p,pnl?cls(pnl.r):"neutral");const dir=r.side==="LONG"?1:-1;const frac=(q.price-r.stop)*dir/((r.tp2-r.stop)*dir);marker.style.left=(Math.max(0,Math.min(1,frac))*100)+"%";marker.classList.remove("hidden");
   let msg=r.filled?"Indicative mark only · awaiting scanner settlement":"Modeled limit pending · scanner confirms completed minute";
   if(r.filled&&((r.side==="LONG"&&q.price<=r.stop)||(r.side==="SHORT"&&q.price>=r.stop)))msg="Reference mark crossed original stop · awaiting scanner verification";
   else if(r.filled&&((r.side==="LONG"&&q.price>=r.tp2)||(r.side==="SHORT"&&q.price<=r.tp2)))msg="Reference mark reached TP2 · awaiting scanner verification";
   else if(!r.filled&&((r.side==="LONG"&&q.price<=r.entry)||(r.side==="SHORT"&&q.price>=r.entry)))msg="Reference mark touched limit · fill not confirmed";
   else if(r.partial)msg="TP1 confirmed · remainder tracked by scanner";
   writeText(alert,msg);
  }else{writeText(e,"—");e.classList.add("quote-stale");writeText(p,"—");writeClass(p,"neutral");marker.classList.add("hidden");writeText(alert,"Live reference quote unavailable or stale · no execution inferred.")}
 }
 const hasFresh=active.some(r=>viewMark(r));writeClass($("marketDot"),"dot "+(hasFresh?"pulse":wsState==="connecting"?"amber":"off"));
 put("marketStatus",hasFresh?"OKX reference live":active.length?(wsState==="connecting"?"Connecting mark feed":"Mark feed unavailable"):"Mark feed standby");
}
function configureMarket(){
 const syms=[...new Set((data?.trades||[]).filter(r=>r.status==="OPEN").map(r=>r.symbol))].sort(),key=syms.join(",");
 if(key!==wsKey){wsKey=key;stopMarket();if(syms.length&&!document.hidden)connectMarket()}
 else if(syms.length&&!socket&&!reconnect&&!document.hidden)connectMarket();
}
function stopMarket(){
 clearTimeout(reconnect);reconnect=null;clearInterval(wsHeartbeat);wsHeartbeat=null;if(socket){socket.onclose=null;socket.onerror=null;socket.close();socket=null}quotes.clear();wsState="standby";updateQuotes();
}
function connectMarket(){
 if(!wsKey||document.hidden||socket)return;wsState="connecting";updateQuotes();
 try{const ws=new WebSocket("wss://ws.okx.com/ws/v5/public");socket=ws;let ready=Date.now();
 ws.onopen=()=>{if(socket!==ws)return;backoff=1000;lastWsMsg=Date.now();ws.send(JSON.stringify({op:"subscribe",args:wsKey.split(",").map(s=>({channel:"tickers",instId:s.slice(0,-4)+"-USDT"}))}));wsHeartbeat=setInterval(()=>{if(socket!==ws||ws.readyState!==1)return;if(Date.now()-lastWsMsg>30000){ws.close();return}if(Date.now()-lastWsMsg>20000)ws.send("ping")},5000)};
 ws.onmessage=ev=>{if(socket!==ws)return;lastWsMsg=Date.now();if(ev.data==="pong")return;try{const j=JSON.parse(ev.data);if(j.arg?.channel!=="tickers")return;for(const item of j.data||[]){const s=String(item.instId).replace("-USDT","USDT"),p=Number(item.last),t=Number(item.ts);if(wsKey.split(",").includes(s)&&p>0&&Number.isFinite(t)&&t<=Date.now()+10000&&Date.now()-t<30000){quotes.set(s,{price:p,ts:t});wsState="live"}}}catch{}};
 ws.onerror=()=>{if(socket===ws){wsState="unavailable";updateQuotes();ws.close()}};
 ws.onclose=()=>{if(socket!==ws)return;socket=null;clearInterval(wsHeartbeat);wsHeartbeat=null;wsState="unavailable";updateQuotes();if(!document.hidden&&wsKey){clearTimeout(reconnect);reconnect=setTimeout(()=>{reconnect=null;connectMarket()},backoff);backoff=Math.min(backoff*2,60000)}};
 }catch{wsState="unavailable";updateQuotes();reconnect=setTimeout(()=>{reconnect=null;connectMarket()},backoff);backoff=Math.min(backoff*2,60000)}
}
function eventRows(){
 const ev=[];for(const r of data.trades){
 ev.push({r,time:r.sentAt,title:"Signal delivered",text:r.tf.toUpperCase()+" · "+r.side+" · limit "+price(r.entry),icon:"S",tone:"blue"});
 if(r.filledAt)ev.push({r,time:r.filledAt,title:"Modeled limit filled",text:"Entry "+price(r.entry),icon:"✓",tone:"green"});
 if(r.tp1At)ev.push({r,time:r.tp1At,title:"TP1 modeled partial",text:"50% at "+price(r.tp1),icon:"½",tone:"green"});
 if(r.resolvedAt&&r.status!=="OPEN")ev.push({r,time:r.resolvedAt,title:r.filled?"Modeled position closed":"Limit expired / cancelled",text:r.filled?plus(r.netR,3,"R")+(r.exitPrice?" · "+price(r.exitPrice):""):"No position opened",icon:r.filled?"↳":"×",tone:r.filled?cls(r.netR):"amber-text"});
 }return ev.sort((a,b)=>b.time-a.time);
}
function renderActivity(){
 const ev=eventRows().slice(0,9);$("activity").innerHTML=ev.length?ev.map(e=>'<div class="event"><div class="event-icon '+esc(e.tone)+'">'+esc(e.icon)+'</div><div class="event-content"><b>'+esc(symbol(e.r)+" · "+e.title)+'</b><span>'+esc(e.text)+'</span></div><time>'+esc(time(e.time))+'</time></div>').join(""):'<div class="empty">No recorded execution events.</div>';
}
function visibleRows(){return (data?.trades||[]).filter(r=>(filter==="all"||filter==="open"&&r.status==="OPEN"||filter==="closed"&&r.status!=="OPEN"&&r.filled||filter==="unfilled"&&r.status!=="OPEN"&&!r.filled)&&(!search||(r.symbol+" "+r.side+" "+r.setup+" "+r.tf).toLowerCase().includes(search.toLowerCase())))}
function renderHistory(){
 const rows=visibleRows();$("tradeRows").innerHTML=rows.length?rows.map(r=>{const st=status(r);return '<tr role="row" tabindex="0" data-id="'+esc(r.id)+'"><td role="cell" data-label="Asset / setup"><div class="row-asset">'+coin(r)+'<div><strong>'+esc(symbol(r))+'</strong><small>'+esc(r.setup+" · "+r.tf.toUpperCase())+'</small></div></div></td><td role="cell" data-label="Direction">'+tag(r.side,r.side.toLowerCase())+'</td><td role="cell" data-label="Entry">'+price(r.entry)+'</td><td role="cell" data-label="Stop loss" class="red">'+price(r.stop)+'</td><td role="cell" data-label="TP1">'+price(r.tp1)+'</td><td role="cell" data-label="TP2">'+price(r.tp2)+'</td><td role="cell" data-label="Status">'+tag(st[0],st[1])+'</td><td role="cell" data-label="Net R" class="'+cls(r.netR)+'">'+(r.netR===null?"—":plus(r.netR,3,"R"))+'</td><td role="cell" data-label="Risk">'+fmt(r.riskPct,2)+'%</td><td role="cell" data-label="Delivered (IST)">'+esc(time(r.sentAt))+'</td><td role="cell" data-label="Details"><button class="detail-btn" type="button" aria-label="View '+esc(symbol(r))+' trade details">Details</button></td></tr>'}).join(""):'<tr><td colspan="11" class="empty">No delivered trades match these filters.</td></tr>';
 put("tableCount","Showing "+rows.length+" of "+(data?.trades.length||0)+" delivered setups");
}
function renderDialog(r){
 const st=status(r);put("dialogTitle",symbol(r)+" · "+r.tf.toUpperCase());const risk=equityAt(r.sentAt)*r.riskPct/100,qty=risk/Math.abs(r.entry-r.stop),events=eventRows().filter(x=>x.r.id===r.id).reverse();
 const facts=[["Recorded status",st[0]],["Signal model",r.version===GUARD2_VERSION?"VECTOR Guard 2.0 · 1.2R":r.version===MAE_VERSION?"VECTOR Guard · 1.2R":r.version===XGB_VERSION?"VECTOR Edge · 1.2R":r.model||"—"],["Entry score",plus(r.expectedR,3,"R")],["Net modeled result",plus(r.netR,3,"R")],["Limit entry",price(r.entry)],["Original stop",price(r.stop)],["Target 1 · 50%",price(r.tp1)],["Target 2 · 50%",price(r.tp2)],["Modeled risk",fmt(r.riskPct,2)+"%"],["Modeled risk allocation",money(risk)],["Illustrative position size",fmt(qty,4)+" "+symbol(r)],["Estimated expiry",r.expiry?dtime(r.sentAt+r.expiry):"—"],["Final modeled exit price",price(r.exitPrice)]];
 $("dialogContent").innerHTML='<div>'+tag(st[0],st[1])+' '+tag(r.side,r.side.toLowerCase())+' '+tag(r.grade||"Grade unknown")+'</div><div class="dialog-grid">'+facts.map(([l,v])=>'<div><small>'+esc(l)+'</small><b>'+esc(v)+'</b></div>').join("")+'</div><h3>Trade timeline</h3><div class="life">'+events.map(e=>'<div><b>'+esc(e.title)+'</b><small>'+esc(dtime(e.time)+" · "+e.text)+'</small></div>').join("")+'</div><div class="detail-note"><b>Model:</b> '+esc(r.model+" · "+r.version)+' · '+esc(r.setup)+'</div><p class="detail-note">This is a modeled setup from the Telegram-delivery ledger. Illustrative quantity assumes the virtual equity at delivery; it is not an actual exchange order. Live reference prices cannot verify fills, slippage, or funding.</p>';
}
function openTrade(id){const r=getRow(id);if(!r)return;dialogId=id;renderDialog(r);$("tradeDialog").showModal()}
document.querySelectorAll("[data-range]").forEach(b=>b.addEventListener("click",()=>{range=b.dataset.range;document.querySelectorAll("[data-range]").forEach(x=>{x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b))});renderChart()}));
document.querySelectorAll("[data-filter]").forEach(b=>b.addEventListener("click",()=>{filter=b.dataset.filter;document.querySelectorAll("[data-filter]").forEach(x=>{x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b))});renderHistory()}));
$("search").addEventListener("input",ev=>{search=ev.target.value.trim().replace(/\s*[-/]\s*USDT$/i,"USDT");renderHistory()});$("refresh").addEventListener("click",()=>refresh(true));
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
  const closed=data.trades.filter(r=>r.version===(v2?GUARD2_VERSION:mae?MAE_VERSION:XGB_VERSION)&&r.filled&&r.status!=="OPEN"&&Number.isFinite(r.netR));
  const n=closed.length, wins=closed.filter(r=>r.netR>0).length;
  const summary=n?n+" closed fills · "+fmt(wins*100/n,1)+"% wins · "+plus(closed.reduce((sum,r)=>sum+r.netR,0),3,"R")+" net":"Awaiting the first closed fill";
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
  const items=[["Fills",fmt(s.fills,0)],["Win rate",s.fills?fmt(100*s.wins/s.fills,1)+"%":"—"],["Mean net R",plus(s.mean,3,"R")]];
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
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');

 const nav=[...document.querySelectorAll('nav a')];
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

 // Track section crossings, with no scroll event or animation-frame loop.
 if(!window.IntersectionObserver)return;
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
 addEventListener('resize',observe);
 addEventListener('pageshow',selectSection);
})();
