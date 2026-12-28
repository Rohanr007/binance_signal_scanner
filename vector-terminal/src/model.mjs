export const ACCOUNT_START=10000;
export const SOURCE="https://github.com/Rohanr007/binance_signal_scanner/releases/download/signal-ledger/signal_state.json";
const STATUSES=new Set(["OPEN","WIN1","WIN2","LOSS","UNFILLED","EXPIRED","INVALIDATED"]);
const SCOPES=new Set(["1h","4h","1h+4h"]);
const number=v=>typeof v==="number"&&Number.isFinite(v)?v:null;
const positive=v=>number(v)!==null&&v>0?v:null;
const short=(v,max=80)=>typeof v==="string"?v.replace(/[^a-zA-Z0-9 .,+:_()/%-]/g,"").slice(0,max):"";
const ts=v=>positive(v)!==null&&v>=1600000000&&v<=4102444800?v:null;
export function sanitize(row){
 if(!row||row.watch_enabled!==true||row.full_minutes_only!==true||row.shadow_reason||row.market!=="futures"||row.limit_entry!==true)return null;
 const symbol=short(row.sym,24).toUpperCase(),tf=String(row.tf||"").toLowerCase(),side=String(row.dir||"").toUpperCase(),status=String(row.status||"");
 if(!/^[A-Z0-9]{2,18}USDT$/.test(symbol)||!SCOPES.has(tf)||!["LONG","SHORT"].includes(side)||!STATUSES.has(status))return null;
 const sent=ts(row.sent_at),entry=positive(row.entry),stop=positive(row.sl),tp1=positive(row.tp1),tp2=positive(row.tp2),risk=positive(row.risk_pct),res=ts(row.resolved_at),filled=row.filled===true,partial=row.hit_tp1===true;
 if(!sent||!entry||!stop||!tp1||!tp2||!risk||risk>12||!((side==="LONG"&&stop<entry&&entry<tp1&&tp1<tp2)||(side==="SHORT"&&stop>entry&&entry>tp1&&tp1>tp2)))return null;
 if(status!=="OPEN"&&(!res||res<sent))return null;
 if(filled&&status!=="OPEN"&&number(row.r)===null)return null;
 if(filled&&(!ts(row.filled_at)||row.filled_at<sent))return null;
 if(partial&&(!filled||!ts(row.hit_tp1_at)||row.hit_tp1_at<row.filled_at))return null;
 if(status==="UNFILLED"&&filled)return null;
 if(["LOSS","WIN1","WIN2"].includes(status)&&!filled)return null;
 const fill=filled?ts(row.filled_at):null,hit=partial?ts(row.hit_tp1_at):null;
 return {
 id:[symbol,tf,side,sent].join(":"),symbol,tf,side,status,sentAt:sent,filledAt:fill,tp1At:hit,resolvedAt:res,checkedAt:ts(row.last_checked_ts),
 entry,stop,tp1,tp2,riskPct:risk,filled,partial,netR:status==="OPEN"||!filled?null:number(row.r),exitPrice:status!=="OPEN"?positive(row.exit_price):null,
 fillWindow:positive(row.fill_window_s),expiry:positive(row.expiry_s),setup:short(row.setup),grade:short(row.grade,10),score:number(row.score),expectedR:number(row.expected_r),model:short(row.active_model,36),version:short(row.model_version,40),ml:row.ml_active===true,funding:row.funding_source==="okx_swap_ref"?"OKX swap reference":row.funding_source==="binance_fapi"?"Binance futures":null
 };
}
export function normalize(state){
 if(!state||!Array.isArray(state.__ledger__))throw Error("Unexpected ledger schema");
 let permitted=0,rejected=0;const map=new Map();
 for(const raw of state.__ledger__){if(raw?.watch_enabled!==true||raw?.full_minutes_only!==true||raw?.shadow_reason)continue;permitted++;const row=sanitize(raw);if(row){map.set(row.id,row)}else rejected++}
 if(permitted>0&&map.size===0)throw Error("No valid delivered rows");
 return {trades:[...map.values()].sort((a,b)=>a.sentAt-b.sentAt),sourceRows:state.__ledger__.length,permitted,rejected};
}
export const stage=r=>r.status!=="OPEN"?3:r.partial?2:r.filled?1:0;
export function performance(rows,start=ACCOUNT_START){
 const settled=rows.filter(r=>r.filled&&r.status!=="OPEN"&&number(r.netR)!==null&&r.resolvedAt!==null).sort((a,b)=>a.resolvedAt-b.resolvedAt||a.sentAt-b.sentAt);
 let equity=start,peak=start,maxDD=0,totalR=0,wins=0,winSum=0,lossSum=0,valid=true;
 const points=[{time:rows.length?Math.min(...rows.map(x=>x.sentAt)):null,value:start,dd:0}];
 for(const r of settled){
  const f=1+r.netR*r.riskPct/100;
  if(!Number.isFinite(f)||f<=0){valid=false;break}
  equity*=f;peak=Math.max(peak,equity);const dd=100*(peak-equity)/peak;maxDD=Math.max(maxDD,dd);totalR+=r.netR;
  if(r.netR>0){wins++;winSum+=r.netR}else if(r.netR<0)lossSum-=r.netR;
  points.push({time:r.resolvedAt,value:equity,dd,id:r.id});
 }
 const active=rows.filter(r=>r.status==="OPEN"),open=active.filter(r=>r.filled),pending=active.filter(r=>!r.filled);
 return {starting:start,equity:valid?equity:null,returnPct:valid?100*(equity/start-1):null,dd:valid?maxDD:null,currentDD:valid?100*(peak-equity)/peak:null,peak:valid?peak:null,
 closed:settled.length,wins,losses:settled.filter(r=>r.netR<0).length,breakeven:settled.filter(r=>r.netR===0).length,winRate:settled.length?100*wins/settled.length:null,netR:valid?totalR:null,expectancy:valid&&settled.length?totalR/settled.length:null,pf:lossSum>0?winSum/lossSum:null,pfUnbounded:lossSum===0&&winSum>0,
 open:open.length,pending:pending.length,unfilled:rows.filter(r=>!r.filled&&r.status!=="OPEN").length,total:rows.length,reservedRisk:active.reduce((s,r)=>s+r.riskPct,0),points:valid?points:[]};
}
