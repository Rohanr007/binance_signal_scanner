import {normalize,performance,stage,SOURCE} from "./model.mjs";
import {HTML,CSS,JS,ICON} from "./assets.mjs";
const DB_UPSERT="INSERT INTO trades(id,sent_at,resolved_at,stage,payload,observed_at) VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET resolved_at=excluded.resolved_at,stage=excluded.stage,payload=excluded.payload,observed_at=excluded.observed_at WHERE excluded.observed_at>=trades.observed_at AND excluded.stage>=trades.stage AND (excluded.payload<>trades.payload OR excluded.stage<>trades.stage)";
const META_UPSERT="INSERT INTO feed_metadata(id,payload) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload";
const standard={"X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","X-Frame-Options":"DENY","Permissions-Policy":"camera=(), microphone=(), geolocation=(), payment=()","Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' wss://ws.okx.com; img-src 'self' data:; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"};
const send=(data,type,status=200,cache="no-store")=>new Response(data,{status,headers:{...standard,"Content-Type":type,"Cache-Control":cache}});
const json=(data,status=200,cache="no-store")=>send(JSON.stringify(data),"application/json; charset=utf-8",status,cache);
async function boundedBody(response,max=4*1024*1024){const length=Number(response.headers.get("content-length"));if(Number.isFinite(length)&&length>max)throw Error("Ledger too large");if(!response.body)throw Error("Missing response body");const reader=response.body.getReader();let size=0;const decoder=new TextDecoder();let output="";try{while(true){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>max){await reader.cancel();throw Error("Ledger too large")}output+=decoder.decode(value,{stream:true})}output+=decoder.decode();return output}finally{reader.releaseLock()}}
async function meta(db){const m=await db.prepare("SELECT payload FROM feed_metadata WHERE id=1").first();return m?JSON.parse(m.payload):{}}
async function sync(env){
 const prior=await meta(env.DB),attempt=Date.now();
 try{
 const response=await fetch(SOURCE,{redirect:"follow",headers:{"Accept":"application/octet-stream","User-Agent":"Rohan-Vector-Paper-Terminal/1.0"},signal:AbortSignal.timeout(25000)});
 if(!response.ok)throw Error("Source returned HTTP "+response.status);
 const payload=normalize(JSON.parse(await boundedBody(response)));
 const modifiedRaw=response.headers.get("last-modified"),sourceModified=modifiedRaw&&Number.isFinite(Date.parse(modifiedRaw))?Date.parse(modifiedRaw):null;
 const observed=sourceModified??attempt;
 const rowStatements=payload.trades.map(row=>env.DB.prepare(DB_UPSERT).bind(row.id,row.sentAt,row.resolvedAt,stage(row),JSON.stringify(row),observed));
 for(let i=0;i<rowStatements.length;i+=75)await env.DB.batch(rowStatements.slice(i,i+75));
 const m={lastSuccess:Date.now(),lastAttempt:attempt,lastSourceModified:sourceModified,sourceRows:payload.sourceRows,deliveredRows:payload.trades.length,rejected:payload.rejected,status:"ok"};
 await env.DB.prepare(META_UPSERT).bind(JSON.stringify(m)).run();
 console.log(JSON.stringify({event:"public_ledger_sync",accepted:payload.trades.length,rejected:payload.rejected}));
 }catch(err){
 const m={...prior,lastAttempt:attempt,status:"degraded",lastError:"Source unavailable or invalid; displaying last verified snapshot."};
 await env.DB.prepare(META_UPSERT).bind(JSON.stringify(m)).run();
 console.warn(JSON.stringify({event:"public_ledger_sync_failed",reason:err instanceof Error?err.message.slice(0,160):"unknown"}));
 }
}
async function snapshot(request,env,ctx){
 const key=new Request(new URL("/api/snapshot",request.url),{method:"GET"});
 const cached=await caches.default.match(key);if(cached)return cached;
 try{
 const m=await meta(env.DB);
 const result=await env.DB.prepare("SELECT payload FROM trades ORDER BY sent_at DESC LIMIT 1000").all();
 const rows=result.results.map(r=>JSON.parse(r.payload));
 const c=await env.DB.prepare("SELECT COUNT(*) AS n FROM trades").first();
 const response=json({asOf:Date.now(),feed:m,archiveTotal:c.n,windowLimit:1000,source:"Telegram-confirmed production ledger",account:performance(rows),trades:rows},200,"public, max-age=15, s-maxage=20");
 ctx.waitUntil(caches.default.put(key,response.clone()));return response;
 }catch(err){console.warn(JSON.stringify({event:"snapshot_read_failed"}));return json({error:"Paper ledger is temporarily unavailable."},503)}
}
export default {
 async fetch(request,env,ctx){
  const u=new URL(request.url),path=u.pathname;
  if(request.method!=="GET"&&request.method!=="HEAD")return json({error:"Read-only simulator"},405);
  if(path==="/api/snapshot")return snapshot(request,env,ctx);
  if(path==="/")return send(HTML,"text/html; charset=utf-8",200,"public, max-age=120");
  if(path==="/app.css")return send(CSS,"text/css; charset=utf-8",200,"public, max-age=600");
  if(path==="/app.js")return send(JS,"application/javascript; charset=utf-8",200,"public, max-age=600");
  if(path==="/favicon.svg")return send(ICON,"image/svg+xml",200,"public, max-age=86400");
  if(path==="/robots.txt")return send("User-agent: *\nAllow: /\nDisallow: /api/\n","text/plain; charset=utf-8",200,"public, max-age=3600");
  return send("Not found","text/plain; charset=utf-8",404);
 },
 async scheduled(controller,env,ctx){ctx.waitUntil(sync(env))}
};
