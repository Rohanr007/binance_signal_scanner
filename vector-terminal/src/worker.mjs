import {normalize,performance,stage,SOURCE} from "./model.mjs";
import {HTML,CSS,JS,ICON} from "./assets.mjs";
import {SITE_ORIGIN,newSession,readSession,apiContextAllowed,obviousAutomation,visitorKey,publicTrade,publicFeed,publicArena} from "./security.mjs";
const DB_UPSERT="INSERT INTO trades(id,sent_at,resolved_at,stage,payload,observed_at) VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET resolved_at=excluded.resolved_at,stage=excluded.stage,payload=excluded.payload,observed_at=excluded.observed_at WHERE excluded.observed_at>=trades.observed_at AND excluded.stage>=trades.stage AND (excluded.payload<>trades.payload OR excluded.stage<>trades.stage)";
const META_UPSERT="INSERT INTO feed_metadata(id,payload) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload";
const standard={
 "X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","X-Frame-Options":"DENY",
 "Strict-Transport-Security":"max-age=31536000","Cross-Origin-Opener-Policy":"same-origin","Cross-Origin-Resource-Policy":"same-origin",
 "X-Robots-Tag":"noindex, nofollow, noarchive, nosnippet",
 "Permissions-Policy":"camera=(), microphone=(), geolocation=(), payment=(), usb=(), bluetooth=(), display-capture=(), accelerometer=(), gyroscope=(), magnetometer=()",
 "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' wss://ws.okx.com; img-src 'self' data:; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; frame-src 'none'; worker-src 'none'; manifest-src 'none'"
};
const send=(data,type,status=200,cache="no-store",extra={})=>new Response(data,{status,headers:{...standard,"Content-Type":type,"Cache-Control":cache,...extra}});
const json=(data,status=200,cache="no-store",extra={})=>send(JSON.stringify(data),"application/json; charset=utf-8",status,cache,extra);
const throttle=()=>json({error:"Please slow down and retry shortly."},429,"private, no-store",{"Retry-After":"60"});
const denied=()=>json({error:"Request not permitted."},403,"private, no-store");
const unavailable=()=>json({error:"Paper ledger is temporarily unavailable."},503,"private, no-store",{"Retry-After":"60"});
const privateSnapshot=response=>{const h=new Headers(response.headers);for(const [k,v] of Object.entries(standard))h.set(k,v);h.set("Cache-Control","private, no-store");h.set("Vary","Cookie");h.set("Pragma","no-cache");return new Response(response.body,{status:response.status,headers:h})};
async function fetchLedger(){
 const allowed=new Set(["github.com","release-assets.githubusercontent.com","objects.githubusercontent.com"]);
 let url=new URL(SOURCE);const signal=AbortSignal.timeout(25000);
 for(let step=0;step<4;step++){
  if(url.protocol!=="https:"||!allowed.has(url.hostname)||url.username||url.password||url.port)throw Error("Untrusted source redirect");
  const r=await fetch(url.href,{redirect:"manual",headers:{"Accept":"application/octet-stream","User-Agent":"Rohan-Vector-Paper-Terminal/1.1"},signal});
  if(![301,302,303,307,308].includes(r.status))return r;
  const next=r.headers.get("location");if(r.body)await r.body.cancel();if(!next)throw Error("Missing source redirect");url=new URL(next,url);
 }
 throw Error("Too many source redirects");
}
async function boundedBody(response,max=4*1024*1024){const length=Number(response.headers.get("content-length"));if(Number.isFinite(length)&&length>max)throw Error("Ledger too large");if(!response.body)throw Error("Missing response body");const reader=response.body.getReader();let size=0;const decoder=new TextDecoder();let output="";try{while(true){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>max){await reader.cancel();throw Error("Ledger too large")}output+=decoder.decode(value,{stream:true})}output+=decoder.decode();return output}finally{reader.releaseLock()}}
async function meta(db){const m=await db.prepare("SELECT payload FROM feed_metadata WHERE id=1").first();return m?JSON.parse(m.payload):{}}
async function sync(env){
 const prior=await meta(env.DB),attempt=Date.now();
 try{
 const response=await fetchLedger();
 if(!response.ok)throw Error("Source returned HTTP "+response.status);
 const source=JSON.parse(await boundedBody(response));
 const payload=normalize(source),arena=publicArena(source.__arena_v1__);
 const modifiedRaw=response.headers.get("last-modified"),sourceModified=modifiedRaw&&Number.isFinite(Date.parse(modifiedRaw))?Date.parse(modifiedRaw):null;
 const observed=sourceModified??attempt;
 const rowStatements=payload.trades.map(row=>env.DB.prepare(DB_UPSERT).bind(row.id,row.sentAt,row.resolvedAt,stage(row),JSON.stringify(row),observed));
 for(let i=0;i<rowStatements.length;i+=75)await env.DB.batch(rowStatements.slice(i,i+75));
 const m={arena,lastSuccess:Date.now(),lastAttempt:attempt,lastSourceModified:sourceModified,sourceRows:payload.sourceRows,deliveredRows:payload.trades.length,rejected:payload.rejected,status:"ok"};
 await env.DB.prepare(META_UPSERT).bind(JSON.stringify(m)).run();
 console.log(JSON.stringify({event:"public_ledger_sync",accepted:payload.trades.length,rejected:payload.rejected}));
 }catch(err){
 const m={...prior,lastAttempt:attempt,status:"degraded",lastError:"Source unavailable or invalid; displaying last verified snapshot."};
 await env.DB.prepare(META_UPSERT).bind(JSON.stringify(m)).run();
 console.warn(JSON.stringify({event:"public_ledger_sync_failed",reason:"upstream_or_schema_validation"}));
 }
}
async function snapshot(env,ctx){
 // A fixed internal cache key, never a public request URL, excludes query/cookie/header poisoning.
 // Only the already-authorized handler can return cached data. The browser response is never publicly cacheable.
 const key=new Request(SITE_ORIGIN+"/__vector_internal/cache/snapshot-v3",{method:"GET"});
 try{
 const cached=await caches.default.match(key);if(cached)return privateSnapshot(cached);
 const m=await meta(env.DB);
 const result=await env.DB.prepare("SELECT payload FROM trades ORDER BY sent_at DESC LIMIT 1000").all();
 const rows=result.results.map(r=>publicTrade(JSON.parse(r.payload)));
 const c=await env.DB.prepare("SELECT COUNT(*) AS n FROM trades").first();
 const response=json({asOf:Date.now(),feed:publicFeed(m),arena:publicArena(m.arena),archiveTotal:c.n,windowLimit:1000,source:"Telegram-confirmed production ledger",account:performance(rows),trades:rows},200,"public, max-age=20");
 ctx.waitUntil(caches.default.put(key,response.clone()).catch(()=>{}));return privateSnapshot(response);
 }catch(err){console.warn(JSON.stringify({event:"snapshot_read_failed"}));return unavailable()}
}
async function serve(request,env,ctx){
 const u=new URL(request.url),path=u.pathname,method=request.method;
 // No previews, aliases, arbitrary origin, reflected route handling or unbounded query inputs.
 if(u.origin!==SITE_ORIGIN||u.href.length>2048)return denied();
 const ip=visitorKey(request);
 const general=await env.REQUEST_LIMIT.limit({key:ip});
 if(!general.success)return throttle();
 if(method!=="GET"&&method!=="HEAD")return json({error:"Read-only simulator"},405,"no-store",{"Allow":"GET, HEAD"});
 if(path==="/api/snapshot"){
  // Do this before cache access, including for HEAD, forged cookies, and cached requests.
  if(method!=="GET")return json({error:"Method not allowed."},405,"private, no-store",{"Allow":"GET"});
  const ipLimit=await env.API_LIMIT.limit({key:ip});if(!ipLimit.success)return throttle();
  if(u.search||obviousAutomation(request)||!apiContextAllowed(request))return denied();
  const id=await readSession(request,env.SESSION_SECRET);
  if(!id)return json({error:"Browser session required."},401,"private, no-store");
  const [session,regional]=await Promise.all([env.SESSION_LIMIT.limit({key:id}),env.REGION_LIMIT.limit({key:"vector-api"})]);
  if(!session.success||!regional.success)return throttle();
  return snapshot(env,ctx);
 }
 if(path==="/"){
  const headers={};
  if(method==="GET"&&!obviousAutomation(request)&&!await readSession(request,env.SESSION_SECRET))headers["Set-Cookie"]=await newSession(request,env.SESSION_SECRET);
  return send(method==="HEAD"?null:HTML,"text/html; charset=utf-8",200,"private, no-store",headers);
 }
 const asset=(body,type,cache)=>send(method==="HEAD"?null:body,type,200,cache);
 if(path==="/app.css")return asset(CSS,"text/css; charset=utf-8","public, max-age=600");
 if(path==="/app.js")return asset(JS,"application/javascript; charset=utf-8","public, max-age=600");
 if(path==="/favicon.svg")return asset(ICON,"image/svg+xml","public, max-age=86400");
 if(path==="/robots.txt")return asset("User-agent: *\nDisallow: /\n","text/plain; charset=utf-8","public, max-age=3600");
 return send(method==="HEAD"?null:"Not found","text/plain; charset=utf-8",404);
}
export default {
 async fetch(request,env,ctx){
  try{return await serve(request,env,ctx)}
  catch(err){console.warn(JSON.stringify({event:"security_or_runtime_failure"}));return unavailable()}
 },
 async scheduled(controller,env,ctx){ctx.waitUntil(sync(env))}
};
