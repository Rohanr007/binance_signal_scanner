import {test} from "node:test";
import assert from "node:assert/strict";
import {readSession,newSession,SESSION_COOKIE,SESSION_TTL,SITE_ORIGIN,visitorKey,publicTrade,publicFeed} from "../src/security.mjs";
import {sanitize} from "../src/model.mjs";
import worker from "../dist/worker.mjs";
const secret="a".repeat(64),ua="Mozilla/5.0 VECTOR-QA";
const req=(path="/",init={})=>new Request(SITE_ORIGIN+path,{...init,headers:{"User-Agent":ua,"CF-Connecting-IP":"192.0.2.42",...init.headers}});
const sessionRequest=async(path="/api/snapshot",init={})=>{
 const cookie=(await newSession(req(),secret)).split(";")[0];
 return req(path,{...init,headers:{Cookie:cookie,"Sec-Fetch-Site":"same-origin","Sec-Fetch-Mode":"cors","Sec-Fetch-Dest":"empty",...init.headers}});
};
test("anonymous cookie is signed, scoped, expires, rejects tampering, duplicates and UA mismatch",async()=>{
 const now=1798470000,cookie=await newSession(req(),secret,now);assert.match(cookie,/^__Host-vector_session=v2\./);assert.match(cookie,/Secure; HttpOnly; SameSite=Strict/);
 const value=cookie.split(";")[0],r=req("/",{headers:{Cookie:value}});assert.ok(await readSession(r,secret,now+20));
 assert.equal(await readSession(r,secret,now+SESSION_TTL+1),null);
 assert.equal(await readSession(req("/",{headers:{Cookie:value.slice(0,-1)+(value.endsWith("a")?"b":"a")}}),secret,now+20),null);
 assert.equal(await readSession(req("/",{headers:{Cookie:value+"; "+value}}),secret,now+20),null);
 assert.equal(await readSession(req("/",{headers:{Cookie:value,"User-Agent":"different"}}),secret,now+20),null);
 assert.equal(await readSession(r,"b".repeat(64),now+20),null);
});
test("IPv6 rotation shares /64; spoofed forwarding header is ignored",()=>{
 assert.equal(visitorKey(req("/",{headers:{"CF-Connecting-IP":"2001:db8:2:3::4","X-Forwarded-For":"1.2.3.4"}})),"2001:db8:2:3::/64");
 assert.equal(visitorKey(req("/",{headers:{"CF-Connecting-IP":"2001:db8:2:3:ffff::1234"}})),"2001:db8:2:3::/64");
});
test("public payload excludes raw model internals and hidden-source counts",()=>{
 assert.equal(publicTrade({id:"x",score:9,ml:true,funding:"internal",model_fingerprints:["secret"]}).score,undefined);
 assert.equal(publicFeed({sourceRows:22,deliveredRows:18,lastError:"secret"}).sourceRows,undefined);
});
test("worker blocks unauthenticated, forged, cross-origin, unsupported and rate-limited requests before database/cache; valid anonymous browser works",async()=>{
 let reads=0,cacheReads=0,stored=null;
 globalThis.caches={default:{async match(){cacheReads++;return stored?.clone()},async put(key,r){stored=r.clone()}}};
 const limit={async limit(){return {success:true}}},fixture=sanitize({sym:"BTCUSDT",tf:"1h",dir:"LONG",market:"futures",watch_enabled:true,full_minutes_only:true,limit_entry:true,entry:100,sl:90,tp1:115,tp2:125,risk_pct:.5,sent_at:1798400000,status:"OPEN",filled:false,hit_tp1:false,model_version:"v",active_model:"LGB+XGB",score:999});
 const DB={prepare(sql){reads++;return {async first(){return sql.includes("feed_metadata")?{payload:JSON.stringify({status:"ok",sourceRows:8,deliveredRows:1})}:{n:1}},async all(){return {results:[{payload:JSON.stringify(fixture)}]}}}}};
 const env={SESSION_SECRET:secret,REQUEST_LIMIT:limit,API_LIMIT:limit,SESSION_LIMIT:limit,REGION_LIMIT:limit,DB},ctx={waitUntil(p){p.catch(()=>{})}};
 let r=await worker.fetch(req("/api/snapshot"),env,ctx);assert.equal(r.status,401);
 r=await worker.fetch(req("/api/snapshot",{headers:{Cookie:SESSION_COOKIE+"=fake"}}),env,ctx);assert.equal(r.status,401);
 r=await worker.fetch(await sessionRequest("/api/snapshot",{headers:{Origin:"https://evil.invalid","Sec-Fetch-Site":"cross-site"}}),env,ctx);assert.equal(r.status,403);
 r=await worker.fetch(await sessionRequest("/api/snapshot?cachebust=1"),env,ctx);assert.equal(r.status,403);
 r=await worker.fetch(req("/api/snapshot",{method:"POST"}),env,ctx);assert.equal(r.status,405);
 r=await worker.fetch(req("/api/snapshot",{method:"HEAD"}),env,ctx);assert.equal(r.status,405);
 r=await worker.fetch(req("/__vector_internal/cache/snapshot-v2"),env,ctx);assert.equal(r.status,404);
 r=await worker.fetch(await sessionRequest(),{...env,API_LIMIT:{async limit(){return {success:false}}}},ctx);assert.equal(r.status,429);assert.equal(r.headers.get("retry-after"),"60");
 r=await worker.fetch(await sessionRequest(),{...env,SESSION_LIMIT:{async limit(){return {success:false}}}},ctx);assert.equal(r.status,429);
 assert.equal(reads,0);assert.equal(cacheReads,0);
 r=await worker.fetch(req("/"),env,ctx);assert.equal(r.status,200);assert.match(r.headers.get("set-cookie"),/__Host-vector_session/);assert.equal(r.headers.get("cache-control"),"private, no-store");assert.equal(r.headers.get("x-frame-options"),"DENY");
 r=await worker.fetch(await sessionRequest(),env,ctx);assert.equal(r.status,200);assert.equal(r.headers.get("cache-control"),"private, no-store");assert.equal(r.headers.get("access-control-allow-origin"),null);const d=await r.json();assert.equal(d.trades.length,1);assert.equal(d.trades[0].score,undefined);assert.equal(d.feed.sourceRows,undefined);
 const oldReads=reads;r=await worker.fetch(req("/api/snapshot"),env,ctx);assert.equal(r.status,401);assert.equal(reads,oldReads);
 r=await worker.fetch(await sessionRequest(),env,ctx);assert.equal(r.status,200);assert.equal(reads,oldReads);
});

test("only verified aggregate counts and net returns appear in research",async()=>{
 const {publicArena}=await import("../src/security.mjs");
 const c={fills:8,wins:4,mean:-.01,features:[1],symbol:"SECRET"};
 const p={live:c,candidate:c},a=publicArena({pairs:{lgbm:p,unknown:p,xgb:{live:c,candidate:{...c,wins:9}}},context:{matured:4}});
 assert.deepEqual(Object.keys(a.pairs),["lgbm"]);
 assert.equal(a.matured,4);assert.deepEqual(publicArena(a),a);
 assert.deepEqual(a.pairs.lgbm.live,{fills:8,wins:4,mean:-.01});
 assert.equal(publicArena(null),null);
 assert.equal(publicArena({pairs:{mlp:{live:c,candidate:{...c,mean:Infinity}}}}),null);
});

test("live policy and ensemble comparison survive the mirror without arbitrary labels",async()=>{
 const {publicArena}=await import("../src/security.mjs");
 const side={fills:0,wins:0,mean:null};
 const pairs={ensemble:{live:side,candidate:side}};
 const report=publicArena({policy:"xgb-12-v1",pairs,privateKey:"no"});
 assert.deepEqual(publicArena(report),{policy:"xgb-12-v1",pairs,matured:null});
 assert.equal(publicArena({policy:"<script>",pairs}).policy,undefined);
 assert.equal(publicArena({policy:"registered",pairs}).policy,"registered");
});


test("MAE champion and XGB challenger remain separate from private estimates",async()=>{
 const {publicArena}=await import("../src/security.mjs");
 const pair={live:{fills:1,wins:1,mean:1.1},candidate:{fills:2,wins:1,mean:.04}};
 const report={policy:"mae-12-v1",pairs:{xgb:pair},mae_r:.55};
 assert.deepEqual(publicArena(publicArena(report)),{policy:report.policy,pairs:{xgb:pair},matured:null});
});

test("scan summary allows counts only and rejects inconsistent input",async()=>{
 const {publicScan}=await import("../src/security.mjs");
 const row={at:1750000000,shortlisted:3,sent:1,degraded:false,secret:"hidden",
 counts:{evaluated:30,no_trigger:12,score_or_direction:15,non_positive_edge:1,portfolio_risk:1,foo:"hidden"}};
 assert.deepEqual(publicScan(row),{at:1750000000,checked:30,setups:3,sent:1,noPattern:12,score:15,model:1,risk:1,degraded:false});
 for(const bad of [null,{}, {...row,sent:2},{...row,at:Infinity},{...row,shortlisted:-1},
                    {...row,counts:{evaluated:"NaN"}}])assert.equal(publicScan(bad),null);
});

test("Guard 2.0 only exposes validated aggregate comparisons",async()=>{
 const {publicArena}=await import("../src/security.mjs");
 const stats={fills:1,wins:0,mean:-1};
 const live={...stats,features:[1,2]};
 const candidate={fills:0,wins:0,mean:null};
 const report={policy:"mae-12-v2",pairs:{guard1:{live,candidate}}};
 assert.equal(publicArena(report).policy,"mae-12-v2");
 assert.deepEqual(publicArena(report).pairs.guard1,{live:stats,candidate});
 candidate.wins=1;
 assert.equal(publicArena(report),null);
});
