export const SITE_ORIGIN="https://rohan-aditya-vector.ndtjv86c8s.workers.dev";
export const SESSION_COOKIE="__Host-vector_session";
export const SESSION_TTL=21600;
const encoder=new TextEncoder();
const hex=bytes=>Array.from(bytes,v=>v.toString(16).padStart(2,"0")).join("");
const decodeHex=s=>Uint8Array.from(s.match(/../g)||[],v=>parseInt(v,16));
const ua=req=>(req.headers.get("user-agent")||"").slice(0,512);
async function sessionKey(secret){
 if(typeof secret!=="string"||secret.length<48)throw Error("Session signing unavailable");
 return crypto.subtle.importKey("raw",encoder.encode(secret),{name:"HMAC",hash:"SHA-256"},false,["sign","verify"]);
}
export async function newSession(req,secret,now=Math.floor(Date.now()/1000)){
 const id=hex(crypto.getRandomValues(new Uint8Array(18)));
 const payload=`v2.${now+SESSION_TTL}.${id}`;
 const sig=await crypto.subtle.sign("HMAC",await sessionKey(secret),encoder.encode(payload+"\n"+ua(req)+"\n"+visitorKey(req)));
 return `${SESSION_COOKIE}=${payload}.${hex(new Uint8Array(sig))}; Max-Age=${SESSION_TTL}; Path=/; Secure; HttpOnly; SameSite=Strict`;
}
export async function readSession(req,secret,now=Math.floor(Date.now()/1000)){
 const raw=req.headers.get("cookie")||"";
 if(raw.length>4096)return null;
 const prefix=SESSION_COOKIE+"=";
 const candidates=raw.split(";").map(s=>s.trim()).filter(s=>s.startsWith(prefix));
 if(candidates.length!==1)return null;
 const value=candidates[0].slice(prefix.length);
 const m=/^(v2\.([0-9]{10})\.([0-9a-f]{36}))\.([0-9a-f]{64})$/.exec(value);
 if(!m)return null;
 const expires=Number(m[2]);
 if(expires<=now||expires>now+SESSION_TTL+30)return null;
 const valid=await crypto.subtle.verify("HMAC",await sessionKey(secret),decodeHex(m[4]),encoder.encode(m[1]+"\n"+ua(req)+"\n"+visitorKey(req)));
 return valid?m[3]:null;
}
export function apiContextAllowed(req){
 const site=req.headers.get("sec-fetch-site"),mode=req.headers.get("sec-fetch-mode"),dest=req.headers.get("sec-fetch-dest"),origin=req.headers.get("origin");
 return (!site||site==="same-origin")&&(!mode||mode==="cors"||mode==="same-origin")&&(!dest||dest==="empty")&&(!origin||origin===SITE_ORIGIN);
}
export function obviousAutomation(req){
 const agent=ua(req);
 return !agent||/(?:curl\/|wget\/|python-requests|python-urllib|scrapy|httpclient|go-http-client|libwww-perl|ahrefsbot|semrushbot|mj12bot|bytespider|claudebot|gptbot|ccbot|petalbot|dotbot|yandexbot|googlebot|bingbot)/i.test(agent);
}
export function visitorKey(req){
 // CF-Connecting-IP is set by the Cloudflare edge; never trust X-Forwarded-For.
 const ip=(req.headers.get("cf-connecting-ip")||"").toLowerCase().slice(0,64);
 if(!ip)return "missing";
 if(!ip.includes(":"))return /^[\d.]{7,15}$/.test(ip)?ip:"invalid";
 // Bucket rotating IPv6 addresses by their /64 prefix, including compressed forms.
 if(ip.startsWith("::ffff:")&&/^[\d.]{7,15}$/.test(ip.slice(7)))return ip.slice(7);
 if(!/^[0-9a-f:]+$/.test(ip))return "invalid";
 const parts=ip.split("::");if(parts.length>2)return "invalid";
 const left=parts[0]?parts[0].split(":"):[],right=parts.length===2&&parts[1]?parts[1].split(":"):[];
 const full=parts.length===2?[...left,...Array(Math.max(0,8-left.length-right.length)).fill("0"),...right]:left;
 if(full.length!==8||full.some(s=>!s||s.length>4))return "invalid";
 return full.slice(0,4).map(s=>parseInt(s,16).toString(16)).join(":")+"::/64";
}
export function publicTrade(row){
 const keys=["id","symbol","tf","side","status","sentAt","filledAt","tp1At","resolvedAt","entry","stop","tp1","tp2","riskPct","filled","partial","netR","exitPrice","expiry","setup","grade","expectedR","model","version"];
 return Object.fromEntries(keys.map(k=>[k,row[k]??null]));
}
export function publicFeed(m){
 const keys=["lastSuccess","lastAttempt","deliveredRows","rejected","status"];
 return Object.fromEntries(keys.map(k=>[k,m[k]??null]));
}

// Only bounded aggregate model results may cross the public boundary.
export function publicArena(report){
 const pairs={};
 const validCount=x=>Number.isInteger(x)&&x>=0&&x<=100000;
 const side=s=>{
  if(!validCount(s?.fills)||!validCount(s?.wins)||s.wins>s.fills)return null;
  if(s.fills&&(!Number.isFinite(s.mean)||Math.abs(s.mean)>1000))return null;
  return {fills:s.fills,wins:s.wins,mean:s.fills?s.mean:null};
 };
 for(const key of ["ensemble","lgbm","xgb","linear","ridge_refit","mlp","tcn","guard2","guard1"]){
  const x=report?.pairs?.[key], live=side(x?.live),candidate=side(x?.candidate);
  if(live&&candidate)pairs[key]={live,candidate};
 }
 if(!Object.keys(pairs).length)return null;
 const count=report?.context?.matured??report?.matured;
 const result={pairs,matured:validCount(count)?count:null};
 if(["mae-12-v2","mae-12-v1","xgb-12-v1","registered"].includes(report?.policy))result.policy=report.policy;
 return result;
}

export function publicScan(row){
 if(!row || !Number.isFinite(row.at) || row.at<1700000000 || row.at>Date.now()/1000+60 ||
    typeof row.degraded!=="boolean")return null;
 const c=row.counts, checked=c?.evaluated??0, setups=row.shortlisted, sent=row.sent;
 const noPattern=c?.no_trigger??0, score=c?.score_or_direction??0;
 const model=(c?.non_positive_edge??0)+(c?.low_edge??0)+(c?.adverse_move??0);
 const risk=c?.portfolio_risk??0;
 if(![checked,setups,sent,noPattern,score,model,risk].every(x=>Number.isSafeInteger(x)&&x>=0&&x<=500)
    ||noPattern+score+setups>checked || sent+model+risk>setups)return null;
 return {at:Math.floor(row.at),checked,setups,sent,noPattern,score,model,risk,degraded:row.degraded};
}
