import fs from "node:fs";
const read=p=>fs.readFileSync(p,"utf8");
const assets={HTML:read("public/index.html"),CSS:read("public/app.css"),JS:read("public/app.js"),ICON:read("public/favicon.svg")};
const strip=s=>s.replaceAll("export const ","const ").replaceAll("export function ","function ").replaceAll("export async function ","async function ");
const source=strip(read("src/model.mjs"))+"\n"+strip(read("src/security.mjs"))+"\n"+Object.entries(assets).map(([k,v])=>"const "+k+"="+JSON.stringify(v)+";").join("\n")+"\n"+read("src/worker.mjs").replace(/^import .*\n/gm,"");
fs.mkdirSync("dist",{recursive:true});fs.writeFileSync("dist/worker.mjs",source);
console.log("Worker built:",Buffer.byteLength(source),"bytes");
