const byId = id => document.getElementById(id);
const worker = new Worker("web/worker.js");
let urls = [];
function busy(value) {
  byId("demo").disabled = value;
  byId("run").disabled = value || !byId("table").files.length;
  for (const k of ["assay","axis","table"]) byId(k).disabled=value;
}
byId("table").onchange=()=>busy(false);
function reset(){urls.forEach(URL.revokeObjectURL);urls=[];byId("outputs").hidden=true;}
async function start(demo) {
  busy(true); reset();
  try{
    const assay=byId("assay").value;
    let name, bytes;
    if(demo){const path="examples/"+assay.toLowerCase()+".tsv";const r=await fetch(path);if(!r.ok)throw Error("Example could not be loaded.");bytes=await r.arrayBuffer();name=assay+"_demo.tsv";}
    else{const f=byId("table").files[0];name=f.name;bytes=await f.arrayBuffer();}
    byId("status").textContent="Starting the local CPU runtime…";
    worker.postMessage({assay,name,bytes,orientation:demo?"auto":byId("axis").value},[bytes]);
  }catch(e){byId("status").textContent=e.message;busy(false);}
}
byId("run").onclick=()=>start(false);byId("demo").onclick=()=>start(true);
worker.onerror=e=>{byId("status").textContent=e.message||"Runtime failed to start. Reload the page to retry.";busy(false);};
worker.onmessage=({data})=>{
  if(data.stage){byId("status").textContent=data.stage;return;}
  busy(false);
  if(data.error){byId("status").textContent=data.error;return;}
  for(const key of ["scores","embedding"]){const u=URL.createObjectURL(new Blob([data[key]],{type:"text/tab-separated-values"}));urls.push(u);byId(key).href=u;}
  byId("status").textContent=data.valid+" of "+data.total+" specimens scored.";
  byId("coverage").textContent="Median matched abundance: "+(100*data.mass).toFixed(1)+"%.";
  byId("outputs").hidden=false;
  const ctx=byId("hist").getContext("2d"), bins=data.bins,bottom=135, peak=Math.max(...bins,1);
  ctx.clearRect(0,0,540,170);ctx.fillStyle="#254940";ctx.font="14px system-ui";ctx.fillText("Research score distribution",12,20);
  bins.forEach((n,i)=>{const h=92*n/peak;ctx.fillStyle="#308878";ctx.fillRect(16+i*51,bottom-h,44,h);if(n){ctx.fillStyle="#183d36";ctx.fillText(String(n),24+i*51,bottom-h-4);}});
  ctx.fillStyle="#29453d";ctx.fillRect(12,bottom,518,1);ctx.fillText("0",12,156);ctx.fillText("1",518,156);
};
