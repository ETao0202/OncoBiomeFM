const version="0.27.7", base="https://cdn.jsdelivr.net/pyodide/v"+version+"/full/";
let runtime;
async function initialize(){
  importScripts(base+"pyodide.js");
  const py=await loadPyodide({indexURL:base});
  postMessage({stage:"Loading numerical libraries and frozen model weights…"});
  await py.loadPackage(["numpy","pandas","scipy"]);
  py.FS.mkdirTree("/app/weights");
  for(const file of ["profiles.py","inference.py","weights/schema.json","weights/inference.npz"]){
    const response=await fetch(new URL("../"+file,self.location.href));
    if(!response.ok)throw Error("Could not load "+file);
    py.FS.writeFile("/app/"+file,new Uint8Array(await response.arrayBuffer()));
  }
  py.runPython("import sys; sys.path.insert(0,'/app'); from inference import run; import numpy as np, json, pathlib");
  return py;
}
self.onmessage=async({data})=>{
  let py, file;
  try {
    if(!runtime)runtime=initialize().catch(e=>{runtime=null;throw e;});
    py=await runtime;
    file="/tmp/"+(data.name.replace(/[^A-Za-z0-9_.-]/g,"_")||"profiles.tsv");
    py.FS.writeFile(file,new Uint8Array(data.bytes));py.globals.set("input_file",file);
    py.globals.set("assay",data.assay);py.globals.set("orientation",data.orientation);
    postMessage({stage:"Scoring specimens and extracting embeddings on this device…"});
    const result=py.runPython(`def infer_uploaded():
    q,e=run(input_file,assay,orientation=orientation)
    scores=q.research_score.dropna()
    return json.dumps(dict(scores=q.to_csv(sep="\\t",na_rep="NA"),embedding=e.to_csv(sep="\\t",na_rep="NA"),total=len(q),valid=len(scores),mass=float(q.matched_abundance_fraction.median()),bins=np.histogram(scores,bins=10,range=(0,1))[0].tolist()))
infer_uploaded()`);
    postMessage(JSON.parse(result));
  }catch(e){const parts=String(e.message||e).trim().split("\n");postMessage({error:parts[parts.length-1]});}
  finally{if(py&&file&&py.FS.analyzePath(file).exists)py.FS.unlink(file);}
};
