const base = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let runtime;

async function initialize() {
  importScripts(base + "pyodide.js");
  const py = await loadPyodide({indexURL: base});
  postMessage({stage: "Loading the model and analysis libraries…"});
  py.FS.mkdirTree("/app/weights");
  py.FS.mkdirTree("/app/oncobiome");
  const assets = [
    "score.py", "web/analysis.py",
    "oncobiome/__init__.py", "oncobiome/profiles.py", "oncobiome/inference.py",
    "oncobiome/genus_input.py", "oncobiome/hybrid_attribution.py", "oncobiome/tumor_site.py",
    "weights/schema.json", "weights/inference.npz", "weights/transfer_heads.npz", "weights/tumor_site.npz"
  ];
  async function load(file) {
    const response = await fetch(new URL("../" + file, self.location.href));
    if (!response.ok) throw Error("Could not load " + file);
    const target = file === "web/analysis.py" ? "analysis.py" : file;
    py.FS.writeFile("/app/" + target, new Uint8Array(await response.arrayBuffer()));
  }
  await Promise.all([py.loadPackage(["numpy", "pandas", "scipy"]), ...assets.map(load)]);
  py.runPython("import sys; sys.path.insert(0, '/app'); from analysis import analyze");
  return py;
}

self.onmessage = async ({data}) => {
  let py, path;
  try {
    if (!runtime) runtime = initialize().catch(e => { runtime = null; throw e; });
    py = await runtime;
    path = "/tmp/" + (data.name.replace(/[^A-Za-z0-9_.-]/g, "_") || "profiles.tsv");
    py.FS.writeFile(path, new Uint8Array(data.bytes));
    postMessage({stage: "Analyzing profiles in your browser…"});
    const analyze = py.globals.get("analyze");
    try {
      postMessage(JSON.parse(analyze(path, data.assay, data.task, data.orientation)));
    } finally {
      analyze.destroy();
    }
  } catch (e) {
    const message = String(e.message || e).trim().split("\n").pop();
    postMessage({error: message.replace(/^ValueError: /, "").replace(
      "Set --taxa-in-rows or --taxa-in-columns.", "Select the orientation under Taxa orientation."
    )});
  } finally {
    if (py && path && py.FS.analyzePath(path).exists) py.FS.unlink(path);
  }
};
