const el = id => document.getElementById(id);
const worker = new Worker("web/worker.js?v=2");
const titles = {
  scores: "Download scores", embeddings: "Download embeddings", coverage: "Download coverage",
  contributions: "Download contributions", site_weights: "Download site weights"
};
const assay = el("assay"), task = el("task"), table = el("table");
let activeSource = "";

function busy(value) {
  for (const control of [assay, el("axis"), table, el("demo")]) control.disabled = value;
  el("run").disabled = value || !table.files.length;
  task.disabled = value || task.options.length === 1;
}

function reset() {
  for (const a of el("downloads").children) URL.revokeObjectURL(a.href);
  el("downloads").replaceChildren();
  el("preview").replaceChildren();
  el("outputs").hidden = true;
  activeSource = "";
  el("help").hidden = false;
  el("status").textContent = "Try the example or choose a table and run the analysis. The first run loads the model.";
  busy(false);
}

function describe() {
  const hints = {
    WGS: "Keep species information in 128 coordinates and compare shared genera in 64.",
    "16S": "Export 128 fused coordinates and 64 shared coordinates for comparison with WGS.",
    wgs_genus: "Use 64 shared coordinates and the genus-level scoring model.",
    ITS: "Export 128 fungal profile coordinates and coverage. ITS has no validated scoring model.",
    sites: "For cohorts with known tumors only. The six relative weights cannot locate an unknown primary.",
    transfer: "Score with the other assay’s model and export signed contributions for the top 20 genera."
  };
  el("hint").textContent = hints[task.value === "embed" ? assay.value : task.value];
  reset();
}

function selectAssay() {
  const its = assay.value === "ITS";
  el("example").href = "examples/" + assay.value.toLowerCase() + ".tsv";
  task.replaceChildren(new Option(its ? "Coverage and embeddings" : "Research scores and embeddings", "embed"));
  if (!its) {
    const direction = assay.value === "16S" ? "WGS → 16S" : "16S → WGS";
    task.add(new Option("Transfer and explain · " + direction, "transfer"));
    if (assay.value !== "wgs_genus") task.add(new Option("Site weights for known tumors", "sites"));
  }
  describe();
}

async function start(demo) {
  reset();
  if (demo) {
    table.value = "";
    el("axis").value = "auto";
  }
  activeSource = demo ? "Synthetic example" : table.files[0].name;
  busy(true);
  el("status").textContent = "Preparing the analysis…";
  try {
    const input = demo ? await fetch(el("example").href) : table.files[0];
    if (demo && !input.ok) throw Error("Example could not be loaded.");
    const bytes = await input.arrayBuffer();
    worker.postMessage({
      assay: assay.value, task: task.value, bytes,
      name: demo ? "example.tsv" : input.name,
      orientation: demo ? "auto" : el("axis").value
    }, [bytes]);
  } catch (e) {
    el("status").textContent = e.message;
    busy(false);
  }
}

function histogram(bins) {
  el("hist").hidden = bins.length === 0 || Math.max(...bins) === 0;
  if (el("hist").hidden) return;
  const ctx = el("hist").getContext("2d"), peak = Math.max(...bins);
  ctx.clearRect(0, 0, 540, 170);
  ctx.fillStyle = "#254940";
  ctx.font = "16px system-ui";
  ctx.fillText("Research score distribution", 12, 20);
  bins.forEach((n, i) => {
    const h = 90 * n / peak;
    ctx.fillStyle = "#308878";
    ctx.fillRect(16 + i * 51, 135 - h, 44, h);
    ctx.fillStyle = "#183d36";
    if (n) ctx.fillText(String(n), 20 + i * 51, 130 - h);
  });
  ctx.fillRect(12, 135, 518, 1);
  ctx.fillText("0", 12, 158);
  ctx.fillText("1", 518, 158);
}

function show(data) {
  const verb = task.value === "sites" ? "with site weights" : data.files.scores ? "scored" : "encoded";
  el("status").textContent = activeSource + " · " + data.valid + " of " + data.total + " samples " + verb + ".";
  el("coverage").textContent = "Median matched abundance: " + (100 * data.mass).toFixed(1) + "%.";
  const preview = el("preview");
  const head = preview.createTHead().insertRow();
  for (const label of data.files.scores ? ["Sample", "Matched", "Score"] : ["Sample", "Matched"]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  const body = preview.createTBody();
  for (const [id, matched, score] of data.preview) {
    const row = body.insertRow();
    row.insertCell().textContent = id;
    row.insertCell().textContent = (100 * matched).toFixed(1) + "%";
    if (data.files.scores) row.insertCell().textContent = score == null ? "NA" : score.toFixed(6);
  }
  histogram(data.bins);
  for (const [key, text] of Object.entries(data.files)) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], {type: "text/tab-separated-values"}));
    a.download = key + ".tsv";
    a.textContent = titles[key];
    el("downloads").append(a);
  }
  el("help").hidden = true;
  el("outputs").hidden = false;
}

assay.onchange = selectAssay;
task.onchange = describe;
table.onchange = el("axis").onchange = reset;
el("demo").onclick = () => start(true);
el("run").onclick = () => start(false);
worker.onerror = () => {
  el("status").textContent = "Could not start the model. Reload the page to retry.";
  busy(false);
};
worker.onmessage = ({data}) => {
  if (data.stage) {
    el("status").textContent = data.stage;
    return;
  }
  busy(false);
  if (data.error) el("status").textContent = data.error;
  else show(data);
};
selectAssay();
