"""Local Gradio interface for the frozen model."""
import shutil
from pathlib import Path
from tempfile import mkdtemp

import gradio as gr
import matplotlib.pyplot as plt

from inference import run


def analyze(path, assay, orientation):
    if not path:
        raise gr.Error("Choose an abundance table or load a synthetic example.")
    try:
        qc, emb = run(path,assay,orientation=orientation)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    folder=Path(mkdtemp(prefix="oncobiome-results-"))
    a,b=folder/"scores.tsv",folder/"embeddings.tsv"
    qc.to_csv(a,sep="\t",na_rep="NA"); emb.to_csv(b,sep="\t",na_rep="NA")
    fig,ax=plt.subplots(figsize=(5.5,2.6));ax.hist(qc.research_score.dropna(),bins=10,range=(0,1),color="#268575")
    ax.set(xlabel="Research score",ylabel="Specimens");fig.tight_layout();plt.close(fig)
    return str(a),str(b),fig,f"{qc.research_score.notna().sum()}/{len(qc)} scored. Median matched abundance: {qc.matched_abundance_fraction.median():.1%}.",str(folder)


with gr.Blocks(title="OncoBiomeFM",delete_cache=(600,3600)) as app:
    gr.Markdown("# OncoBiomeFM\nScore fecal abundance profiles and export embeddings. For research use.")
    upload=gr.File(label="Abundance table",type="filepath",file_types=[".tsv",".csv",".txt",".tab"])
    assay=gr.Radio(["WGS","16S"],value="WGS",label="Assay")
    axis=gr.Dropdown(["auto","rows","columns"],value="auto",label="Taxa orientation")
    gr.Examples([["examples/wgs.tsv","WGS","auto"],["examples/16s.tsv","16S","auto"]],[upload,assay,axis])
    button=gr.Button("Run analysis",variant="primary")
    message=gr.Textbox(label="Coverage");plot=gr.Plot(label="Research scores")
    scores=gr.File(label="Scores");embeddings=gr.File(label="Embeddings")
    state=gr.State(None,time_to_live=3600,delete_callback=lambda p: shutil.rmtree(p,ignore_errors=True) if p else None)
    button.click(analyze,[upload,assay,axis],[scores,embeddings,plot,message,state])

if __name__=="__main__":
    app.launch()
