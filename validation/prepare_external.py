"""Create evaluation inputs from the published Zenodo tarballs and ENA study reports."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from oncobiome.inference import DEFAULT_RELEASE,run
from oncobiome.profiles import prepare
import json


def get_table(archive, cohort):
    member,= [m for m in archive.getmembers() if m.isfile() and f"cohort{cohort}__" in m.name]
    return archive.extractfile(member).read()


def main(directory):
    def checked(name,expected):
        path=directory/f"{name}.tar.gz"
        if hashlib.md5(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Checksum mismatch for {path.name}")
        return tarfile.open(path)
    schema=json.loads((DEFAULT_RELEASE/"schema.json").read_text())
    with checked("metadata","13d70ee2fa4297a6652ef5f7f8c76878") as metadata, checked("profiles","5f38041c5e5aa776f365881fd606cddb") as profiles:
        for cohort,project in [(3,"PRJEB72525"),(4,"PRJEB72526")]:
            meta=pd.read_csv(io.BytesIO(get_table(metadata,cohort)),sep="\t",dtype=str)
            ena=pd.read_csv(directory/f"{project}.tsv",sep="\t",dtype=str)
            assert set(ena.study_accession)=={project}
            links=[]
            for _,r in meta.iterrows():
                if r["Study condition"] not in {"CRC","Control"}:continue
                hit=ena[ena.sample_alias.map(lambda a:r.Name==a or r.Name.endswith("_"+a))]
                if len(hit)==1:
                    links.append(dict(name=r.Name,label=int(r["Study condition"]=="CRC"),**hit.iloc[0].to_dict()))
            records=pd.DataFrame(links).set_index("name")
            assert records.index.is_unique and records.sample_accession.is_unique
            records.to_csv(directory/f"{project}_ids.tsv",sep="\t")
            path=directory/f"{project}_abundance.tsv"
            path.write_bytes(get_table(profiles,cohort))
            qc,_=run(path,"WGS")
            qc=qc.loc[records.index]
            qc.to_csv(directory/f"{project}_fm.tsv",sep="\t")
            x,_,full=prepare(path,"WGS",schema)
            cols=np.asarray(schema["feature_assay"])==schema["assays"].index("WGS")
            np.save(directory/f"{project}_rf_input.npy",np.log1p(10000*x[full.index.get_indexer(records.index)][:,cols]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);main(p.parse_args().directory)
