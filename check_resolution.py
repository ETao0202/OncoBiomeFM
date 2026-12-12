"""Swap two species of one genus and compare the frozen public representations."""
import json
from collections import Counter
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd


def main(repo):
    sys.path.insert(0,str(repo))
    from oncobiome.inference import run
    schema=json.loads((repo/"weights/schema.json").read_text())
    names=["WGS|B|Roseburia_inulinivorans","WGS|B|Roseburia_intestinalis","WGS|B|Faecalibacterium_prausnitzii"]
    first,second=[schema["names"].index(n) for n in names[:2]]
    ranks=[schema["groups"][m[first]] for m in schema["maps"]]
    assert all(m[first]==m[second] and m[first]>=0 for m in schema["maps"])
    p=pd.DataFrame([[40,10,50],[10,40,50]],columns=names,index=pd.Index(["A","B"],name="sample_id"))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"profiles.tsv"
        p.to_csv(path,sep="\t")
        scores,emb=run(path,"WGS",repo/"weights")
    def max_diff(prefix):
        a,b=emb.filter(regex=prefix).to_numpy()
        return float(np.max(np.abs(a-b)))
    counts=Counter("|".join(name.split("|")[:2]) for name in schema["names"])
    result={"native_panel_counts":dict(counts),"shared_genera":len(schema["shared"]),
            "lineage_groups":len(schema["groups"]),"same_lineage":ranks,"shared64_max_abs_difference":max_diff("^shared_"),
            "fused128_max_abs_difference":max_diff("^z_"),"synthetic_WGS_scores":scores.research_score.tolist()}
    assert result["shared64_max_abs_difference"] < 1e-6 and result["fused128_max_abs_difference"] > 1e-4
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)
