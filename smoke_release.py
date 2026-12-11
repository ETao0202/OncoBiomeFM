"""Check a standalone research bundle from an arbitrary working directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
from urllib.request import Request,urlopen

import numpy as np
import pandas as pd
from app import Handler,ThreadingHTTPServer

ROOT=Path(__file__).resolve().parent


def main():
    for line in (ROOT/"weights/SHA256SUMS.txt").read_text().splitlines():
        sha,name=line.split()
        if hashlib.sha256((ROOT/"weights"/name).read_bytes()).hexdigest()!=sha:raise ValueError(name)
    with tempfile.TemporaryDirectory() as t:
        t=Path(t)
        for a in ["WGS","16S","ITS"]:
            inp=ROOT/"examples"/(a.lower()+".tsv")
            for cmd in ["score","embed"]:
                subprocess.run([sys.executable,str(ROOT/(cmd+".py")),"--input",str(inp),"--assay",a,"--out",str(t/(cmd+".tsv"))],cwd=t,check=True)
            q=pd.read_csv(t/"score.tsv",sep="\t")
            if a=="ITS":
                assert q.research_score.isna().all() and q.matched_nonzero_taxa.gt(0).all()
            else:
                subprocess.run([sys.executable,str(ROOT/"examples/check_scores.py"),str(t/"score.tsv"),
                                str(ROOT/"examples"/(a.lower()+"_expected.tsv"))],check=True,cwd=t)
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as http:
            th=Thread(target=http.serve_forever,daemon=True);th.start()
            base="http://127.0.0.1:"+str(http.server_port)
            try:
                assert b"OncoBiomeFM" in urlopen(base,timeout=10).read()
                for a in ["16S","WGS"]:
                    body=json.dumps(dict(assay=a,task="tumor-site",table=urlopen(base+"/example/"+a,timeout=10).read().decode())).encode()
                    req=Request(base+"/analyze",data=body,headers={"Content-Type":"application/json"})
                    data=json.load(urlopen(req,timeout=30))
                    assert data["matched"]==2 and data["coverage"].splitlines()[0].count("site_weight_")==6
            finally:
                http.shutdown();th.join()
    print("Passed staged weights, three-assay command-line checks and both tumor-site HTTP outputs.")


if __name__=="__main__":main()
