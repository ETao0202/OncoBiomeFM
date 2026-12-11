import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from compare_registered import evaluate


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "manifest.tsv"
        self.track = self.root / "track.json"
        self.inputs = {m:self.root/(m+".tsv") for m in ["a","b"]}
        frame = pd.DataFrame({"fold":["f"]*7,"cell":list("aabbccd"),"sample_id":[str(i) for i in range(7)],
                              "linked_group":list("1111223"),"label":[0,1,0,1,0,1,0]})
        frame.to_csv(self.manifest,sep="\t",index=False)
        self.track.write_text(json.dumps(dict(name="synthetic",bootstrap_seed=42,manifest="manifest.tsv",
                                              manifest_sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest())))
        k=frame[["fold","cell","sample_id"]]
        k.assign(score=[0,1,0,1,1,0,0]).to_csv(self.inputs["a"],sep="\t",index=False)
        k.assign(score=.5).iloc[::-1].to_csv(self.inputs["b"],sep="\t",index=False)

    def run_eval(self):
        return evaluate(self.track,self.inputs,"a")

    def test_paired_groups_and_one_class(self):
        out=self.run_eval()
        self.assertEqual(len(out["excluded_cells"]),1)
        result=next(r for r in out["paired"] if r["metric"]=="AUROC")
        self.assertEqual(result["reference_mean"],.5)
        self.assertEqual(result["reference_minus_comparator"],0.)
        self.assertEqual(result["linked_group_95ci"],[-.5,.5])

    def test_altered_manifest(self):
        self.manifest.write_bytes(self.manifest.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"digest"):
            self.run_eval()

    def test_invalid_predictions(self):
        path=self.inputs["b"]
        original=pd.read_csv(path,sep="\t")
        for bad in [original.iloc[:-1],pd.concat([original,original.iloc[:1]]),original.assign(score=np.inf),
                    original.assign(sample_id=original.sample_id+50)]:
            bad.to_csv(path,sep="\t",index=False)
            with self.assertRaises(ValueError):
                self.run_eval()


if __name__=="__main__":
    unittest.main()
