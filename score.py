"""Score fecal taxon abundance profiles with the frozen release."""
import argparse
from pathlib import Path
from inference import run, DEFAULT_RELEASE


def score(input_tsv, assay, release=DEFAULT_RELEASE, orientation="auto"):
    return run(input_tsv, assay, release, orientation)[0]


def arguments(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--assay",choices=["WGS","16S"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--release",type=Path,default=DEFAULT_RELEASE)
    axis=p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows",dest="orientation",action="store_const",const="rows")
    axis.add_argument("--taxa-in-columns",dest="orientation",action="store_const",const="columns")
    p.set_defaults(orientation="auto")
    return p.parse_args()


if __name__ == "__main__":
    a=arguments(__doc__)
    score(a.input,a.assay,a.release,a.orientation).to_csv(a.out,sep="\t",na_rep="NA")
