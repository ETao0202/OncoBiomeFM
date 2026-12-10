#!/bin/bash -l
#SBATCH --account=PCON0721
#SBATCH --partition=nextgen
#SBATCH --job-name=onco_score
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
repo=$PWD
project=${ONCOBIOME_PROJECT:-/fs/scratch/PCON0721/tao0202/OncoBiomeFM_work/OncoBiomeFM}
release=${ONCOBIOME_RELEASE:-$project/results_kris_pandisease_v2/release}

if [[ $# -eq 0 ]]; then
    out="runs/${SLURM_JOB_ID:?}"
    mkdir -p "$out"
    for assay in WGS 16S; do
        name=${assay,,}
        python score.py --release "$release" --assay "$assay" \
            --input "examples/$name.tsv" --out "$out/$name.tsv"
        python examples/check_scores.py "$out/$name.tsv" "examples/${name}_expected.tsv"
    done
    echo "Outputs: $out"
elif [[ $# -eq 1 && $1 == --holdout ]]; then
    export PYTHONPATH="$repo:$repo/training${PYTHONPATH:+:$PYTHONPATH}"
    cd "$project"
    python "$repo/examples/replay_heldout.py"
elif [[ ( $# -eq 3 || $# -eq 4 ) && ( $1 == WGS || $1 == 16S ) ]]; then
    python score.py --release "$release" --assay "$1" --input "$2" --out "$3"
    if [[ $# -eq 4 ]]; then
        python evaluate_labels.py "$3" "$4"
    fi
else
    echo 'Usage: sbatch osc/run.sbatch [--holdout | WGS|16S input.tsv scores.tsv [labels.tsv]]' >&2
    exit 2
fi
