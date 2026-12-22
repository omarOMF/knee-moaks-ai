#!/bin/bash
#SBATCH --job-name=km-examples
#SBATCH --qos=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
# Web pages of every test knee, the model's read next to the OAI readers' read, sorted by agreement, in one zip.
# For only a few knees, submit with --export=ALL,N=5
#   sbatch cluster/mantis/6_examples.slurm /path/to/runs/<run> [/path/to/work folder]
set -eo pipefail
RUN=${1:?give the run folder}
source "${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
OUT=$RUN/knee_examples
kneemoaks-ai examples --checkpoint "$RUN/best.pt" --work "${2:-$KM_WORK}" --out "$OUT" ${N:+--n $N} $([ -n "${N:-}" ] || echo --all) --device cpu
cd "$RUN" && python -m zipfile -c knee_examples.zip knee_examples
ls -lh "$RUN/knee_examples.zip"
