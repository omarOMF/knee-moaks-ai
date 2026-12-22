#!/bin/bash
#SBATCH --job-name=km-examples
#SBATCH --qos=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Web pages of 5 test knees, the model's read next to the OAI readers' read, in one zip to copy to your computer.
#   sbatch cluster/mantis/6_examples.slurm /path/to/runs/<run>
set -eo pipefail
RUN=${1:?give the run folder}
source "${KM_CODE:-$HOME/knee-moaks-ai}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
OUT=$RUN/knee_examples
kneemoaks-ai examples --checkpoint "$RUN/best.pt" --work "$KM_WORK" --out "$OUT" --n "${N:-5}" --device cpu
cd "$RUN" && python -m zipfile -c knee_examples.zip knee_examples
ls -lh "$RUN/knee_examples.zip"
