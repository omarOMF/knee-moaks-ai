#!/bin/bash
#SBATCH --job-name=km-prepare
#SBATCH --qos=general
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.log
# Find each knee's three scans, line them up, and cache them with masks and grades.
# First the same knees as the first run:  sbatch --time=12:00:00 --export=ALL,FIRST=1 cluster/mantis/4_prepare.slurm
# Then the full run:                    sbatch cluster/mantis/4_prepare.slurm
# Another settings file, e.g. for smaller GPUs:  sbatch --export=ALL,CONFIG=$HOME/knee-moaks-ai/configs/small_gpu.yaml ...
set -eo pipefail
source "${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}/cluster/mantis/env.sh"
conda activate "$KM_ENV"

if [ -n "${FIRST:-}" ]; then
  OUT=$KM_ROOT/work_full_first; FROM="--from-work $KM_ROOT/work"
else
  OUT=$KM_WORK; FROM="--oai $KM_OAI"
fi
kneemoaks-ai prepare --reasonknee "$KM_RK" $FROM --masks "$KM_MASKS" \
    --out "$OUT" --config "${CONFIG:-$KM_CODE/configs/default.yaml}" --workers "$SLURM_CPUS_PER_TASK"
# a reference view of the first prepared knee, to check the scans line up with the regions
kneemoaks-ai show --work "$OUT" --study 0 --out "$OUT/check_first_knee"
