#!/bin/bash
#SBATCH --job-name=km-prepare
#SBATCH --qos=general
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.log
# Find each knee's three scans, line them up, and cache them with masks and grades.
# First a trial on 20 knees per split:  sbatch --export=ALL,TRIAL=1 cluster/mantis/4_prepare.slurm
# Then the full run:                    sbatch cluster/mantis/4_prepare.slurm
# Another settings file, e.g. for smaller GPUs:  sbatch --export=ALL,CONFIG=$HOME/knee-moaks-ai/configs/small_gpu.yaml ...
set -eo pipefail
source "${KM_CODE:-$HOME/knee-moaks-ai}/cluster/mantis/env.sh"
conda activate "$KM_ENV"

if [ -n "${TRIAL:-}" ]; then
  OUT=$KM_ROOT/work_trial; EXTRA="--limit 20"
else
  OUT=$KM_WORK; EXTRA=""
fi
kneemoaks-ai prepare --reasonknee "$KM_RK" --oai "$KM_OAI" --masks "$KM_MASKS" \
    --out "$OUT" --config "${CONFIG:-$KM_CODE/configs/default.yaml}" --workers "$SLURM_CPUS_PER_TASK" $EXTRA
# a reference view of the first prepared knee, to check the scans line up with the regions
kneemoaks-ai show --work "$OUT" --study 0 --out "$OUT/check_first_knee"
