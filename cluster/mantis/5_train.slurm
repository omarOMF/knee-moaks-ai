#!/bin/bash
#SBATCH --job-name=km-train
#SBATCH --partition=gpu
#SBATCH --qos=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.log
# Train on one GPU (Mantis has A100 80 GB and L40S 48 GB; either is enough), then evaluate on the test split.
# First a one-epoch trial on the trial cache:  sbatch --export=ALL,TRIAL=1 cluster/mantis/5_train.slurm
# Then the full run:                           sbatch cluster/mantis/5_train.slurm
set -eo pipefail
source "${KM_CODE:-$HOME/knee-moaks-ai}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -n "${TRIAL:-}" ]; then
  WORK=$KM_ROOT/work_trial; EPOCHS="--epochs 1"; RUN=$KM_RUNS/trial_$(date +%Y%m%d_%H%M)
else
  WORK=$KM_WORK; EPOCHS=""; RUN=$KM_RUNS/r34_$(date +%Y%m%d_%H%M)
fi
kneemoaks-ai train --work "$WORK" --out "$RUN" --workers "$SLURM_CPUS_PER_TASK" $EPOCHS
kneemoaks-ai evaluate --work "$WORK" --checkpoint "$RUN/best.pt"
echo "Results: $RUN/eval_test/summary.md"
