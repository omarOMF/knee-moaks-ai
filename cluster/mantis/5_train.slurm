#!/bin/bash
#SBATCH --job-name=km-train
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.log
# Train on one A100 (the GPUs are in the general partition; for an L40S, submit with --gres=gpu:L40S:1), then evaluate on the test split.
# First a one-epoch trial on the trial cache:  sbatch --export=ALL,TRIAL=1 cluster/mantis/5_train.slurm
# Then the full run:                           sbatch cluster/mantis/5_train.slurm
set -eo pipefail
source "${KM_CODE:-$HOME/knee-moaks-ai}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot use the GPU on this node, so the job stops here instead of training on the CPU.")
print("Training will use:", torch.cuda.get_device_name(0))
PY

if [ -n "${TRIAL:-}" ]; then
  WORK=$KM_ROOT/work_trial; EPOCHS="--epochs 1"; RUN=$KM_RUNS/trial_$(date +%Y%m%d_%H%M)${SLURM_JOB_ID:+_$SLURM_JOB_ID}
else
  WORK=$KM_WORK; EPOCHS=""; RUN=$KM_RUNS/r34_$(date +%Y%m%d_%H%M)${SLURM_JOB_ID:+_$SLURM_JOB_ID}
fi
kneemoaks-ai train --work "$WORK" --out "$RUN" --workers "$SLURM_CPUS_PER_TASK" $EPOCHS
kneemoaks-ai evaluate --work "$WORK" --checkpoint "$RUN/best.pt"
echo "Results: $RUN/eval_test/summary.md"
