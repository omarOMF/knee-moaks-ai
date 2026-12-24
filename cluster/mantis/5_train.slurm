#!/bin/bash
#SBATCH --job-name=km-train
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.log
# Train on one A100 (needs about 40 GB of GPU memory, so not an A10), then evaluate on the test split.
# First on the same knees as the first run:  sbatch --time=12:00:00 --mem=64G --export=ALL,FIRST=1 cluster/mantis/5_train.slurm
# Add SOFT=1 (--export=ALL,FIRST=1,SOFT=1) to make the menisci and other soft tissue count more.
# Then the full run:                           sbatch cluster/mantis/5_train.slurm
set -eo pipefail
source "${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
ulimit -n "$(ulimit -Hn)" || true   # as many open files as this node allows
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot use the GPU on this node, so the job stops here instead of training on the CPU.")
print("Training will use:", torch.cuda.get_device_name(0))
PY

if [ -n "${FIRST:-}" ]; then
  WORK=$KM_ROOT/work_full_first; RUN=$KM_RUNS/full_first_$(date +%Y%m%d_%H%M)${SLURM_JOB_ID:+_$SLURM_JOB_ID}
else
  WORK=$KM_WORK; RUN=$KM_RUNS/full_$(date +%Y%m%d_%H%M)${SLURM_JOB_ID:+_$SLURM_JOB_ID}
fi
EXTRA=()
if [ -n "${SOFT:-}" ]; then
  EXTRA+=(--soft-tissue); RUN=${RUN}_soft
  echo "Each meniscus grade counts 4 times and each other soft tissue grade twice."
fi
kneemoaks-ai train --work "$WORK" --out "$RUN" --workers "$SLURM_CPUS_PER_TASK" "${EXTRA[@]}"
kneemoaks-ai evaluate --work "$WORK" --checkpoint "$RUN/best.pt"
echo "Results: $RUN/eval_test/summary.md"
