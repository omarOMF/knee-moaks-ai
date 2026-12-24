#!/bin/bash
#SBATCH --job-name=km-eval
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
# Score the test knees with a model that is already trained (5_train.slurm does this itself when it finishes).
#   sbatch cluster/mantis/7_evaluate.slurm /path/to/runs/<run> [/path/to/work folder]
set -eo pipefail
RUN=${1:?give the run folder}
source "${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}/cluster/mantis/env.sh"
conda activate "$KM_ENV"
ulimit -n "$(ulimit -Hn)" || true   # as many open files as this node allows
python -c 'import sys, torch; sys.exit(None if torch.cuda.is_available() else "PyTorch cannot use the GPU on this node.")'
kneemoaks-ai evaluate --work "${2:-$KM_WORK}" --checkpoint "$RUN/best.pt"
echo "Results: $RUN/eval_test/summary.md"
