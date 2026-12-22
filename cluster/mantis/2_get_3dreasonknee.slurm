#!/bin/bash
#SBATCH --job-name=km-3drk
#SBATCH --qos=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
# The 3DReasonKnee labels and masks from Hugging Face, then a check of the labels.
set -eo pipefail
source "${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}/cluster/mantis/env.sh"
conda activate "$KM_ENV"

python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("rajpurkarlab/3DReasonKnee", repo_type="dataset",
                  local_dir=os.path.join(os.environ["KM_ROOT"], "3DReasonKnee"),
                  allow_patterns=["data/split_files/*", "data/generate_data/*", "data/masks_a*"])
PY

cd "$KM_ROOT/3DReasonKnee/data"
if [ ! -d "$KM_MASKS" ]; then
  cat masks_a* > masks.zip
  mkdir -p "$KM_MASKS" && unzip -q masks.zip -d "$KM_MASKS" && rm masks.zip
fi
kneemoaks-ai inspect --reasonknee "$KM_RK"
