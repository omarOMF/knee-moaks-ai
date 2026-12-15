#!/bin/bash
# Run once, inside an interactive session:
#   srun --qos=general --mem=16gb --cpus-per-task=4 --pty bash
#   bash cluster/mantis/1_setup.sh
set -eo pipefail
source "$(dirname "$0")/env.sh"

if ! command -v conda >/dev/null; then
  echo "Installing Miniforge (conda) in ~/miniforge3, as the Mantis docs recommend"
  wget -q -O /tmp/Miniforge3.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash /tmp/Miniforge3.sh -b -p "$HOME/miniforge3"
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi

conda create -y -n "$KM_ENV" python=3.11
conda activate "$KM_ENV"
pip install --upgrade pip
pip install torch torchvision          # the default wheels include CUDA
pip install -e "$KM_CODE"
pip install nda-tools huggingface_hub

python - <<'PY'
import torch, timm, SimpleITK, dicom2nifti
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
# fetch the ImageNet weights now, so training does not depend on the network
timm.create_model("resnet34", pretrained=True, features_only=True)
print("ok")
PY
