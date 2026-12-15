# Settings shared by every step. Edit the first line once, then `source cluster/mantis/env.sh`.
export KM_ROOT=/labs/YOUR_LAB/kneemoaks        # data, cache and runs: your lab folder (scratch is purged after 90 days)

export KM_CODE="${KM_CODE:-$HOME/knee-moaks-ai}"   # this repository, on the multi-sequence branch
export KM_ENV=kneemoaks                           # conda environment
export KM_RK=$KM_ROOT/3DReasonKnee/data           # 3DReasonKnee split files and MOAKS grades
export KM_MASKS=$KM_ROOT/3DReasonKnee/masks       # 3DReasonKnee region masks
export KM_OAI=$KM_ROOT/OAI                        # unpacked OAI DICOM series
export KM_WORK=$KM_ROOT/work                      # the training cache
export KM_RUNS=$KM_ROOT/runs                      # checkpoints and results
mkdir -p "$KM_ROOT" "$KM_ROOT/logs"

# conda in batch jobs
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
