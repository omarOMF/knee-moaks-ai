# Settings shared by every step of the full-detail version. It uses the same downloads as the first version.
export KM_ROOT=/scratch/$USER/kneemoaks        # data, cache and runs (scratch deletes files after 90 days)

export KM_CODE="${KM_CODE_FULL:-$HOME/knee-moaks-ai-full}"   # this repository, on the full-detail branch
export PYTHONPATH=$KM_CODE                        # use this copy of the code, not the first version's
export KM_ENV=kneemoaks                           # conda environment
export KM_RK=$KM_ROOT/3DReasonKnee/data           # 3DReasonKnee split files and MOAKS grades
export KM_MASKS=$KM_ROOT/3DReasonKnee/masks       # 3DReasonKnee region masks
export KM_OAI=$KM_ROOT/OAI                        # unpacked OAI DICOM series
export KM_WORK=$KM_ROOT/work_full                 # the training cache, at full detail
export KM_RUNS=$KM_ROOT/runs                      # checkpoints and results
mkdir -p "$KM_ROOT" "$KM_ROOT/logs"

# conda in batch jobs
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
