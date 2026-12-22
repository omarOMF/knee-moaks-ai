#!/bin/bash
# The OAI scans from the NIMH Data Archive: only the three series per knee that 3DReasonKnee grades.
#
# Before this: on nda.nih.gov, make a personal data package from the OAI collection with the image03
# table and its associated files ticked, and note its package ID. Making the package downloads nothing;
# this script then fetches only the archives we need from it.
#
# The download takes hours and asks for your NDA password, so run it interactively inside tmux:
#   tmux new -s oai
#   srun --qos=general --cpus-per-task=4 --mem=8gb --time=3-00:00:00 --pty bash
#   bash cluster/mantis/3_get_oai.sh <package-id> <nda-username>
# Detach with Ctrl-b d; reattach later with `tmux attach -t oai`.
# To start with one visit only (e.g. baseline), put VISITS=00M in front of the command. Running it
# again later without VISITS downloads the rest, and what is already there is skipped.
# For a small first run, put SUBSET=300 in front instead: about 300 knees, split 70/15/15 into train,
# validation and test. Running it later with a larger number, or without it, adds to what is there.
set -eo pipefail
PKG=${1:?give the NDA package ID}
USER_NDA=${2:?give your NDA username}
source "$(dirname "$0")/env.sh"
conda activate "$KM_ENV"

# 1. only the image03 table from the package (one row per OAI series, with its archive address)
FILES=$HOME/NDA/nda-tools/downloadcmd/packages/$PKG/package_file_metadata_$PKG.txt   # the tool's list of the package's files
IMAGE03=$(find "$KM_ROOT/nda_package" -name 'image03*.txt' 2>/dev/null | head -1)
if [ -z "$IMAGE03" ] || [ ! -f "$FILES" ]; then
  downloadcmd -dp "$PKG" -u "$USER_NDA" --file-regex '.*image03\.txt$' -d "$KM_ROOT/nda_package"
  IMAGE03=$(find "$KM_ROOT/nda_package" -name 'image03*.txt' | head -1)
fi
echo "image03: $IMAGE03"
[ -f "$FILES" ] || FILES=$(find "$HOME/NDA" -name "package_file_metadata_$PKG.txt" | head -1)
echo "package file list: $FILES"

# 2. which archives to fetch: fat-sat sagittal, coronal and DESS of each knee in 3DReasonKnee
kneemoaks-ai oai-list --image03 "$IMAGE03" --reasonknee "$KM_RK" --out "$KM_ROOT/oai_series" --package-files "$FILES" ${VISITS:+--visits $VISITS} ${SUBSET:+--subset $SUBSET}
N=$(grep -c '^s3://' "$KM_ROOT/oai_series.txt" || true)
if [ "$N" -eq 0 ]; then
  echo "No addresses were found. Send me what these two commands print:"
  echo "  head -3 $KM_ROOT/oai_series.csv"
  echo "  head -3 $FILES"
  exit 1
fi
echo "$N archives to download (about three per knee)"

# 3. fetch them (if this stops, run the script again: files already downloaded are skipped), then unpack
downloadcmd -dp "$PKG" -u "$USER_NDA" -t "$KM_ROOT/oai_series.txt" -d "$KM_ROOT/oai_downloads" -wt 8
kneemoaks-ai oai-unpack --archives "$KM_ROOT/oai_downloads" --out "$KM_OAI"
du -sh "$KM_OAI"
