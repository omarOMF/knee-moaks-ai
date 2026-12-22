# Running on Mantis (UConn Health)

There are five steps, and each script says at the top how to run it. Before the first step, log in, get the code, and set your lab folder in `env.sh`:

```bash
ssh <CAM user>@mantis.hpc.cam.uchc.edu
git clone -b multi-sequence https://github.com/omarOMF/knee-moaks-ai.git ~/knee-moaks-ai
cd ~/knee-moaks-ai
nano cluster/mantis/env.sh        # first line: KM_ROOT=/labs/<your lab>/kneemoaks
```

| Step | What it does | How to run it |
|---|---|---|
| 1 | Installs Python, the packages and the ImageNet weights | `srun --qos=general --mem=16gb --cpus-per-task=4 --pty bash`, then `bash cluster/mantis/1_setup.sh` |
| 2 | Downloads the 3DReasonKnee grades and masks (about 3 GB) | `sbatch cluster/mantis/2_get_3dreasonknee.slurm` |
| 3 | Downloads the OAI scans of the knees 3DReasonKnee grades, three series per knee | interactive, inside `tmux`, as the top of `3_get_oai.sh` says |
| 4 | Lines up the three scans of each knee and builds the training cache | trial: `sbatch --export=ALL,TRIAL=1 cluster/mantis/4_prepare.slurm`, then full: `sbatch cluster/mantis/4_prepare.slurm` |
| 5 | Trains on one GPU, then evaluates on the test split | trial: `sbatch --export=ALL,TRIAL=1 cluster/mantis/5_train.slurm`, then full: `sbatch cluster/mantis/5_train.slurm` |

`squeue -u $USER` shows your jobs. Each job writes its log as `<job name>-<job id>.log` in the folder you submitted it from.

## What to check after each step

* **Step 2** ends with the list of MOAKS items and how many abnormal cases each has.
* **Step 3** writes `oai_series.csv`, which lists what was selected, and ends with the size of the OAI folder.
* **Step 4 (trial)**: the last lines of the log say how many knees were prepared and which scans each one had. Every knee should have `sag_fs,cor,sag_3d`. If knees have only `sag_3d`, the other two series were not matched to the knee, and the log will help me fix it. `work_trial/check_first_knee/reference.html` shows the first knee with the regions drawn over each scan, and they should sit on the anatomy.
* **Step 5 (trial)**: the log shows the seconds one epoch took on the 20 trial knees. From that we can estimate the full run, which is 30 epochs over all the training knees.
* **Step 5 (full)**: `runs/<run>/eval_test/summary.md` has the results, including the agreement with the OAI readers next to the agreement between two expert readers.

## A small first run

Put `SUBSET=300` in front of the step 3 command to download about 300 knees instead of all of them. Steps 4 and 5 then use only the knees that are there. A later run with a larger number, or without `SUBSET`, adds the rest.

## Notes

* The repository is private, so `git clone` asks for your GitHub username and a personal access token as the password.
* For step 3, the NDA package needs the image03 table with its associated files ticked. Making the package downloads nothing; the script fetches only the archives we need.
* `downloadcmd` asks for your NDA password the first time. If it fails with a keyring error, `pip install keyrings.alt` and run it again.
* By my rough estimate, everything together takes about 1 TB in the lab folder. The downloaded archives in `oai_downloads` are about a third of that and can be deleted once step 4 has finished.
* Every job on Mantis needs `--qos`, and the scripts set it. The GPUs are in the `general` partition. The training job asks for an A100; to use an L40S, add `--gres=gpu:L40S:1` to the `sbatch` command.
* `/scratch` deletes files that have not changed for 90 days, so the data live in the lab folder.

## Pages to show people

`sbatch cluster/mantis/6_examples.slurm <run folder>` makes web pages of every test knee (or a few, with `--export=ALL,N=5`), with the model's read next to the OAI readers' read, sorted by agreement, and zips them as `knee_examples.zip` in the run folder. Copy the zip to your computer, unzip it and open `index.html`.
