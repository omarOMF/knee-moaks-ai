# Running the full-detail version on Mantis

This branch reads each scan at its own resolution. It sits next to the first version and uses the same downloads, so steps 1 to 3 (setup, 3DReasonKnee, OAI) don't have to be repeated.

```bash
git clone -b full-detail https://github.com/omarOMF/knee-moaks-ai.git ~/knee-moaks-ai-full
cd ~/knee-moaks-ai-full
```

| Step | First, on the same knees as the first run | Then, on everything |
|---|---|---|
| Prepare | `sbatch --time=12:00:00 --export=ALL,FIRST=1 cluster/mantis/4_prepare.slurm` | `sbatch cluster/mantis/4_prepare.slurm` |
| Train | `sbatch --time=12:00:00 --mem=64G --export=ALL,FIRST=1 cluster/mantis/5_train.slurm` | `sbatch cluster/mantis/5_train.slurm` |

The prepared knees go to `work_full_first` and `work_full`, and the runs to `runs/full_first_*` and `runs/full_*`. Nothing of the first version is changed.

## Notes

* The repository is private, so `git clone` asks for your GitHub username and a personal access token as the password.
* For step 3, the NDA package needs the image03 table with its associated files ticked. Making the package downloads nothing; the script fetches only the archives we need.
* `downloadcmd` asks for your NDA password the first time. If it fails with a keyring error, `pip install keyrings.alt` and run it again.
* By my rough estimate, everything together takes about 1 TB in the lab folder. The downloaded archives in `oai_downloads` are about a third of that and can be deleted once step 4 has finished.
* Every job on Mantis needs `--qos`, and the scripts set it. The GPUs are in the `general` partition. The training job asks for an A100; to use an L40S, add `--gres=gpu:L40S:1` to the `sbatch` command.
* `/scratch` deletes files that have not changed for 90 days, so the data live in the lab folder.

## Pages to show people

`sbatch cluster/mantis/6_examples.slurm <run folder>` makes web pages of every test knee (or a few, with `--export=ALL,N=5`), with the model's read next to the OAI readers' read, sorted by agreement, and zips them as `knee_examples.zip` in the run folder. Copy the zip to your computer, unzip it and open `index.html`.
