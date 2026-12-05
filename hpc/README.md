# Running experiments on Insomnia (Columbia HPC)

Written by Shuorui(Ray) Li, 2026-12-03. Official docs:
https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145124

## Account facts (checked with `sacctmgr` / `scontrol` on 2026-12-03)
| | |
|---|---|
| Login | `ssh <UNI>@insomnia.rcs.columbia.edu` (Columbia VPN off campus; UNI password, then Duo) |
| Slurm account | `edu`; use partition **`burst`** with QoS **`burst`** (`--partition=burst --qos=burst`). The account's QoS list (checked 2026-12-04): burst, burst_interactive, free, free_interactive, free_short, h012, interactive. Until 2026-12-05 our scripts used partition `short` with the default QoS `free`: jobs waited for hours as `PD (Priority)`. Not every partition accepts every QoS: check a changed request with `sbatch --test-only` first |
| Max walltime | 12 h per job |
| GPUs | at most 2 per user at once. Types: `A6000` (48 GB), `l40`, `l40s`, `h100`; choose with `--gres=gpu:A6000:1` |
| Work dir | `/insomnia001/depts/edu/users/<UNI>`: group storage, **no backups**, the `edu` group is ~97% full |
| Home | `/insomnia001/home/<UNI>`, 50 GB; keep envs and caches out of it |

## Connecting from an agent (verified 2026-12-04)
1. The user opens a new PowerShell tab, runs Git Bash's `bash -lc 'bash ~/.insomnia.sh --login'`, completes
   password + Duo there and leaves the tab open (the shared connection lasts up to 10 h; VPN/network loss
   or laptop sleep ends it). Credentials are never typed into a chat.
2. The agent checks `~/.insomnia.sh --check` **and** a real remote command
   (`~/.insomnia.sh "hostname; squeue -u \$USER"`): "Master running" alone is not enough.
3. The account also runs other projects' jobs: only touch jobs of this project.

## Rules we follow
- **Login node:** only git, `sbatch`, `squeue` and reading files. Builds, downloads of large packages and
  all experiments run in Slurm jobs.
- **Transfers:** code moves through GitHub. Small text results are read over SSH. Large files go through
  Globus (endpoint "Insomnia-CUIT"), not scp/sftp.
- **No sensitive data** on the cluster.

## One-time setup
1. Clone the repo into the work dir, then `sbatch hpc/setup_env.sbatch`.
2. That job creates the conda env at `$WORK/envs/gs` (Python 3.10, PyTorch 2.4.1 + CUDA 12.1). It installs
   the CUDA 12.1 compiler into the env (GPU nodes have no `nvcc`), builds simple-knn /
   diff-gaussian-rasterization / fused-ssim for A6000/L40/H100, and downloads the 8 Blender scenes from the
   same mirror and revision as the Colab baseline.

## Job scripts
| Script | Runs |
|---|---|
| `hpc/env.sh` | Sourced by every job: env on PATH, caches in the work dir |
| `hpc/run.sbatch` | `python <args>` on one GPU, e.g. `train_factorized.py ...` |
| `hpc/kerbl.sbatch` | Kerbl 3DGS: `train.py`, `render.py`, `metrics.py` for one scene |

Logs go to `hpc/logs/<jobname>-<jobid>.out` (git-ignored).

## From the laptop (Git Bash, repo root)
```bash
~/.insomnia.sh --login        # once per session: password + Duo, connection reused for 10 h
hpc/local/hpc.sh sync         # cluster checks out your current branch (push it first)
hpc/local/hpc.sh submit -J v2-ficus hpc/run.sbatch train_factorized.py -s data/nerf_synthetic/ficus -m output/v2_ficus -w -r 2
hpc/local/hpc.sh status
hpc/local/hpc.sh log <jobid>
hpc/local/hpc.sh results output/v2_ficus
~/.insomnia.sh --logout       # close the shared connection
```
`~/.insomnia.sh` and the `insomnia` entry in `~/.ssh/config` are per-laptop; see the top of `hpc/local/hpc.sh`.
