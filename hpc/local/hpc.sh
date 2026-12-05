#!/bin/bash
# Laptop-side control for Insomnia (run in Git Bash from the repo root).
# Needs the shared SSH connection:  ~/.insomnia.sh --login   (password + Duo once, lasts 10 h)
#
#   hpc/local/hpc.sh sync                 cluster checks out the current branch from GitHub (push it first)
#   hpc/local/hpc.sh submit <sbatch args> submit a job from the cluster repo, e.g.
#        hpc/local/hpc.sh submit -J v2-ficus hpc/run.sbatch train_factorized.py -s data/nerf_synthetic/ficus ...
#   hpc/local/hpc.sh status               queued/running jobs + today's finished jobs
#   hpc/local/hpc.sh log <jobid>          last 40 lines of a job's log
#   hpc/local/hpc.sh results <output dir> print metrics.json (v2) or results.json (Kerbl)
#   hpc/local/hpc.sh cancel <jobid>
#   hpc/local/hpc.sh quota                storage used by you and free space in the edu group
#
# Code moves through GitHub, small text results are read in place over SSH. Large files
# (models, image sets) should go through Globus (endpoint "Insomnia-CUIT"), per Columbia policy.
set -euo pipefail
REPO='/insomnia001/depts/edu/users/$USER/gaussian-splat-ieor-2026'   # $USER expands on the cluster
INS=~/.insomnia.sh
cmd=${1:-status}; shift || true

remote() { "$INS" "cd $REPO && $*"; }
q() { printf '%q ' "$@"; }

case "$cmd" in
  sync)
    branch=$(git branch --show-current)
    git fetch -q origin
    if [ "$(git rev-parse HEAD)" != "$(git rev-parse "origin/$branch" 2>/dev/null)" ]; then
      echo "Local $branch differs from origin/$branch: push it first (git push -u origin $branch)." >&2; exit 1
    fi
    remote "git fetch -q origin && git checkout -q $branch && git pull -q --ff-only origin $branch && git log -1 --oneline" ;;
  submit) remote "mkdir -p hpc/logs && sbatch $(q "$@")" ;;
  status) remote "squeue -u \$USER -o '%.10i %.20j %.8T %.10M %.10l %.6D %R'; echo; sacct -X -S today -o jobid,jobname%20,state,elapsed,alloctres%40 | tail -n +1" ;;
  log)    remote "tail -n 40 hpc/logs/*-$1.out" ;;
  results)
    remote "cat $(q "$1")/metrics.json 2>/dev/null || cat $(q "$1")/results.json" ;;
  cancel) remote "scancel $(q "$1") && echo cancelled $1" ;;
  quota)  remote "du -sh /insomnia001/depts/edu/users/\$USER; df -h /insomnia001/depts/edu | tail -1" ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
