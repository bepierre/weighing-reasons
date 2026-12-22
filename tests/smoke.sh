#!/bin/bash
# Smoke run: stages 01-04 of the pipeline (run.sh) on 11 concepts with Qwen3-0.6B and canned API answers, in about 11 minutes, so
# that bugs show up before days of GPU time are spent. Outputs stay apart (outputs/*/smoke, outputs/smoke/results,
# settings/qwen.smoke.yaml). From the repository root, with the pinned environment active and a CUDA toolkit on PATH:
#   bash tests/smoke.sh        (on a GPU machine)      or      sbatch tests/smoke.sh   (Slurm; log smoke_<job id>.out here)
# The #SBATCH lines below are generic: cluster users adapt them (e.g. add `#SBATCH -A <account>` or a GPU constraint
# such as `#SBATCH --constraint=<gpu type>`, and the partition name below); any single GPU with 24 GB or more is enough
# for Qwen3-0.6B (about 11 minutes on one RTX 3090, 2026-12-21).
#SBATCH -p gpu
#SBATCH -J smoke
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 48G
#SBATCH -t 01:30:00
#SBATCH -o %x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run.sh ] && [ -f experiments/config.smoke.yaml ] || { echo "tests/smoke.sh: run (or submit) it from the repository root" >&2; exit 1; }
rm -rf outputs/0[1-4]_*/smoke outputs/smoke settings/qwen.smoke.yaml
SMOKE=1 bash run.sh qwen
echo "SMOKE OK"
