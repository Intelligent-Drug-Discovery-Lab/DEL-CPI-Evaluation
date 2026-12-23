#!/bin/bash
#SBATCH -J cpx_archive_pretrain
#SBATCH -p L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH -o conplex_archive_pretrain_%j.out
#SBATCH -e conplex_archive_pretrain_%j.err

set -euo pipefail
if [[ -n "${CONPLEX_ARCHIVE_ROOT:-}" ]]; then
  ROOT="$CONPLEX_ARCHIVE_ROOT"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
  ROOT="${SLURM_SUBMIT_DIR:?Submit from model_training/ConPLex or set CONPLEX_ARCHIVE_ROOT}"
else
  ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi
PYTHON="${CONPLEX_PYTHON:-/share/home/u25511/wangyan/conplex_env/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Set CONPLEX_PYTHON to a Python >=3.9 interpreter with ConPLex dependencies." >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1

exec "$PYTHON" "$ROOT/scripts/run_archive_training.py" pretrain "$@"
