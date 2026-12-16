#!/bin/bash
# End-to-end data pipeline and report table/figure generation on ICM Rysy.
# Keeps the 31 GB raw download, uv cache, and .venv on local NVMe (/scratch)
# to stay well within Lustre (/lu/tetyda) disk and inode quotas.
#
# Usage on rysy.icm.edu.pl (from the repository root):
#   mkdir -p logs
#   sbatch scripts/run_rysy_report.sh
#
# Optional overrides:
#   KEEP_PROCESSED=0 sbatch scripts/run_rysy_report.sh   # skip saving 2.2 GB parquet to $PROJECT_DIR/data/
#   KEEP_RAW=1       sbatch scripts/run_rysy_report.sh   # also copy 31 GB raw/ to $PROJECT_DIR/data/
#
#SBATCH --job-name=nsa_report
#SBATCH --account=g104-2639
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1,nvme:100
#SBATCH --output=logs/nsa_report_%j.out
#SBATCH --error=logs/nsa_report_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
KEEP_PROCESSED="${KEEP_PROCESSED:-1}"
KEEP_RAW="${KEEP_RAW:-0}"
MIN_SCRATCH_GB="${MIN_SCRATCH_GB:-50}"

resolve_scratch() {
    if [ -n "${HPC_SCRATCH:-}" ] && [ -d "$HPC_SCRATCH" ] && [ -w "$HPC_SCRATCH" ]; then
        echo "$HPC_SCRATCH"
        return 0
    fi
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -d "/scratch/$SLURM_JOB_ID" ] && [ -w "/scratch/$SLURM_JOB_ID" ]; then
        echo "/scratch/$SLURM_JOB_ID"
        return 0
    fi
    for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}"; do
        if [ -n "$cand" ] && [ -d "$cand" ] && [ -w "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    echo "/tmp"
}

BASE_SCRATCH="$(resolve_scratch)"
avail_kb="$(df -Pk "$BASE_SCRATCH" | awk 'NR==2 {print $4}')"
avail_gb=$((avail_kb / 1048576))
if [ "$avail_gb" -lt "$MIN_SCRATCH_GB" ]; then
    echo "ERROR: Not enough free space on $BASE_SCRATCH (${avail_gb} GiB < ${MIN_SCRATCH_GB} GiB)." >&2
    exit 1
fi

WORKSPACE="$BASE_SCRATCH/nsa_report_${SLURM_JOB_ID:-local}_$$"
mkdir -p "$WORKSPACE"/{bin,tmp,uv_cache,uv_python,hf_cache,data} "$PROJECT_DIR/logs"
trap 'rm -rf "$WORKSPACE"' EXIT

export TMPDIR="$WORKSPACE/tmp"
export UV_CACHE_DIR="$WORKSPACE/uv_cache"
export UV_PYTHON_INSTALL_DIR="$WORKSPACE/uv_python"
export UV_PROJECT_ENVIRONMENT="$WORKSPACE/venv"
export HF_HOME="$WORKSPACE/hf_cache"
export DATA_DIR="$WORKSPACE/data"
export MPLBACKEND="Agg"
export PATH="$WORKSPACE/bin:$HOME/.local/bin:$PATH"

echo "[INFO] host=$(hostname) job=${SLURM_JOB_ID:-local} scratch=$BASE_SCRATCH (${avail_gb} GiB free)"
echo "[INFO] project=$PROJECT_DIR data_dir=$DATA_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "[0/5] Installing uv into $WORKSPACE/bin..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORKSPACE/bin" sh
fi
uv --version

cd "$PROJECT_DIR"

echo "[1/5] Syncing locked Python 3.12 environment on scratch..."
uv sync --locked
uv run pytest

echo "[2/5] Downloading JuDDGES/pl-nsa (~31 GB) to $DATA_DIR/raw/pl-nsa..."
if [ -f "$PROJECT_DIR/data/raw/pl-nsa/_meta.json" ]; then
    echo "  Reusing existing raw data from $PROJECT_DIR/data/raw/pl-nsa"
    ln -s "$PROJECT_DIR/data/raw" "$DATA_DIR/raw"
else
    uv run nsa-download
fi

echo "[3/5] Running nsa-pairs and nsa-dataset..."
uv run nsa-pairs
uv run nsa-dataset
uv run nsa-dataset --verify

echo "[4/5] Running nsa-report (tables, figures, and docs/data-report.md update)..."
uv run nsa-report

if [ "$KEEP_PROCESSED" = "1" ]; then
    echo "[5/5] Copying frozen dataset (~2.2 GB) and pairs.parquet to $PROJECT_DIR/data/..."
    mkdir -p "$PROJECT_DIR/data/processed" "$PROJECT_DIR/data/interim"
    cp -f "$DATA_DIR"/processed/nsa-cassation-*.parquet "$DATA_DIR"/processed/nsa-cassation-*.json \
        "$PROJECT_DIR/data/processed/"
    cp -f "$DATA_DIR/interim/pairs.parquet" "$PROJECT_DIR/data/interim/"
fi

if [ "$KEEP_RAW" = "1" ] && [ ! -L "$DATA_DIR/raw" ]; then
    echo "  Copying raw/pl-nsa (~31 GB) to $PROJECT_DIR/data/raw/..."
    mkdir -p "$PROJECT_DIR/data"
    cp -a "$DATA_DIR/raw" "$PROJECT_DIR/data/"
fi

echo "[DONE] Updated results/, docs/img/, and docs/data-report.md."
ls -lh "$PROJECT_DIR/results"/report-*.csv "$PROJECT_DIR/docs/img"/*.png
