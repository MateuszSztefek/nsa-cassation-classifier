#!/bin/bash
# End-to-end data pipeline and report table/figure generation on ICM Rysy.
# Keeps the 31 GB raw download, uv cache, and .venv on local NVMe (/scratch)
# to stay well within Lustre (/lu/tetyda) disk and inode quotas.
#
# Usage on rysy.icm.edu.pl (from the repository root):
#   mkdir -p logs
#   sbatch --account=<your grant id> scripts/run_rysy_report.sh
#
# The job uses only the CPU (pandas, pyarrow); the GPU partition is requested as
# in the run that produced the committed results, and could likely be dropped.
#
# Optional overrides:
#   KEEP_PROCESSED=0 sbatch scripts/run_rysy_report.sh   # skip saving 2.2 GB parquet to $PROJECT_DIR/data/
#   KEEP_RAW=1       sbatch scripts/run_rysy_report.sh   # also copy 31 GB raw/ to $PROJECT_DIR/data/
#
#SBATCH --job-name=nsa_report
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
mkdir -p "$WORKSPACE"/{home,tmp,apt_tmp,apt_cache,uv_cache,hf_cache,data} "$PROJECT_DIR/logs"
trap 'rm -rf "$WORKSPACE"' EXIT

APPTAINER_BIN="$(command -v apptainer || command -v singularity || true)"
if [ -z "$APPTAINER_BIN" ]; then
    echo "ERROR: apptainer/singularity not found in PATH." >&2
    exit 1
fi

# Rysy host has glibc 2.17, whereas pyarrow/pandas/numpy in uv.lock require manylinux_2_28+.
# Running inside Debian Bookworm (glibc 2.36) with Python 3.12 + uv uses prebuilt wheels only.
UV_IMAGE="${UV_IMAGE:-docker://ghcr.io/astral-sh/uv:python3.12-bookworm-slim}"
UV_SIF="$WORKSPACE/uv_py312.sif"

echo "[INFO] host=$(hostname) job=${SLURM_JOB_ID:-local} scratch=$BASE_SCRATCH (${avail_gb} GiB free)"
echo "[INFO] project=$PROJECT_DIR data_dir=$WORKSPACE/data"

echo "[0/5] Pulling container $UV_IMAGE to scratch..."
APPTAINER_TMPDIR="$WORKSPACE/apt_tmp" \
APPTAINER_CACHEDIR="$WORKSPACE/apt_cache" \
    "$APPTAINER_BIN" pull "$UV_SIF" "$UV_IMAGE"

if [ -f "$PROJECT_DIR/data/raw/pl-nsa/_meta.json" ]; then
    echo "  Reusing existing raw data from $PROJECT_DIR/data/raw/pl-nsa"
    ln -s "$PROJECT_DIR/data/raw" "$WORKSPACE/data/raw"
fi

run_in_container() {
    APPTAINERENV_HOME="$WORKSPACE/home" \
    APPTAINERENV_TMPDIR="$WORKSPACE/tmp" \
    APPTAINERENV_UV_CACHE_DIR="$WORKSPACE/uv_cache" \
    APPTAINERENV_UV_PROJECT_ENVIRONMENT="$WORKSPACE/venv" \
    APPTAINERENV_UV_LINK_MODE="copy" \
    APPTAINERENV_HF_HOME="$WORKSPACE/hf_cache" \
    APPTAINERENV_DATA_DIR="$WORKSPACE/data" \
    APPTAINERENV_MPLBACKEND="Agg" \
    "$APPTAINER_BIN" exec \
        --containall \
        --bind "$PROJECT_DIR:$PROJECT_DIR" \
        --bind "$WORKSPACE:$WORKSPACE" \
        --pwd "$PROJECT_DIR" \
        "$UV_SIF" "$@"
}

echo "[1/5] Syncing locked Python 3.12 environment on scratch..."
run_in_container uv --version
run_in_container uv sync --locked
run_in_container uv run pytest

echo "[2/5] Downloading JuDDGES/pl-nsa (~31 GB) to $WORKSPACE/data/raw/pl-nsa..."
if [ ! -f "$WORKSPACE/data/raw/pl-nsa/_meta.json" ]; then
    run_in_container uv run nsa-download
fi

echo "[3/5] Running nsa-pairs and nsa-dataset..."
run_in_container uv run nsa-pairs
run_in_container uv run nsa-dataset
run_in_container uv run nsa-dataset --verify

echo "[4/5] Running nsa-report (tables, figures, and docs/data-report.md update)..."
run_in_container uv run nsa-report

if [ "$KEEP_PROCESSED" = "1" ]; then
    echo "[5/5] Copying frozen dataset (~2.2 GB) and pairs.parquet to $PROJECT_DIR/data/..."
    mkdir -p "$PROJECT_DIR/data/processed" "$PROJECT_DIR/data/interim"
    cp -f "$WORKSPACE/data"/processed/nsa-cassation-*.parquet \
        "$WORKSPACE/data"/processed/nsa-cassation-*.json \
        "$PROJECT_DIR/data/processed/"
    cp -f "$WORKSPACE/data/interim/pairs.parquet" "$PROJECT_DIR/data/interim/"
fi

if [ "$KEEP_RAW" = "1" ] && [ ! -L "$WORKSPACE/data/raw" ]; then
    echo "  Copying raw/pl-nsa (~31 GB) to $PROJECT_DIR/data/raw/..."
    mkdir -p "$PROJECT_DIR/data"
    cp -a "$WORKSPACE/data/raw" "$PROJECT_DIR/data/"
fi

echo "[DONE] Updated results/, docs/img/, and docs/data-report.md."
ls -lh "$PROJECT_DIR/results"/report-*.csv "$PROJECT_DIR/docs/img"/*.png
