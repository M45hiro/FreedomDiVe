#!/usr/bin/env bash
# Environment setup script for FreedomDiVe (Heteroscedastic Bayesian Diffusion Fusion).
#
# Usage:
#   bash scripts/setup_env.sh                    # Creates conda env 'freedomdive' (CUDA 12.1)
#   bash scripts/setup_env.sh myenv cu118        # Custom env name and PyTorch CUDA wheel tag
#   bash scripts/setup_env.sh myenv cpu          # CPU-only installation
set -euo pipefail

ENV_NAME="${1:-freedomdive}"
TORCH_TAG="${2:-cu121}"
PYTHON_VER="${PYTHON_VER:-3.10}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "======================================================================"
echo " Setting up FreedomDiVe environment: ${ENV_NAME} (PyTorch: ${TORCH_TAG})"
echo " Repository root: ${REPO_ROOT}"
echo "======================================================================"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        echo "[1/4] Conda environment '${ENV_NAME}' already exists; activating..."
    else
        echo "[1/4] Creating Conda environment '${ENV_NAME}' (Python ${PYTHON_VER})..."
        conda create -y -n "${ENV_NAME}" "python=${PYTHON_VER}"
    fi
    conda activate "${ENV_NAME}"
else
    echo "[1/4] Conda not found; falling back to Python venv at ${REPO_ROOT}/.venv"
    python3 -m venv "${REPO_ROOT}/.venv"
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
fi

echo "[2/4] Installing PyTorch (${TORCH_TAG})..."
if [ "${TORCH_TAG}" = "cpu" ]; then
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
    pip install --upgrade pip
    pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_TAG}"
fi

echo "[3/4] Installing FreedomDiVe dependencies and package in editable mode..."
pip install -r "${REPO_ROOT}/requirements.txt"
pip install -e "${REPO_ROOT}"

echo "[4/4] Verifying installation via unit tests..."
python "${REPO_ROOT}/tests/test_freedomdive.py"

echo ""
echo "Setup complete! Next steps:"
echo "  1. Download the frozen DDPM checkpoint:  python scripts/download_model.py"
echo "  2. Download standard fusion benchmarks:  python scripts/download_datasets.py --dataset all"
echo "  3. Run zero-shot fusion inference:       python scripts/fuse.py --source1 imgA.jpg --source2 imgB.jpg --output fused.png"
