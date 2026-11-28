#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GDINO_DIR="${ROOT_DIR}/third_party/GroundingDINO"

mkdir -p "${ROOT_DIR}/third_party" "${ROOT_DIR}/weights"

pip install -U setuptools wheel ninja cython
pip install -r "${ROOT_DIR}/requirements.txt"
pip install --no-cache-dir git+https://github.com/huggingface/transformers.git

if [ ! -d "${GDINO_DIR}" ]; then
    git clone https://github.com/IDEA-Research/GroundingDINO.git "${GDINO_DIR}"
fi

MSDEFORM="${GDINO_DIR}/groundingdino/models/GroundingDINO/csrc/MsDeformAttn/ms_deform_attn_cuda.cu"
if [ -f "${MSDEFORM}" ]; then
    sed -i 's/value.type()/value.scalar_type()/g' "${MSDEFORM}"
    sed -i 's/value.scalar_type().is_cuda()/value.is_cuda()/g' "${MSDEFORM}"
fi

BERTWARPER="${GDINO_DIR}/groundingdino/models/GroundingDINO/bertwarper.py"
if [ -f "${BERTWARPER}" ]; then
    sed -i 's/self.get_head_mask = bert_model.get_head_mask/# self.get_head_mask = bert_model.get_head_mask/g' "${BERTWARPER}"
fi

cd "${GDINO_DIR}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
python setup.py build_ext --inplace
pip install --no-build-isolation --no-deps -e .
cd "${ROOT_DIR}"
echo "Setup completed."
