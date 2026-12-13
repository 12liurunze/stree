#!/bin/bash
# Creates $ENV_DIR (python 3.11 venv) with sglang 1.0.0, builds runtime/ = stock sglang 1.0.0 + patches/sglang-1.0.0_stree.patch,
# and writes setup/cuda_home.sh (CUDA_HOME for JIT compilation).
#   PIP_INDEX_URL / TORCH_FIND_LINKS can point to mirrors. PYTHON311 = python3.11 interpreter to base the venv on.
set -euo pipefail
source "$(dirname "$0")/../scripts/env.sh"
PYTHON311=${PYTHON311:-python3.11}
if [ ! -x "$PYS" ]; then
  $PYTHON311 -m venv "$ENV_DIR"
fi
PIP="$PYS -m pip"
$PIP install -U pip wheel
# sglang 1.0.0 pins torch 2.14.1 (cu130 build on PyPI). If the driver is < 580 (CUDA 13.0), see AGENT.md "环境" for the cu12x route.
$PIP install "sglang==1.0.0" ${TORCH_FIND_LINKS:+-f $TORCH_FIND_LINKS}
$PIP install scipy requests
# nvcc for JIT: pip CUDA 13.0 toolchain (13.5 breaks the CCCL header check used by flashinfer JIT)
TV=$($PYS -c "import torch;print(torch.version.cuda)")
echo "torch CUDA = $TV"
if [[ "$TV" == 13.* ]]; then
  $PIP install "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88"
  CU=$($PYS -c "import nvidia,os;print([os.path.join(p,'cu13') for p in nvidia.__path__ if os.path.exists(os.path.join(p,'cu13','bin','nvcc'))][0])")
  # flashinfer / torch extension linking expects these names
  [ -e "$CU/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CU/lib/libcudart.so" || true
  [ -e "$CU/lib64" ] || ln -s lib "$CU/lib64" || true
  echo "export CUDA_HOME=$CU" > "$PKG/setup/cuda_home.sh"
else
  echo "torch is CUDA $TV: set CUDA_HOME to a local CUDA $TV toolkit (with nvcc) in setup/cuda_home.sh" >&2
  echo "export CUDA_HOME=\${CUDA_HOME:-/usr/local/cuda}" > "$PKG/setup/cuda_home.sh"
fi
# runtime = stock sglang 1.0.0 copy + ST-Tree patch (patch must apply cleanly; otherwise the installed sglang is not 1.0.0)
STOCK=$($PYS -c "import sglang,os;print(os.path.dirname(sglang.__file__))")
VER=$($PYS -c "import importlib.metadata as m;print(m.version('sglang'))")
[ "$VER" = "1.0.0" ] || { echo "sglang version $VER != 1.0.0" >&2; exit 1; }
rm -rf "$RUNTIME"; mkdir -p "$RUNTIME"
cp -r "$STOCK" "$RUNTIME/sglang"
find "$RUNTIME" -name __pycache__ -prune -exec rm -rf {} +
patch -p1 -d "$RUNTIME" --forward --no-backup-if-mismatch < "$PKG/patches/sglang-1.0.0_stree.patch"
# patched runtime must equal the shipped overlay
for f in $(cd "$PKG/overlay" && find sglang -name "*.py"); do
  cmp -s "$PKG/overlay/$f" "$RUNTIME/$f" || { echo "runtime differs from overlay: $f" >&2; exit 1; }
done
echo "runtime ready: $RUNTIME"
source "$PKG/setup/cuda_home.sh"
PYTHONPATH=$RUNTIME $PYS -c "import sglang.srt.speculative.rheo_utils as R; print('rheo_utils (ST-Tree / RheoSampling kernels) from', R.__file__)"
