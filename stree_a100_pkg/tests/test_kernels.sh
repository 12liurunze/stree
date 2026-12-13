#!/bin/bash
# Rheo CUDA kernels (pool sampling + token/traversal verification) vs the exact target law, chi2 on the joint law of
# the first two emitted tokens. Each case prints p-values; they should look uniform (no systematic p < 0.01).
#   GPU=0 bash tests/test_kernels.sh
source "$(dirname "$0")/../scripts/env.sh"
cd "$PKG/tests"
export PYTHONPATH=$RUNTIME CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
"$PYS" -c "import sglang.srt.speculative.rheo_utils as R; print('rheo_utils from', R.__file__); R._ext(); print('ext built')" || exit 1
for a in "token all 12 1.0" "traversal all 12 1.0" "token drop_y0 12 0.6" "traversal drop_y0 12 0.6" "traversal all 8 0.6"; do
  echo "-- ref pool: $a"; "$PYS" test_kernel.py $a
  echo "-- fused pool: $a"; "$PYS" test_kernel_fused.py $a
done
echo "== kernel tests done"
