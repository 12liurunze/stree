# Shared settings, sourced by every script. Override any variable by exporting it before running.
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PKG
export ENV_DIR=${ENV_DIR:-$PKG/env}                     # venv created by setup/install_env.sh
export PYS=${PYS:-$ENV_DIR/bin/python}                  # python that runs the sglang server
export PY=${PY:-$PYS}                                   # python that runs clients / summaries
export RUNTIME=${RUNTIME:-$PKG/runtime}                 # patched sglang 1.0.0 (runtime/sglang), put first on PYTHONPATH
export MODEL_4B=${MODEL_4B:-$PKG/models/Qwen3.5-4B}        # dense target model with built-in MTP head (sanity checks only)
export MODEL_35B=${MODEL_35B:-$PKG/models/Qwen3.5-35B-A3B} # MoE target model with built-in MTP head (main experiments)
export MODEL=${MODEL:-$MODEL_35B}                        # model of the current job (scheduler sets it per phase)
export DATA=${DATA:-$PKG/data/specbench.jsonl}          # SpecBench, 644 prompts, 7 subsets
export RUNS=${RUNS:-$PKG/runs}
export RHEO_EXT_DIR=${RHEO_EXT_DIR:-$PKG/.rheo_ext_build}   # JIT build dir of the CUDA extension (sampling / verification kernels)
export RHEO_MAX_ROWS=${RHEO_MAX_ROWS:-4096}             # draft buffers: rows per rank = running requests x topk
# nvcc for JIT (flashinfer + our extension); must match torch's CUDA major version. setup/install_env.sh writes this.
# "if" rather than "&&": cuda_home.sh does not exist before the first install, and a trailing false
# test makes sourcing this file return non-zero, which aborts any caller that runs under "set -e".
if [ -f "$PKG/setup/cuda_home.sh" ]; then source "$PKG/setup/cuda_home.sh"; fi
