#!/bin/bash
# Hardware / software snapshot -> results/env.txt
source "$(dirname "$0")/env.sh"
mkdir -p "$PKG/results"
{
  echo "date: $(date '+%F %T %z')"; echo "host: $(hostname)"; uname -a
  echo "--- nvidia-smi"; nvidia-smi
  echo "--- nvidia-smi topo -m"; nvidia-smi topo -m
  echo "--- gpu clocks / power"; nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm,power.limit --format=csv
  echo "--- CPU"; lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)"
  echo "--- memory"; free -g
  echo "--- CUDA_HOME=$CUDA_HOME"; "$CUDA_HOME/bin/nvcc" --version 2>&1 | tail -2
  echo "--- python"; "$PYS" -V
  "$PYS" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'devices',torch.cuda.device_count(),torch.cuda.get_device_name(0))"
  echo "--- pip freeze"; "$PYS" -m pip freeze
  for M in "$MODEL_4B" "$MODEL_35B"; do echo "--- model $M"; ls -la "$M"; cat "$M/config.json" 2>/dev/null | head -80; done
} > "$PKG/results/env.txt" 2>&1
echo "wrote $PKG/results/env.txt"
