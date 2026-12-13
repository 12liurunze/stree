#!/bin/bash
# Bundles everything that should be sent back: results/ (env, summary, kernel/lossless reports, notes) and runs/
# (scheduler logs, per-job logs, client outputs, conc_*.jsonl incl. generated text, server logs compressed).
source "$(dirname "$0")/env.sh"
cd "$PKG"
T=results_a100_$(hostname)_$(date +%Y%m%d_%H%M).tar.gz
tar czf "$T" --exclude='*.pyc' results runs
ls -la "$T"
