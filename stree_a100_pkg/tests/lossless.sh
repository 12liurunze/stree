#!/bin/bash
# End-to-end lossless check (default model: 4B, TP1; set MODEL=<35B path> TP=4 GPU=0,1,2,3 for the 35B): many short
# (8-token, ignore_eos) continuations of 4 fixed prompts at T=1.0 and 0.6. ref = plain target sampling (no speculation),
# ref_b = a 2nd plain run (shows the run-to-run noise level), then chainrs / rheo / sttree_tok / sttree / sttree_k4.
# tests/lossless_test.py runs chi2 of every run vs ref.
#   GPU=0 bash tests/lossless.sh        -> runs/lossless/{*.json,*.client.out,*.server.log,report.txt}
set -u
# Capture the caller's MODEL first: env.sh exports MODEL=${MODEL:-$MODEL_35B}, so after sourcing it
# MODEL is always set and a ${MODEL:-$MODEL_4B} default below would never apply - this test would
# then silently run the 35B on one GPU with TP=1 instead of the 4B it documents.
MODEL_ARG=${MODEL:-}
source "$(dirname "$0")/../scripts/env.sh"
MODEL=${MODEL_ARG:-$MODEL_4B}; TP=${TP:-1}
OUT=$RUNS/lossless${TAG:-}; mkdir -p "$OUT"; PORT=${PORT:-31900}; GPU=${GPU:-0}
CHAIN="--speculative-algorithm NEXTN --speculative-num-steps 7 --speculative-eagle-topk 1 --speculative-num-draft-tokens 8"
K2="--speculative-algorithm NEXTN --speculative-num-steps 7 --speculative-eagle-topk 2 --speculative-num-draft-tokens 8"
K4="--speculative-algorithm NEXTN --speculative-num-steps 7 --speculative-eagle-topk 4 --speculative-num-draft-tokens 8"
RHEO="--speculative-rheo-m 1 --speculative-rheo-verify traversal"
STT="--speculative-rheo-m 0 --speculative-rheo-verify traversal"
STTT="--speculative-rheo-m 0 --speculative-rheo-verify token"
run() {  # name args
  [ -s "$OUT/$1.json" ] && { echo "skip $1"; return; }
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$RUNTIME env ${3:+HEDGE_L=$3} setsid "$PYS" -m sglang.launch_server \
    --model-path "$MODEL" --trust-remote-code --port $PORT --tp-size $TP ${EXTRA_ARGS:-} --mem-fraction-static 0.88 --max-running-requests 64 \
    --cuda-graph-max-bs-decode 64 --max-total-tokens 40000 --context-length 2048 --disable-radix-cache $2 \
    > "$OUT/$1.server.log" 2>&1 &
  SPID=$!
  for i in $(seq 900); do curl -s -m 2 localhost:$PORT/health >/dev/null && break
    kill -0 $SPID 2>/dev/null || { echo "server died $1"; tail -3 "$OUT/$1.server.log"; return; }; sleep 2; done
  "$PY" -u "$PKG/tests/lossless_client.py" --port $PORT --out "$OUT/$1.json" --temps 1.0,0.6 ${N:+--n $N} > "$OUT/$1.client.out" 2>&1
  tail -9 "$OUT/$1.client.out"
  kill -TERM -- -$SPID 2>/dev/null; sleep 10; kill -KILL -- -$SPID 2>/dev/null; sleep 5
}
echo "== lossless $(date '+%F %T')"
run ref ""
run ref_b ""
run chainrs "$CHAIN --speculative-use-rejection-sampling"
run rheo "$K2 $RHEO"
run sttree_tok "$K2 $STTT" 4
run sttree "$K2 $STT" 4
run sttree_k4 "$K4 $STTT" 4
"$PY" "$PKG/tests/lossless_test.py" "$OUT/ref.json" "$OUT/ref_b.json" "$OUT/chainrs.json" "$OUT/rheo.json" "$OUT/sttree_tok.json" "$OUT/sttree.json" "$OUT/sttree_k4.json" \
  | tee "$OUT/report.txt"
echo "== lossless done $(date '+%F %T')"
