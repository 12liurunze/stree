#!/bin/bash
# One server + one concurrency sweep; every SpecBench subset is measured on its own (bench_conc.py).
# Required env: NAME OUTDIR GPUS PORT TEMP     Optional: SPEC RHEO NOSPEC HEDGE_L TP MAXRUN MAXTOK MEMF CONC EXTRA_ARGS MODEL MINF
#   SPEC    = draft shape, e.g. "--speculative-num-steps 7 --speculative-eagle-topk 2 --speculative-num-draft-tokens 8"
#   RHEO    = verification flags: "--speculative-rheo-m 0 --speculative-rheo-verify traversal" (ST-Tree, needs HEDGE_L),
#             "--speculative-rheo-m 1 --speculative-rheo-verify traversal" (RheoSampling), "--speculative-use-rejection-sampling" (ChainRS)
#   NOSPEC  = non-empty: no speculation at all (autoregressive decoding, SPEC/RHEO are ignored)
#   HEDGE_L = trunk length L of ST-Tree (environment variable read by the patched runtime; unset for every other method)
# Writes $OUTDIR/$NAME/{server.log,client.out,conc_<C>_<subset>.jsonl}; prints "<NAME> CONC ..." lines (the scheduler
# checks the CONC_DONE ones).
set -u
source "$(dirname "$0")/env.sh"
OUT=$OUTDIR/$NAME; rm -rf "$OUT"; mkdir -p "$OUT"
CONC=${CONC:-4,16,32,64}
MAXC=$(echo "$CONC" | tr , '\n' | sort -n | tail -1)
MAXRUN=${MAXRUN:-$MAXC}
EXTRA="--mem-fraction-static ${MEMF:-0.88} --max-running-requests $MAXRUN --cuda-graph-max-bs-decode $MAXRUN --max-total-tokens ${MAXTOK:-$((MAXRUN * 1200))}"
if [ -n "${NOSPEC:-}" ]; then ALGO=""; SPEC=""; RHEO=""; else ALGO="--speculative-algorithm NEXTN"; fi
if [ -n "${HEDGE_L:-}" ]; then export HEDGE_L; else unset HEDGE_L; fi
echo "== $NAME T=$TEMP gpus=$GPUS tp=${TP:-1} conc=$CONC nospec='${NOSPEC:-}' spec='${SPEC:-}' verify='${RHEO:-}' HEDGE_L='${HEDGE_L:-}' extra='${EXTRA_ARGS:-}' $EXTRA $(date '+%F %T')"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=$RUNTIME \
setsid "$PYS" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code --port "$PORT" --tp-size "${TP:-1}" \
  $EXTRA --context-length 4096 --disable-radix-cache $ALGO ${SPEC:-} ${RHEO:-} ${EXTRA_ARGS:-} \
  > "$OUT/server.log" 2>&1 &
SPID=$!
for i in $(seq 3600); do
  curl -s -m 2 "localhost:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "server died $NAME"; grep -a -i "error\|out of memory" "$OUT/server.log" | tail -5; exit 1; }
  sleep 2
done
"$PY" -u "$PKG/scripts/bench_conc.py" --port "$PORT" --model "$MODEL" --data "$DATA" --out "$OUT" --conc "$CONC" \
  --temperature "$TEMP" --chat-kwargs '{"enable_thinking": false}' --min-factor "${MINF:-4}" \
  > "$OUT/client.out" 2>&1
grep "^CONC" "$OUT/client.out" | sed "s/^/$NAME /"
grep -a "\[rheo-tp\]\|\[rheo\]" "$OUT/server.log" | tail -3
kill -TERM -- -$SPID 2>/dev/null; sleep 10; kill -KILL -- -$SPID 2>/dev/null
echo "== done $NAME $(date '+%F %T')"
