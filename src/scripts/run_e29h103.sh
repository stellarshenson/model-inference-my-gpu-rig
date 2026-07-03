#!/usr/bin/env bash
# E29-H103: draft host-thread scheduling lever sweep on P6 (E17-H52 pair, concurrency 1)
set -u
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
BIN=vendor/llama.cpp/build/bin/llama-server
TGT=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
DFT=models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf
COMMON="--model $TGT --model-draft $DFT --gpu-layers 99 --gpu-layers-draft 99 \
  --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75 \
  --parallel 1 --ctx-size 8192 --host 127.0.0.1 --port 8090 -lv 3"

run_arm () {
  local name="$1"; shift
  local extra="$*"
  local slog="logs/e29h103_${name}_server.log"
  echo "===== ARM $name : extra=[$extra] ====="
  pkill -9 -f 'bin/llama-server' 2>/dev/null; sleep 3
  nohup setsid bash -c "exec $BIN $COMMON $extra" > "$slog" 2>&1 < /dev/null &
  disown
  # wait for ready
  local ready=0
  for i in $(seq 1 40); do
    sleep 2
    if grep -q 'listening on' "$slog" 2>/dev/null; then ready=1; break; fi
    grep -qiE 'error|failed|terminate|abort' "$slog" 2>/dev/null && { echo "STARTUP ERROR in $name"; break; }
  done
  if [ "$ready" -ne 1 ]; then echo "ARM $name NOT READY, skipping"; pkill -9 -f 'bin/llama-server'; return; fi
  echo "ARM $name ready, running qbench..."
  python3 src/scripts/qbench_llamaserver.py --url http://127.0.0.1:8090 --label "e29h103_${name}" \
    --n-requests 32 --concurrency 1 --chunks reports/results/chunks.json \
    --out "reports/results/qbench/e29h103_${name}.json"
  pkill -9 -f 'bin/llama-server' 2>/dev/null; sleep 3
  echo "ARM $name done."
}

run_arm baseline ""
run_arm poll   "--spec-draft-poll 1"
run_arm prio   "--spec-draft-prio 2"
run_arm affinity "--spec-draft-threads 8 --spec-draft-cpu-mask FF --cpu-mask FFFFFFFFFFFFFF00"
run_arm combined "--spec-draft-poll 1 --spec-draft-prio 2 --spec-draft-threads 8 --spec-draft-cpu-mask FF --cpu-mask FFFFFFFFFFFFFF00"

echo "ALL ARMS COMPLETE"
