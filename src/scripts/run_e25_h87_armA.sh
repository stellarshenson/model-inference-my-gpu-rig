#!/bin/bash
# E25-H87 arm A: llama-server per-stream (p1) ngram-mod vs no-spec, copy vs prose.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
B=vendor/llama.cpp/build/bin
MODEL=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
PY=python3
URL=http://127.0.0.1:8090

wait_ready() {
  for i in $(seq 1 120); do
    curl -sf $URL/health >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "SERVER FAILED TO START"; return 1
}

run_arm() {  # $1=tag  $2...=extra server flags
  local tag=$1; shift
  echo "=== [$tag] launching server: $* ==="
  $B/llama-server -m $MODEL -ngl 99 -fa 1 --parallel 1 --ctx-size 8192 \
    --port 8090 "$@" > logs/E25-H87-server-$tag.log 2>&1 &
  local SPID=$!
  if ! wait_ready; then kill $SPID 2>/dev/null; return 1; fi
  for wl in prose copy; do
    echo "=== [$tag] bench workload=$wl ==="
    $PY src/scripts/qbench_ngram_server.py --label e25_h87_${tag}_${wl} --workload $wl \
      --n-requests 24 --out reports/results/qbench/e25_h87_${tag}_${wl}.json
  done
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  sleep 3
}

run_arm nospec
run_arm ngram --spec-type ngram-mod
echo "=== E25-H87 arm A done ==="
