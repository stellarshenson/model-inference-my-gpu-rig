#!/bin/bash
# E26-H93 driver: llama.cpp microbatch geometry sweep on P6 (RTX PRO 6000, 96 GB, PCI idx 1).
# Part A: llama-server geometry sweep -ub {512,1024,2048} x -b {2048,4096} (6 combos, b>=ub),
#         --parallel 32, load via qbench_llamaserver.py at concurrency 32, total-token basis.
# Part B: llama-batched-bench B4/B8/B16 with -ub 2048 for Q4_K_M (q8_0 shards absent -> skipped).
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
B=vendor/llama.cpp/build/bin
MODEL=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
PY=python3
URL=http://127.0.0.1:8090
PORT=8090

wait_ready() {
  for i in $(seq 1 240); do
    curl -sf $URL/health >/dev/null 2>&1 && return 0
    kill -0 $1 2>/dev/null || { echo "SERVER PROCESS DIED"; return 1; }
    sleep 1
  done
  echo "SERVER FAILED TO START"; return 1
}

wait_port_free() {
  for i in $(seq 1 60); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " || return 0
    sleep 1
  done
  echo "PORT $PORT STILL BUSY"; return 1
}

# ---------- Part A: geometry sweep ----------
for UB in 512 1024 2048; do
  for BB in 2048 4096; do
    if [ "$BB" -lt "$UB" ]; then continue; fi
    LABEL=e26_h93_ub${UB}_b${BB}
    echo "=== $LABEL server start $(date -Is) ==="
    $B/llama-server -m "$MODEL" -ngl 99 -fa 1 --parallel 32 \
      -ub $UB -b $BB --ctx-size 65536 --port $PORT \
      > logs/E26-H93-server-${LABEL}.log 2>&1 &
    SPID=$!
    if wait_ready $SPID; then
      $PY src/scripts/qbench_llamaserver.py --label $LABEL --concurrency 32 --n-requests 64 \
        --prompt-words 384 --chunks reports/results/chunks.json --gen-len 128 \
        --url $URL --out reports/results/qbench/${LABEL}.json 2>&1 | tee -a logs/E26-H93-load-${LABEL}.log
    else
      echo "$LABEL: server not ready, skipping load"
    fi
    kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
    wait_port_free || echo "$LABEL: WARNING port not freed"
    echo "=== $LABEL done $(date -Is) ==="
  done
done

# ---------- Part B: batched-bench Q4_K_M, -ub 2048 ----------
echo "=== E26-H93 batched-bench Q4 -ub 2048 start $(date -Is) ==="
$B/llama-batched-bench -m "$MODEL" -c 32768 -b 2048 -ub 2048 \
  -npp 512 -ntg 128 -npl 4,8,16 -fa 1 -ngl 99 \
  > reports/results/llamacpp/e26_h93_q4_ub2048_batched.txt 2> logs/E26-H93-batched-q4.log
echo "=== E26-H93 batched-bench Q4 done rc=$? $(date -Is) ==="

echo "=== E26-H93 DRIVER DONE $(date -Is) ==="
