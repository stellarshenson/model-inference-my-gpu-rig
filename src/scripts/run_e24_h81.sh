#!/bin/bash
# E24-H81 driver: gpt-oss-120b native MXFP4 fully resident on P6 (RTX PRO 6000, 96 GB, PCI idx 1)
# Arm 1: llama-bench tg128/pp512 bs=1, -ngl 99, -r 3, -o json + VRAM sampling.
# Arm 2: llama-server --parallel 8 with q8_0 KV, driven by qbench_llamaserver.py --concurrency 8.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
B=vendor/llama.cpp/build/bin
MODEL=models/gguf/gpt-oss-120b/gpt-oss-120b-mxfp4-00001-of-00003.gguf
PY=python3
URL=http://127.0.0.1:8090

# ---------- Arm 1: llama-bench bs=1 ----------
echo "=== E24-H81 arm1 llama-bench start $(date -Is) ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 10 > logs/E24-H81-vram.log 2>&1 &
SMIPID=$!
$B/llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 3 -o json --progress \
  > reports/results/qbench/e24_h81_bs1.json 2> logs/E24-H81-bench.err
RC1=$?
kill $SMIPID 2>/dev/null
echo "=== arm1 exit $RC1 $(date -Is) ==="

# ---------- Arm 2: llama-server --parallel 8, q8_0 KV ----------
wait_ready() {
  for i in $(seq 1 240); do
    curl -sf $URL/health >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "SERVER FAILED TO START"; return 1
}

echo "=== E24-H81 arm2 llama-server start $(date -Is) ==="
$B/llama-server -m "$MODEL" -ngl 99 -fa on --parallel 8 \
  -ctk q8_0 -ctv q8_0 --ctx-size 16384 --port 8090 \
  > logs/E24-H81-server.log 2>&1 &
SPID=$!
if wait_ready; then
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 10 > logs/E24-H81-vram-p8.log 2>&1 &
  SMIPID2=$!
  $PY src/scripts/qbench_llamaserver.py --label e24_h81_p8 --concurrency 8 --n-requests 64 \
    --url $URL --out reports/results/qbench/e24_h81_p8.json
  RC2=$?
  kill $SMIPID2 2>/dev/null
else
  RC2=99
fi
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null

echo "=== E24-H81 DRIVER DONE arm1=$RC1 arm2=$RC2 $(date -Is) ==="
