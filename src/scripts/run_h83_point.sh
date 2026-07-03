#!/usr/bin/env bash
# Run one llama-bench point for E24-H83 expert CPU-offload sweep on P4.
set -u
NCMOE="$1"
BIN=/home/lab/workspace/test-gpu/vendor/llama.cpp/build/bin
MODEL=/home/lab/workspace/test-gpu/models/gguf/gpt-oss-120b/gpt-oss-120b-mxfp4-00001-of-00003.gguf
OUTJSON=/home/lab/workspace/test-gpu/reports/results/qbench/point_ncmoe_${NCMOE}.json
VRAMFILE=/home/lab/workspace/test-gpu/reports/results/qbench/vram_ncmoe_${NCMOE}.txt

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}

echo "=== E24-H83 point ncmoe=${NCMOE} start $(date -Is) ==="

# VRAM sampler in background (GPU index 0 = P4 under PCI_BUS_ID)
: > "$VRAMFILE"
( while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i 0 >> "$VRAMFILE" 2>/dev/null
    sleep 2
  done ) &
SAMPLER=$!

"$BIN/llama-bench" -m "$MODEL" -ngl 999 -ncmoe "$NCMOE" -p 512 -n 128 -r 3 -o json 2> >(cat >&2) 1> "$OUTJSON"
RC=$?

kill "$SAMPLER" 2>/dev/null
wait "$SAMPLER" 2>/dev/null

PEAK=$(sort -n -t, -k1 "$VRAMFILE" 2>/dev/null | tail -1 | cut -d, -f1 | tr -d ' ')
echo "=== ncmoe=${NCMOE} rc=${RC} peak_vram_mib=${PEAK:-NA} end $(date -Is) ==="
cat "$OUTJSON" 2>/dev/null | grep -E '"n_cpu_moe"|"avg_ts"|"n_gen"|"n_prompt"' || echo "(no json parsed)"
