#!/usr/bin/env bash
# E29-H105 verbatim-copy confirmation: clean per-stream numbers + acceptance on the paying template.
set -u
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
B=vendor/llama.cpp/build/bin
TGT=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
DRAFT=models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf
PORT=8090
SRVPID=""
start_srv() {
  CUDA_VISIBLE_DEVICES="$1" setsid "$B/llama-server" -m "$TGT" -ngl 99 -fa on \
    --host 127.0.0.1 --port $PORT "${SRVFLAGS[@]}" > "$2" 2>&1 &
  SRVPID=$!
  for i in $(seq 1 40); do sleep 2
    curl -s http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && { echo "[ready $SRVPID ${i}x2s]"; return 0; }
    kill -0 $SRVPID 2>/dev/null || { echo "[server DIED]"; return 1; }
  done; echo "[never ready]"; return 1
}
stop_srv() { [ -n "$SRVPID" ] && kill $SRVPID 2>/dev/null
  for i in $(seq 1 15); do kill -0 $SRVPID 2>/dev/null || break; sleep 1; done
  kill -9 $SRVPID 2>/dev/null; SRVPID=""; sleep 2; }

# no-spec verbatim baselines p1 + p8 (single card P6)
SRVFLAGS=(--parallel 8 --ctx-size 16384)
if start_srv 1 logs/h105_srvG0_nospec_verb.log; then
  python3 src/scripts/qbench_h105.py --label G0_nospec_p1_verbatim --workload verbatim --concurrency 1 --n-requests 24 --out reports/results/qbench/h105_G0_nospec_p1_verbatim.json
  python3 src/scripts/qbench_h105.py --label G0_nospec_p8_verbatim --workload verbatim --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_G0_nospec_p8_verbatim.json
fi
stop_srv

# spec p1 verbatim, isolated draft P4, n=16 p=0
SRVFLAGS=(--parallel 1 --ctx-size 8192 -md "$DRAFT" -ngld 99 -dev CUDA1 -devd CUDA0 --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.0)
if start_srv 0,1 logs/h105_srvG_spec_p1_verb_n16.log; then
  python3 src/scripts/qbench_h105.py --label G_spec_p1_verbatim_iso_n16 --workload verbatim --concurrency 1 --n-requests 24 --out reports/results/qbench/h105_G_spec_p1_verbatim_iso_n16.json
fi
stop_srv

# spec p1 verbatim, isolated draft P4, n=32 p=0 (does a longer draft grow the verbatim win?)
SRVFLAGS=(--parallel 1 --ctx-size 8192 -md "$DRAFT" -ngld 99 -dev CUDA1 -devd CUDA0 --spec-type draft-simple --spec-draft-n-max 32 --spec-draft-p-min 0.0)
if start_srv 0,1 logs/h105_srvG_spec_p1_verb_n32.log; then
  python3 src/scripts/qbench_h105.py --label G_spec_p1_verbatim_iso_n32 --workload verbatim --concurrency 1 --n-requests 24 --out reports/results/qbench/h105_G_spec_p1_verbatim_iso_n32.json
fi
stop_srv

# spec p8 verbatim, co-resident P6, n=16 p=0
SRVFLAGS=(--parallel 8 --ctx-size 16384 -md "$DRAFT" -ngld 99 --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.0)
if start_srv 1 logs/h105_srvH_spec_p8_verb_n16.log; then
  python3 src/scripts/qbench_h105.py --label H_spec_p8_verbatim_n16 --workload verbatim --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_H_spec_p8_verbatim_n16.json
fi
stop_srv
echo "[VERBATIM DONE]"
