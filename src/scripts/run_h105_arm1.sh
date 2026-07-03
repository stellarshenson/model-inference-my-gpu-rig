#!/usr/bin/env bash
# E29-H105 Arm 1: llama-server generic-draft stack. pid-based server lifecycle (no pkill patterns).
set -u
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
B=vendor/llama.cpp/build/bin
TGT=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
DRAFT=models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf
PORT=8090
SRVPID=""

start_srv() {  # $1=visible_devices  $@rest via global SRVFLAGS array
  CUDA_VISIBLE_DEVICES="$1" setsid "$B/llama-server" -m "$TGT" -ngl 99 -fa on \
    --host 127.0.0.1 --port $PORT "${SRVFLAGS[@]}" > "$2" 2>&1 &
  SRVPID=$!
  for i in $(seq 1 40); do
    sleep 2
    curl -s http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && { echo "[ready $SRVPID after ${i}x2s]"; return 0; }
    kill -0 $SRVPID 2>/dev/null || { echo "[server $SRVPID DIED early]"; return 1; }
  done
  echo "[server $SRVPID never became ready]"; return 1
}

stop_srv() {
  [ -n "$SRVPID" ] && kill $SRVPID 2>/dev/null
  for i in $(seq 1 15); do kill -0 $SRVPID 2>/dev/null || break; sleep 1; done
  kill -9 $SRVPID 2>/dev/null; SRVPID=""; sleep 2
}

# ---- Config B: no-spec p8 (single card P6) ----
SRVFLAGS=(--parallel 8 --ctx-size 16384)
if start_srv 1 logs/h105_srvB_nospec_p8.log; then
  python3 src/scripts/qbench_h105.py --label B_nospec_p8_prose --workload prose --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_B_nospec_p8_prose.json
  python3 src/scripts/qbench_h105.py --label B_nospec_p8_copy  --workload copy  --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_B_nospec_p8_copy.json
fi
stop_srv

# ---- Config C: spec p1 prose, isolated draft on P4, gate p=0 n=4 ----
SRVFLAGS=(--parallel 1 --ctx-size 8192 -md "$DRAFT" -ngld 99 -dev CUDA1 -devd CUDA0 --spec-type draft-simple --spec-draft-n-max 4 --spec-draft-p-min 0.0)
if start_srv 0,1 logs/h105_srvC_spec_p1_prose_iso.log; then
  python3 src/scripts/qbench_h105.py --label C_spec_p1_prose_iso --workload prose --concurrency 1 --n-requests 24 --out reports/results/qbench/h105_C_spec_p1_prose_iso.json
fi
stop_srv

# ---- Config D: spec p8 prose, co-resident P6, gate p=0 n=4 ----
SRVFLAGS=(--parallel 8 --ctx-size 16384 -md "$DRAFT" -ngld 99 --spec-type draft-simple --spec-draft-n-max 4 --spec-draft-p-min 0.0)
if start_srv 1 logs/h105_srvD_spec_p8_prose.log; then
  python3 src/scripts/qbench_h105.py --label D_spec_p8_prose --workload prose --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_D_spec_p8_prose.json
fi
stop_srv

# ---- Config E: spec p1 copy, isolated draft on P4, gate p=0 n=16 ----
SRVFLAGS=(--parallel 1 --ctx-size 8192 -md "$DRAFT" -ngld 99 -dev CUDA1 -devd CUDA0 --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.0)
if start_srv 0,1 logs/h105_srvE_spec_p1_copy_iso.log; then
  python3 src/scripts/qbench_h105.py --label E_spec_p1_copy_iso --workload copy --concurrency 1 --n-requests 24 --out reports/results/qbench/h105_E_spec_p1_copy_iso.json
fi
stop_srv

# ---- Config F: spec p8 copy, co-resident P6, gate p=0 n=16 ----
SRVFLAGS=(--parallel 8 --ctx-size 16384 -md "$DRAFT" -ngld 99 --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.0)
if start_srv 1 logs/h105_srvF_spec_p8_copy.log; then
  python3 src/scripts/qbench_h105.py --label F_spec_p8_copy --workload copy --concurrency 8 --n-requests 32 --out reports/results/qbench/h105_F_spec_p8_copy.json
fi
stop_srv

echo "[ARM1 DONE]"
