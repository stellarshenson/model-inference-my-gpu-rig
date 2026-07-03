#!/bin/bash
# E29-H104: acceptance calibration frontier. no-spec baselines + 32-point grid
# p-min {0,0.5,0.75,0.9} x n-max {4,8,16,24} x sampling {greedy T=0, default T=0.8}
# One server start per point (per-request spec override is compiled out in this build).
set -u
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=/home/lab/workspace/test-gpu/vendor/llama.cpp/build/bin
BIN=vendor/llama.cpp/build/bin/llama-server
TGT=models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
DFT=models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf
PORT=8090
URL=http://127.0.0.1:$PORT
KILLPAT="llama-server -m models/gguf"

start_server() {  # $LOG must be set; extra spec flags passed as args
  nohup setsid $BIN -m $TGT -ngl 99 -c 4096 -np 1 --host 127.0.0.1 --port $PORT "$@" \
    > "$LOG" 2>&1 &
  for i in $(seq 1 60); do
    curl -s $URL/health 2>/dev/null | grep -q '"status":"ok"' && return 0
    sleep 1
  done
  echo "!! SERVER FAILED ($LOG)"
  return 1
}

stop_server() {
  pkill -f "$KILLPAT" 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "$KILLPAT" >/dev/null 2>&1 || break; sleep 0.5; done
  sleep 1
}

echo "=== BASELINES (no-spec) ==="
for T in 0 0.8; do
  LOG=logs/h104/srv_nospec_t${T}.log
  start_server || { stop_server; continue; }
  python3 src/scripts/qbench_spec_grid.py --label E29H104-nospec-t${T} --temperature $T \
    --out reports/results/qbench/e29h104_nospec_t${T}.json
  stop_server
  echo "DONE nospec t${T}"
done

echo "=== GRID ==="
for P in 0 0.5 0.75 0.9; do
  for N in 4 8 16 24; do
    for T in 0 0.8; do
      TAG=p${P}_n${N}_t${T}
      LOG=logs/h104/srv_${TAG}.log
      start_server -md $DFT --spec-type draft-simple --spec-draft-n-max $N --spec-draft-p-min $P -ngld 99 \
        || { stop_server; echo "SKIP $TAG"; continue; }
      python3 src/scripts/qbench_spec_grid.py --label E29H104-${TAG} --temperature $T \
        --out reports/results/qbench/e29h104_${TAG}.json
      # authoritative mean-accepted-length + acceptance from server log (skip warmup line 1)
      python3 - "$LOG" reports/results/qbench/e29h104_${TAG}.json <<'PY'
import sys, re, json
log, out = sys.argv[1], sys.argv[2]
pat = re.compile(r"draft acceptance = ([0-9.]+) \(\s*([0-9]+) accepted /\s*([0-9]+) generated\), mean len =\s*([0-9.]+)")
rows = pat.findall(open(log).read())[1:]  # drop warmup
if rows:
    acc = sum(int(r[1]) for r in rows); gen = sum(int(r[2]) for r in rows)
    mlen = [float(r[3]) for r in rows]
    d = json.load(open(out))
    d["srvlog_accept_rate"] = acc/gen if gen else None
    d["srvlog_mean_len_avg"] = sum(mlen)/len(mlen)
    d["srvlog_accepted_total"] = acc; d["srvlog_drafted_total"] = gen
    d["srvlog_n_requests"] = len(rows)
    json.dump(d, open(out, "w"), indent=2)
    print(f"   srvlog: accept {acc}/{gen}={acc/gen:.3f} mean_len_avg {sum(mlen)/len(mlen):.2f} n={len(rows)}")
PY
      stop_server
      echo "DONE $TAG"
    done
  done
done
echo "=== ALL DONE ==="
