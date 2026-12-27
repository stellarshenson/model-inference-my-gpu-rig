#!/usr/bin/env bash
# Stage 6 action 6 PRO 5000 card result, Setup B: vLLM NVFP4 multiagent winner.
# Usage: run-vllm-pro5000.sh <ladder|repair>
#   ladder: Start 1 - gates, start, probes, warm-up, proof, full ladder, stop
#   repair: Start 2 - gates, start, probes, warm-up, proof, new-text levels 1 and 8, level-1 128 tokens, stop
set -u

P=/home/lab/workspace/learning/projects/gpu-benchmark
C=$P/<campaign>
R=$C/results/pro5000
PY=$P/.venv/bin/python
COOL_TARGET=50
PORT=8110
KEY=pro5000-vllm-nvfp4
NAME=${1:-}
case "$NAME" in ladder|repair) ;; *) echo "usage: $0 <ladder|repair>" >&2; exit 2 ;; esac
SERVER_PID=
START_UTC=
CLEANED=0
FAIL=0

mkdir -p "$R"
LOG="$P/logs/muse-glimmer-$KEY-$NAME.log"
PROOF="$R/pro5000-vllm-nvfp4-proof-$NAME.txt"
: > "$LOG"
: > "$PROOF"

say() { printf '%s\n' "$*" | tee -a "$LOG"; }
append_proof() { printf '%s\n' "$1" >> "$PROOF"; }

cleanup() {
  [ "$CLEANED" = "1" ] && return
  CLEANED=1
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    say "STOP: SIGTERM pid $SERVER_PID at $(date -u +%FT%TZ)"
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.5; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      say "STOP: still alive after 60 s, SIGKILL"
      kill -KILL "$SERVER_PID" 2>/dev/null || true
      sleep 2
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    say "STOP: server exited at $(date -u +%FT%TZ)"
  fi
  SERVER_PID=
  if ss -ltn 2>/dev/null | grep -qE "[:.]${PORT}[[:space:]]"; then
    say "STOP: WARNING port $PORT still open"
  else
    say "STOP: port $PORT closed"
  fi
  say "HOST_END: $(cat /proc/loadavg)"
  say "GPU_END: $(nvidia-smi -i 2 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader) (mem MiB, temp C, SM MHz)"
  say "HOLDERS_END: $(cd "$P" && src/scripts/gpu_holders.sh)"
  {
    echo "== STOP =="
    echo "STOP $(date -u +%FT%TZ) host=$(cat /proc/loadavg) gpu=$(nvidia-smi -i 2 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader)"
    echo "port $PORT listeners: $(ss -ltn 2>/dev/null | grep -cE "[:.]${PORT}[[:space:]]" || true)"
    echo "holders: $(cd "$P" && src/scripts/gpu_holders.sh)"
  } >> "$PROOF"
}

trap 'rc=$?; cleanup; printf "DRIVER_EXIT rc=%s\n" "$rc" | tee -a "$LOG"' EXIT

MODEL="$P/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4"
DRAFT="$P/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant"
SPEC_CONFIG='{"method":"dflash","model":"'"$DRAFT"'","num_speculative_tokens":15}'
CMD=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
  CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
  "CPATH=$HOME/.cache/pyinc:/usr/local/cuda/include"
  "LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs"
  "PATH=$P/.venv-mistral/bin:/usr/local/cuda/bin:$PATH"
  VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
  VLLM_KV_CACHE_LAYOUT=BLNHC
  "$P/.venv-mistral/bin/vllm" serve "$MODEL"
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer
  --host 127.0.0.1 --port "$PORT"
  --speculative-config "$SPEC_CONFIG"
  --max-num-seqs 32 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8)

# Gates: wait up to 900 s for an idle card, then cool to COOL_TARGET
gate_ok=0
for _ in $(seq 1 180); do
  used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  holders=$(cd "$P" && src/scripts/gpu_holders.sh)
  foreign=$(printf '%s\n' "$holders" | grep -v -E "btop-web|no /dev/dxg holders" || true)
  port_open=$(ss -ltn 2>/dev/null | grep -cE "[:.]${PORT}[[:space:]]" || true)
  if [ "$port_open" = "0" ] && [ "${used:-99999}" -lt 1024 ] 2>/dev/null && [ -z "$foreign" ]; then
    gate_ok=1; break
  fi
  sleep 5
done
if [ "$gate_ok" != "1" ]; then
  say "GATE FAIL: port $PORT open? $port_open; memory.used=$used MiB; foreign holder: $foreign"
  exit 1
fi

t0=$(date +%s)
cooled=0
for _ in $(seq 1 600); do
  t=$(nvidia-smi -i 2 --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d ' ')
  if awk -v t="$t" -v c="$COOL_TARGET" 'BEGIN{exit !(t<=c)}'; then cooled=1; break; fi
  sleep 1
done
say "COOL: target=${COOL_TARGET}C temp=${t}C cooled=$cooled waited=$(( $(date +%s) - t0 ))s"

# Re-check gates after cooling
used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
holders=$(cd "$P" && src/scripts/gpu_holders.sh)
foreign=$(printf '%s\n' "$holders" | grep -v -E "btop-web|no /dev/dxg holders" || true)
port_open=$(ss -ltn 2>/dev/null | grep -cE "[:.]${PORT}[[:space:]]" || true)
say "GATE: port $PORT open? $port_open"
say "GATE: nvidia-smi -i 2 memory.used=$used MiB temp=$(nvidia-smi -i 2 --query-gpu=temperature.gpu --format=csv,noheader)C clocks=$(nvidia-smi -i 2 --query-gpu=clocks.sm --format=csv,noheader)"
say "GATE: holders: $holders"
if [ "$port_open" != "0" ]; then say "GATE FAIL: port $PORT open"; exit 1; fi
if [ "${used:-99999}" -ge 1024 ] 2>/dev/null; then say "GATE FAIL: GPU 2 in use ($used MiB)"; exit 1; fi
if [ -n "$foreign" ]; then say "GATE FAIL: foreign holder: $foreign"; exit 1; fi
if [ "$cooled" != "1" ]; then say "GATE FAIL: GPU not cooled to ${COOL_TARGET}C (temp ${t}C)"; exit 1; fi

START_UTC=$(date -u +%FT%TZ)
say "START $START_UTC host=$(cat /proc/loadavg) key=$KEY name=$NAME seqs=32"
say "ENV: VLLM_KV_CACHE_LAYOUT=BLNHC SPEC_CONFIG=$SPEC_CONFIG"
say "CMD: ${CMD[*]}"
{
  echo "== PRO 5000 $KEY $NAME (Setup B, multiagent tuned launch, card index 2) =="
  echo "START $START_UTC host=$(cat /proc/loadavg)"
  echo "GATE: $(sed -n '/^GATE: port/p;/^GATE: nvidia/p;/^GATE: holders/p;/^COOL:/p' "$LOG" | tr '\n' ';')"
  echo "CMD: ${CMD[*]}"
} >> "$PROOF"
"${CMD[@]}" >> "$LOG" 2>&1 &
SERVER_PID=$!

ready=0
t0=$(date +%s%N)
for _ in $(seq 1 7200); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    say "ERROR: server exited before ready at $(date -u +%FT%TZ)"
    tail -80 "$LOG"
    exit 1
  fi
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || true)
  if [ "$code" = "200" ]; then ready=1; break; fi
  sleep 0.5
done
if [ "$ready" != "1" ]; then say "ERROR: port $PORT did not answer /v1/models within 3600 s"; tail -80 "$LOG"; exit 1; fi
READY_ELAPSED=$(( ($(date +%s%N) - t0) / 1000000 ))
say "READY $(date -u +%FT%TZ) after ${READY_ELAPSED} ms; nvidia-smi -i 2: $(nvidia-smi -i 2 --query-gpu=memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm --format=csv,noheader)"

probe() {
  local label=$1 prompt=$2 expect=$3 out
  say "== $label: $prompt (must answer $expect) =="
  out=$("$PY" "$C/tune-single-http.py" --url "http://127.0.0.1:$PORT" --model muse-glimmer-1.5-30b \
          --prompt "$prompt" --max-tokens 2048 --effort high --raw 2>&1)
  printf '%s\n' "$out" >> "$LOG"
  append_proof "$out"
  local content norm
  content=$(printf '%s\n' "$out" | sed -n "s/^PARSED content='\(.*\)'$/\1/p" | head -1)
  norm=$(printf '%s' "$content" | tr -d "* .\`'\"" | tr -d ' ')
  case "$norm" in
    "$expect"|*"$expect") say "PROBE OK: $label content='$content'" ;;
    *) say "PROBE FAILED: expected answer '$expect', content was '$content'"; exit 1 ;;
  esac
}

warmup() {
  local out
  say "== Warm-up (discarded, 512 tokens) =="
  out=$("$PY" "$C/tune-single-http.py" --url "http://127.0.0.1:$PORT" --model muse-glimmer-1.5-30b \
          --prompt 'Explain briefly how a refrigerator works.' --max-tokens 512 --effort high --ignore-eos 2>&1)
  printf '%s\n' "$out" >> "$LOG"
  append_proof "$out"
}

log_greps() {
  sed -E 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -aE "Resolved architecture|Using max model len|Model loading took|KV cache layout|GPU KV cache size|Graph capturing finished|Available KV cache memory|Worker startup took|Default vLLM sampling|SpecDecoding metrics|Running: [0-9]+ reqs|non-default args" || true
}

run_bench() {
  local tag=$1; shift
  local bench=("$PY" "$P/src/scripts/bench_saturation.py" --base-url "http://127.0.0.1:$PORT" \
    --model muse-glimmer-1.5-30b --reasoning-effort high --timeout 3600 "$@")
  say "== bench_saturation ($tag): ${bench[*]} =="
  say "BENCH_START $(date -u +%FT%TZ) host=$(cat /proc/loadavg)"
  "${bench[@]}" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  say "BENCH_END $(date -u +%FT%TZ) rc=$rc host=$(cat /proc/loadavg)"
  [ "$rc" = "0" ] || FAIL=1
}

probe "Probe 1" "What is 2+2?" "4"
probe "Probe 2" "What is 1234*2?" "2468"

{
  echo "== GET /v1/models =="
  curl -s "http://127.0.0.1:$PORT/v1/models"; echo
  echo "== GET /metrics before measurement (selected) =="
  curl -s "http://127.0.0.1:$PORT/metrics" | grep -E "^vllm:(num_preemptions_total|num_requests_running|num_requests_waiting|spec_decode|kv_cache_usage_perc|prefix_cache)" || true
  echo "== nvidia-smi -i 2 after probes =="
  nvidia-smi -i 2 --query-gpu=name,memory.total,memory.used,memory.free,power.draw,power.limit,temperature.gpu --format=csv
} >> "$PROOF"

warmup

{
  echo "== Key server log lines (ANSI stripped) =="
  log_greps
} >> "$PROOF"

if [ "$NAME" = "ladder" ]; then
  run_bench "ladder-512" --levels 1,2,4,8,16,32 --max-tokens 512 --repeats 3 \
    --csv-out "$R/pro5000-vllm-nvfp4-ladder-512.csv" --md-out "$R/pro5000-vllm-nvfp4-ladder-512.md"
else
  run_bench "newtext-1" --levels 1 --max-tokens 512 --repeats 1 \
    --prompt "$R/prompt-pro5000-vllm-newtext-1.txt" \
    --csv-out "$R/pro5000-vllm-nvfp4-newtext-1.csv" --md-out "$R/pro5000-vllm-nvfp4-newtext-1.md"
  run_bench "newtext-8" --levels 8 --max-tokens 512 --repeats 1 \
    --prompt "$R/prompt-pro5000-vllm-newtext-8.txt" \
    --csv-out "$R/pro5000-vllm-nvfp4-newtext-8.csv" --md-out "$R/pro5000-vllm-nvfp4-newtext-8.md"
  run_bench "level1-128" --levels 1 --max-tokens 128 --repeats 3 \
    --csv-out "$R/pro5000-vllm-nvfp4-level1-128.csv" --md-out "$R/pro5000-vllm-nvfp4-level1-128.md"
fi

{
  echo "== GET /v1/models after measurement =="
  curl -s "http://127.0.0.1:$PORT/v1/models"; echo
  echo "== GET /metrics after measurement (selected) =="
  curl -s "http://127.0.0.1:$PORT/metrics" | grep -E "^vllm:(num_preemptions_total|num_requests_running|num_requests_waiting|spec_decode|kv_cache_usage_perc|prefix_cache)" || true
  echo "== nvidia-smi -i 2 after measurement =="
  nvidia-smi -i 2 --query-gpu=name,memory.total,memory.used,memory.free,power.draw,power.limit,temperature.gpu --format=csv
  echo "== Key server log lines (ANSI stripped) =="
  log_greps
} >> "$PROOF"

cleanup
exit "$FAIL"
