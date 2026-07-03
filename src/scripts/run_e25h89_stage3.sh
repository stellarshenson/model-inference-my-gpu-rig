#!/usr/bin/env bash
# Stage 3: max-autotune plain + gated arms for E25-H89
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
cd /home/lab/workspace/test-gpu
M=jhu-clsp/mmBERT-base
CH=reports/results/chunks.json
W() { timeout 700 python3 src/scripts/qbench_worker.py --model $M --chunks $CH --batch "$1" --seq 256 --attn "$2" --method "$3" --compile "$4" --out "$5"; echo "EXIT=$? -> $5"; }
A() { timeout 700 python3 src/scripts/qbench_alt.py --model $M --kind encoder --batch "$1" --seq 256 --method "$2" --compile "$3" --out "$4"; echo "EXIT=$? -> $4"; }

echo "### bf16 eager max-autotune (exact E06-H22 config, characterize block) ###"
W 32 eager bf16 max-autotune reports/results/qbench/e25_h89_bf16_eager_maxauto.json

echo "### int8dyn sdpa max-autotune plain ###"
W 32 sdpa ao-int8dyn max-autotune reports/results/qbench/e25_h89_int8dyn_maxauto.json
echo "### int8dyn sdpa max-autotune + TRITON backend ###"
( export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON; W 32 sdpa ao-int8dyn max-autotune reports/results/qbench/e25_h89_int8dyn_maxauto_triton.json )
echo "### int8dyn sdpa max-autotune-no-cudagraphs ###"
W 32 sdpa ao-int8dyn max-autotune-no-cudagraphs reports/results/qbench/e25_h89_int8dyn_maxauto_nocg.json

echo "### mxfp8 max-autotune plain (RECORD ATTACK) ###"
A 32 ao-mxfp8 max-autotune reports/results/qbench/e25_h89_mxfp8_maxauto.json
echo "### mxfp8 max-autotune + TRITON backend ###"
( export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON; A 32 ao-mxfp8 max-autotune reports/results/qbench/e25_h89_mxfp8_maxauto_triton.json )
echo "### mxfp8 max-autotune-no-cudagraphs ###"
A 32 ao-mxfp8 max-autotune-no-cudagraphs reports/results/qbench/e25_h89_mxfp8_maxauto_nocg.json
echo "### mxfp8 max-autotune + autotune_in_subproc=True (task variant) ###"
( export TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC=1; A 32 ao-mxfp8 max-autotune reports/results/qbench/e25_h89_mxfp8_maxauto_subproc.json )
echo "### mxfp8 b64 max-autotune plain (record shape variant) ###"
A 64 ao-mxfp8 max-autotune reports/results/qbench/e25_h89_mxfp8_b64_maxauto.json
echo "### mxfp8 b64 default (b64 baseline) ###"
A 64 ao-mxfp8 default reports/results/qbench/e25_h89_mxfp8_b64_default.json

echo "### STAGE3 DONE ###"
