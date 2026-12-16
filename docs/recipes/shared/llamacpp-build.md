---
name: llamacpp-build
description: "Use when building or rebuilding llama.cpp from source with CUDA on this WSL2 host, which has no system CUDA toolkit, gcc or binutils, so one binary runs on Ada and Blackwell sm_120 cards; every llama.cpp and llama-server recipe uses this build and its conda env."
---

# llama.cpp CUDA build (shared)

The reproducible llama.cpp source build with CUDA for this workstation (RTX 5000 Ada sm_89 plus RTX PRO 4000/6000 Blackwell sm_120) on a WSL2 host that has no system CUDA toolkit, no system gcc and no binutils. Every llama.cpp recipe uses it: [Qwen2.5-0.5B-Instruct](../models/qwen25-05b-instruct.md), [Qwen2.5-7B-Instruct](../models/qwen25-7b-instruct.md), [Qwen2.5-72B-Instruct](../models/qwen25-72b-instruct.md), [Qwen3-30B-A3B](../models/qwen3-30b-a3b.md), [gpt-oss-120b](../models/gpt-oss-120b.md), [Mistral-Large-Instruct-2407](../models/mistral-large-instruct-2407.md) and [DeepSeek V4.1 Flash-1017](../models/deepseek-v41-flash-1017.md), and the copy-work case in [Speculative decoding](speculative-decoding.md).

## Use when

- **Building or rebuilding llama.cpp on this host** - the whole toolchain comes from pip wheels and one conda env; the resulting binaries run without any environment setup because the RPATH is baked in
- **The host has no system CUDA, gcc or binutils** - a WSL2 container is rebuilt periodically and loses packages installed outside `~/.cache`
- **Both Ada and Blackwell must run from one binary** - compile native SASS for Ada (`89-real`) plus SASS and PTX for sm_120 (`120`)
- **llama.cpp needs a compiler only at build time** - vLLM needs the run-time env in [Toolchain env](toolchain-env.md); llama.cpp does not

Verified working: build from master `4fc4ec5`, all three GPUs enumerate, decode ordering Q4_K_M > Q8_0 > F16 confirmed on Ada and Blackwell, build time about 7 minutes at `-j 60` with `GGML_CUDA_FA_ALL_QUANTS=ON`.

## Steps

Three routes look obvious and each fails on this host:

- **apt CUDA** - Ubuntu's packaged toolkit lags (CUDA 12.x) and cannot emit sm_120; NVIDIA's repo install mutates the system
- **conda `cuda-nvcc` alone** - conda-forge splits the toolkit across `targets/x86_64-linux/`; CMake's `FindCUDAToolkit` derives the root from the nvcc path and never finds `cuda_runtime.h` (`CUDAToolkit_ROOT` is ignored once `CMAKE_CUDA_COMPILER` is set)
- **pip NVIDIA wheels alone** - unified layout that `FindCUDAToolkit` accepts, but wheels ship only runtime artefacts: no unversioned `.so` dev symlinks, no `lib64`, no `stubs/libcuda.so`, and no host compiler

The recipe combines both: pip wheels provide nvcc + headers + libs (three small symlink fixes), conda provides gcc 13 + binutils (activation scripts wire CC/CXX/AR/RANLIB automatically).

### CUDA 13 toolkit from pip wheels

```bash
uv venv ~/venvs/cuda13 --python 3.12
uv pip install --python ~/venvs/cuda13/bin/python \
    nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cublas nvidia-cuda-crt nvidia-cuda-cccl

CU13=~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
```

The CUDA 13 wheels are the **unsuffixed** names (`nvidia-cuda-nvcc`, not `nvidia-cuda-nvcc-cu13`); the `-cu13`-suffixed names do not exist and pip will try to build a broken stub sdist.

Patch the three gaps that distinguish a wheel tree from a real `CUDA_HOME`:

```bash
# 1. unversioned .so dev symlinks (wheels ship only libfoo.so.13)
(cd $CU13/lib && for f in lib*.so.*; do base=${f%%.so.*}.so; [ -e $base ] || ln -s $f $base; done)

# 2. lib64 -> lib (FindCUDAToolkit searches lib64 on x86_64)
ln -sfn lib $CU13/lib64

# 3. driver stub (CUDA::cuda_driver target; WSL keeps libcuda in the system lib dir)
mkdir -p $CU13/lib/stubs
ln -sfn /usr/lib/x86_64-linux-gnu/libcuda.so $CU13/lib/stubs/libcuda.so
```

### Host compiler from conda

```bash
conda create -y -n cudabuild -c conda-forge gcc=13 gxx=13
```

gcc 13 is the sweet spot: new enough for llama.cpp's C++17, old enough for nvcc 13.x host-compiler checks (conda's default gcc 15 is rejected). `conda run -n cudabuild` exports CC/CXX but **not** AR/RANLIB/NM/OBJDUMP/STRIP, and this host has no `/usr/bin/ar`, so pass every binutils path explicitly (see below). Without them, static-library archiving fails at about 4% with "Error running link command: no such file or directory".

### Configure and build

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp
CU13=~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13

CE=~/.conda/envs/cudabuild
LFLAGS="-L$CU13/lib -Wl,-rpath-link,$CU13/lib -Wl,-rpath,$CU13/lib"

conda run -n cudabuild bash -c "cmake -S llama.cpp -B llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES='89-real;120' \
  -DCMAKE_CUDA_COMPILER=$CU13/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=$CE/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_C_COMPILER=$CE/bin/x86_64-conda-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=$CE/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_AR=$CE/bin/x86_64-conda-linux-gnu-ar \
  -DCMAKE_RANLIB=$CE/bin/x86_64-conda-linux-gnu-ranlib \
  -DCMAKE_NM=$CE/bin/x86_64-conda-linux-gnu-nm \
  -DCMAKE_OBJDUMP=$CE/bin/x86_64-conda-linux-gnu-objdump \
  -DCMAKE_STRIP=$CE/bin/x86_64-conda-linux-gnu-strip \
  -DCMAKE_BUILD_RPATH=$CU13/lib \
  -DCMAKE_EXE_LINKER_FLAGS='$LFLAGS' \
  -DCMAKE_SHARED_LINKER_FLAGS='$LFLAGS' \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_CURL=OFF \
  && cmake --build llama.cpp/build --config Release -j 60"
```

Flag rationale:

- `CMAKE_CUDA_ARCHITECTURES='89-real;120'` - native SASS for Ada (`89-real`) plus SASS **and** PTX for sm_120 (`120` without `-real` keeps `compute_120` PTX for forward compatibility); the preinstalled build was `120`-only, so Ada fell back to PTX JIT or failed
- `CMAKE_AR` / `CMAKE_RANLIB` / `CMAKE_NM` / `CMAKE_OBJDUMP` / `CMAKE_STRIP` - `conda run` does not export these, and the host carries no system binutils; omitting them stops the build at about 4% on the first static archive
- `CMAKE_BUILD_RPATH=$CU13/lib` - bakes the wheel lib dir into the binaries so they run without `LD_LIBRARY_PATH` (the preinstalled `llama-server` failed with `libcublas.so.13: cannot open shared object file`); it sets the runtime path only, not the link-time search path
- `-Wl,-rpath-link,$CU13/lib` - required, and `-L` and `-Wl,-rpath` are both insufficient substitutes; linking `llama-server` must resolve `libcublas.so.13` as an indirect dependency of `libggml-cuda.so`, and GNU ld consults `-rpath` for indirect dependencies only for a native linker; `x86_64-conda-linux-gnu-ld` is a cross linker built without `--with-sysroot`, so it consults `-rpath-link` alone; without it the build reaches 100% and then fails the final link with `undefined reference to cublasGemmEx@libcublas.so.13`
- `GGML_CUDA_FA_ALL_QUANTS=ON` - flash-attention kernels for all KV-cache quant combos (for example `q8_0`/`q4_0` KV), needed for long-context serving with quantized KV; costs about 2x compile time, worth it once
- `CMAKE_CUDA_HOST_COMPILER=\$GXX` - `$GXX` is set by the conda activation script to the env's g++ 13
- `LLAMA_CURL=OFF` - avoids a libcurl dev dependency; models are downloaded with `hf download` instead of `-hf` auto-pull
- no `--target` list - the default target builds every tool llama.cpp ships (`llama-server`, `llama-cli`, `llama-bench`, `llama-batched-bench`, `llama-quantize`, `llama-embedding`, `llama-perplexity`, `llama-imatrix`, `llama-gguf-split`, `llama-tokenize`, ...); pass `--target <names>` to restrict if build time matters (the six-tool subset builds a few minutes faster)

### Batched and parallel llama-server

Verified: 4 concurrent OpenAI-style chat requests served correctly with the invocation below (health endpoint ok, all completions returned).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server \
  -m model.gguf -ngl 99 -fa 1 \
  --parallel 8 --ctx-size 32768 \
  --host 0.0.0.0 --port 8080
```

- `--parallel N` - N decode slots share the context (`--ctx-size` is divided across slots); continuous batching is on by default in current builds
- `-ngl 99` - full GPU offload
- add `--cache-type-k q8_0 --cache-type-v q8_0` to halve KV memory at negligible quality cost (needs the FA_ALL_QUANTS build)

Parallel decode scaling measured with `llama-batched-bench` (Qwen2.5-7B Q4_K_M, PRO 6000, pp512/tg128): aggregate decode 224 tok/s at B1 → 555 at B4 → 2,075 at B16 → 3,317 at B32 (14.8x). Scaling is stepped - a batched-kernel switch at B16 triples throughput, and Q4 has a local dip at exactly B8 (627 vs Q8_0's 790); if serving about 8 concurrent streams, either use Q8_0 or size slots to 16.

## Verify

```bash
B=llama.cpp/build/bin
$B/llama-cli --list-devices
# CUDA0: NVIDIA RTX 5000 Ada Generation ...
# CUDA1: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition ...
# CUDA2: NVIDIA RTX PRO 4000 Blackwell ...

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> $B/llama-bench \
  -m qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -fa 1
```

Measured on this box (Qwen2.5-0.5B, `-fa 1`): RTX 5000 Ada decode tg128 - Q4_K_M 242 tok/s, Q8_0 228, F16 146 (quant ordering realized); prefill pp512 inverts - F16 31.0k, Q8_0 29.7k, Q4_K_M 22.4k (compute-bound prefill prefers fp16). Pick quant by regime: interactive decode → Q4_K_M/Q8_0; bulk prefill/embedding → higher precision.

PRO 6000, same harness (E12-H34): 7B decode tg128 - Q4_K_M 212.8 > Q8_0 163.8 > F16 93.6 tok/s (Q4 = 2.27x fp16); 0.5B - Q4 688 ≈ Q8 685 > F16 625 (+10%, launch-bound on the big card); prefill pp512 - 0.5B F16 66.0k > Q8 58.2k > Q4 54.6k; 7B Q8 12.8k ≈ Q4 11.9k ≈ F16 11.2k.

GPU selection caveat: llama.cpp enumerates CUDA devices **fastest-first**, not PCI order - always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`.

Environment fingerprint:

- llama.cpp master `4fc4ec5` (2026-07-01), CUDA wheels 13.3 (nvcc `13.3.r13.3/compiler.38244171_0`), conda-forge gcc 13.4, cmake 4.3.4, WSL2 kernel 6.18, driver-side libcuda from `/usr/lib/x86_64-linux-gnu`

The `--list-devices` output and the Ada decode numbers above are from the build-time rig. The RTX 5000 Ada was replaced by the RTX PRO 5000 72GB on 2026-10-16; the Ada rows remain the sm_89 verification of the `89-real` half of the build.

## Traps

- **apt CUDA cannot emit sm_120** - Ubuntu's packaged toolkit lags at CUDA 12.x; NVIDIA's repo install mutates the system, so keep the toolchain in user space
- **conda `cuda-nvcc` alone does not configure** - CMake's `FindCUDAToolkit` never finds `cuda_runtime.h` from the split conda layout, and `CUDAToolkit_ROOT` is ignored once `CMAKE_CUDA_COMPILER` is set
- **pip wheels alone cannot link** - no unversioned `.so` symlinks, no `lib64`, no `stubs/libcuda.so` and no host compiler; apply the three symlink fixes
- **`-cu13`-suffixed wheel names do not exist** - install the unsuffixed `nvidia-cuda-*` names, or pip tries to build a broken stub sdist
- **A missing binutils path stops the build at about 4%** - `conda run` exports CC/CXX only; pass `CMAKE_AR`, `CMAKE_RANLIB`, `CMAKE_NM`, `CMAKE_OBJDUMP` and `CMAKE_STRIP` explicitly
- **A build without `-rpath-link` fails at the last step** - all objects compile, then the `llama-server` link fails with `undefined reference to cublasGemmEx@libcublas.so.13`
- **A build without RPATH fails at run time** - the preinstalled `llama-server` failed with `libcublas.so.13: cannot open shared object file`; `CMAKE_BUILD_RPATH` fixes it
- **The preinstalled build is `120`-only** - Ada falls back to PTX JIT or fails; compile `89-real;120` in one binary
- **conda's default gcc 15 is rejected by nvcc 13.x** - pin `gcc=13 gxx=13`
- **The conda env path moved after the rebuild of 2026-10-16** - `conda create -n cudabuild` writes into the first `envs_dirs` entry of `~/.condarc`, `~/.cache/conda/envs`; set `CE=~/.cache/conda/envs/cudabuild` on the current host ([Toolchain env](toolchain-env.md))
- **CUDA device order is fastest-first** - pin `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>` before the launch
- **Q4_K_M dips at batch 8** - B8 627 tok/s against Q8_0's 790; use Q8_0 at about 8 streams or size the slots to 16

## Sources

- Old recipe [r9-llamacpp-build-recipe.md](../../../tmp/workflows/recipes-per-model/before/docs-recipes/r9-llamacpp-build-recipe.md) (absorbed as this file)
- [SOTA design](../../quantized-inference-sota.md): Implementation (Build recipe), Setup (Software)
- my-gpu `SKILL.md`: Recipe - language models (decoders), the Toolchain bullet
- Ledger [quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md): E12-H33 to E12-H36 (`hypothesis-tools show`), E12-H34's PRO 6000 measurements
