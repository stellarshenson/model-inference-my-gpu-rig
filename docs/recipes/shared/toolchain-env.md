---
name: toolchain-env
description: "Use when vLLM or Triton must compile sm_120 kernels at engine start on this WSL2 host without a system CUDA toolkit or gcc, before any vLLM launch: the conda-forge nvcc, g++ and environment variables that FlashInfer and Triton JIT need, and why llama.cpp does not need them at run time."
---

# Toolchain env (shared)

The environment that lets vLLM and Triton compile sm_120 kernels at engine start on this WSL2 host, which has no system CUDA toolkit and no system gcc. Every vLLM recipe uses it: [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md), [Qwen2.5-0.5B-Instruct](../models/qwen25-05b-instruct.md), [Qwen2.5-7B-Instruct](../models/qwen25-7b-instruct.md), [Qwen2.5-72B-Instruct](../models/qwen25-72b-instruct.md), [Qwen3-8B](../models/qwen3-8b.md), [Qwen3-30B-A3B](../models/qwen3-30b-a3b.md), [gpt-oss-120b](../models/gpt-oss-120b.md), [bge-m3](../models/bge-m3.md) and the blocked EXL3 attempt in [DeepSeek V4.1 Flash-1017](../models/deepseek-v41-flash-1017.md). The llama.cpp build carries its own toolchain; see [llama.cpp CUDA build](llamacpp-build.md).

## Use when

- **Before any vLLM launch on this host** - vLLM's FlashInfer and Triton paths JIT-compile sm_120 kernels at engine start and need nvcc, g++, curand headers and `Python.h` wired through environment variables; a stock environment without nvcc fails at engine init (E13-H37)
- **llama.cpp does not need it at run time** - llama.cpp needs a compiler only at build time; its binaries carry an RPATH (see [llama.cpp CUDA build](llamacpp-build.md))
- **A normal Linux box with system CUDA and gcc needs none of this** - keep only `VLLM_WSL2_ENABLE_PIN_MEMORY=1` on WSL2
- **First engine init pays the JIT once** - FlashInfer's fused-MoE build (97 steps) adds about 6 min to the first start of an NVFP4 MoE model (Qwen3.8-Flash-Next profiling run 353 s), cached thereafter under `~/.cache/flashinfer`; a dense model pays about 60 s, and later inits take 22-24 s (E13-H37)

## Steps

Export this block before any vLLM launch. The env and the pyinc directory sit under `~/.cache`, the only part of the home directory that survived the container rebuild found on 2026-10-16 (`~/.conda/envs/cudabuild` and `~/venvs/pyinc` were lost; `~/.condarc` lists `~/.cache/conda/envs` first):

```bash
export CUDA_HOME=~/.cache/conda/envs/cudabuild  # conda-forge CUDA 13.2, matched to the vLLM 0.31.0 venv's CUDA 13.2 runtime
export CPATH=~/.cache/pyinc:$CUDA_HOME/targets/x86_64-linux/include   # pyconfig.h plus the CUDA headers
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs              # conda has no lib64
export CC=$CUDA_HOME/bin/gcc CXX=$CUDA_HOME/bin/g++
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1   # WSL2 only; without it NVFP4 fails ("UVA is not available")
```

- **Install the env once, pinned to the venv's CUDA runtime** - `conda create -y -p ~/.cache/conda/envs/cudabuild -c conda-forge "cuda-version=13.2" cuda-nvcc cuda-libraries-dev cuda-driver-dev gcc=13 gxx=13` (2026-10-16: nvcc 13.2.86, gcc 13.4.0); take the major.minor from the venv's `nvidia-cuda-runtime` wheel (13.2.75 for vLLM 0.31.0 with torch 2.13.0+cu132; 13.0 for the earlier nightly), because CCCL's `cuda_toolkit.h:41` refuses any nvcc whose version differs from `CUDART_VERSION`
- **`CPATH` is not optional and the pyinc directory is not shipped** - build it once against the interpreter that will run vLLM, or Triton fails to find `Python.h`; the links point into `~/.local/share/uv/python`, so rebuild them if that directory is lost:

  ```bash
  mkdir -p ~/.cache/pyinc
  ln -sfn "$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")"/* ~/.cache/pyinc/
  ```

- **`CPATH` and `LIBRARY_PATH` carry the conda layout** - conda keeps CUDA headers under `targets/x86_64-linux/include` and libraries under `lib/`, while FlashInfer compiles with `-isystem $CUDA_HOME/include` and links with `-L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda -lnvrtc`; the built kernel resolves `libcudart.so.13` and `libnvrtc.so.13` at run time from the copies `libtorch_cuda.so` has already loaded
- **FlashInfer passes `-ccbin $CC` itself** - no `NVCC_PREPEND_FLAGS` is needed, and the host compiler must be the one named in `CC`
- **Keep the compiler out of `/opt/conda`** - the rebuild of 2026-09-11 removed gcc installed into conda base, and the next start failed with `nvcc fatal : Failed to preprocess host compiler properties`; the rebuild found on 2026-10-16 also removed `~/.conda` and `~/venvs`, hence `~/.cache`
- **`CCCL_DISABLE_CTK_COMPATIBILITY_CHECK` is a preprocessor macro** - exporting it as an environment variable has no effect; deliberate version skew needs `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`
- **The software stack the recipes were measured on** - torch 2.12+cu130, transformers 5.0, torchao 0.17 (including `torchao.prototype.mx_formats` for MXFP8/NVFP4), vLLM 0.24 in its own venv with torch 2.11+cu130 (vLLM 0.31.0 with torch 2.13.0+cu132 for the Qwen3.8 launcher), llama.cpp master `4fc4ec5` built from source with CUDA 13.3 ([llama.cpp CUDA build](llamacpp-build.md)), TensorRT 11.1 (pip, cu13), gemlite 0.5.1, bitsandbytes 0.49, sageattention 1.0.6, gptqmodel 7.1.0, exllamav3 0.0.43, ik_llama.cpp from source and SGLang 0.5.14; `HF_HUB_OFFLINE=1` and `reference_compile=False` on ModernBERT

## Verify

A test build that mirrors FlashInfer's compile and link flags passes, and the resulting `.so` needs only `libcudart.so.13` and `libnvrtc.so.13`, both already loaded by `libtorch_cuda.so` (E30-H107). A vLLM engine start then proves the block end to end: E13-H37 reached serving on the PRO 4000 after these fixes, and E30-H107 loaded Qwen3.8-Flash-Next and returned a 28-token completion (`ready`, `finish_reason` stop, 0.68 s).

The first start writes the FlashInfer cache. E13-H37's first init paid about 60 s of JIT and later inits took 22-24 s; the first start of an NVFP4 MoE pays the 97-step fused-MoE build, about 6 min (Qwen3.8-Flash-Next profiling run 353 s).

## Traps

- **Do not point `CUDA_HOME` at the venv's `nvidia/cu13` tree** - pip versions the CUDA components independently (nvcc 13.4.46 beside CUDART 13.0 headers), and the tree has no `lib64` and no unversioned `libcudart.so` or `libnvrtc.so`, so the fused-MoE link fails with `cannot find -lcudart` after all 96 objects compile (E30-H107)
- **Keep `CPATH` narrow** - a broad `CPATH` breaks conda-gcc's glibc; point it at the pyinc symlink directory, not at a system include tree
- **Apply the block in full** - with `CC` unset, Triton JIT dies with `Failed to find C compiler`; with `CUDA_HOME` unset, FlashInfer's ninja build calls `/usr/local/cuda/bin/nvcc` and fails (E30-H107)
- **`VLLM_WSL2_ENABLE_PIN_MEMORY=1` is mandatory for NVFP4** - without it the engine aborts with `UVA is not available` (E19-H59)
- **WSL2 `nvidia-smi` memory is not CUDA free memory** - nvidia-smi read 90,973 MiB used on the PRO 6000 while an allocation probe reached 92.0 GiB and a fresh CUDA probe read 93.9 GiB free after release; usable capacity is about 94 GiB, and the authoritative check is `cudaMemGetInfo` from a fresh process (E30-H106)
- **A 0.02 GiB staging buffer can fail the start** - the staging preflight compares a PyTorch allocation against driver-level free memory, and the caching allocator's reserved pool can drive the driver reading to 0.0 GiB; release cached blocks before the snapshot (E30-H107)
- **The block is not portable by copy** - on a host where `~/.cache/conda/envs/cudabuild` or `~/.cache/pyinc` does not exist, run the install and pyinc steps first; a missing path fails at the first JIT

## Sources

- Old recipe [r0-toolchain-env.md](../../../tmp/workflows/recipes-per-model/before/docs-recipes/r0-toolchain-env.md) (absorbed as this file)
- [SOTA design](../../quantized-inference-sota.md): FAQ "What env wiring does vLLM need on this host?", Setup (Software), Limitations (Bare-host JIT friction), Implementation (Build recipe)
- my-gpu `SKILL.md`: Recipe - language models (decoders), the Toolchain-on-bare-WSL-host bullet
- Ledger [quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md): E12-H33 to E12-H36, E13-H37 to E13-H41, E19-H59 to E19-H61, E19-H72, E30-H106 to E30-H109 (`hypothesis-tools show`)
- Reports: `reports/research/deepseek-v41/` (E31 environment notes, host driver 621.14 in report 12)
