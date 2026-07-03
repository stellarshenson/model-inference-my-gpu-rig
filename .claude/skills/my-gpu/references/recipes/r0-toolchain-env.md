# R0 - Toolchain env (bare host, WSL2)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E12/E13/E19 in the [experiments log](../experiments/quantized-inference-experiments.md).

vLLM/FlashInfer and Triton JIT-compile kernels at engine start; llama.cpp needs a compiler only at build time. On a host with no system CUDA/gcc, export this block before any vLLM launch (paths per [`r9-llamacpp-build-recipe.md`](r9-llamacpp-build-recipe.md), which builds the toolkit venv and conda env):

```bash
export CUDA_HOME=~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13   # pip CUDA-13 wheels
export CC=/opt/conda/envs/cudabuild/bin/gcc CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=~/venvs/pyinc          # narrow symlink dir with pyconfig.h - a broad CPATH breaks conda-gcc
export VLLM_WSL2_ENABLE_PIN_MEMORY=1   # WSL2 only; without it NVFP4 fails ("UVA is not available")
```

- **Portability** - a normal Linux box with system CUDA + gcc needs none of this; keep only the pin-memory flag on WSL2
- **First engine init pays ~60 s JIT**, cached thereafter
