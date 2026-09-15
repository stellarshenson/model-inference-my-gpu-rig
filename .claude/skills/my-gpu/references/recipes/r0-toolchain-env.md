# R0 - Toolchain env (bare host, WSL2)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E12/E13/E19 in the [experiments log](../experiments/quantized-inference-experiments.md).

vLLM/FlashInfer and Triton JIT-compile kernels at engine start; llama.cpp needs a compiler only at build time. Export this block before any vLLM launch (paths per [`r9-llamacpp-build-recipe.md`](r9-llamacpp-build-recipe.md), which builds the conda env). The env sits on the home volume, so it survives a container rebuild that recreates `/opt/conda`:

```bash
export CUDA_HOME=~/.conda/envs/cudabuild      # conda-forge CUDA 13.0, matched to the serving venv's CUDA 13.0 runtime
export CPATH=~/venvs/pyinc:$CUDA_HOME/targets/x86_64-linux/include   # pyconfig.h plus the CUDA headers
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs              # conda has no lib64
export CC=$CUDA_HOME/bin/gcc CXX=$CUDA_HOME/bin/g++
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1   # WSL2 only; without it NVFP4 fails ("UVA is not available")
```

- **Install the env once, pinned to the venv's CUDA runtime** - `conda install -p ~/.conda/envs/cudabuild -c conda-forge "cuda-version=13.0" cuda-nvcc cuda-libraries-dev cuda-driver-dev gcc=13 gxx=13`; take the major.minor from the venv's `nvidia-cuda-runtime` wheel, because CCCL's `cuda_toolkit.h:41` refuses any nvcc whose version differs from `CUDART_VERSION`
- **`CPATH` is not optional and the pyinc directory is not shipped** - build it once against the interpreter that will run vLLM, or Triton fails to find `Python.h`:

  ```bash
  mkdir -p ~/venvs/pyinc
  ln -sfn "$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")"/* ~/venvs/pyinc/
  ```

- **`CPATH` and `LIBRARY_PATH` carry the conda layout** - conda keeps CUDA headers under `targets/x86_64-linux/include` and libraries under `lib/`, while FlashInfer compiles with `-isystem $CUDA_HOME/include` and links with `-L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda -lnvrtc`; the built kernel resolves `libcudart.so.13` and `libnvrtc.so.13` at run time from the copies `libtorch_cuda.so` has already loaded
- **FlashInfer passes `-ccbin $CC` itself** - no `NVCC_PREPEND_FLAGS` is needed, and the host compiler must be the one named in `CC`
- **Do not point `CUDA_HOME` at the venv's `nvidia/cu13` tree** - pip versions the CUDA components independently (nvcc 13.4.46 beside CUDART 13.0 headers), and the tree has no `lib64` and no unversioned `libcudart.so` or `libnvrtc.so`, so the fused-MoE link fails with `cannot find -lcudart` after all 96 objects compile
- **Keep the compiler out of `/opt/conda`** - the rebuild of 2026-09-11 removed gcc installed into conda base, and the next start failed with `nvcc fatal : Failed to preprocess host compiler properties`
- **`CCCL_DISABLE_CTK_COMPATIBILITY_CHECK` is a preprocessor macro** - exporting it as an environment variable has no effect; deliberate version skew needs `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`
- **Portability** - a normal Linux box with system CUDA + gcc needs none of this; keep only the pin-memory flag on WSL2
- **First engine init pays the JIT** - FlashInfer's fused-MoE build (97 steps) adds about 6 min to the first start of an NVFP4 MoE model (Qwen3.8-Flash-Next profiling run 353 s), cached thereafter under `~/.cache/flashinfer`
