# E28-H101 tier 3: build vLLM Marlin W4A16 (GPTQ kU4B8) as a standalone torch extension for sm_120
import os
import time

ARCH = os.environ.get("E28_ARCH", "12.0a")
os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
CU13 = os.path.expanduser("~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13")
os.environ["CUDA_HOME"] = CU13
os.environ["PATH"] = f"{CU13}/bin:" + os.environ.get("PATH", "")

from torch.utils.cpp_extension import load  # noqa: E402

E28 = "/home/lab/workspace/test-gpu/e28"
EXT = f"{E28}/marlin_ext"
VCSRC = "/home/lab/workspace/test-gpu/vendor/vllm/csrc"
build_dir = f"{E28}/build_tier3"
os.makedirs(build_dir, exist_ok=True)

t0 = time.time()
print(f"[tier3] building marlin for TORCH_CUDA_ARCH_LIST={ARCH}", flush=True)
load(
    name="marlin_sm120",
    sources=[
        f"{EXT}/marlin_defs.cpp",
        f"{EXT}/marlin.cu",
        f"{EXT}/gptq_marlin_repack.cu",
        f"{EXT}/sm80_kernel_bfloat16_u4b8_bfloat16.cu",
        f"{EXT}/sm80_kernel_float16_u4b8_float16.cu",
    ],
    extra_include_paths=[
        f"{E28}/shim",  # patched List_inl.h (nvcc host-pass typename-decltype, gcc13)
        EXT,
        VCSRC,  # for libtorch_stable/torch_utils.h and core/scalar_type.hpp
    ],
    extra_cflags=[
        "-std=c++17",
        "-DUSE_CUDA",
        "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
    ],
    extra_cuda_cflags=[
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-DUSE_CUDA",
        "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
        "-DMARLIN_NAMESPACE_NAME=marlin",
        "-static-global-template-stub=false",
    ],
    build_directory=build_dir,
    verbose=True,
    is_python_module=False,
)
print(f"[tier3] BUILD OK in {time.time() - t0:.0f}s -> {build_dir}", flush=True)
