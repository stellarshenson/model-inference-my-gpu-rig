# E28-H101 tier 1: build MSLK bf16i4bf16 (Sm90-tagged CUTLASS kernel) with sm_120 in the arch list
import os
import sys
import time

ARCH = os.environ.get("E28_ARCH", "12.0a")
os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
CU13 = os.path.expanduser(
    "~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13"
)
os.environ["CUDA_HOME"] = CU13
os.environ["PATH"] = f"{CU13}/bin:" + os.environ.get("PATH", "")

from torch.utils.cpp_extension import load  # noqa: E402

MSLK = "/home/lab/workspace/test-gpu/vendor/mslk"
E28 = "/home/lab/workspace/test-gpu/e28"
tag = ARCH.replace(".", "").replace("a", "a")
build_dir = f"{E28}/build_tier1_{tag}"
os.makedirs(build_dir, exist_ok=True)

t0 = time.time()
print(f"[tier1] building for TORCH_CUDA_ARCH_LIST={ARCH}", flush=True)
mod = load(
    name=f"mslk_local_{tag.replace('.', '_')}",
    sources=[
        f"{E28}/mslk_local_reg.cpp",
        f"{MSLK}/csrc/gemm/cutlass/bf16i4bf16.cu",
    ],
    extra_include_paths=[
        f"{E28}/shim",  # patched List_inl.h (nvcc host-pass typename-decltype bug, gcc13)
        f"{MSLK}/include",
        f"{MSLK}/external/cutlass/include",
        f"{MSLK}/external/cutlass/tools/util/include",
    ],
    extra_cflags=["-std=c++17"],
    extra_cuda_cflags=[
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
    ],
    build_directory=build_dir,
    verbose=True,
)
print(f"[tier1] BUILD OK in {time.time() - t0:.0f}s -> {mod.__file__ if hasattr(mod, '__file__') else build_dir}", flush=True)
