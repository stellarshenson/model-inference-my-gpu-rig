#!/usr/bin/env bash
# Build .venv-vllm-cpu: vLLM compiled from source with VLLM_TARGET_DEVICE=cpu. Run by make vllm_cpu_environment.
# Owned by the vLLM lane of tmp/workflows/decision-models/qat-cpu; the lane records the freeze in
# requirements/vllm-cpu.txt. Steps follow docs/getting_started/installation/cpu.x86.inc.md of the vLLM source.
# Idempotent: the venv is kept (--allow-existing) and the clone in build/vllm-cpu-src is reset to VLLM_REV.
# numa.h: libnuma-dev, or NUMA_PREFIX holding include/numa.h; without either the build defines VLLM_NUMA_DISABLED
# (init_cpu_memory_env becomes a no-op; this workstation has one NUMA node) and links -lnuma against libnuma.so.1.
# Downloads at build time: the vLLM source (GitHub vllm-project), PyPI, the PyTorch CPU index, oneDNN v3.13
# (cmake FetchContent from github.com/oneapi-src/oneDNN unless FETCHCONTENT_SOURCE_DIR_ONEDNN names a local
# source) and the triton-cpu 3.8.0 wheel (github.com/triton-lang/triton-cpu releases, required on x86 at engine
# start). The optional Rust frontend is built offline or skipped (CARGO_NET_OFFLINE, RUSTUP_AUTO_INSTALL=0).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-$ROOT/.venv-vllm-cpu}
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
VLLM_REV=${VLLM_REV:-d27e3d87f9d1331c42ad5a35cd764d1564b1f0b3}   # the .venv-serve vLLM, 0.35.0rc1.dev648
SRC=${VLLM_SRC:-$ROOT/build/vllm-cpu-src}

if [ -n "${NUMA_PREFIX:-}" ]; then
  export CPATH="$NUMA_PREFIX/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$NUMA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
elif [ ! -f /usr/include/numa.h ]; then
  NUMA_LINK=$ROOT/build/vllm-cpu-numa-link
  mkdir -p "$NUMA_LINK"
  ln -sf /usr/lib/x86_64-linux-gnu/libnuma.so.1 "$NUMA_LINK/libnuma.so"
  export CXXFLAGS="-DVLLM_NUMA_DISABLED${CXXFLAGS:+ $CXXFLAGS}"
  export LIBRARY_PATH="$NUMA_LINK${LIBRARY_PATH:+:$LIBRARY_PATH}"
  echo "build_vllm_cpu: numa.h not found; building with VLLM_NUMA_DISABLED" >&2
fi
export CARGO_NET_OFFLINE=true RUSTUP_AUTO_INSTALL=0

uv venv -q --allow-existing --python "$PYTHON_VERSION" "$VENV"
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin https://github.com/vllm-project/vllm.git
fi
git -C "$SRC" fetch -q --depth 1 origin "$VLLM_REV"
git -C "$SRC" checkout -q --force FETCH_HEAD

cd "$SRC"
export PATH="$VENV/bin:$PATH"   # the venv cmake and ninja from requirements/build/cpu.txt
export UV_INDEX_STRATEGY=unsafe-best-match
uv pip install --python "$VENV/bin/python" -r requirements/build/cpu.txt --torch-backend cpu
uv pip install --python "$VENV/bin/python" -r requirements/cpu.txt --torch-backend cpu
VLLM_TARGET_DEVICE=cpu uv pip install --python "$VENV/bin/python" . --no-build-isolation
"$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
