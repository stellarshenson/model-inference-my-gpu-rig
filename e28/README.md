# E28 - int4 kernel route on sm_120

Round E28 working files: hand-building the int4 GEMM kernel path (Marlin, mslk/tinygemm) against torch 2.12 on sm_120 - the round that produced the engine-only law (H101: fast int4 decode exists only inside serving engines).

- `marlin_ext/` - vLLM Marlin kernel sources extracted for a standalone torch extension build
- `shim/` - compatibility shims for the local extension builds
- `build_tier1_120a/`, `build_tier3/` - ninja build trees (regenerable): mslk local build and Marlin sm120 build
- `tier1_build.py` / `tier1_test.py`, `tier3_build.py` / `tier3_test.py` - build drivers and smoke tests per tier
- `microbench.py`, `microbench_results.json` - GEMM-level int4 vs bf16 microbenchmarks
- `e2e_marlin.py`, `e2e_int4.py`, `e2e_marlin_result.json` - end-to-end decode benches with the local kernels
- `probe_tinygemm.py`, `probe_torchao_paths.py`, `mslk_local_reg.cpp`, `marlin_helpers.py` - kernel-path probes and registration glue
