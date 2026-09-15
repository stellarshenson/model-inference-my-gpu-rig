# Defects

**Canonical Defects Document**

Defects found in the gpu-benchmark project and its toolchain.

## Authors

- `@kj` Konrad Jelen

## Experiments ledger `LEDGER`

The canonical hypothesis ledger and its validation gate

- [ ] `DEF-LEDGER-1` **Four recorded verdicts carry no parseable label, so the ledger gate fails** - MEDIUM; hypothesis-tools check exits non-zero with 4 errors: E05-H17, E18-H57, E21-H68 and E23-H76 open their Verdict bullet with prose instead of a canonical label, so no verdict can be read off them mechanically
  - repro: run: hypothesis-tools check docs/experiments/quantized-inference-experiments.md
  - test-tags: UNIT
  - root-cause: 2026-09-02T08:24:11Z @kj not repairable through the toolchain: hypothesis-tools field refuses Verdict with 'an outcome field with its own command and its own immutability rule', and verdict records once only, so the immutability guarantee that protects recorded judgements also blocks a purely cosmetic relabel; closing this needs either a new hypothesis-tools affordance for format-only repair, or a deliberate hand-edit accepted as an exception, or the four rounds re-run - it is a decision, not a fix
  - root-cause: 2026-09-02T08:09:48Z @kj the four verdicts were written before the canonical label vocabulary existed and each opens with a compound judgement (for example 'Refuted vs the offline anchors, confirmed mechanistically') rather than a single label followed by a semicolon and the justifying number; the tool anchors on the leading label, so a compound opening is unreadable to it
  - log: 2026-09-02T08:09:48Z @kj added
  - log: 2026-09-02T08:24:12Z @kj attempted repair via hypothesis-tools field --name Verdict --update on all four ids; all four refused, ledger unchanged

## Toolchain `TOOL`

Built binaries and environments the experiments depend on

- [ ] `DEF-TOOL-2` **Preinstalled llama-server on PATH is broken and silently stale** - MINOR; /home/lab/.local/bin/llama-server aborts with 'error while loading shared libraries: libllama-server-impl.so: cannot open shared object file'; it also predates qwen4exp support and the -lzm lazy-read flag, so even if it loaded it would be the wrong build
  - repro: run: /home/lab/.local/bin/llama-server --version
  - test-tags: MANUAL
  - root-cause: 2026-09-02T08:09:48Z @kj the binary survives on PATH from a previous container image while its companion shared object does not, so the first symptom is a link error rather than an obviously missing tool; a fresh build per docs/recipes/r9-llamacpp-build-recipe.md bakes RPATH and avoids the class entirely
  - log: 2026-09-02T08:09:48Z @kj added
- [x] `DEF-TOOL-3` **r9 build recipe omits AR and RANLIB, so the llama.cpp build dies at 4%** - MAJOR; following docs/recipes/r9-llamacpp-build-recipe.md verbatim fails: every static-library archive step aborts with 'Error running link command: no such file or directory' and the build stops at 4 percent with no binary
  - evidence: docs/recipes/r9-llamacpp-build-recipe.md now carries the explicit binutils paths and -Wl,-rpath-link; the corrected recipe built llama-server, llama-cli and llama-bench at tmp/qwen38/llama.cpp/build/bin (b81c99b, logs/qwen38-build-llamacpp4.log) with --lazy-mode present in llama-server --help
  - repro: run the recipe's cmake block through 'conda run -n cudabuild' on a host with no /usr/bin/ar; libllama-common-base.a, libvendor-hash.a and libcpp-httplib.a all fail to archive
  - test-tags: MANUAL
  - root-cause: 2026-09-02T11:24:00Z @kj two omissions, not one: conda run exports CC/CXX but not AR/RANLIB/NM/OBJDUMP/STRIP (build stops at 4% on the first static archive), and CMAKE_BUILD_RPATH sets only the runtime path - the conda cross linker consults -rpath-link alone for indirect dependencies, so libcublas.so.13 stays unresolved and the final link fails at 100%
  - root-cause: 2026-09-02T09:03:15Z @kj the recipe asserts that running through 'conda run -n cudabuild' exports AR and RANLIB via the activation scripts; on this host it exports CC and CXX only, which is why C++ compilation reaches 4 percent before the first archive step fails, and there is no /usr/bin/ar to fall back on - the fix is to pass -DCMAKE_AR and -DCMAKE_RANLIB (plus NM, OBJDUMP, STRIP) explicitly as x86_64-conda-linux-gnu-* paths, as tmp/qwen38/build_llamacpp2.sh now does
  - log: 2026-09-02T09:03:15Z @kj added
  - log: 2026-09-02T11:24:00Z @kj closed
- [x] `DEF-TOOL-4` **GNU patch left four rejected hunks reported as a clean apply** - MAJOR; MAJOR; applying the vLLM PR 54129 diff onto the installed nightly 0.28.1rc1.dev284+gc00091e02 with 'patch -p1' produced .rej files for vllm/models/qwen4_exp/nvidia/ple_layer.py (3 hunks) and model.py (1 hunk), but the run was reported as fully applied. The rejected hunks were exactly the ones wiring VLLM_PLE_MMAP into the embedding construction, so the flag was accepted and silently inert
  - evidence: the four hunks were applied by hand against the drifted nightly (import of ple_mmap, the enabled()-branched embedding construction, six mmap staging methods plus the forward branch in ple_layer.py, and _preflight_ple_mmap_reload in model.py); no .rej files remain and the engine now passes Qwen4ExpNGramEmbedding construction, which previously raised torch.OutOfMemoryError on a 95.37 GiB allocation
  - repro: apply the PR diff to the nightly, then run find .venv -name '*.rej' - four hunks remain unapplied while the env vars and ple_mmap.py module are present
  - test-tags: MANUAL
  - root-cause: 2026-09-02T11:23:03Z @kj the nightly had drifted from the PR base (an added 'from .ops.ple import ...' import, a removed positions_buffer registration, and an ngram-id custom-op refactor of forward), so three ple_layer.py hunks and one model.py hunk failed on context; patch exits non-zero on rejects but the exit status was not checked
  - log: 2026-09-02T11:23:03Z @kj added
  - log: 2026-09-02T11:24:30Z @kj closed
- [ ] `DEF-TOOL-6` **PLE mmap staging preflight compares a PyTorch allocation against driver-level free memory** - MEDIUM; MEDIUM; _initialize_mmap_staging in vllm/models/qwen4_exp/nvidia/model_state.py sizes its staging buffers, then rejects them if the total exceeds MemorySnapshot.free_memory. Streaming the 206-shard checkpoint grows the caching allocator's reserved pool to the whole card, so a 0.02 GiB buffer was refused against a reported 0.0 GiB free while 74.33 GiB was actually allocated out of a ~95 GiB reserved pool
  - repro: serve RadixArk/Qwen3.8-Flash-Next-NVFP4 with VLLM_PLE_MMAP=1; after 'Model loading took 74.33 GiB' it raises RuntimeError 'aggregate staging allocation for 1 layer(s) at max_num_tokens=8192 requires 0.02 GiB but only 0.0 GiB is free'
  - test-tags: MANUAL
  - root-cause: 2026-09-02T13:06:18Z @kj one cause, not two. cudaMemGetInfo counts the caching allocator's reserved-but-unallocated blocks as used, and the staging buffers allocate out of that same pool, so the preflight must release the cache before the two sides are commensurable. The earlier second cause recorded here - that the driver's free counter lags the release - is withdrawn: the run it was inferred from had an orphaned VLLM::EngineCore holding the card, which explains the 0.0 GiB reading without any lag
  - root-cause: 2026-09-02T12:49:58Z @kj two causes, both about when the counter is read. First, cudaMemGetInfo counts the caching allocator's reserved-but-unallocated blocks as used, so the preflight must release them before comparing. Second, the driver's free counter lags the release under WSL2: a read taken in the same second the load finished reported 0.0 GiB where a read one second later reported 19.3 GiB on the same card. Both are fixed by releasing the cache and then re-reading on a bounded backoff rather than trusting the first, stalest figure
  - root-cause: 2026-09-02T12:19:53Z @kj cudaMemGetInfo counts the caching allocator's reserved-but-unallocated blocks as used, and the staging buffers allocate out of that same pool, so the comparison measures the wrong quantity; releasing cached blocks before the snapshot makes the two sides commensurable
  - log: 2026-09-02T12:19:53Z @kj added
- [x] `DEF-TOOL-7` **r0 toolchain recipe names two paths that do not exist on this host** - MAJOR; MAJOR; docs/recipes/r0-toolchain-env.md tells the reader to export CC and CXX from /opt/conda/envs/cudabuild and CPATH from ~/venvs/pyinc. Neither path exists: the conda environment lives at ~/.conda/envs/cudabuild and the narrow include directory had never been created. Following the recipe verbatim leaves CC unset, and vLLM dies after a full 130 s model load with 'Failed to find C compiler'
  - evidence: docs/recipes/r0-toolchain-env.md now names ~/.conda/envs/cudabuild/bin/x86_64-conda-linux-gnu-gcc, derives NVCC_PREPEND_FLAGS from CXX, and carries the one-time command that builds ~/venvs/pyinc; the directory was created against the serving interpreter and holds 76 headers including Python.h and pyconfig.h
  - repro: run the r0 export block as written, then start vllm serve; the exports point at absent directories and Triton JIT fails at engine init
  - test-tags: MANUAL
  - root-cause: 2026-09-02T12:23:05Z @kj the recipe was written against an earlier host layout and never re-verified; this host carries no system compiler at all (no cc, gcc, clang or x86_64-linux-gnu-gcc on PATH), so the wrong CC path is not merely suboptimal - nothing else can satisfy Triton
  - log: 2026-09-02T12:23:05Z @kj added
  - log: 2026-09-02T12:23:19Z @kj closed

## Runtime environment `ENV`

Host and driver behaviour of the WSL2 workstation that inference stacks must accommodate

- [ ] `DEF-ENV-5` **vLLM startup memory guard reads the WSL2 phantom reservation and refuses to start** - MAJOR; MAJOR; on the RTX PRO 6000 (96 GB, PCI index 1) under WSL2, request_memory in vllm/v1/worker/utils.py compares gpu_memory_utilization against MemorySnapshot.free_memory, which reports 76.81 of 95.59 GiB when the card is idle. Any utilization above 0.80 is rejected before a single weight loads, although E30-H106 measured 92.0 GiB actually allocatable
  - repro: with nothing on the card, start vllm serve with --gpu-memory-utilization 0.93 on device index 1; it raises ValueError 'Free memory on device cuda:0 (76.81/95.59 GiB) on startup is less than desired GPU memory utilization'
  - test-tags: MANUAL
  - root-cause: 2026-09-02T15:24:41Z @kj the reading is not phantom - it is real memory committed by a consumer outside this WSL2 distro, which /proc cannot enumerate and which this host offers no Windows interop to inspect. vLLM's guard compares against that genuinely-committed figure, while the allocation would in fact succeed because WDDM evicts the other consumer's pages to host RAM. The guard is therefore measuring contention correctly and refusing for a real reason; clearing it with an allocate-and-free probe wins the card by displacing another workload rather than by correcting a misreading
  - root-cause: 2026-09-02T11:23:20Z @kj the understatement is a host-side reservation that an allocate/free cycle clears, and the clearing does not survive the process that performed it - a warm-up run as a separate process before vllm serve leaves the EngineCore worker reading the stale figure again
  - log: 2026-09-02T11:23:20Z @kj added
- [x] `DEF-ENV-8` **Serving venv pairs nvcc 13.4 with CUDART 13.0 headers, which CCCL refuses to compile** - MAJOR; MAJOR; the vLLM CUDA-13 wheel index pins nvidia-cuda-nvcc at 13.4.46rc1 while nvidia-cuda-runtime stays at 13.0.96, so $CUDA_HOME/include declares CUDART_VERSION 13000 against a 13.4 compiler. FlashInfer's fused-MoE JIT includes cccl, whose cuda_toolkit.h asserts the two match, and the engine dies after the model has already loaded
  - evidence: attempt 14 on 2026-09-13 compiled and linked fused_moe_120.so (60 MB) with conda-forge nvcc 13.0.88 against CUDART_VERSION 13000 from /home/lab/.conda/envs/cudabuild, no CCCL override, and vLLM reached Application startup complete
  - repro: start vllm serve on RadixArk/Qwen3.8-Flash-Next-NVFP4; after 'Model loading took 74.35 GiB' the ninja build fails with cuda_toolkit.h:41 error 'CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths'
  - test-tags: MANUAL
  - root-cause: 2026-09-13T10:05:40Z @kj the escape recorded on 2026-09-02 never took effect: CCCL_DISABLE_CTK_COMPATIBILITY_CHECK is tested with #ifndef, so exporting it as an environment variable leaves nvcc unaware of it; a trivial nvcc compile including cuda/std/utility fails with the env var set and passes with NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK, which nvcc reads for every invocation including FlashInfer's ninja build
  - root-cause: 2026-09-02T12:44:36Z @kj the CUDA-13 component wheels version independently, so a single venv holds a mixed toolkit; cccl's guard is a strict equality on major.minor, and the header itself documents CCCL_DISABLE_CTK_COMPATIBILITY_CHECK as the escape for deliberate skew. A CUDA -devel container image avoids the split by shipping nvcc and headers from one toolkit
  - log: 2026-09-02T12:44:36Z @kj added
  - log: 2026-09-13T10:34:13Z @kj closed
- [ ] `DEF-ENV-9` **Killed vLLM leaves an orphan holding the GPU that pkill patterns do not match** - MAJOR; MAJOR; vLLM renames the engine worker's process title to VLLM::EngineCore, so it survives pkill patterns written against the venv path or the string vllm. The orphan keeps /dev/dxg open and holds the card, and because nvidia-smi --query-compute-apps reports [N/A] for every process under WSL2, nothing names the holder. A later run then fails on memory with no visible cause
  - repro: kill a vllm serve run, then enumerate holders: for p in $(ls /proc | grep -E '^[0-9]+$'); do ls -l /proc/$p/fd 2>/dev/null | grep -q dxg && echo $p $(tr '\0' ' ' < /proc/$p/cmdline); done
  - test-tags: MANUAL
  - root-cause: 2026-09-02T13:06:18Z @kj the process title no longer contains the launch command, so pattern-based kills miss it; the reliable holder list under WSL2 is the set of processes with /dev/dxg open, since the nvidia-smi compute-apps table carries no memory figures here
  - log: 2026-09-02T13:06:18Z @kj added
- [x] `DEF-ENV-10` **Container rebuild removes the conda compiler** - MEDIUM; a container rebuild recreates /opt/conda from the image, so gcc 13 installed into conda base is gone and every nvcc JIT (flashinfer fused_moe, Triton) fails after the model load
  - evidence: tmp/qwen38/serve_vllm.sh takes CC and CXX from /home/lab/.conda/envs/cudabuild on the home volume, which survives a rebuild; attempt 14 JIT-compiled all FlashInfer MoE kernels with it and started
  - test-tags: MANUAL
  - repro: after a container rebuild run /opt/conda/bin/gcc --version; vLLM start fails with nvcc fatal: Failed to preprocess host compiler properties
  - root-cause: 2026-09-13T10:20:22Z @kj correction: the rebuild replaced /opt/conda but did not leave the host without a compiler - the new image is Ubuntu 24.04 with system gcc 13.3 and a CUDA 13.2 toolkit at /usr/local/cuda-13.2, and the persistent env /home/lab/.conda/envs/cudabuild (created 2026-09-02) still holds gcc 13.4; the failure came from serve_vllm.sh naming /opt/conda/bin/gcc, the one compiler path that does not survive a rebuild
  - root-cause: 2026-09-13T10:01:53Z @kj /opt/conda is an image layer, not a persisted volume; conda-meta dated 2026-09-11, uptime since 2026-09-12 01:41, while $HOME survived; fix is conda install -n base -c conda-forge gcc=13 gxx=13 after each rebuild, or bake it into the image
  - log: 2026-09-13T10:01:53Z @kj added
  - log: 2026-09-13T10:02:00Z @kj edited test-tags (added)
  - log: 2026-09-13T10:34:13Z @kj closed
- [x] `DEF-ENV-11` **NVIDIA driver 596.72 corrupts the cached recurrent state that vLLM prefix hits reuse on Qwen3.8-Flash-Next** - MAJOR; on the RTX PRO 6000 under WSL2 with host driver 596.72, vLLM (0.28.1rc1.dev284 + PR 54129, MTP k=3, prefix caching on) served Qwen3.8-Flash-Next-NVFP4 replies that were garbage from the first token whenever a request hit a cached Mamba/GDN state of some prompt shapes: the E30 agent trials of 2026-09-13 and 2026-09-14 ended in reasoning loops with no tool call. Fresh prefills were always clean (replay V4 0/8, V6 0/8 against V3 5/8 and 6/8), the same 4-tool prompt gave a bad cache fill 12 of 15 times while the 25-tool and short prompts never did, and identical fills differed at random, so the defect sat in the driver's memory handling rather than in the weights, the NVFP4 kernels, the compiler or the vLLM scheduler logic; the host driver upgrade to 616.92 on 2026-09-14 removed it. Evidence in notebooks/03-kj-e30-degeneration-replay.ipynb and logs/e30-prefix-hit-probe.log
  - evidence: fill probe of 2026-09-14 21:36-21:48 on driver 616.92 (notebooks/03-kj-e30-degeneration-replay.ipynb, tmp/e30-replay/fill-probe.jsonl): 0 of 18 cache fills bad (4-tool, 25-tool and short prompts, 6 each, median MTP acceptance 0.51-0.66) against 6 of 6 bad for the 4-tool prompt on 596.72; bs=1 MTP decode median 84.2 tok/s (logs/e30-qwen38-vllm-mtp3-decode-driver616.log)
  - repro: on driver 596.72 send the dsh step-7 request (21,445 tokens, 4 tools) three times under one cache_salt; the third request hits 19,200 cached tokens and returns repeated garbage with MTP acceptance under 0.10 in about 4 of 5 fills
  - test-tags: MANUAL
  - root-cause: 2026-09-14T19:33:36Z @kj the corrupted data is the recurrent (Mamba) state block that the second identical prefill writes at the backed-off block boundary and the third request reads; identical fills give different results and every other path is clean, which fits a stale read or race in driver 596.72's memory handling, and driver 616.92 gives 0 bad fills in 18 (6 per prompt shape) with the same server command
  - log: 2026-09-14T19:33:36Z @kj added
  - log: 2026-09-14T19:33:53Z @kj closed: closed by the host driver upgrade to 616.92
- [ ] `DEF-ENV-12` **RTX PRO 6000 throttles at 91 C under sustained decode with the fan at 44%** - MEDIUM; During the E30 goal-round trial of 2026-09-15 (09:28-10:04) the P6 card (PCI idx 1) reported 91 C, SW thermal slowdown active for most of the trial (slowdown counter about 6,000 s), SM clock 1,140 of 3,090 MHz, fan 44%, power 182 W, GPU utilisation 84%; the day before the same load ran at 86 C. Throughput measured while throttled is not comparable with unthrottled runs (decode 86.5 tok/s in that trial)
  - repro: Run any E30 agent trial for 30 min, then nvidia-smi -i 1 -q -d PERFORMANCE,TEMPERATURE shows SW Thermal Slowdown Active and GPU Current Temp above 90 C
  - test-tags: MANUAL
  - log: 2026-09-15T08:06:34Z @kj added
