# Benchmarking a new model on this rig - the generic plan

2026-12-06. Derived from the DeepSeek V4.1 Flash, Qwen3.8-Flash-Next and GLM-5.3-Flash campaigns. Use it for any new model candidate considered for local serving on the RTX PRO 6000 and PRO 5000 pair.

## The decision the plan serves

- One question: at the precision that fits this rig, does the new model beat the current served model on quality and on working comfort enough to replace it? `ACC-DSV-27-MODEL-CHOICE` is that criterion.
- Every measured build keeps its recipe. A losing build is recorded, not deleted.
- One user is judged by the 512-token single-stream mean against a 100 tok/s target. Multi-agent work is judged by per-request speed that stays steady as requests are added, with the half-rate point, the peak aggregate mean and the aggregate at 32 requests, all read from the same 512-token saturation ladder.
- Every speed measurement runs at the model's maximum supported context that loads (for Qwen 4 35B-A3B and DeepSeek V4.1 Flash, 1,048,576 tokens, the trained model maximum), never a smaller setup default such as 32,768. Load ladder: try 1,048,576 first; if it fails, try the engine's memory tunings at the same context (for vLLM: --max-num-seqs, KV dtype, CUDA-graph bounds, --enforce-eager, --cpu-offload-gb) before a smaller context; fallback contexts in order are 786,432 (768k), 655,360 (640k), 524,288, 262,144 and 131,072; 768k and 640k are accepted fallback targets. Record every attempt (context, tuning flags, outcome, exact error) so what works and what fails is visible, run the full 512-token saturation ladder and the rest of the suite at the largest working context, and record the context with every reading; a lower context than 1,048,576 is recorded as a fallback result, not the maximum-context result.

## 1. Rig and constraints (about one hour)

- Record the card inventory, CUDA free memory, host RAM, free disk, NAS mount and the booking end before any trial.
- Gate every trial on CUDA free memory, never on nvidia-smi: under WSL2 index 2 shows about 63.5 GiB used when no foreign job runs.
- Run one GPU experiment at a time. Record host load at start and end, and the overlap when other projects run.
- The NAS is the archive, not a serving location: reads measured 1.3 MB/s. Serve from local NVMe only, and archive every download afterwards through `/mnt/nas-shared`, never SSH.

## 2. Checkpoint search and fit (about half a day)

- Name the model family, its active and total parameters, and every published quant level.
- Record exact sizes and bytes per decoded token: expert bytes, attention cache per token, recurrent state per sequence.
- Fit arithmetic: weights + KV cache + activations + headroom, against total card memory and host RAM. A build that fits with under 2 GiB free will refuse a larger cache later.
- Read the publisher's quality claims and mark them as publisher-run. A claim disputed by another quantizer is recorded with both figures.
- Public benchmarks: use one index version throughout. The Artificial Analysis index was rebased to v5.0.2 on 2026-10-27, and v4.3.2 values cannot be mixed with it. Name the harness for every row, because the same Terminal-Bench row reads 33.8, 42.3 and 19.70 under three harnesses.
- Shortlist two or three builds: the smallest that fits with headroom, a 3-bit class, and the best-quality build that fits. Never start a campaign with one build, because a refused load is common.

## 3. The probe ladder - screening a new model in one session

- Before any load, do the bytes and placement arithmetic and prefer the build whose experts fit on the card: the Coder IQ2_XXS pack at 70.9 GiB device-resident measured 114.05 tok/s at 512 tokens on 2026-12-06, against 85.50 for the 1.75 general build with host experts the same day.
- Load gate: record the exact launch line, the ready time and CUDA free memory. A readiness poll must also watch the server process: a refused startup otherwise leaves the port poll blocked (K1-dhi refused `--draft-tokens 6` 12 s after launch; the poll watched only the port, and its timeout is 1800 s).
- Run the two exact-answer probes before any measurement: `What is 2+2?` must answer `4` and `What is 1234*2?` must answer `2468`; a wrong chat template is caught here.
- Take one decisive reading: level 1, 512 tokens, three rounds. Read every result against a control repeated at the start of its batch: the Strata control repeated on 2026-12-05 measured 54.4 against the 2026-12-04 figure 59.2 (-8.1%), and the NInfer control repeated on 2026-12-06 measured 44.67 against the 2026-12-05 figure 50.8 (-12.1%).
- Apply the levers in this order and stop at the first loss: CUDA graphs (+84% measured), draft depth (5 is the DSpark ceiling; 4 lost 0.4%), all draft experts on the GPU (+3.8%), cache size, lanes, card placement.
- Read refusals as the envelope: the engine names its own limits (expert delivery needs 75612 MiB, drafts 1 to 5, mutually exclusive flags, the two-card CUDA-graph delivery hang); record the text instead of retrying blindly.
- Kill rules: a failed startup, an out-of-memory, a failed probe, an HTTP 503 delivery hang on two cards with graphs.
- Recommendation gate: quality first; never recommend a build on speed or bit width alone.

## 4. Engine selection (about one day)

- Host-capability check before an engine is chosen: run `docker run --rm --gpus all hello-world` and confirm the daemon accepts the GPU device request, then start `bwrap` or `unshare -rm` and confirm unprivileged namespaces work. A daemon that pulls images can still refuse every GPU request by field name.
- Booking-shim check before any vLLM launch: `/etc/ld.so.preload` may load `/usr/local/libgpubooking/libgpubooking.so`, whose `dlopen` intercept returns a private fake libcuda handle; the CuTe-DSL runtime resolves its driver entry points on that handle and every kernel dies in `cuda_dialect_init_library_once` with `cudaErrorUnknown` (999). The per-process route is an LD_PRELOAD dlopen forwarder (43 lines, exports only `dlopen`, forwards to the real loader); a mount-namespace mask is impossible because the container lacks `CAP_SYS_ADMIN` and `unshare -m` returns EPERM. Never edit `/etc/ld.so.preload`.
- When neither holds, two routes remain: the host-side interpreter run from an exported image rootfs through its own dynamic loader (no runtime, no namespaces, no chroot; launching works, serving is unproven until measured), and a plain Linux Docker daemon with the NVIDIA container runtime as the alternative.
- Order of preference: the engine the project already runs (llama.cpp or ik_llama.cpp), then the model-specific engine (Strata, Maya, NInfer), then datacenter engines (vLLM, SGLang) only when they support sm_120 and run under WSL2.
- Check the upstream support: merged PRs, open sm_120 defects, WSL2 notes. A build that predates the model's architecture refuses by name.
- Prefer an engine with speculative decoding and CUDA graphs. Measured on NInfer: CUDA graphs lifted the 1.75 build from 44.7 to 82.3 tok/s (+84%), and full-expert drafting added another 3.8%.
- Verify with a load and two probe questions before any measurement. Probe answers also catch a wrong chat template.
- Qwen 4 35B-A3B evidence, 2026-12-08: the vLLM 0.36.0 nightly pip first failed in the CuTe-DSL GDN kernels with `cudaErrorUnknown` (999); the cause was the booking shim, and under the per-process forwarder the same nightly served the FP8 build at 269.92 tok/s mean at 512 tokens with 60/60 quality (E01-H13).
- Both qwen4 images were blocked at the Docker socket before any GPU request: 5 vLLM and 6 SGLang attempts, 0 containers.
- The vLLM qwen4 image was later pulled by digest (34,990,048,537 bytes) and exported to a rootfs for the host-side run below.
- ik_llama.cpp served the same Q4_K_M GGUF at 65.26 tok/s mean at 512 tokens against mainline llama.cpp's 187.6, so loading the architecture is not the same as speed.
- CUDA graphs off measured 68.26 against 184.62, so the graphs lever is checked first on this engine too.
- The exported vLLM rootfs ran host-side through its own loader, its torch saw the RTX PRO 6000 and the engine loaded all 33 FP8 shards, then the CuTe-DSL GDN warmup raised `cudaErrorUnknown` and 0 of 2 probes were served; the failure carries the same booking-shim signature as the pip carrier, and the image is untested with the forwarder.
- Full record: [Qwen 4 35B-A3B recipe](recipes/models/qwen4-35b-a3b.md), [report 30](../reports/research/qwen4/30-qwen4-35b-a3b-2026-12-08.md), `tmp/workflows/qwen4-vllm-rootfs/probe.md` for the E01-H12 rootfs result, and `tmp/workflows/qwen4-vllm-fix/attempts.md` for the E01-H13 forwarder fix.

## 5. Performance protocol (one to two days)

- The 512-token saturation ladder is mandatory for EVERY speed measurement, not only a final sweep. Runner `src/scripts/bench_saturation.py`, fixed prompt, temperature 0, max tokens 512, levels 1, 2, 4, 8, 16 and 32, three rounds per level, 0 failed; always pass `--csv-out` and `--md-out`.
- Maximum context: every speed measurement runs at the model's maximum supported context that loads (for Qwen 4 35B-A3B and DeepSeek V4.1 Flash, 1,048,576 tokens, the trained model maximum), never a smaller setup default such as 32,768. Load ladder: try 1,048,576 first; if it fails, try the engine's memory tunings at the same context (for vLLM: --max-num-seqs, KV dtype, CUDA-graph bounds, --enforce-eager, --cpu-offload-gb) before a smaller context; fallback contexts in order are 786,432 (768k), 655,360 (640k), 524,288, 262,144 and 131,072; 768k and 640k are accepted fallback targets. Record every attempt (context, tuning flags, outcome, exact error) so what works and what fails is visible, run the full 512-token saturation ladder and the rest of the suite at the largest working context, and record the context with every reading; a lower context than 1,048,576 is recorded as a fallback result, not the maximum-context result.
- Report for every setup: single-stream level 1 at 128 and at 512 tokens; the ladder aggregate mean, min and max and the per-request mean at every level; the peak aggregate mean and the level where it occurs; the peak single-round aggregate; and the half-rate point - the largest tested level whose per-request mean stays at or above half the level-1 per-request mean - plus the first level below 90 percent and below 50 percent of level-1 per-request speed.
- A setup measured only at level 1 has an incomplete performance measurement and cannot be named a winner for speed or many users.
- Engine cap: when an engine caps parallel conversations below 32 (for example Maya `--parallel` up to 8), run the server at that maximum and record the exact parallel setting and context with the ladder. Levels above the engine cap measure queueing and still count in the tested-level rule.
- Per-trial record: exact launch command, ready time, VRAM per card, the engine's placement lines, drafter acceptance, host load, every error, and the CSV names.
- Gates: no server on the port, CUDA free memory above the plan's bar, and the host-overlap rule - wait up to 15 minutes, then run and record the overlap.
- Kill rules: a load error, a failed probe, an out-of-memory, or an erroring screen ends the trial. One retry maximum, then record the error text.
- Optimise in this order: CUDA graphs, draft depth, draft experts, cache size, lane count, then card placement. Stop when a lever loses; do not retry deeper settings after the first loss.
- Every screen runs the same ladder as a final sweep. A setup that beats the control by more than noise earns further optimisation sweeps; the others keep their ladder numbers as recorded.

## 6. Quality (about one day)

- Public benchmark scores come first. A build with no per-quant public score is unproven, whatever its bit width.
- Local measurement: a fixed exact-answer set of 60 items, scored by exact match, run against the full-precision reference. The DeepSeek campaign's hosted reference scored 60/60, so any local error is a measured drop.
- Compare the quantized build against the base on the same set. Record the ceiling caveat when the reference scores 100%.
- Never recommend a build on bit width or speed alone. A 1-bit build is ruled out only when its measured quality drops too much, not because it is 1-bit.

## 7. Post-inference post-processing and harness setup (about half a day)

- Source: [report 31](../reports/research/qwen4/31-qwen4-reasoning-history-2026-12-08.md). Each control below carries one label: verified-local (read in the installed encoder, renderer or binary, or measured by a CPU render), documented-upstream (stated in a fetched public page) or proposed (not yet measured on a live server).
- History rule: the harness sends prior thinking in the assistant `reasoning` field (llama.cpp accepts `reasoning_content`), never inlined in `content`; thinking inlined in `content` is ordinary text and no engine strip can remove it (verified-local).
- History strip: the server default is `preserve_thinking=true`; set `preserve_thinking=false` in `chat_template_kwargs` per request, or set the server-wide default to false with `--default-chat-template-kwargs '{"preserve_thinking": false}'`. It strips prior-turn reasoning before the last user message and keeps the reasoning inside the active tool loop (verified-local; the server flag is documented-upstream, and the live server behaviour is proposed until the check below passes). On llama.cpp the equivalent is `--no-reasoning-preserve` (verified-local).
- Effort cap: top-level `reasoning_effort` with `xhigh`, `high`, `low` or `none` on Qwen 4, where `none` becomes `off` and `off` is the encoder level, not a top-level request value; default `high`. It is a prompt instruction, not a token cap (verified-local). `--reasoning-effort-map '{"xhigh": "low"}'` rewrites the typed effort at the server and does not rewrite an effort inside `chat_template_kwargs` (documented-upstream; implemented in the installed source, verified-local). The hard cap is `thinking_token_budget` (verified-local). On llama.cpp the equivalents are `--reasoning-budget N` and per-request `reasoning_budget_tokens`, with the forced end tag proposed until a live run (the flag and the sampler arming are verified-local).
- Response side: `--reasoning-parser qwen4` splits thinking out of `content` into the response `reasoning` field, so the next request can carry it as history (verified-local; documented-upstream). Without the parser, thinking stays in `content` and the strip has nothing to act on.
- Harness stage: the agentic pass rate is measured at this setup, with the harness named and its history policy stated. A Claude Code style harness points at the vLLM Anthropic route with the server strip; an OpenAI chat-completions harness (DeepSeek Harness 0.1.5-rc.1, qwen-code, Qwen-Agent) points at the engine direct and sets the request kwargs. The harness resends prior thinking in the reasoning field and never resends it inlined (proposed: no live harness run against Qwen 4 yet). The pass-rate bar and its task set are registered in the model's hypothesis document, `docs/experiments/<model>-experiments.md` (section 9), not in this step.
- Live check (proposed: needs a GPU): send one request with prior-turn thinking in the history and one without, and compare the prompt-token counts; equal counts show the strip. Decode the rendered prompt and confirm the prior-turn think block is empty and the active tool loop's reasoning is present.

## 8. Agentic tests (one to two days)

- Fix the task set and the agent scaffold before the first run. A single task is not a benchmark.
- Run every trial at the best post-inference and harness setup from section 7, never at the engine and client defaults: the history strip, the effort cap and the harness history policy are part of the measured setup.
- Run the same tasks on the quantized build and on the full-precision reference. The pass-rate gap is the result.
- Name the harness with every number: the scaffold moves a score more than a version bump does.

## 9. Decision and records (about half a day)

- The served default changes only when the new model leads on quality and keeps satisfactory comfort. Otherwise the current model stays and the new one is recorded. A tie on the fixed local quality set is broken by the public full-precision scores: the model that leads them leads on quality (Star Colonel, 2026-12-07).
- Records: one numbered report with Scope, Protocol, Results, Half-rate point, Limitations; an independent verifier that traces every number to a CSV or a checkpoint; a result and a verdict per hypothesis; criteria closed through `pm-tools`; a journal entry through the journal plugin.
- Hypothesis document per model: each model campaign keeps its own `docs/experiments/<model>-experiments.md`, named for the model; the probing ladder and its hypotheses run per model. The shared `docs/experiments/quantized-inference-experiments.md` remains the legacy cross-model log E01-E31.
- SOTA is recorded per model: each model's recipe holds that model's best setup per workload and that model's SOTA. The cross-model document gathers each model's SOTA side by side to help choose a model for a job, without a single global champion.
- Cleanup: stop every server, confirm the ports and both cards are idle, archive the downloads, and record the freed disk.

## 10. Traps collected from the campaigns

- WSL2: nvidia-smi reports phantom memory; gate on CUDA free memory.
- CUDA graphs are off by default in NInfer for host-resident experts; turning them on is the largest single lever measured.
- ik_llama.cpp sizes the DeepSeek cache for the full context in every slot; 32 slots overflow the card, so it is not a contender under the protocol layout.
- vLLM + vllm-exl3 under WSL2: the cudart driverStatus is never written (fixed with an LD_PRELOAD shim), the cudaHostRegister alias differs from the host address (fixed in `_uva_alias`), and a Gloo all-reduce cannot be captured in CUDA graphs (not fixed).
- NInfer on two cards with CUDA graphs hung in expert delivery under WSL2; record the hang, do not retry indefinitely.
- The NFS mount consumes `/home` free space during writes and releases it about three minutes after close; a copy tool must wait for both sides.
- Hugging Face Xet was CPU-bound at 8-9 MB/s; plain HTTP was faster. A token passed in argv leaks into the process list; pass it by environment.
- The prefix cache changes the measured first-token wait (99.6% hit inside a session); report whether the cache was warm.
- Readiness poll: a poll that watches only the port waits out its whole timeout when startup is refused; K1-dhi refused `--draft-tokens 6` 12 s after launch and the poll stayed blocked on a port that never opened; watch the server process too.
- Draft ceiling: the DSpark drafter accepts 1 to 5 drafts a round; `--draft-tokens 6` is refused at startup with `--spec dspark verifies 1 to 5 drafts a round`, so 5 is the maximum and K1's default is also the highest.
- Docker socket proxy: `docker run --gpus all` is refused with `HostConfig field is not allowed: DeviceRequests`; device passthrough, privileged mode, host path bind mounts and a non-default runtime are refused by name, and `docker info` reports `Runtimes: null`.
- Unprivileged namespaces off: `bwrap` 0.9.0 fails with `No permissions to create new namespace` and `unshare -rm` fails EPERM, so no namespace-based fallback exists.
- GPU booking shim: `/etc/ld.so.preload` loads `/usr/local/libgpubooking/libgpubooking.so`, whose `dlopen` intercept hands back a private fake libcuda handle; CuTe-DSL kernels die with `RuntimeError: Got Cuda Runtime Error: cudaErrorUnknown unknown error` (999) in `cuda_dialect_init_library_once`. Fix it per process with an LD_PRELOAD dlopen forwarder; never edit the preload file; no namespace mask (no `CAP_SYS_ADMIN`, `unshare -m` EPERM).
- Rootfs-loader fallback: an exported image rootfs runs host-side through its own `ld-linux-x86-64.so.2` with `PYTHONNOUSERSITE=1` and the host driver libraries first on the loader path; on Qwen 4 it launched the vLLM engine with its torch on the GPU, then the CuTe-DSL GDN warmup raised `cudaErrorUnknown`, the booking-shim signature, so a launchable rootfs is not a serving engine and this image is untested with the forwarder. Record: [recipe](recipes/models/qwen4-35b-a3b.md), [report 30](../reports/research/qwen4/30-qwen4-35b-a3b-2026-12-08.md) and `tmp/workflows/qwen4-vllm-rootfs/probe.md` (E01-H12).

## 11. Budget and resumability

- A full model campaign takes two to five days and three to six GPU hours per build, with booking ends bounding every trial.
- Checkpoint every stage to disk under `tmp/workflows/<campaign>/`; write every agent's result to a file before it returns; make each agent idempotent so a rerun rewrites nothing.
- Persist the workflow script and its args; record the run id and the resume command in the journal at launch.
