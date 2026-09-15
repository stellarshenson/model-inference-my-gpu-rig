**FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution (2026)**

FreeToken is a serving system for Mixture-of-Experts models on personal hardware, from an 8 GB laptop GPU to a single 96 GB workstation GPU. It addresses models whose complete routed-expert pool is larger than VRAM, where existing edge engines (llama.cpp, Ollama, KTransformers, MoE-Infinity) fix expert placement at load or prefill time, stream experts serially during prefill and re-prefill long contexts after every agent tool call. The system keeps the full expert pool in pinned host memory, uses the remaining VRAM as one LRU expert cache shared by all layers, hides prefill expert transfer behind computation, anchors recurrent-state checkpoints at tool-call and thinking boundaries, and splits each decode step's cache misses between PCIe transfer and CPU execution using two bandwidths measured on the machine. The result matters because it moves 284B and 753B MoE models into interactive decode rates on a gaming desktop and a single workstation card. The paper is an arXiv preprint written by the system's authors, not peer-reviewed, and every benchmark is run by them.

**Key mechanism**

- Two-level expert memory: the complete routed-expert pool stays in pinned host RAM as the source of truth, non-expert weights stay on the GPU, and the remaining VRAM becomes one slot pool where each slot holds every tensor of one (layer, expert) pair
- Prefill full-layer double buffering: two full-layer buffers come from the slot pool; while the GPU computes the experts of layer l, a transfer stream loads the complete expert set of layer l+1 before its routing is known; when two full layers do not fit, prefill falls back to on-demand loading
- Semantic-aware state cache: full-attention KV uses a radix prefix tree, and recurrent-state checkpoints (gated DeltaNet, sliding-window layers) are placed at special-token anchors (end of thinking, tool call, tool output, turn) and recycled with LRU independently of the KV pool, so a harness edit to history re-prefills only the new suffix
- Decode q* policy: the m missed experts of a step are split into q cache fills over PCIe and m-q experts executed on the CPU; with BP the pinned PCIe transfer bandwidth and BH the host-side expert kernel bandwidth, both profiled on the deployed machine, q* = m x BP / BH, at least one fill per step; CPU and GPU partial outputs merge exactly, with no approximation
- CUDA-graph capture: one GPU kernel per MoE layer deduplicates routes, classifies them against the residency table, computes q and selects K least-recently-used victims in one pass; the CPU branch (pinned I/O buffers, a persistent C++ worker pool with SIMD kernels) is captured in the same graph
- Elastic memory: the split of VRAM between KV pages and expert slots is rebuilt at scheduler safe points without reloading the host pool; the FTW weight format loads experts into their final host layout and pins memory after it is filled; when the pool cannot be pinned or registered for DMA, the engine falls back to a pure-CPU expert path

**Main findings**

- RTX 5090 decode (per-request mean): Qwen3.6-35B-A3B in BF16 at 77-83 tok/s, 1.8-2.3x the strongest baseline per workload; DeepSeek-V4-Flash (284B, 13B active, native MXFP4 experts) at 22-25 tok/s, 1.5-1.9x
- Decode stays within 12% of the single-turn math workload across three agent workloads; KTransformers on DeepSeek-V4-Flash loses 31% of its single-turn rate on the first agent workload
- Tail time to first token: the worst FreeToken turn stays under 44 s in every cell, while each baseline exceeds 150 s somewhere (llama.cpp 232 s, Ollama 179 s, KTransformers 946 s); FreeToken has the lowest mean TTFT in 5 of 6 multi-turn cells, and llama.cpp wins on short single-turn prompts
- Prefill on the RTX 5090: an 8,192-token chunk completes in 1.19-1.22 s, bound by streaming the 64.4 GB expert pool at 52.7 GB/s; throughput reaches 6.7k tok/s at 16k tokens; disabling the second buffer costs 19%, 25% and 26% at 4k, 8k and 16k tokens
- Expert miss rate in trace replay at equal cache capacity (37% of the Qwen3.6 pool, 11% of DeepSeek-V4-Flash): LRU 16% and 39%, KTransformers prefill-updated placement 41% and 59%, llama.cpp static split 62% and 89%
- Coding agent across five consumer systems (Qwen3.6): 1.3x on RTX 3090 and 4090, 1.9x on the 5090 server, 2.1x on the 5090 desktop, 1.8x on the RTX 4060 laptop, where the NVFP4 build reaches 39.3 tok/s; moving the 5090 from a server host to a dual-channel desktop costs FreeToken 4% and leaves llama.cpp with 80% of its rate
- RTX PRO 6000 (96 GB, PCIe 5.0 x16, 512 GiB DDR5, BP 51.5 GB/s, BH 178 GB/s): GLM-5.2 (753B, 40B active, 433 GB NVFP4 checkpoint) at 14.9 tok/s against llama.cpp's 7.3 on the math workload, mean TTFT 7.5 s against 7.8 s; KTransformers cannot serve it within 512 GiB of host memory
- Methodology caveats: the 3090, 4090 and 5090 servers are rented dual-socket machines capped at 6 CPU threads (8 for DeepSeek-V4-Flash) to emulate edge hosts; no repeat counts, variance or confidence intervals are reported; the baselines are edge engines only, with no vLLM or SGLang comparison; every evaluated configuration has an expert pool larger than VRAM

**Key takeaways**

- Compare offload engines on multi-turn agent traces, not single-stream benchmarks; baseline decode fell by up to 31% from single-turn to agentic serving while single-stream numbers hid it
- Profile PCIe and host-memory bandwidth on the actual machine before choosing an offload split; the paper's systems range from 11.8 to 52.7 GB/s over PCIe and 47.5 to 178 GB/s on the host
- Report worst-turn TTFT alongside the mean for agent serving; stalls above a client watchdog (OpenClaw: 120 s) make a request fail, not only slow down
- For hybrid recurrent models, where recurrent-state checkpoints sit decides whether prefix reuse survives harness edits; test tool-call-anchored checkpoints on real harness traces
- The decode and prefill gains depend on the expert pool exceeding VRAM; when the model fits on the card, the expert cache, q* split and double buffering do nothing and any speed difference comes from kernels
- Validate that the host allows large page-locked allocations before relying on the fast path; where pinning fails the engine drops to a pure-CPU expert path with far lower decode bandwidth
- Strongest practical insight: a missed expert can be computed where its weights live, so host bandwidth left over after a saturated PCIe link is usable decode work

**Relevance**

- Qwen3.8-Flash-Next is not in the paper; its support arrived later (FreeToken PR #257, disk-read n-gram table PR #311), so no paper number transfers to E30-H110..H112 in `docs/experiments/quantized-inference-experiments.md`
- On P6 the 79 GiB language model fits in VRAM, so under `--moe-strategy fused` the paper's offload mechanisms are inactive and E30-H111 measures kernels only; the semantic-aware state cache is the one mechanism that applies, and E30-H112 tests it on the agent benchmark
- The paper's PRO 6000 host is native Linux; our host is WSL2, where page-locked memory is capped, and the paper does not evaluate that platform

**Tags**

- #MoE
- #EdgeInference
- #ExpertOffloading

**Source**

- https://arxiv.org/abs/2608.16157
