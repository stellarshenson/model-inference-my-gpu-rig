# Flagged hypotheses backlog

**NOT the canonical experiments log.** This is a staging doc for pre-registered-but-unexecuted candidate rounds, split off from `quantized-inference-experiments.md`. Nothing here has run. A round enters the canonical log (claiming its reserved E-number) only when the Star Colonel gives the run order; until then the E-numbers below are provisional reservations.

Reservation state (canonical log ends at E29-H105): plan files reserve E30 (H106-H115, engines), E31 (H116-H120, DeBERTa), E32 (H121-H125, DwarfStar). This doc reserves **E33 (H126-H130)**, **E34 (H131-H134)** and **E35 (H135-H137)**.

Discipline carried over: in-session baselines primary; every build/kernel gets an sm_120 kill-at-gate; delta form against the campaign law; nothing perturbs a live production run.

---

## E33 - vLLM serving optimization (H126-H129)

**Origin**: the live vLLM run serving `openai/gpt-oss-120b` (port 8010, `--max-model-len 32768 --gpu-memory-utilization 0.9`, single P6) for the Knowledge Graph Foundry extraction pipeline (`/home/lab/workspace/learning/projects/knowledge-graph-foundry`), observed 2026-07-09 during its r29 extraction chain.

**Observed regime** (client `extraction.concurrency: 8` from `config-r29-v2.yml`): Running 8, Waiting 0, GPU KV cache 15%, prefix-cache hit 13%, 99% GPU util, 88.8 GB resident. Aggregate generation ~213-265 tok/s across 8 streams - only ~1.07x the campaign's bs=1 record of 242 tok/s (E24-H81). Eight concurrent streams yield barely more than one; KV is 85% idle with zero queue. Compute-saturated, capacity-idle - the anomaly this round separates.

**Applicability**: vLLM-resident regime (not offloaded). Distinct engine and regime from E34.

**Hard constraint**: none of these may run against the live endpoint (would corrupt the KGF r29 chain). Each runs on a scratch corpus, a second endpoint, or after r29 completes.

| ID | Serving lever under test (claim) | Lever (one knob) | Prediction | Falsifier (acceptance bar) | Verdict |
|----|----|----|----|----|----|
| E33-H126 | The extraction endpoint gets near-zero concurrency scaling - 8 streams ≈ 1 stream - so raising concurrency alone buys little | `extraction.concurrency` 8 → 16 → 24, same corpus, same server | aggregate barely rises (99% util = already compute-bound); real chance it is flat | Refuted unless aggregate ≥ 1.3x the 8-way baseline at some concurrency ≤ 24 with p50 latency ≤ 2x - else the compute wall is confirmed | pending |
| E33-H127 | Bursty prefill is stalling decode - smoothing it recovers the lost concurrency scaling | tune `--max-num-batched-tokens` / chunked-prefill on a scratch endpoint, fixed 8-way load | steadier prompt throughput lifts aggregate decode ≥ 1.3x | Refuted unless aggregate ≥ 1.3x the untuned 8-way baseline at equal fidelity | pending |
| E33-H128 | KGF's stable purpose+schema prefix is not being cached - reordering the prompt makes APC catch it | move the invariant purpose+schema+recipe block to the front of the extraction prompt | prefix-cache hit 13% → ≥ 40%, prefill tokens/s down ≥ 25% | Refuted unless hit-rate ≥ 40% AND prefill-token reduction ≥ 25% at identical extractions | pending |
| E33-H129 | The idle P4 can run a second independent extraction replica at zero P2P cost | add a gpt-oss-120b expert-offload replica on P4 (E24-H83 regime, no tensor-parallel → no-P2P law does not bite) | P4 replica adds ≥ 25 tok/s aggregate extraction without slowing the P6 replica | Refuted unless total aggregate ≥ 1.2x P6-alone with P6 per-stream unharmed; killed if P4 offload will not co-exist with the resident NLI model | pending |
| E33-H130 | fp8 KV cache and CPU KV-offload only pay off once concurrency is pushed until the endpoint is KV-bound - not in today's compute-bound, KV-15% regime | `--kv-cache-dtype fp8` (and `--kv-offloading-size` / `--kv-offloading-backend` if needed) while ramping `extraction.concurrency` past the H126 point | fp8 doubles the KV budget, but 99% util says compute is the wall - predicted near-null unless H126 turns KV into the limit | Refuted unless fp8 KV lets a higher concurrency reach ≥ 1.2x the H126 best aggregate at equal fidelity; predicted-null otherwise | pending |

H126/H127 are a diagnostic pair (one confirms the compute wall, the other tries to break it); H128 is the cheapest real win (prompt reorder, ~free); H129 puts the idle 24 GB card to work; H130 is a conditional KV lever, only live if the concurrency ramp turns KV-bound.

---

## E34 - Fable / llama.cpp MoE-offload internals (H130-H133)

**Origin**: a video walkthrough of using Fable (claude-fable-5) to optimize llama.cpp for offloaded-MoE inference on a 12 GB RTX 3060 + PCIe 4.0, 35B MoE (~3B active). Four optimizations; two worked (token-identical +64.5% prefill on his hardware), two failed with instructive reasons. Public fork available.

**Mechanisms surfaced** (a regime the campaign works in but a metric it never measured):
- Offloaded-MoE **prefill** is PCIe-copy-bound, GPU idle ~41.7% (llama.cpp pulls ~all experts RAM→VRAM past a batch threshold, GPU idles during the copy). The campaign only ever measured offload **decode** (E24-H83, tg128 32.35 tok/s). Prefill is the gap
- Two token-identical patches: a dead `mmap`-pin path (pins only expert weights → no-mmap transfer speed with instant load, +21%); prefetch the whole expert layer during attention instead of waiting for the router (idle 41.7% → 2.8%). Combined +64.5% prefill on PCIe4
- Speculation on offloaded MoE degrades with draft length - verifying N drafted tokens needs the union of experts across all N, ballooning toward all experts. Cap draft 2-3 → +23% decode. Refines the campaign speculation law (E29-H105 tested resident models only)
- CPU+GPU same-layer co-compute failed 14x slower on PCIe4; author predicts it pays off on **PCIe 5 / NVLink**

**Hardware pivot**: both Blackwell cards here are **PCIe 5.0 x16** (verified) - 2x the video's PCIe 4.0. The overlap/pin wins will likely be **smaller** here (a faster bus leaves less copy-idle to reclaim), but the co-compute split that failed for him becomes a live, invited hypothesis for us.

**Applicability**: MoE-**offload** regime only - P4 (24 GB) running gpt-oss-120b `--n-cpu-moe` (E24-H83), or any model too big for P6's 96 GB. Irrelevant to P6-resident serving and to the E33 vLLM track.

**Execution precondition**: these are llama.cpp source patches (build/apply gate, like the E30/E32 engine gates); fetching/building the public fork is an execution step.

| ID | Optimization under test (claim) | Lever (one knob) | Prediction | Falsifier (acceptance bar) | Verdict |
|----|----|----|----|----|----|
| E34-H131 | The dead `mmap`-pin path (pins only expert weights) gives no-mmap transfer speed with instant load, on our offload setup | enable the pin path (env var / dead code) on llama.cpp `--n-cpu-moe` gpt-oss-120b, P4, vs mainline | prefill up, but < the video's +21% because PCIe5 copy is already fast | Refuted unless prefill pp ≥ 1.10x mainline with instant load retained | pending |
| E34-H132 | Prefetching the expert layer during attention (the video's headline) lifts our offload prefill too - less, on the faster bus | apply the overlap-prefetch patch, P4 `--n-cpu-moe` gpt-oss-120b, vs mainline prefill | prefill pp ≥ 1.25x (video got 1.36x overlap-alone / 1.645x combined on PCIe4); GPU-idle drops from a measured baseline | Refuted unless prefill pp ≥ 1.25x mainline at token-identical output | pending |
| E34-H133 | On offloaded MoE, short speculative drafts win and long ones regress - the expert-union balloon (extends the speculation law to the offload regime) | speculative draft length {2,3,8} on P4-offloaded gpt-oss-120b decode | draft 2-3 ≥ 1.2x no-spec; draft ≥ 8 < 1.0x (regresses) | Refuted unless draft 2-3 ≥ 1.2x no-spec AND a long draft is shown to regress | pending |
| E34-H134 | The CPU+GPU same-layer co-compute that failed on PCIe4 pays off on our PCIe5 Blackwell - the author's own prediction | split expert compute CPU+GPU on one layer, P4-offload decode, vs pure CPU-offload | PCIe5 x16 (2x his bus) flips his 14x-slower loss into a win | Refuted unless co-compute ≥ 1.15x pure-offload decode; killed if it still regresses (bus still the wall) | pending |

H134 is the one genuinely novel result available to us and not to him, because of the bus. It is the same physics bet as E35-H136, one via a source patch, the other via a stock vLLM flag.

---

## E35 - offload mechanism bake-off: vLLM-native vs llama.cpp (H135-H137)

**Origin**: vLLM 0.24.0 (`/home/lab/venvs/vllm`) exposes selective expert offload (`--cpu-offload-params experts`) and a native async-prefetch backend (`--offload-backend prefetch` + `--offload-group-size` / `--offload-prefetch-step`) that already implements the overlap trick Fable hand-patched into llama.cpp (E34). So the offload question is a mechanism bake-off with no patching for the vLLM arm.

**The mechanism gap**: vLLM always computes experts on the GPU (streams weights up each forward pass, via UVA zero-copy or async prefetch); it never CPU-executes experts. llama.cpp CPU-executes resident experts in decode (zero PCIe copy per token) and only pulls them to GPU in prefill. So the prediction splits by phase - prefill favours whichever hides the copy best (both can); decode favours CPU-execution unless the PCIe5 bus (~63 GB/s, 2x the Fable video's PCIe4) is fast enough to make GPU-streaming win.

**Applicability**: MoE-offload regime, P4 24 GB gpt-oss-120b (`--cpu-offload-gb ~48 --cpu-offload-params experts` for vLLM; `--n-cpu-moe` for llama.cpp). Carries an sm_120 kill-at-gate for the vLLM offload backends (untested on Blackwell). Cross-links E24-H83 (llama.cpp decode frontier) and E34-H132/H134.

| ID | Offload mechanism under test (claim) | Lever (one knob) | Prediction | Falsifier (acceptance bar) | Verdict |
|----|----|----|----|----|----|
| E35-H135 | vLLM's native prefetch-offload matches Fable-patched llama.cpp on prefill - both hide the RAM→VRAM copy | `--offload-backend prefetch --offload-params experts` vs Fable-llama.cpp, P4 gpt-oss-120b prefill | within ±15% (both overlap the copy; PCIe5 leaves little idle) | Refuted unless vLLM prefetch-offload prefill ≥ 0.85x Fable-llama.cpp; killed-at-gate if the vLLM offload backend fails on sm_120 | pending |
| E35-H136 | On decode, llama.cpp CPU-execution still beats vLLM GPU-streaming even on PCIe5 - per-token bandwidth is the wall | engine (vLLM prefetch-offload vs llama.cpp `--n-cpu-moe`), P4 decode | llama.cpp decode > vLLM offload decode (CPU-exec pays no per-token copy) | Refuted unless llama.cpp decode ≥ 1.2x vLLM offload decode - else PCIe5 has closed the gap (heresy: GPU-streaming wins) | pending |
| E35-H137 | vLLM's prefetch backend earns its keep over its own naive UVA zero-copy | `--offload-backend prefetch` vs `uva`, identical offloaded config, P4 | prefetch ≥ 1.2x uva (latency hidden, not just zero-copied) | Refuted unless prefetch ≥ 1.2x uva throughput at equal output | pending |

H136 is the physics bet - the same PCIe5 question as E34-H134 (co-compute), testable with a stock vLLM flag instead of a fork.

---

## When greenlit (per round, on the run order)

1. Confirm the round's build/config precondition (E33: scratch endpoint or post-r29 window; E34: llama.cpp fork builds on sm_120; E35: vLLM offload backends run on sm_120)
2. Pre-register the round into `quantized-inference-experiments.md`, claiming its reserved E-number with byte-frozen Hypothesis / Lever / Mechanism / Prediction / Acceptance bar; add rows to the research-at-a-glance table
3. Re-measure the in-session baseline on this hardware before judging any bar
4. Run on the chosen executor tier; record immutable verdicts; update the SOTA doc + re-export the my-gpu skill
