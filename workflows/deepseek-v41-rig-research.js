export const meta = {
  name: 'deepseek-v41-rig-research',
  description: 'Research the best DeepSeek V4.1 Flash inference setup on the three-Blackwell workstation: rig survey, engine refresh, fit analysis, adversarial check',
  whenToUse: 'Start, resume or re-run the DeepSeek V4.1 Flash rig research; an agent whose output file is complete skips its work',
  phases: [
    { title: 'Survey', detail: 'local read-only rig inventory and bandwidth measurements' },
    { title: 'Engines', detail: 'web refresh of engine support, checkpoints and quality since 2026-09-15' },
    { title: 'Fit', detail: 'placements, decode estimates, ranked shortlist' },
    { title: 'Verify', detail: 'adversarial check of the top three shortlist entries' },
  ],
}

// Checkpointed: every agent writes its result to OUT and ends the file with DONE; a re-run skips complete files.
// Pause: stop the workflow task (TaskStop) at any time. Resume in the same session with
// Workflow({scriptPath, resumeFromRunId}); after a restart, re-run Workflow({scriptPath}) - finished agents skip.
// args: {today: 'YYYY-MM-DD', stopAfter: 'Engines' | 'Fit'} - stopAfter returns early at that phase boundary.

const ROOT = '/home/lab/workspace/learning/projects/gpu-benchmark'
const OUT = ROOT + '/reports/research/deepseek-v41'
const PRIOR = ROOT + '/references/[research] DeepSeek V4.1 Flash.md'
const TODAY = (args && args.today) || '2026-10-16'
const STOP_AFTER = args && args.stopAfter
const DONE = '<!-- complete -->'

const RESULT = {
  type: 'object',
  properties: {
    file: { type: 'string' },
    summary: { type: 'string' },
    key_findings: { type: 'array', items: { type: 'string' } },
  },
  required: ['file', 'summary', 'key_findings'],
}

const SHORTLIST = {
  type: 'object',
  properties: {
    file: { type: 'string' },
    summary: { type: 'string' },
    shortlist: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          rank: { type: 'integer' },
          engine: { type: 'string' },
          checkpoint: { type: 'string' },
          placement: { type: 'string' },
          est_decode_tok_s: { type: 'string' },
          basis: { type: 'string' },
          blockers: { type: 'array', items: { type: 'string' } },
          claims_to_verify: { type: 'array', items: { type: 'string' } },
        },
        required: ['rank', 'engine', 'checkpoint', 'placement', 'est_decode_tok_s', 'basis', 'blockers', 'claims_to_verify'],
      },
    },
  },
  required: ['file', 'summary', 'shortlist'],
}

const VERDICT = {
  type: 'object',
  properties: {
    file: { type: 'string' },
    rank: { type: 'integer' },
    verdict: { type: 'string', enum: ['holds', 'weakened', 'refuted'] },
    corrections: { type: 'array', items: { type: 'string' } },
    summary: { type: 'string' },
  },
  required: ['file', 'rank', 'verdict', 'corrections', 'summary'],
}

const RIG = `Workstation (WSL2 on Windows, driver 616.92, all cards sm_120, AMD Ryzen Threadripper PRO 7975WX 32 cores, 503 GB host RAM):
- nvidia-smi index 0: RTX PRO 4000 Blackwell 24 GB - held by another project's process (20,490 MiB); no CUDA work on it
- nvidia-smi index 1: RTX PRO 6000 Blackwell Max-Q 96 GB, PCIe Gen5 x16 - the primary card; at 18:53 another project's process (.venv-moge/bin/python src/smoke.py, pid 1591809) held 26,336 MiB on it - do not stop it
- nvidia-smi index 2: RTX PRO 5000 72GB Blackwell, PCIe Gen5 running x8 - drives the Windows display; on 2026-10-16 the Star Colonel approved it for joint use with the RTX PRO 6000 for this model; keep CUDA work on it short and leave about 2 GiB for the display
- No GPU peer-to-peer under WSL2 (NCCL stages through host shared memory, busbw 25.8 GB/s, 74 us latency floor; tensor parallel across two cards ran at about 0.5x one card, rounds E23/E24; a layer split moves only one hidden-state vector per token between cards)
- CUDA selection: export CUDA_DEVICE_ORDER=PCI_BUS_ID before CUDA_VISIBLE_DEVICES, both before importing torch`

const COMMON = `You are one agent of a research workflow on the DeepSeek V4.1 Flash model for the workstation below. Today is ${TODAY}.

${RIG}

The prior research note, dated 2026-09-15, is ${PRIOR}. Read it first; your job extends and corrects it.

Rules:
- Tools: Bash, Read, Write, Grep, Glob, WebSearch, WebFetch only (load the web tools with ToolSearch if needed); no MCP tools
- Do not install, download or start any inference engine; do not write outside ${OUT} and ${ROOT}/logs
- Every fact carries its source: a URL for web facts (state it was read on ${TODAY}), the exact command for local facts
- Mark each number as measured (by whom, on which hardware) or claimed or estimated
- Literal technical English, no metaphors; tables for anything past three numbers
- No pkill -f or pgrep -f; foreground sleep is blocked`

function checkpointed(file, task) {
  return `${COMMON}

Output file: ${file}

Checkpoint rule: first check whether the output file exists and its last line is exactly ${DONE}. If it does, the work is already done: do not repeat it - read the file and return the result from it. Otherwise do the task below, write the full result to the output file (create the folder if missing), end the file with the line ${DONE}, and only then return.

Task:
${task}`
}

const SURVEY_TASK = `Survey this workstation for serving a 500 GB-class mixture-of-experts model with experts split across GPU VRAM, host RAM and NVMe. Read-only inventory plus short measurements (each under 2 minutes, output teed to ${ROOT}/logs/deepseek-v41-survey-<name>.log).

A first run of this survey was stopped at 18:50 after it had logged results to ${ROOT}/logs/deepseek-v41-survey-{cpu,disks,gpu,memory,nvme-read,pcie-copy,ram-bw}.log (measured 18:43-18:50 while the RTX PRO 6000 was free). Read those logs first and reuse every result they hold; repeat a measurement only when its log is missing or incomplete. Write new results to new log names; do not overwrite those logs.

Added after the stop (the RTX PRO 5000 is now approved):
- Host-to-device and device-to-host copy on the RTX PRO 5000 alone (CUDA_VISIBLE_DEVICES=2), same method as the RTX PRO 6000 log, confirming the device name first; its link reports Gen5 x8
- Both cards at the same time: two processes, one per card, pinned host-to-device copies started together, to show whether the two links share upstream bandwidth; note that another project's process holds 26 GB on the RTX PRO 6000 and may disturb the result
- In the first run the RTX PRO 6000 showed 43-46% utilization and 195 W with 1,030 MiB used and no WSL process on it; record whether that load is still there (nvidia-smi utilization and power for all cards), since a Windows-side process cannot be seen from WSL

Inventory:
- GPUs: nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,power.limit,clocks.max.sm,clocks.max.mem,memory.total,memory.used --format=csv; nvidia-smi topo -m; driver and CUDA versions; the published memory bandwidth of each card model
- CPU: lscpu - model, sockets, cores, threads, NUMA nodes, cache sizes, and the flags avx512f, avx512_bf16, avx512_vnni, avx512_fp16, amx_tile, amx_bf16, amx_int8, avx_vnni
- Memory: free -g, /proc/meminfo (MemTotal, HugePages_*), ulimit -l, /dev/shm size, transparent hugepage mode; the WSL config in /mnt/c/Users/*/.wslconfig if readable (say if not)
- Disks: lsblk, df -h for /, /home/lab/.cache and /mnt/nas-shared; which device holds /home/lab/.cache and its free space; the NVMe model if visible

Measurements:
- Host RAM bandwidth: single-thread and all-thread read and copy GB/s, with an installed tool (sysbench, mbw, stream) or a numpy/torch CPU script in the base conda python3; state thread count and buffer size (4 GiB or more)
- NVMe sequential read: dd with iflag=direct, bs=64M, 16 GiB, from an existing large file on the cache disk (for example a pack under /home/lab/.cache/strata-data); never write a test file larger than 1 GiB
- Host-to-device and device-to-host copy on the RTX PRO 6000 (already in the first-run log): base conda python3 (torch 2.12.0+cu130) with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 exported before import; confirm torch.cuda.get_device_name(0) names the RTX PRO 6000 before measuring; 2 GiB pinned and 2 GiB pageable buffers, 10 copies each direction, GB/s
- Pinned host memory: do NOT probe the limit and never allocate in a loop until failure; report the known evidence instead - Strata pinned a 46.84 GiB expert arena (${ROOT}/docs/recipes/r13-qwen38-flash-next-strata.md) and FreeToken held 63.3 GiB (${ROOT}/docs/recipes/r11-qwen38-flash-next-freetoken.md)

Write a markdown report: inventory tables, measurement table (value, unit, command), and a closing list of the bandwidth tiers (VRAM, PCIe per card, host RAM, NVMe) that a decode-speed estimate needs.`

const ENGINE_TASKS = [
  {
    key: 'datacenter-engines',
    task: `Scope: vLLM, SGLang, TensorRT-LLM and their kernel libraries (FlashInfer, FlashMLA, DeepGEMM, DeepEP) for DeepSeek V4.1 Flash.
- Current V4.1 Flash support per engine, latest releases and nightlies
- sm_120 status: vLLM issues #56837 (no FlashInfer SM120 sparse-MLA decode kernel for topk 1152) and #56892 (CUDA graph capture fails on SM120), SGLang issue #31578 (SM120 sparse prefill); fixes merged since 2026-09-15
- CPU or host offload in these engines that applies to this model: expert offload, --cpu-offload-gb, hierarchical caches, Engram table placement
- Multi-card options across unequal cards (96 GB + 72 GB + 24 GB): pipeline parallel with uneven layer split, expert parallel; whether any works under WSL2 without peer-to-peer
- Deployments with measured numbers on RTX PRO 6000 Blackwell or RTX 5090 cards (for example github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000 and any 1-2 card setups)`,
  },
  {
    key: 'hybrid-engines',
    task: `Scope: engines that split a mixture-of-experts model between GPU and CPU or host RAM, for DeepSeek V4.1 Flash.
- KTransformers (github.com/kvcache-ai/ktransformers): V4 and V4.1 support, CPU expert kernels and the instruction sets they need (AMX, AVX-512), GPU attention path, measured numbers on one 96 GB or 32 GB Blackwell card plus host RAM
- FreeToken PR #460 (github.com/FlashML-org/FreeToken/pull/460, branch feat/deepseek-v4_1-flash): merged or not, changes since 2026-09-15, numbers on any card, CUDA graphs, MTP or DSpark, pinned-memory needs under WSL2
- llama.cpp (PR #28696 conversion and any inference PR), ik_llama.cpp, fastllm, and any other hybrid engine with V4.1 Flash support
- For each engine: how it places routed experts, shared experts, attention, KV cache and the Engram tables across VRAM, host RAM and disk; minimum host RAM; whether it can use more than one GPU`,
  },
  {
    key: 'specialised-engines',
    task: `Scope: DeepSeek-specific and newly released engines for DeepSeek V4.1 Flash.
- DwarfStar ds4 (github.com/antirez/ds4, docs/MODELS.md, docs/CUDA_MULTI_GPU.md): V4.1 on discrete CUDA cards, multi-card pipeline execution for V4.1, NVMe expert streaming on CUDA, Engram handling, measured numbers
- Strata (github.com/Niko1221/Strata): any DeepSeek family support or plan
- DeepSeek's own releases relevant to workstation inference (inference code, FlashMLA or DeepEP updates for sm_120 consumer and workstation Blackwell)
- Any engine or fork released since 2026-09-15 that targets V4.1 Flash on workstation cards
- Reports (GitHub issues, discussions, blog posts, Reddit r/LocalLLaMA) of V4.1 Flash on one RTX PRO 6000 or RTX 5090 plus host RAM, with numbers and configuration`,
  },
  {
    key: 'checkpoints-quality',
    task: `Scope: every downloadable DeepSeek V4.1 Flash checkpoint and its quality.
- Official deepseek-ai/DeepSeek-V4.1-Flash; community NVFP4 (LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4); GGUF variants (JigSawPT, unsloth, bartowski, ubergarm and others); DwarfStar ds41f-q2 and ds41f-q4; AWQ, GPTQ, AutoRound, MXFP4; expert-pruned variants (REAP or similar); variants with quantised Engram tables
- For each: total bytes from the Hugging Face API (https://huggingface.co/api/models/<repo>?blobs=true), precision of routed experts, shared experts, attention and Engram, which engines load it, upload date
- Published quality evaluations of each against the official checkpoint (benchmarks, perplexity, KL divergence), and the official V4.1 Flash benchmark results as the reference`,
  },
]

const FIT_TASK = `Inputs: the rig survey ${OUT}/01-rig-survey.md, the engine reports ${OUT}/02-*.md, and the prior note.

Placement rules: the main configuration is the RTX PRO 6000 (96 GB, Gen5 x16) and the RTX PRO 5000 (72 GB, Gen5 x8, drives the display - reserve about 2 GiB on it) together, approved by the Star Colonel on 2026-10-16. Show the RTX PRO 6000 alone as the comparison. Treat the RTX PRO 4000 (24 GB) as unavailable now and show separately what it adds if freed. Plan with the full RTX PRO 6000 even though another project's process held 26 GB on it during the survey. A model above 256 GB goes into host RAM only with the Star Colonel's approval - state it on every placement that needs it. Weights are never read from the NAS share during inference; an NVMe copy is allowed when the engine memory-maps weights.

Task:
- List every engine and checkpoint combination from the reports that runs now or is close to running on sm_120 under WSL2
- For each: placement (GiB on each GPU, host RAM, NVMe), context capacity, startup estimate
- Decode estimate: bytes read per token from each tier (16B active parameters in decode, 6 of 384 routed experts per layer plus the shared expert, Engram lookups, attention and KV) divided by the measured bandwidth of that tier; give a tok/s range and show the arithmetic; compare with any measured number from the reports
- Rank by expected single-user decode speed, then by feasibility (merged code, kernel support, effort)
- Shortlist the top five with blockers and the specific claims a skeptic must check
- Write the analysis to the output file`

function verifyTask(entry) {
  return `Adversarial check of shortlist entry ${entry.rank} from ${OUT}/03-fit-analysis.md:
- engine: ${entry.engine}
- checkpoint: ${entry.checkpoint}
- placement: ${entry.placement}
- estimated decode: ${entry.est_decode_tok_s} (basis: ${entry.basis})
- blockers named: ${entry.blockers.join('; ') || 'none'}
- claims to check: ${entry.claims_to_verify.join('; ') || 'none'}

Try to refute the entry. Re-read each cited source (WebFetch), confirm the engine supports sm_120, this checkpoint and this placement under WSL2, and redo the bandwidth arithmetic with the measured numbers in ${OUT}/01-rig-survey.md. A claim you cannot confirm counts against the entry. Verdict: holds, weakened or refuted, with each correction stated and sourced. Write the check to the output file.`
}

phase('Survey')
log(`Outputs in ${OUT}; complete files are skipped on re-run`)
const surveyP = agent(checkpointed(`${OUT}/01-rig-survey.md`, SURVEY_TASK), {
  label: 'survey:rig', phase: 'Survey', schema: RESULT,
})
const engineP = ENGINE_TASKS.map(e => agent(checkpointed(`${OUT}/02-${e.key}.md`, e.task), {
  label: `engines:${e.key}`, phase: 'Engines', schema: RESULT,
}))
const [survey, ...engines] = await Promise.all([surveyP, ...engineP])
if (!survey || engines.some(e => !e)) log('An agent of the survey or engine phase returned nothing; the fit analysis reads whatever files exist')
if (STOP_AFTER === 'Engines') return { survey, engines, stoppedAfter: 'Engines' }

phase('Fit')
const fit = await agent(checkpointed(`${OUT}/03-fit-analysis.md`, FIT_TASK), {
  label: 'fit:analysis', phase: 'Fit', schema: SHORTLIST,
})
if (!fit) return { survey, engines, fit: null }
if (STOP_AFTER === 'Fit') return { survey, engines, fit, stoppedAfter: 'Fit' }

phase('Verify')
// The Star Colonel excluded 2-bit checkpoints on 2026-10-16
const TWO_BIT = /2-bit|IQ2|Q2_K|ds41f-q2/i
const excluded = fit.shortlist.filter(e => TWO_BIT.test(`${e.engine} ${e.checkpoint}`))
if (excluded.length) log(`Excluded as 2-bit: ${excluded.map(e => `rank ${e.rank} ${e.engine}`).join('; ')}`)
const eligible = fit.shortlist.filter(e => !TWO_BIT.test(`${e.engine} ${e.checkpoint}`))
const top = eligible.slice().sort((a, b) => a.rank - b.rank).slice(0, 3)
if (eligible.length > 3) log(`Verifying the top 3 of ${eligible.length} eligible shortlist entries; the rest are not checked`)
const verdicts = await parallel(top.map(entry => () =>
  agent(checkpointed(`${OUT}/04-verify-rank${entry.rank}.md`, verifyTask(entry)), {
    label: `verify:rank${entry.rank}`, phase: 'Verify', schema: VERDICT,
  })))

return { survey, engines, fit, verdicts: verdicts.filter(Boolean) }
