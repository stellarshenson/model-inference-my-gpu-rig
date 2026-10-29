export const meta = {
  name: 'glm-53-flash-rig-research',
  description: 'Research the best GLM-5.3-Flash inference setup on the three-Blackwell workstation and compare it with DeepSeek V4.1 Flash: model facts, engines, checkpoints, fit, adversarial check',
  whenToUse: 'Start, resume or re-run the GLM-5.3-Flash rig research; an agent whose output file is complete skips its work',
  phases: [
    { title: 'Research', detail: 'web research: model facts and quality, datacenter engines, hybrid and local engines incl. Strata, deployment recipes, checkpoints' },
    { title: 'Fit', detail: 'placements, decode estimates, ranked shortlist, comparison with DeepSeek V4.1 Flash' },
    { title: 'Verify', detail: 'adversarial check of the top three shortlist entries' },
  ],
}

// Checkpointed: every agent writes its result to OUT and ends the file with DONE; a re-run skips complete files.
// Pause: stop the workflow task (TaskStop) at any time. Resume in the same session with
// Workflow({scriptPath, resumeFromRunId}); after a restart, re-run Workflow({scriptPath}) - finished agents skip.
// args: {today: 'YYYY-MM-DD', stopAfter: 'Research' | 'Fit'} - stopAfter returns early at that phase boundary.
// The rig survey is reused from the DeepSeek V4.1 Flash research (model-independent).

const ROOT = '/home/lab/workspace/learning/projects/gpu-benchmark'
const OUT = ROOT + '/reports/research/glm-53-flash'
const DS = ROOT + '/reports/research/deepseek-v41'
const SURVEY = DS + '/01-rig-survey.md'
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

const RIG = `Workstation (WSL2 in a Docker container on Windows, driver 616.92, all cards sm_120, AMD Ryzen Threadripper PRO 7975WX 32 cores with AVX-512 and no AMX, 503 GB host RAM). Full measured survey: ${SURVEY}. Key numbers: host RAM read 136-150 GB/s (32 threads); pinned copies PRO 6000 56.7 GB/s (Gen5 x16), PRO 5000 28.8 GB/s (Gen5 x8), both at once 71.7-73.2 GB/s; cache disk is a Hyper-V virtual disk, 3.3-4.2 GB/s sequential, 1.3 TB free; pinned host memory proven up to 46.84 GiB, limit unknown (FreeToken caps its pin budget at 40% of RAM under WSL2).
- nvidia-smi index 0: RTX PRO 4000 Blackwell 24 GB (672 GB/s) - held by another project; unavailable
- nvidia-smi index 1: RTX PRO 6000 Blackwell Max-Q 96 GB (1,792 GB/s) - primary card; other projects sometimes hold up to 26 GiB on it
- nvidia-smi index 2: RTX PRO 5000 72GB Blackwell (1,344 GB/s) - drives the Windows display (reserve about 2 GiB); the Star Colonel approved it jointly with the PRO 6000 for DeepSeek V4.1 Flash on 2026-10-16; for GLM the pair is the planning configuration, and running GLM on it needs the Star Colonel's confirmation
- No GPU peer-to-peer under WSL2 (NCCL through host shared memory, 25.8 GB/s, 74 us latency floor; tensor parallel across two cards ran at about 0.5x one card, rounds E23/E24; a layer split moves one hidden-state vector per token between cards)
- The Star Colonel excluded 2-bit checkpoints: list them only as existing, never recommend them`

const COMMON = `You are one agent of a research workflow on the GLM-5.3-Flash model (Hugging Face zai-org/GLM-5.3-Flash) for the workstation below. Today is ${TODAY}.

${RIG}

Known starting points, to be verified, not trusted: Hugging Face API (read ${TODAY}) - created 2026-08-25, MIT license, not gated, 321,323,031,390 parameters (F8_E4M3 314.4B, BF16 6.9B, F32 0.3M), 74 files, 328,366,173,639 bytes. Third-party pages claim about 18B active parameters, 45 layers, 8 of 288 routed experts per token, architecture glm5_next with hybrid sparse and linear attention, a vision path, and a context of 256k or 1,048,576 tokens.

The DeepSeek V4.1 Flash research of ${TODAY} on the same workstation is in ${DS}/ (01-rig-survey.md, 02-*.md, 03-fit-analysis.md, 04-verify-rank{2,3,4}.md). Its checked single-user decode estimates on this host: FreeToken on the PRO 6000 alone 18.9 tok/s (13.1-33.9), vLLM + EXL3 3.0 bpw across both cards 23.3 (15.2-50.6), ik_llama.cpp Q3_K_M across both cards 22.5 (17.0-33.2). Reuse its findings on engines and sm_120 kernels where they apply; do not repeat that research.

Rules:
- Tools: Bash, Read, Write, Grep, Glob, WebSearch, WebFetch only (load the web tools with ToolSearch if needed); no MCP tools
- Do not install, download model weights or start any inference engine; reading config.json, model cards, safetensors or GGUF headers by HTTP range request and the Hugging Face API is allowed; do not write outside ${OUT} and ${ROOT}/logs
- Every fact carries its source: a URL for web facts (state it was read on ${TODAY}), the exact command for local facts; prefer primary sources (model card, config.json, GitHub code, PRs, issues, release notes) over blogs
- Mark each number as measured (by whom, on which hardware) or claimed or estimated; never present an estimate as a fact
- Literal technical English, no metaphors; tables for anything past three numbers
- No pkill -f or pgrep -f; foreground sleep is blocked`

function checkpointed(file, task) {
  return `${COMMON}

Output file: ${file}

Checkpoint rule: first check whether the output file exists and its last line is exactly ${DONE}. If it does, the work is already done: do not repeat it - read the file and return the result from it. Otherwise do the task below, write the full result to the output file (create the folder if missing), end the file with the line ${DONE}, and only then return.

Task:
${task}`
}

const RESEARCH_TASKS = [
  {
    key: 'model-facts-quality',
    task: `Scope: what GLM-5.3-Flash is and how good it is.
- Architecture from the official config.json and model card: layers, hidden size, routed and shared experts per layer, experts per token, expert intermediate size, dense layers, attention type per layer (sparse, linear, full), KV cache bytes per token, MTP or draft layers, vision encoder, context length, active parameters per token
- Derived per-token bytes: routed-expert bytes and dense bytes read per decoded token at FP8, 4-bit and 3-bit (show the arithmetic from the config)
- Official checkpoint precision layout (which tensors are FP8, BF16), recommended sampling and chat template, reasoning modes
- Published quality: official benchmark table, and every benchmark where GLM-5.3-Flash and DeepSeek V4.1 Flash appear side by side (coding, agentic, tool use, reasoning, long context); independent evaluations if any
- Release history: GLM-5.3-Flash versus GLM-5.3 and other GLM-5.x models, and any later revision of the Flash checkpoint`,
  },
  {
    key: 'datacenter-engines',
    task: `Scope: vLLM, SGLang, TensorRT-LLM and their kernel libraries (FlashInfer, FlashMLA, DeepGEMM, flash-linear-attention or similar) for GLM-5.3-Flash.
- Support status per engine (merged PR, release, nightly), the architecture name they register, and which attention kernels the model needs
- sm_120 status of each needed kernel (sparse attention, linear attention, FP8 block GEMM, MoE GEMM); open issues on RTX PRO 6000, RTX 5090 or other sm_120 cards
- Uneven pipeline parallel across a 96 GB and a 72 GB card (VLLM_PP_LAYER_PARTITION, SGLANG_PP_LAYER_PARTITION); expert or weight offload to host RAM; behaviour under WSL2 (pinned memory, UVA)
- Published measured runs on RTX PRO 6000, RTX 5090 or other workstation Blackwell cards with configuration and numbers`,
  },
  {
    key: 'hybrid-local-engines',
    task: `Scope: engines for one or two workstation GPUs plus host RAM, for GLM-5.3-Flash.
- Strata (github.com/Niko1221/Strata): this workstation serves Qwen3.8-Flash-Next on it (${ROOT}/docs/recipes/r13-qwen38-flash-next-strata.md; local checkout ${ROOT}/tmp/strata, read-only). Check its model families (setup.sh --family), docs, issues and discussions for GLM-5.3-Flash support or plans; its owner said on 2026-10-02 that DeepSeek is "not on the roadmap now"
- FreeToken (github.com/FlashML-org/FreeToken), KTransformers, llama.cpp, ik_llama.cpp, ExLlamaV3 / TabbyAPI, fastllm, and any other engine with GLM-5.3-Flash support, including engines built for one model family
- For each: support status (merged or not), how it places routed experts, attention, KV cache across VRAM, host RAM and disk; multi-GPU support (layer split across unequal cards); sm_120 status and open defects; WSL2 notes
- Published measured numbers on one or two GPUs plus host RAM (decode tok/s, prefill, context, hardware)`,
  },
  {
    key: 'deployment-recipes',
    task: `Scope: published recipes for running GLM-5.3-Flash locally or on workstation cards.
- The model card deployment section, Z.ai documentation, engine recipe pages (vLLM recipes, SGLang cookbook), Unsloth, AtomicChat, LM Studio and Ollama guides, Hugging Face discussions on zai-org/GLM-5.3-Flash, GitHub repositories with deployment scripts, Reddit r/LocalLLaMA posts, blog posts
- For each recipe: engine and version, checkpoint, exact commands and flags, hardware (cards, host RAM, OS), context, and measured numbers with who measured them
- Mark which recipes apply to sm_120 cards under WSL2, and which need hardware this workstation lacks (NVLink, more VRAM, AMX, native Linux)
- Compare the best applicable recipe with this workstation's own recipes in ${ROOT}/docs/recipes/ (r10 vLLM, r11 FreeToken, r13 Strata for Qwen3.8-Flash-Next; r6 gpt-oss-120b; r7 dual-card capacity) and say which of our recipes a GLM-5.3-Flash recipe would extend`,
  },
  {
    key: 'checkpoints-quality',
    task: `Scope: every downloadable GLM-5.3-Flash checkpoint and its quality.
- Official FP8 and any official BF16 or quantised release; community NVFP4, MXFP4, AWQ, GPTQ, AutoRound, EXL3 (by bpw), GGUF (Q3, Q4, Q5, Q6, Q8 and IQ variants), expert-pruned variants; 2-bit files are listed only as existing
- For each: total bytes from the Hugging Face API (https://huggingface.co/api/models/<repo>?blobs=true), precision of routed experts, dense layers and attention, which engines load it, upload date
- Published quality of each against the official checkpoint (KL divergence, perplexity, benchmarks) and the protocol used`,
  },
]

const FIT_TASK = `Inputs: the rig survey ${SURVEY}, the five reports ${OUT}/02-*.md, and the DeepSeek V4.1 Flash fit and checks in ${DS}/03-fit-analysis.md and ${DS}/04-verify-rank*.md.

Placement rules: the planning configuration is the RTX PRO 6000 and RTX PRO 5000 together (reserve about 2 GiB on the PRO 5000 for the display; running GLM on the pair needs the Star Colonel's confirmation). Show the RTX PRO 6000 alone as the comparison. Treat the RTX PRO 4000 as unavailable and show separately what it adds if freed. A model above 256 GB goes into host RAM only with the Star Colonel's approval - state it on every placement that needs it. Weights are never read from the NAS share during inference. No 2-bit checkpoint.

Task:
- List every engine and checkpoint combination from the reports that runs now or is close to running on sm_120 under WSL2
- For each: placement (GiB on each GPU, host RAM, disk), whether everything fits in VRAM, context capacity, startup estimate
- Decode estimate: bytes read per token from each tier (from the model-facts report) divided by the measured bandwidth of that tier, with an efficiency factor taken from a measured run on this workstation (for example gpt-oss-120b 242 tok/s in E24-H81, Qwen3.8 on Strata 187 tok/s in r13, Mistral-Large layer split 11.2 tok/s in E23-H77 - read ${ROOT}/docs/quantized-inference-sota.md and ${ROOT}/docs/recipes/); give a tok/s range, show the arithmetic, compare with any measured number from the reports
- Rank by expected single-user decode speed, then by feasibility (merged code, kernel support, effort), then by quality loss
- Shortlist the top five with blockers and the specific claims a skeptic must check
- Close with a comparison table GLM-5.3-Flash against DeepSeek V4.1 Flash on this workstation: best checked decode estimate, quality on shared benchmarks, host RAM needed, approvals needed, effort
- Write the analysis to the output file`

function verifyTask(entry) {
  return `Adversarial check of shortlist entry ${entry.rank} from ${OUT}/03-fit-analysis.md:
- engine: ${entry.engine}
- checkpoint: ${entry.checkpoint}
- placement: ${entry.placement}
- estimated decode: ${entry.est_decode_tok_s} (basis: ${entry.basis})
- blockers named: ${entry.blockers.join('; ') || 'none'}
- claims to check: ${entry.claims_to_verify.join('; ') || 'none'}

Try to refute the entry. Re-read each cited source (WebFetch), confirm the engine supports sm_120, this checkpoint and this placement under WSL2, and redo the bandwidth arithmetic with the measured numbers in ${SURVEY}. Short measurements on the PRO 6000 or PRO 5000 are allowed if a claim depends on them (CUDA_DEVICE_ORDER=PCI_BUS_ID before CUDA_VISIBLE_DEVICES; no pinned-memory limit probe; leave other projects' processes running). A claim you cannot confirm counts against the entry. Verdict: holds, weakened or refuted, with each correction stated and sourced. Write the check to the output file.`
}

phase('Research')
log(`Outputs in ${OUT}; complete files are skipped on re-run`)
const research = await parallel(RESEARCH_TASKS.map(t => () =>
  agent(checkpointed(`${OUT}/02-${t.key}.md`, t.task), { label: `research:${t.key}`, phase: 'Research', schema: RESULT })))
if (research.some(r => !r)) log('A research agent returned nothing; the fit analysis reads whatever files exist')
if (STOP_AFTER === 'Research') return { research, stoppedAfter: 'Research' }

phase('Fit')
const fit = await agent(checkpointed(`${OUT}/03-fit-analysis.md`, FIT_TASK), {
  label: 'fit:analysis', phase: 'Fit', schema: SHORTLIST,
})
if (!fit) return { research, fit: null }
if (STOP_AFTER === 'Fit') return { research, fit, stoppedAfter: 'Fit' }

phase('Verify')
// The Star Colonel excluded 2-bit checkpoints on 2026-10-16
const TWO_BIT = /2-bit|IQ2|Q2_K|2\.[0-9]+ ?bpw/i
const excluded = fit.shortlist.filter(e => TWO_BIT.test(`${e.engine} ${e.checkpoint}`))
if (excluded.length) log(`Excluded as 2-bit: ${excluded.map(e => `rank ${e.rank} ${e.engine}`).join('; ')}`)
const eligible = fit.shortlist.filter(e => !TWO_BIT.test(`${e.engine} ${e.checkpoint}`))
const top = eligible.slice().sort((a, b) => a.rank - b.rank).slice(0, 3)
if (eligible.length > 3) log(`Verifying the top 3 of ${eligible.length} eligible shortlist entries; the rest are not checked`)
const verdicts = await parallel(top.map(entry => () =>
  agent(checkpointed(`${OUT}/04-verify-rank${entry.rank}.md`, verifyTask(entry)), {
    label: `verify:rank${entry.rank}`, phase: 'Verify', schema: VERDICT,
  })))

return { research, fit, verdicts: verdicts.filter(Boolean) }
