# E30 Proposal - Engine Challengers

**Proposal - not yet pre-registered.** Candidate round for the quantized-inference campaign, to be pre-registered in the canonical experiments log if accepted. Context: E21-H67 found the dense-model throughput ceiling engine-invariant (vLLM, SGLang, TensorRT-LLM converge on the same bandwidth wall), so a fifth mainstream engine buys nothing on dense models. The open flanks are MoE expert offload (E24-H83 frontier) and the int4 serving path - plus the compiler route that sidesteps hand-written kernel support on sm_120.

## Serious candidates for this box

- **LMDeploy (TurboMind)** - InternLM's engine; historically the strongest AWQ-int4 serving numbers outside vLLM, blocked KV cache, persistent batching. The most credible untested challenger to our E17/E21 engine hierarchy
- **ktransformers** - the MoE-offload specialist: CPU+GPU hybrid with experts in host RAM (optionally using CPU AMX/AVX512 kernels), built for "DeepSeek at home". Directly attacks the territory of our H83 `--n-cpu-moe` verdict - if anything could beat llama.cpp's 24-32 tok/s for 120B-class MoE on the 24 GB card, it's this
- **MLC-LLM** - the TVM compiler route: quantized models compiled to fused kernels per-device. Interesting on sm_120 precisely because it doesn't wait for hand-written kernel support the way torchao does
- **mistral.rs** - Rust, llama.cpp's niche with ISQ (in-situ quantization) and a fast-moving feature set

## Sketch hypotheses (to be pre-registered with bars and kill criteria at round open)

- LMDeploy int4 serving vs the recorded vLLM GPTQ/AWQ anchors (E17-H53 b128 aggregate, E21-H66 bs=1) on the PRO 6000 - does TurboMind move either number, or does E21-H67's engine-invariance law absorb it
- ktransformers vs llama.cpp expert offload on the PRO 4000 24 GB - gpt-oss-120b class MoE against the recorded H83 frontier (full offload 24.3 tok/s, best point 32.4 at ncmoe=24, spill ≤ ~90% VRAM rule)
- MLC-LLM compiled quantized model on sm_120 - does the compiler route reach engine-class decode where torch/torchao cannot (E28-H101's engine-only law as the anchor)
- mistral.rs as the llama.cpp alternative - same GGUF-class artifacts, does ISQ + the Rust engine hold the bs=1 and served numbers

## Notes

- Knowledge cutoff January 2026; release states and current benchmarks unverified - verify each candidate's sm_120/CUDA 13 support before registering bars
- WSL2 caveats apply to every candidate (pinned memory, /dev/shm, host-thread scheduling - see E19-H59, E29)
