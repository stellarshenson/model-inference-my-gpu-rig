# Speculative Decoding in LLMs

Avi Chawla, 2026, Daily Dose of Data Science (web article)

**Paper**: https://www.dailydoseofds.com/p/speculative-decoding-in-llms/

Survey-style explainer of speculative decoding: the draft-verify mechanism, HF Transformers and vLLM usage, the tokenizer constraint, production tradeoffs, and the single-model variants (EAGLE, Medusa, self-speculative, diffusion drafting). Used by E22 for orientation across variants.

## Key facts

- **Mechanism** - small draft model proposes K tokens autoregressively (~1-2% of a target forward pass for a 100x smaller draft), target verifies all K in one forward pass; typically 60-80% of draft tokens accepted
- **Why it can win** - decode is memory-bandwidth bound: 70B FP16 = ~140 GB of weights read per token, ~42 ms/token on an H100 (3.35 TB/s) just to move weights; verification saturates compute like prefill
- **Losslessness** - target compares full probability distributions at every position; every output token is either target-approved or target-generated → output identical to running the target alone
- **Best/worst case** - K=5 all accepted + 1 bonus token = 6 tokens per target pass; all rejected still yields 1 token, marginally more expensive than plain decoding
- **HF Transformers** - `assistant_model=draft` in `generate()`; article demo OPT-6.7B + OPT-125M → 1.9x speedup
- **vLLM** - supports draft models, EAGLE, n-gram, and MTP out of the box (`speculative_model`, `num_speculative_tokens`)
- **Tokenizer constraint** - draft and target traditionally must share a tokenizer; even same-family Instruct pairs (Qwen2.5-7B/0.5B) trip the check because chat-template configs differ; Universal Assisted Generation (Transformers 4.46, Oct 2024) removes it via decode → re-encode → LCS alignment; same-tokenizer pairs 1.5-3x vs cross-tokenizer 1.5-1.9x
- **Draft size tradeoff** - Llama 3.2 1B draft for Llama 3.1 70B → 2.31x, Llama 3.1 8B draft → 2.08x; higher acceptance is eaten by drafting overhead, the fastest draft often beats the most accurate one
- **Temperature** - greedy (T≈0) gives highest acceptance; higher temperature flattens distributions → more rejections, lower speedups
- **EAGLE** - trained head (<1B params) drafts from the target's second-to-last-layer hidden state, no separate model and no tokenizer issue; tops the article's variant chart at ~2.8-3.1x vs Medusa ~1.9x and Lookahead ~1.5x
- **Medusa** - multiple parallel prediction heads, one per future position, in a single pass; heads guess independently (head 3 cannot see head 2's pick) → lower acceptance than EAGLE; Medusa-1 2.2x, Medusa-2 2.3-2.8x
- **Self-speculative (LayerSkip)** - early-exit first N layers as drafter, full model verifies; 1.3-1.8x but requires nothing extra (no second model, no trained heads)
- **Diffusion drafting (DFlash)** - small diffusion head conditioned on target hidden states drafts a whole block in parallel; drafting cost no longer scales with K (16 tokens = 1 pass, not 16 sequential steps)
- **KV cache dependency** - all variants rely on KV caching in both models; speculation reduces forward-pass count, KV caching keeps each pass cheap
- **Bottom line** - article claims two-model same-family drafting is the simplest path to 2-3x in production, with the field converging on single-model (built-in draft) solutions

## Relevance to this campaign

- The headline 2-3x two-model claim did not reproduce here: E17-H52 and E22 (H69/H70/H71/H73) tested every off-the-shelf config on llama.cpp (7B Q4_K_M target + 0.5B q8_0 draft) and all LOST, best 0.49x of no-spec - the article's H100/70B memory-bandwidth framing does not transfer to a fast Q4 7B target already at 213 tok/s bs=1 on the P6
- The draft-size tradeoff bullet (drafting overhead beats acceptance rate) is the article's version of what E23-H79 isolated: acceptance was 0.932, far above the article's typical 60-80%, yet dual-GPU draft isolation still lost 136.2 vs 497.8 tok/s - per-step draft-verify serialization, not draft quality, is the mechanism
- The article's EAGLE section flagged the variant that finally won on this hardware: E25-H86 trained EAGLE-3 head (RedHatAI/Qwen3-8B-speculator.eagle3) CONFIRMED 2.0-2.11x bs=1 on bf16 Qwen3-8B in vLLM (87.1 → 184.0 mean tok/s at k=6), in line with the article's EAGLE-tops-the-chart ranking
- Article's drafting-overhead axis (drafting latency, kernel cost per draft step) is exactly what E29 probes next: H102 draft kernel-launch tax (CUDA graphs), H103 draft host-thread scheduling, H104 acceptance-calibration sweep, H105 stacked recipe
