# Accelerating Large Language Model Decoding with Speculative Sampling

Chen et al., 2023, arXiv (DeepMind technical report)

**Paper**: https://arxiv.org/abs/2302.01318

Introduces speculative sampling (SpS): a small draft model proposes K tokens, the target model scores all of them in one parallel call, and a modified rejection sampling rule accepts a prefix while provably recovering the exact target distribution. This acceptance rule is the ancestor of the verify step in llama.cpp and vLLM speculative decoding.

## Key facts

- **Algorithm** - draft model autoregressively proposes K tokens; target computes K+1 logit sets in one parallel call; tokens accepted left-to-right, first rejection truncates the draft
- **Acceptance rule** - accept draft token x̃ with probability min(1, q(x̃)/p(x̃)), where q = target and p = draft probability of that token
- **Residual resample** - on rejection, sample from the normalized (q(x) - p(x))+ distribution; guarantees ≥ 1 token per loop and up to K+1 with the bonus token when all K are accepted
- **Lossless** - Theorem 1 proves the scheme recovers the target distribution exactly (within hardware numerics); nucleus / top-k / temperature are handled by modifying the probabilities before applying the rule, and acceptance rate is robust to those parameters
- **No target changes** - the target model is untouched; the method composes with quantization and multi-query attention
- **Setup** - Chinchilla 70B target at 14.1 ms/token on 16 TPU v4; custom 4B draft (d_model 6144, 48 heads, only 8 layers to cut inter-chip communication) at 1.8 ms/token on the same hardware
- **Results at K=4, batch 1** - XSum nucleus 1.92x (7.52 ms/token), XSum greedy 2.01x (7.00 ms/token), HumanEval nucleus 2.46x (5.73 ms/token); speedup exceeded the memory-bandwidth ceiling of naive autoregressive sampling
- **Quality parity** - XSum ROUGE-2 0.112 (ArS) vs 0.114 (SpS); HumanEval 45.1% vs 47.0% - empirically lossless downstream
- **Acceptance is domain-dependent** - HumanEval (code, common subsequences, sharper logits) accepts far more than XSum summarization; acceptance efficiency decreases as K grows
- **K tradeoff** - total loop time grows roughly linearly with K, so speedup plateaus or regresses (XSum nucleus is optimal at K=3) and sequence-time variance grows with K, hurting P90/P99 latency
- **Naive small draft can backfire** - a Chinchilla-optimal 7B reaches 5 ms/token on 4 TPUs but gets slower when served on the target's 16-TPU topology; hence the wide-shallow custom draft
- **Concurrent work** - independent of Leviathan et al. 2022 speculative decoding; same core idea, this paper adds the distributed-serving focus

## Relevance to this campaign

- The min(1, q/p) accept + normalized-residual resample is the rule (in modified form) inside the llama.cpp and vLLM verify steps used across E17/E22/E23/E25 - speculation losses on this workstation are never distribution bias, always scheduling economics
- The paper's win regime is a 70B target at 14.1 ms/token with a ~7.8x-faster draft; E17-H52 / E22 (H69/H70/H71/H73) targeted a 7B Q4_K_M already running 213 tok/s bs=1, so per-step draft+verify overhead cannot amortize - every off-the-shelf config lost, best 0.49x of no-spec
- E23-H79 (dual-GPU draft isolation, 136.2 vs 497.8 tok/s no-draft) matches the paper's own mechanism split: total loop time grows with every extra sequential model call (Figure 1 right), while acceptance at 0.932 shows draft quality was never the problem
- E25-H86 EAGLE-3 (2.0-2.11x bs=1, 87.1 → 184.0 tok/s on bf16 Qwen3-8B in vLLM) lands in the paper's predicted 2-2.5x band, and the paper's third draft-choice option - train a draft fed by target activations - is precisely the EAGLE lineage
- E29 H104 (acceptance-calibration sweep) re-tests the paper's K tradeoff: speedup plateaus or regresses beyond a domain-dependent optimal K (XSum K=3) while variance rises with K
