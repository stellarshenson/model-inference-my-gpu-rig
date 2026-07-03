# Fast Inference from Transformers via Speculative Decoding

Yaniv Leviathan et al., 2023, ICML (PMLR 202)

**Paper**: https://arxiv.org/abs/2211.17192

The founding draft-then-verify speculative decoding paper: a small approximation model Mq drafts γ tokens autoregressively, the target Mp scores them all in one parallel pass, and a rejection rule (speculative sampling) keeps a prefix such that the output distribution is provably identical to running the target alone. No retraining, no architecture change - 2-3x walltime measured on T5-XXL.

## Key facts

- **Speculative sampling** - accept draft token x when q(x) ≤ p(x), else reject with probability 1 - p(x)/q(x) and resample from norm(max(0, p - q)); exact target distribution for any draft model
- **Tokens per target pass** - with acceptance rate α (i.i.d. assumption), E = (1 - α^(γ+1)) / (1 - α), capped at γ+1; each target run always yields ≥ 1 token
- **Walltime factor** - (1 - α^(γ+1)) / ((1 - α)(γc + 1)), where c = draft-step time / target-step time; improvement requires α > c; in the paper's experiments c < 0.05
- **Compute is not free** - total arithmetic ops grow by factor (1 - α)(γĉ + γ + 1) / (1 - α^(γ+1)); latency is bought with concurrency, and the method "is not helpful for configurations where additional computation resources are not available"
- **Memory traffic drops** - target weights and KV cache are read once per accepted block, shrinking memory accesses by the tokens-per-pass factor; motivation is that decode is memory-bandwidth-bound, not compute-bound
- **Measured α** - draft ~2 orders of magnitude smaller than target gives α ≈ 0.5-0.9; sharper sampling (argmax, T=0) raises α; even a trivial bigram draft reaches α ≈ 0.2 → 1.25x on T5-XXL translation
- **Headline results** - T5-XXL 11B + T5-small 77M draft: 3.4x EnDe translation (T=0, γ=7, α=0.75), 2.6x at T=1; 3.1x / 2.3x on CNNDM summarization; LaMDA 137B + LaMDA 8B draft reaches α = 0.75; independent replication (Chen et al. 2023) got 2-2.5x on Chinchilla 70B
- **Choosing γ** - optimal γ is computable numerically from measured α and c (§3.5); larger γ pays only while α is high and compute headroom exists

## Relevance to this campaign

- Every E17-H52 / E22 (H69/H70/H71/H73) speculation config descends from this algorithm; all LOST (best 0.49x of no-spec, llama.cpp 7B Q4_K_M target + 0.5B q8_0 draft) because the paper's walltime model assumes the γ+1-wide target evaluation costs ~one step and c ≪ 1 - llama.cpp's per-step draft-verify serialization violates exactly that assumption
- E23-H79 measured acceptance 0.932, which by the paper's Eq. 1 predicts large tokens-per-pass gains, yet dual-GPU draft isolation still lost decisively (136.2 vs 497.8 tok/s no-draft) - confirms draft quality was never the problem; the concurrency/compute-headroom precondition (§3.4, Discussion) is what fails on this stack
- E25-H86 (trained EAGLE-3 head on bf16 Qwen3-8B in vLLM, 2.0-2.11x at bs=1, 87.1 → 184.0 mean tok/s at k=6) lands inside the paper's 2-3x band and follows its own suggested extension: custom-trained approximation models beat off-the-shelf drafts (§3.6, Discussion)
- E29-H104 acceptance-calibration sweep is the paper's §3.5 "choosing γ" problem: given measured α and c, the optimal speculation depth is computed, not guessed
