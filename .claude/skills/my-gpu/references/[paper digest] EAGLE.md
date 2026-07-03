# EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty

Li et al., 2024, ICML 2024

**Paper**: https://arxiv.org/abs/2401.15077

First EAGLE paper. Replaces the separate draft model with a tiny feature-level autoregressive head bolted onto the target LLM, resolving sampling uncertainty by feeding the head the token sequence advanced by one step - the direct ancestor of the EAGLE-3 head that won E25-H86.

## Key facts

- **Two core observations** - (1) autoregression over features (second-to-top-layer hidden states, before the LM head) is more regular than over tokens; (2) sampling injects uncertainty into the feature sequence - the next feature depends on which token was sampled, so feature-only prediction is ill-posed
- **Fix for uncertainty** - draft head input is the feature sequence PLUS the token sequence shifted one step ahead (the sampling outcomes); ablation on Vicuna 7B: feature-only draft → 1.9x, feature and shifted token → 2.8x, token-only far worse
- **Draft architecture** - reuses target's frozen embedding layer and LM head; trains only an Autoregression Head = one FC layer (2×hidden_dim → hidden_dim, fusing token embedding + feature) + one transformer decoder layer
- **Draft accuracy** ~0.8 vs Medusa ~0.6 and Lookahead lower; τ (tokens accepted per target forward pass) = 3.2-4.5 across models and tasks
- **Speedups (MT-bench, greedy)** - 2.90x Vicuna 7B, 3.07x Vicuna 13B, 3.01x LLaMA2-Chat 70B; 2.7x-3.5x for LLaMA2-Chat 70B across tasks; 1.7x-2.1x faster than Lookahead, 1.5x-1.6x faster than Medusa
- **Lossless** - uses standard speculative sampling accept/resample, output distribution provably unchanged in both greedy and non-greedy settings (unlike Medusa/Lookahead)
- **Tree attention** - tree-structured draft, ~10-token tree in 3 draft forward passes; ablation vs chain drafts: +0.6-0.8 τ, +0.3-0.5 speedup; even chain-only EAGLE reaches 2.3x-2.7x
- **Training cost** - trainable head 0.24B/0.37B/0.56B/0.99B params for 7B/13B/33B/70B targets; fixed ShareGPT dataset (68k dialogues, no target-generated data needed), 1-2 days on 4x A100 40G for 70B, RTX 3090 node suffices up to 33B
- **Loss** - Smooth L1 feature regression + 0.1 × cross-entropy token classification; uniform noise U(-0.1, 0.1) added to training features to tolerate error accumulation; 1-α to 4-α acceptance barely degrades vs 0-α (e.g. 0.74 → 0.67 Vicuna 7B), confirming robustness
- **Separate-draft baseline weakness** - classic speculative sampling on LLaMA2 13B with a 7B draft gave no speedup, 33B → 1.12x, 70B → 1.88x; draft overhead, not acceptance, is the bottleneck
- **Stacks with other acceleration** - EAGLE + gpt-fast int4: LLaMA2-Chat 7B 160.4 tok/s on one RTX 3090 (vanilla HF fp16 24.5, gpt-fast int4 alone 106.9)
- **Batch size erodes the win** - Vicuna 7B 2.90x at bs=1 → 2.76x at bs=4; 70B 3.01x → 2.40x; throughput gain at max batch ~2x; MoE Mixtral 8x7B only 1.5x (verification touches more expert weights)

## Relevance to this campaign

- **E25-H86 direct ancestor** - the RedHatAI/Qwen3-8B-speculator.eagle3 head that CONFIRMED 2.0-2.11x bs=1 (87.1 → 184.0 mean tok/s at k=6 on bf16 Qwen3-8B in vLLM) is the EAGLE lineage: frozen target embedding/LM head + single trained decoder layer over features + shifted tokens comes straight from this paper
- **Explains E17-H52/E22 losses** - the paper documents that separate-model speculation fails when draft overhead is high (no win for 13B target with 7B draft); campaign's llama.cpp 7B + 0.5B q8_0 configs bottomed at 0.49x for the same structural reason
- **Confirms E23-H79 mechanism** - paper states the speculation bottleneck is drafting overhead, not acceptance; campaign measured acceptance 0.932 yet dual-GPU draft isolation still lost 136.2 vs 497.8 tok/s no-draft - the per-step draft-verify serialization is exactly the overhead EAGLE's one-decoder-layer head amortizes
- **bs=1 is EAGLE's home turf** - Table 7 shows speedup shrinking with batch (2.90x → 2.76x, 3.01x → 2.40x by bs=4), matching the campaign's bs=1 interactive framing for the H86 win and why batch-128 records (NVFP4 12,528 tok/s) do not use speculation
- **E29 headroom pointers** - tree vs chain ablation (+0.6-0.8 τ, +0.3-0.5x) and the untuned draft-tree admission bound the gains available to H104 acceptance-calibration sweeps and the H105 stacked recipe (paper shows quantization + speculation compose: gpt-fast int4 106.9 → 160.4 tok/s)
