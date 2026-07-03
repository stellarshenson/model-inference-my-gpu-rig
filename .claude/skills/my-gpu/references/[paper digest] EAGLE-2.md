# EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees

Li et al., 2024, arXiv:2406.16858

**Paper**: https://arxiv.org/abs/2406.16858

EAGLE-2 keeps EAGLE's feature-level autoregressive draft head unchanged but replaces its fixed draft-tree shape with a context-aware dynamic tree, grown and pruned per step from the draft model's own confidence scores. The key empirical finding is that draft-token acceptance is context-dependent (not just position-dependent) and that EAGLE's draft confidence is well-calibrated to acceptance rate, so the tree can be adapted with zero extra target-model forwards.

## Key facts

- **Observation 1 (context dependence)** - acceptance rate at a fixed tree position varies widely with context (Vicuna 7B, Alpaca); static trees like EAGLE-1/Medusa assume position-only dependence and waste candidates on easy tokens (Fig 4/5)
- **Observation 2 (calibration)** - draft confidence approximates acceptance rate: tokens with confidence < 0.05 are accepted ~4% of the time, confidence > 0.95 accepted ~98% (Vicuna 7B, Alpaca, Fig 6)
- **Value metric** - V_i = product of confidence scores on the root→node path approximates global acceptance probability of token i; drives all tree decisions
- **Expansion phase** - per draft layer, only the top-k nodes by value are fed back to the draft model (one forward pass per layer via tree attention), avoiding exponential tree growth
- **Reranking phase** - all draft tokens reranked globally by value, top-m kept (shallower node wins ties, so the selection stays a connected tree), flattened to 1D with a tree-structured attention mask where each token sees only its ancestors
- **No training, lossless** - reuses EAGLE's draft head as-is, no new model, no fine-tuning of the target, no relaxed acceptance; output distribution provably identical to vanilla autoregressive decoding
- **Speedups** - 3.05x-4.26x over vanilla autoregressive, 20-40% faster than EAGLE-1; best per-task 5.00x (LLaMA2-Chat 13B, HumanEval, T=0); mean 4.04x on Vicuna 13B T=0 vs EAGLE's 2.95x (Table 1)
- **Acceptance length τ** - 4-5.5 tokens per draft-verify cycle, roughly 2x standard speculative sampling (SpS τ ~2.2) and Medusa (τ ~2.4); best τ 5.52 (L2-13B HumanEval)
- **vs other methods** - on MT-bench ~2x faster than Medusa, ~2.3x faster than Lookahead; SpS with Vicuna-68M draft reaches only 1.88x mean on Vicuna 13B
- **Ablation (Vicuna 7B, MT-bench, T=0)** - static-ish baseline (no value, no reranking) 2.81x/τ 3.92 → value-based expansion 3.48x/τ 4.86 → + reranking 3.62x/τ 4.98; confidence-only expansion (no path product) lands at 3.21x
- **Coverage** - Vicuna 7B/13B, LLaMA2-Chat 7B/13B/70B, LLaMA3-Instruct 8B/70B on six tasks (MT-bench, HumanEval, GSM8K, Alpaca, CNN/DM, Natural Questions); QA/summarization show lower τ because the SFT-only draft training data lacks world knowledge
- **vs partial-dynamic trees** - BiLD/Kangaroo only early-stop depth, GLIDE/CAPE only widen when top-1 confidence is low; EAGLE-2 adjusts full tree structure and beats both families

## Relevance to this campaign

- Middle link in the lineage behind the E25-H86 win (RedHatAI Qwen3-8B EAGLE-3 head, CONFIRMED 2.0-2.11x bs=1 in vLLM, 87.1 → 184.0 tok/s at k=6): EAGLE-2 contributes the confidence-driven dynamic drafting that EAGLE-3 inherits; its 20-40% gain over EAGLE-1 comes purely from tree shape, not from a better draft model
- Reinforces the E23-H79 lesson (acceptance 0.932 yet 136.2 vs 497.8 tok/s no-draft): the paper's lever is tokens accepted per target forward (τ 4-5.5) at near-zero draft cost, not acceptance rate - exactly the axis the off-the-shelf E17-H52/E22 configs (best 0.49x, 7B Q4_K_M + 0.5B draft) could not exploit because their separate draft model pays the full serialization tax per step
- Direct ammunition for E29-H104 (acceptance-calibration sweep): Fig 6's confidence≈acceptance calibration is the mechanism that makes calibration-driven k/depth tuning viable without extra target forwards; the ablation (2.81x → 3.62x from value+reranking alone) bounds what tree-shape tuning is worth at paper scale
- Caveat for H105 (stacked recipe): EAGLE-2's gains are measured at bs=1 against a vanilla autoregressive baseline in the authors' own framework; realizing the dynamic-tree benefit on this workstation requires the serving stack (vLLM in E25-H86) to expose tree-shape control - verify before folding into the stacked recipe
