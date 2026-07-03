# Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads

Cai et al., 2024, ICML 2024 (PMLR 235)

**Paper**: https://arxiv.org/abs/2401.10774

Medusa replaces the separate draft model of speculative decoding with K extra decoding heads bolted onto the backbone LLM's last hidden state, predicting tokens t+2..t+K+1 in parallel within the same forward pass; tree attention verifies many candidate continuations at once. It is the main alternative head architecture to EAGLE - heads predict independently from the last hidden state instead of autoregressing over features.

## Key facts

- **Head design** - k-th head is a single feed-forward layer with residual connection and SiLU: softmax(W2·(SiLU(W1·h_t) + h_t)); W2 initialized to the original LM head, W1 to zero, so initial head predictions match the backbone
- **No draft model** - heads ride the backbone's own forward pass, so no separate model to acquire, serve, or serialize against; contrasted with draft pre-training costs (275 A100 GPU hours reported for a Miao et al. draft) and distributed-serving complexity
- **Medusa-1 (frozen backbone)** - only heads trained, lossless output; 2.18x on Vicuna-7B, 2.33x on Vicuna-13B; trainable on one GPU with a quantized (QLoRA-style) backbone, ~5 h on a single A100 for Vicuna-7B on 60k ShareGPT samples
- **Medusa-2 (joint training)** - backbone + heads trained together via combined loss, differential learning rates, and heads-warmup two-stage schedule; 2.83x Vicuna-7B/13B, 2.3-2.8x overall without quality loss (MT-Bench, GPT-4 judge)
- **Tree attention** - Cartesian product of top-s_k predictions per head forms candidate tree; a tree-structured attention mask verifies all candidates in one decoding step without growing batch size; total new tokens = Σ_k Π_i s_i
- **Optimized sparse tree** - greedy tree construction from per-head top-i accuracies on a calibration set; sparse 64-node tree beats dense 256-node settings on acceleration rate, and speed drops as candidate-token count grows (compute-bound overhead, Fig 4b)
- **Ablation ladder (Table 3)** - heads without tree attention ~1.5x → adding tree attention ~1.9x → optimized tree config ~2.2x → Medusa-2 training ~2.8x
- **Typical acceptance** - replaces rejection sampling: accept candidate token if p_original > min(ε, δ·exp(-H(p_original))); first token always greedy-accepted; longest accepted prefix wins; higher temperature → longer accepted sequences
- **Acceptance rates (Table 1)** - Medusa-2 accepted length 3.47 (Vicuna-7B), 3.14 (Zephyr-7B), 3.51 (Vicuna-13B), 3.01 (Vicuna-33B) at per-step overhead 1.18-1.27; Medusa speedup 2.83/2.66/2.83/2.35 vs two-model SpecDecoding 1.47/1.56/1.60 on the same models
- **Self-distillation** - for RLHF-tuned models without public SFT data, generate ~100k training samples from the model itself (ShareGPT/UltraChat seed prompts), fine-tune backbone via LoRA with KL loss against the original model's distribution
- **Head count** - 5 heads at most are sufficient; 3-4 often enough with optimized tree attention; redundant heads ignorable at inference without overhead
- **Scope** - experiments at batch size 1 (locally hosted LLM use case), baseline is default HuggingFace implementation; per-category speedups up to 3.29x coding, 3.62x extraction (MT-Bench, Vicuna-7B Medusa-2)

## Relevance to this campaign

- Confirms the campaign's E17-H52/E22 lesson from the other side: Medusa's stated motivation is that separate draft models are hard to obtain and integrate - every off-the-shelf two-model config on this workstation LOST (best 0.49x of no-spec), while Table 1 shows classic SpecDecoding managing only 1.47-1.60x even in the authors' hands vs 2.35-2.83x for heads
- Directly addresses the E23-H79 mechanism (per-step draft-verify serialization, 136.2 vs 497.8 tok/s): Medusa heads are one extra matmul inside the target's forward pass - zero sequential draft calls, so the serialization tax and the E29 candidates H102 (draft kernel-launch tax) and H103 (draft host-thread scheduling) vanish by construction
- Sibling architecture to the E25-H86 win (EAGLE-3 head, CONFIRMED 2.0-2.11x bs=1 on bf16 Qwen3-8B in vLLM, 87.1 → 184.0 tok/s at k=6): Medusa-1's 2.18x frozen-backbone result is the same magnitude, supporting "trained head on target hidden states" as the only speculation family that wins on this hardware; EAGLE's feature-autoregressive drafting generally yields higher accepted length than Medusa's independent heads
- Fig 4b (speed falls as candidate tokens grow despite stable acceptance rate) is the paper-scale version of H104's acceptance-calibration sweep: more speculation breadth is compute-bound overhead at bs=1, so tune tree/k budget, not acceptance - echoing E23's finding that acceptance (0.932) was never the problem
- Typical acceptance (entropy-thresholded, no second rejection-sampling pass) is a knob worth noting for the H105 stacked recipe if head-based speculation is extended beyond greedy decoding
