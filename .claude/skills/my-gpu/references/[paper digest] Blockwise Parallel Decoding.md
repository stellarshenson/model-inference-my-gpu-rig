# Blockwise Parallel Decoding for Deep Autoregressive Models

Stern et al., 2018, NeurIPS

**Paper**: https://arxiv.org/abs/1811.03115

The origin of the predict-verify-accept loop with multi-token prediction heads attached to the base model itself - the ancestor of the Medusa/EAGLE lineage. Instead of a separate draft model, k auxiliary output heads propose the next k tokens in one pass; the base model verifies all proposals in parallel and accepts the longest prefix matching greedy decoding, guaranteeing output identical to plain greedy decode under exact-match verification.

## Key facts

- **Predict-verify-accept** - proposal heads p_2..p_k predict k future tokens in parallel; base model p_1 scores all k positions in one parallel pass; accept the longest prefix where proposals match greedy argmax; at least 1 token accepted per step
- **Combined scoring+proposal model** - the verify pass of step n doubles as the predict pass of step n+1, cutting model invocations from 2m/k to m/k+1; single model, no separate draft network
- **Head architecture** - one feedforward layer (hidden k × d_hidden, output k × d_model) inserted after decoder output with residual connections, then the original vocabulary projection applied to all k outputs → this is the direct blueprint for Medusa heads
- **Training** - base Transformer pre-trained, heads trained on top; one of the k cross-entropy sub-losses sampled per minibatch (memory); options studied: frozen vs fine-tuned base, gold vs sequence-distilled data
- **Exact vs approximate verification** - exact match reproduces greedy output; relaxations (top-k selection, distance-based ε match for images, minimum block size) trade quality for larger accepted blocks
- **WMT14 En-De (dev, newstest2013)** - transformer_base greedy BLEU 25.56; mean accepted block size 1.76 frozen/gold, 1.91 distilled, up to 4.95 with distillation + fine-tuning at k=10 (only 0.81 BLEU below the distilled baseline)
- **Test (newstest2014)** - distilled greedy k=1 baseline 29.11 BLEU; k=6 → 28.11 at 3.10x wall-clock; k=8 → 27.88 at 3.31x
- **Iteration vs wall-clock gap** - iteration reductions reach 5x (translation) and 7x (super-resolution, mean block 6.79 at k=10) but wall-clock peaks at 3.3x (k=8) and 4.0x (k=6) - larger k keeps shrinking iterations while wall-clock declines from per-step overhead
- **Human eval (CelebA super-resolution)** - blockwise outputs preferred ~50-57% vs baseline → no perceived quality loss

## Relevance to this campaign

- Direct ancestor of E25-H86's win: the trained EAGLE-3 head (RedHatAI/Qwen3-8B-speculator.eagle3, 2.0-2.11x at bs=1, 87.1 → 184.0 tok/s in vLLM) descends from this paper's single-model heads-on-base design; the paper's measured 3.3x wall-clock on 2018 hardware set the expectation that head-based speculation pays where two-model drafting does not
- Explains why E17-H52/E22 off-the-shelf two-model speculation lost (best 0.49x): the paper's own analysis shows a separate proposal model costs 2m/k invocations per output and motivates merging proposer into the target - the merged combined model (m/k+1) is the fix, not a better draft
- E23-H79's refuted dual-GPU draft isolation (136.2 vs 497.8 tok/s no-draft) confirms the same mechanism the paper designed around: per-step draft-verify serialization; blockwise decoding removes the second model entirely, so there is nothing to serialize against
- The paper's iteration-count vs wall-clock divergence (5-7x iterations but 3.3-4.0x wall-clock, declining at large k) is the same overhead gap E29 targets with H102 (draft kernel-launch tax / CUDA graphs) and H103 (host-thread scheduling)
- Mean accepted block size as the primary tuning metric prefigures H104's acceptance-calibration sweep - the paper's frontier (block size vs BLEU across k, distillation, fine-tuning) is the original version of that trade-off curve
