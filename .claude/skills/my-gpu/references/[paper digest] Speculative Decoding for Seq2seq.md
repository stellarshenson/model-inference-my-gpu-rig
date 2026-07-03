# Speculative Decoding: Exploiting Speculative Execution for Accelerating Seq2seq Generation

Heming Xia et al., 2022, Findings of EMNLP 2023 (arXiv v1 March 2022 as "Generalized Aggressive Decoding")

**Paper**: https://arxiv.org/abs/2203.16487

First work to formally frame draft-then-verify Transformer inference as speculative execution, independently of the Google/DeepMind line, and to show the drafter itself must be co-designed - a specialized Spec-Drafter plus relaxed Spec-Verification lifts seq2seq speedup from the previously assumed 1.4-2x ceiling to ~5x lossless over beam search.

## Key facts

- **Independent formulation** - announced March 2022, renamed "Speculative Decoding" September 2022; predates and is independent of Leviathan et al. / Chen et al., which the paper's related work credits as follow-on adopters of the paradigm
- **Latency model (Eq 4)** - T = (L/Tok)·t_d + (L/Tok)·t_v; mean accepted tokens per iteration (Tok) divides both drafting and verification cost, so end-to-end speed is set jointly by drafter accuracy (Tok) and per-iteration drafter latency (t_d)
- **Capability Principle** - the drafter must be seriously invested: Blockwise Decoding's shared-attention FFN-head drafter accepts only Tok 2.32 → 1.7x, and raising its k from 10 to 25 makes it slower (1.9x → 1.6x)
- **Latency Principle** - the drafter must be fast per iteration: Spec-Drafter is an independent encoder-decoder (12-layer encoder + 2-layer decoder vs the 6+6 target) that mask-predicts all k drafted tokens in one parallel pass with distinct attention queries per position
- **Drafter training** - sequence-level knowledge distillation from the target AR model aligns drafter behavior with the target; glancing (curriculum) training improves drafting accuracy
- **Spec-Verification** - accept drafted token i if it falls in the target's top-β candidates AND its log-likelihood gap to the top-1 is ≤ τ; β=3, τ=1.0 gives best dev BLEU 26.97 at 5.0x, relaxing to β=5, τ=5.0 pushes Tok 6.41 → 11.01 and ~6.8x at BLEU 26.58
- **Headline result** - SpecDec k=25: 5.1x on WMT14 EN→DE with BLEU 28.93 vs 28.89 beam-search baseline; 4.6x-5.5x across four WMT directions; batch=1, fairseq, PyTorch 1.10.1, single Tesla P100 16GB
- **Ablations (Table 2)** - full Spec-Drafter Tok 8.23 / t_d 5.21 → 5.1x; dropping Capability (smaller drafter) Tok 7.05 → 4.4x; dropping Latency (balanced 6+6 drafter) t_d 10.87 → 4.0x despite Tok 8.21
- **Block size** - best at k=25 (Tok 7.89, 5.04x); larger k degrades because drafting too many tokens in one pass exceeds drafter capacity
- **Behavior retention** - SpecDec output agrees with the target model at 86.52 relative BLEU vs ~55-65 for NAR replacements; BART-base CNN-DM summarization gets 5.1x with ROUGE parity by only fine-tuning the drafter downstream
- **Stated limitation** - the extra drafter costs GPU memory at test time; the paper explicitly frames SpecDec as trading surplus GPU memory for latency

## Relevance to this campaign

- **Eq 4 names the E23-H79 mechanism** - per-step serialization means t_d taxes every iteration regardless of where the draft runs; dual-GPU draft isolation was refuted (136.2 vs 497.8 tok/s no-draft) exactly because moving t_d to another GPU does not remove it from the critical path, and acceptance 0.932 showed capability was never the failing axis
- **Latency Principle ablation mirrors the campaign's losses** - a drafter with doubled t_d (5.21 → 10.87) costs a full 1.1x of end-to-end speedup even at equal acceptance; E17-H52/E22's off-the-shelf 0.5B q8_0 draft on a 7B Q4_K_M target (best 0.49x of no-spec) is the extreme of an un-co-designed drafter whose latency tax exceeds its token yield
- **Capability Principle explains the E25-H86 win** - Spec-Drafter's KD-aligned, purpose-built drafter is the seq2seq analogue of the trained EAGLE-3 head (RedHatAI/Qwen3-8B-speculator.eagle3) that delivered the first speculation win here: 2.0-2.11x bs=1, 87.1 → 184.0 tok/s on bf16 Qwen3-8B in vLLM
- **Spec-Verification anticipates E29-H104** - the paper's β/τ relaxation sweep (Tok 6.41 → 11.01, 5.0x → 6.8x, BLEU 26.97 → 26.58) is the same acceptance-calibration lever the pending H104 sweep probes; measurable extra speed is available at a small, quantifiable quality cost
- **k tuning is drafter-dependent** - paper's optimum k=25 comes from a one-pass mask-predict drafter with near-flat cost in k; E25-H86's optimum k=6 with an autoregressive EAGLE head fits the same Eq 4 logic, since each extra drafted token there adds serial t_d
