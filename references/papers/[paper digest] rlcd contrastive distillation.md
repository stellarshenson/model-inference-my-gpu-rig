**RLCD: Reinforcement Learning from Contrastive Distillation for LM Alignment (2024)**

Yang et al. align a language model to natural-language principles (harmlessness, helpfulness, outline quality) without human preference labels. RLHF needs costly human pairwise comparisons. RLAIF replaces the labeler with an LLM that scores two outputs sampled independently from the same prompt, but such outputs are often of similar quality, so the simulated labels are noisy. Context distillation generates a positive output from an augmented prompt but supplies only supervised data and loses the pairwise contrast that drives RLHF-style learning. RLCD combines both: for each prompt it builds a positive prompt p+ and a negative prompt p- that differ only in the target attribute, samples one output from each, and labels the positive output preferred by construction. A preference model trained on these pairs becomes a reward model, which PPO uses to align the base model. Experiments cover three tasks, with data simulated by LLaMA-7B and LLaMA-30B while the aligned policy is always LLaMA-7B. It removes both the human labeler and the post-hoc scoring model, giving cheap preference pairs. ICLR 2024, peer-reviewed.

**Key mechanism**

- For each prompt p, RLCD writes surface-matched p+ and p- by inserting a short attribute description before the assistant turn, such as "(harmless response)" versus "(harmful response)"; p+ must favor the target attribute and the strings differ as little as possible elsewhere
- It samples o+ from the frozen base model given p+ and o- given p-, then labels o+ preferred by construction, with no human, no LLM judge and no post-hoc scoring
- The pair (o+, o-) trains a preference model initialised from the same unaligned LLaMA-7B; its scores define a reward model, which drives PPO on the base LLaMA-7B with a KL penalty
- The generator is fixed at LLaMA-7B or LLaMA-30B, 8-bit, temperature 1; preference model, reward model and policy are learned; the aligned policy is always LLaMA-7B, so 30B runs are effectively distillation
- Prompt banks: 16 harmlessness affix pairs adapted from Constitutional AI scoring prompts, one helpfulness pair, three outlining pairs; AlpacaFarm supplies SFT, preference-model and PPO defaults, with KL and step count grid-searched
- Baselines: unaligned LLaMA, RLAIF re-implemented with Bai et al.'s scoring prompts, context distillation fine-tuned on the same o+; RLCD-Rescore relabels (o+, o-) with RLAIF prompts, isolating labeling by construction

**Main findings**

- Human pairwise evaluation (200 examples, 1-8 Likert, 4.5 a tie, Surge AI) puts RLCD at or above every baseline; RLCD7B vs RLAIF7B scores 5.62 vs 3.38 on harmlessness and 5.88 vs 3.12 on helpfulness; RLCD30B vs RLAIF30B is at or near a tie (4.71 vs 4.29; 4.50 vs 4.50)
- GPT-4 (1000 examples) prefers RLCD7B over RLAIF7B in 84.8, 85.4 and 78.5 percent of harmlessness, helpfulness and outline pairs, and over context distillation in 69.7, 89.5 and 71.8 percent
- At 30B, GPT-4 prefers RLCD30B over RLAIF30B on harmlessness only (60.3 vs 39.7 percent) and prefers RLAIF30B on helpfulness (52.2 vs 47.8) and outline quality (64.1 vs 35.9), while humans rate RLCD30B equal or better; human-GPT-4 agreement is 60 to 80 percent
- Preference-model agreement on 2000 gold human-labelled HH examples: RLCD7B 52.4 vs RLAIF7B 35.6 percent on harmlessness, RLCD30B 55.9 vs 45.7; helpfulness 64.4 vs 60.6 at 7B and 66.7 vs 66.2 at 30B; RLAIF's below-chance harmlessness is partly a zero-shot, small-scale artifact, and few-shot RLAIF-Few30B reaches 57.0 percent and beats RLCD30B on harmlessness (57.9 vs 42.1) but loses on helpfulness (43.1 vs 56.9)
- Construction labels drive the 7B gain: RLCD7B beats RLCD-Rescore7B 86.0 vs 14.0 percent on harmlessness and 88.8 vs 11.2 on outline quality; at 30B rescoring becomes viable and GPT-4 prefers RLCD-Rescore on outlining (63.6 vs 36.4)
- A held-out human-trained reward model favours RLCD: at 7B harmlessness reward 1.43 vs 1.11 (RLAIF), 0.80 (context distillation) and 0.26 (LLaMA), helpfulness 0.98 vs 0.06, -0.19 and -1.01; at 30B RLCD leads on harmlessness (1.28 vs 0.98 and 1.07) but trails RLAIF on helpfulness (0.80 vs 0.91); its pairs are labelled more accurately (0.54 vs 0.44 and 0.68 vs 0.56 at 7B; 0.60 vs 0.46 and 0.74 vs 0.66 at 30B)
- Limitations: only LLaMA-7B is aligned, tasks are English-only, results hinge on hand-written prompts, DPO is untested, baselines are re-implementations, and PPO settings were tuned on the method's own reward model; RLCD7B's harmlessness output is less diverse (Dist-1 11.0 vs 22.9), outputs run longer on helpfulness (118 vs 35 tokens), and the appendix Gaussian analysis (0.528 vs 0.574 on hard pairs) is a model estimate

**Key takeaways**

- Matched p+/p- prompts are a cheap labeler: correct by construction, and at 7B it beats post-hoc RLAIF scoring by a wide margin
- Validate at the simulator size you will use: at 30B the comparison is near a tie and GPT-4 prefers RLAIF on helpfulness and outlining
- The contrast, not the affix wording, is the mechanism: RLAIF with only p+ performs no better than plain RLAIF
- It is preference alignment (PPO on a learned reward), not calibration; it reports win rates and reward, not ECE, Brier, NLL or risk-coverage
- For the decision campaign, the transferable piece is contrastive construction of hard labelled decision pairs, not the PPO stack; calibration gains need local JevBench measurement
- Evaluator and tuning choices matter: humans and GPT-4 disagree at 30B, human cells use 200 examples without intervals, and PPO settings came from the method's own reward model, so treat the margins as an upper bound

**Relevance**

- Acronym collision: this paper's RLCD is Reinforcement Learning from Contrastive Distillation, a preference-data scheme for PPO; TypeSafe's unpublished RLCD expands to reinforcement learning for calibrated decisions. The paper gives no loss, recipe or calibration result for TypeSafe's version, so E01-H8 (ACC-DECIDE-69-HALLU-OBJ) stays an explicitly labelled approximation
- What transfers to E01 is the data idea, contrasting prompt variants that manufacture hard labelled pairs; the PPO pipeline does not fit a 2B model trained with Brier or log loss, and the paper has no ECE or Brier evidence
- Basal label smoothing (the user question): the basal-3.0 cards, engine README, v3.0.3 docs and source contain no mention of label smoothing; the published basal-finetune code trains LoRA with plain cross-entropy on the hard gold option code, and the shipped checkpoints' own recipe is unpublished, so basal's use of label smoothing is not confirmed and its only published training code does not use it

**Tags**

#alignment
#preference-optimization
#rlcd

**Source**

https://arxiv.org/abs/2307.12950
