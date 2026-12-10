**FIRST: Teach A Reliable Large Language Model Through Efficient Trustworthy Distillation (2024)**

This EMNLP 2024 paper studies tuning-induced mis-calibration: fine-tuning improves accuracy but makes a model overconfident on its top-1 token and underconfident below it, and distillation from such a teacher passes the bias to the student. FIRST is an offline white-box method that transfers only the teacher's top-5 token probabilities per position, re-calibrates them with temperature scaling chosen on validation, and trains a 7B student with KL divergence against them. It compares fine-tuning, direct top-5 distillation, a label-smoothing variant and the temperature-scaled method across Llama-1 33B, Llama-2 13B and OpenLlama 13B teachers, in-domain on CSQA and BoolQ and out-of-domain on CSQA and OBQA. The headline is 2.3 accuracy points and 10 ECE points better than fine-tuning on average. The direct-distillation baseline uses no label smoothing; smoothing is a separate arm on the teacher's top-5 distribution and is rejected. The basal-3.0 family publishes no smoothing statement either; see Relevance.

**Key mechanism**

- Concentrated knowledge: the top-5 teacher candidates carry over 95% of the probability mass; the full 50k-vocabulary distribution over 100,000 samples of 2,048 tokens is estimated at 120 TB versus 1.2 GB for top-5
- Teacher preparation is offline: fine-tune the teacher with hard labels, freeze it, and extract top-5 probabilities for every training position; the student later sees the same data
- Trustworthy maximization: temperature-scale each top-5 distribution, P_T(i) = exp(P_T(i)/c) / sum_j exp(P_T(j)/c), on probabilities rather than logits; c is selected by grid search on validation ECE from 0 to 1 in 0.1 steps then 0.02, with c=1 flattening toward 0.2 and small c sharpening
- Label smoothing is the alternative: delta=0.1 subtracts 0.1 from top-1 and adds 0.025 to ranks 2 through 5; the paper rejects it because it can disturb the top-1/top-2 ranking and applies a constant correction regardless of overconfidence
- Knowledge matching: the student scores the teacher's top-5 tokens and minimizes KL divergence, the sum over positions of D_KL(P_T || P_S); teacher weights stay frozen, c is fitted on validation, and only student weights are learned
- Trust is Accuracy minus ECE, with ECE adapted to single-token choice and the chosen token's probability as confidence; subtracting ECE avoids weighting calibration by accuracy

**Main findings**

- The plain distillation baseline uses the teacher's raw top-5 distribution with no smoothing; label smoothing appears only as the "Distill 7B w/ LS" ablation, which smooths the teacher distribution with delta=0.1
- Fine-tuning is badly mis-calibrated: OpenLlama 7B out-of-domain CSQA reaches 21.6 ECE at 28.3 accuracy (Trust 6.7), and mean ECE over the 12 Table 1 cells is 14.9 points
- Direct distillation inherits the problem: Llama-1 7B and Llama-2 7B reach ECE 9.4 and 10.9 on in-domain CSQA, close to fine-tuning, and OpenLlama BoolQ distillation is worse than fine-tuning at 6.2 versus 3.6
- FIRST improves every cell against fine-tuning: better ECE and accuracy in all 12 cells; Table 1 averages 2.24 accuracy points and 9.96 ECE points, so the abstract's 2.3% and 10% are percentage points
- FIRST beats direct top-5 distillation: lower ECE in 11 of 12 cells with one tie, mean ECE 4.9 versus 9.2 and mean accuracy 2.5 points higher; mean Trust is 58.1 versus 45.9 for fine-tuning and 51.3 for distillation (averages over the 12 cells)
- Label smoothing is unstable: Llama-1 BoolQ reaches 19.0 ECE versus 4.0 for plain distillation and 6.5 for fine-tuning, while Llama-2 BoolQ slightly improves to 3.9; fixed-delta smoothing is unstable rather than never helpful
- Limitations: largest teacher 33B, 7B Llama-family students, single-token multiple choice on CSQA, BoolQ and OBQA; no comparison with post-hoc temperature scaling of the student, student-side smoothing or full-distribution distillation, and the out-of-domain selection protocol is not described

**Key takeaways**

- The campaign's label-smoothing arm (E01-H5, ACC-DECIDE-57-FT-SMOOTH) smooths student hard labels; FIRST smooths teacher soft labels, so its negative result does not settle that arm and should not be cited against it
- FIRST supports the calibration-first premise: a temperature fitted on held-out rows against ECE improves the probability source before use, the same lever as the E01-H3 refit
- For four or five decision options, top-5 truncation buys nothing; use the full option distribution and refit one temperature per question type, as basal's shipped calibration does
- Compare against post-hoc temperature scaling of the sharp-SFT model, which FIRST omits; it is the cheapest calibration baseline and is needed before crediting any loss intervention
- Treat FIRST's gains as mechanism evidence, not transferable effect sizes: 7B Llama teachers and multiple-choice evaluation differ from 2B Qwen decision models on JevBench, and it reports single runs without intervals
- If label smoothing is kept, sweep delta and report per-cell results; a fixed delta of 0.1 was catastrophic on one task and mildly helpful on another

**Relevance**

- The campaign's label-smoothing arm tests student-side smoothing, while FIRST tests teacher-side smoothing and rejects it; the paper is context for the hypothesis, not a test of it
- Basal answer, from the campaign's basal screening record: basal-3.0's cards, engine README and source publish no training recipe and never mention label smoothing; they state only fine-tuning from Bielik v3.0 instruct bases; the published basal-finetune tool trains LoRA with the readout loss on option codes and has no smoothing parameter, and the shipped calibration is post-hoc per-type temperature scaling; so no published evidence that basal used label smoothing, and its original recipe cannot be confirmed or denied
- The scale and task mismatch is real: 7B Llama models and single-token CSQA/BoolQ ECE are not evidence for transfer to 2B Qwen decision models on JevBench; the useful part is the mechanism, calibrating soft targets on held-out data, not the reported averages

**Tags**

- #calibration
- #knowledge-distillation
- #label-smoothing

**Source**

- https://arxiv.org/abs/2408.12168
