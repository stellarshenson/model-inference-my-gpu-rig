**SaySelf: Teaching LLMs to Express Confidence with Self-Reflective Rationales (2024)**

SaySelf is a two-stage training framework that makes a language model emit an answer, a 1-10 confidence score and a first-person rationale. LLMs hallucinate and rarely state confidence; prompting methods are poorly calibrated or need many samples, and training methods give binary or coarse labels. SaySelf samples 100 reasoning chains per question, clusters them, derives the confidence label from cluster consistency, has GPT-4 summarize the inconsistencies into a rationale, fine-tunes on answer, rationale and confidence, then applies PPO with a quadratic reward tying confidence to correctness. It reports lower calibration error than six baselines with maintained accuracy and one-pass inference; it is peer-reviewed at EMNLP 2024 and NVIDIA co-authored.

**Key mechanism**
- The dataset covers 90,000 HotpotQA questions; the vanilla model samples N=100 chains at temperature 1.2, embeds them, clusters at similarity threshold T=0.9 and keeps one representative per cluster
- The confidence label is c = round(Sc/N * 10), where Sc is the size of the cluster containing a correct response; questions with no correct sample are dropped, so c is a sample-consistency score in 1-10, not a ground-truth probability
- GPT-4 reads the representatives and writes a 1-3 sentence first-person rationale of the inconsistent knowledge facts; the prompt forbids mentioning multiple responses or the ground truth, since the student sees only its own answer at inference
- SFT maximizes log P(s|q) + log P(r|s,q) + log P(c'|s,r,q) over all parameters, where s is the chain, r the rationale and c' the natural-language confidence; the full model is trained with no separate calibration head, in about one hour per stage on four A6000 GPUs
- PPO uses reward R = 1 - 2*(I(response) - confidence)^2, with I()=1 for a correct answer and confidence normalized to [0,1]; the reward is 1 when confidence equals correctness, an incorrect answer at confidence 1 gets -1, and a correct answer at confidence 0 also gets -1
- The reward is an affine transform of the per-sample Brier score, R = 1 - 2*(I - c)^2, hence a strictly proper scoring rule; the policy and value function are learned, and test-time inference is one pass with no sampling

**Main findings**
- With all methods implemented on Mistral-7B, ECE (Equation 4, the mean absolute per-response difference |I(a) - conf(a)|; lower is better) is lowest on all six datasets: HotpotQA 0.3558 against GCE 0.3597; TruthfulQA 0.3368 against GCE 0.3639; StrategyQA 0.3907 against SC 0.3957; FEVER 0.3704 against AS 0.3973; HaluEval 0.2661 against R-Tuning 0.2777; ParaRel 0.3272 against AS 0.3926; Table 1 marks p < 0.05, though the HotpotQA margin is only 0.0039
- AUROC is best on every dataset (higher is better): 0.7156, 0.6107, 0.6074, 0.6481, 0.7318 and 0.6816 in table order; accuracy is maintained, for example HotpotQA 0.3585 against R-Tuning 0.3664, while self-consistency is overall more accurate but slower
- Ablations separate the parts: without RL, HotpotQA ECE is 0.3704 against 0.3558; without rationales and confidence targets it is 0.5063; without rationales only it is 0.3750; a naive signed reward gives 0.6129, so the quadratic shape carries much of the gain
- On SQUADRUN, confidence is 0.4962 on unanswerable questions and 0.7406 on answerable ones, a gap of 0.2444, the largest among the methods; GCE has a gap of 0.0004 and AS 0.0122
- GPT-4 faithfulness scores for SaySelf rationales are 8.3, 8.6, 5.5, 7.8, 8.5 and 7.4 in table order; StrategyQA is the exception, where AS scores 8.1 against 5.5 because true/false questions yield one or two clusters and high variance; GPT-4 ratings correlate with two PhD annotators at Spearman 0.89 on 200 questions
- Llama 3 8B reproduces the direction: HotpotQA ECE 0.3296 against AS 0.3525 and R-Tuning 0.4094; FEVER 0.3844 against AS 0.3944; HaluEval 0.2427 against AS 0.3027, with HotpotQA accuracy 0.4284 against R-Tuning 0.4348
- The paper states its dependence on multiple sampled chains and the open question of CoT faithfulness; human evaluation is 200 questions from two annotators; Equation 4's ECE is a per-sample L1 measure, not the binned ECE of Guo et al., so it is not numerically comparable to a 10-bin top-label ECE

**Key takeaways**
- If calibration is the target, optimize a proper scoring rule directly; R = 1 - 2*(I - c)^2 is Brier-equivalent, and the same construction applies to a decision model's option probabilities
- Do not port the pipeline to a 2B decision model unchanged: 90,000 questions times 100 samples is 9 million generations, GPT-4 writes the rationales, and the label comes from the same model's consistency
- Treat the confidence target as self-consistency pseudo-labels, not ground truth; validate on held-out rows and check that clusters capture knowledge differences rather than paraphrase noise
- Keep a calibration stage after SFT; SFT alone leaves HotpotQA ECE at 0.3704 against 0.3558 with PPO, a 0.0146 absolute gain
- Design the reward shape deliberately; a naive signed reward produced 0.6129 ECE, so the quadratic penalty, which also punishes underconfidence on correct answers, is doing work
- For multiclass typed decisions, replace the scalar confidence reward with a proper scoring rule over the option simplex and compare only metrics computed the same way; one-pass inference still generates rationale tokens, so measure latency on the target card

**Relevance**
- The reward is the transferable part: a Brier-score transform that targets calibration directly, relevant to the E01-H8 (ACC-DECIDE-69-HALLU-OBJ) RLCD approximation and the calibration-first scoring (ECE, Brier, NLL, risk-coverage); SaySelf is not TypeSafe's unpublished RLCD and must not be labelled as a reproduction
- The full pipeline is scale-inappropriate for the 2B one-pass decision models: 7B/8B full fine-tuning, 90,000 HotpotQA questions, 100 samples each and GPT-4 rationales do not transfer, and the multi-sample consistency label has no analogue at typed-decision inference
- The paper does not use or mention label smoothing, relevant to ACC-DECIDE-57-FT-SMOOTH; on basal, no published statement says it used label smoothing either: the project's survey (tmp/workflows/decision-models/basal/survey.md) and its collected cards, engine README, docs and source contain no label-smoothing mention, and the only published fine-tune path trains a LoRA on the option-code loss, so the record neither confirms nor rules it out

**Tags**
- #calibration
- #reinforcement-learning
- #decision-models

**Source**
- https://arxiv.org/abs/2405.20974
