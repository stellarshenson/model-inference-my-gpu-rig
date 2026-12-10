**Contrastive Language Models: A System One Model for Fast and Generalizable Decision-Making (2026)**

The article introduces Contrastive Language Models (CLMs), a class of System One models trained with a contrastive objective that maps states and actions into a shared embedding space. A CLM scores candidate actions by their alignment with the current state and selects the highest-scoring one. The authors release CLM-8B, pre-trained on 60M Nemotron Q&A pairs, mid-trained on 30M synthetic hard negatives, and post-trained on 1M agentic trajectories. They report performance comparable to Jev on computer-use, gaming, and tool-calling tasks with up to 9x lower latency, and new state-of-the-art numbers when fine-tuned as a trajectory reward model. The training and serving infrastructure disaggregates states and actions so their embeddings can be cached and reused independently. The result matters because it treats action selection as retrieval over embeddings, a route to low-latency decisions; the caveat is that the decision scores are similarity values with no calibration evaluation reported.

**Key mechanism**
- Two learned encoders: a state encoder maps an observation to an embedding, and an action encoder maps an action or an action phrase such as "Mario should (action)." to the same space
- Training uses InfoNCE over (state, action) pairs: a state is pulled toward the action taken and pushed away from all other actions, so the encoders learn similarity rather than a next-token distribution
- At inference the encoders serve directly as a zero-shot classifier: the model computes dot products between the state embedding and candidate action embeddings, softmaxes the scores, and selects the highest one
- Candidate generation stays outside the model: the deployment loop builds the set, scores it against the current observation, and acts on the selected action
- The recipe has three stages: 60M Nemotron Q&A pairs, 30M synthetic hard negatives, and 1M agentic trajectories, with the hard negatives sharpening discrimination among plausible alternatives
- State and action embeddings are produced by separate encoders and cached and reused independently, which is the basis of the serving-efficiency claim

**Main findings**
- CLM-8B is an 8B-parameter model trained on the three-stage recipe (60M Q&A pairs, 30M synthetic hard negatives, 1M agentic trajectories); no stage ablation is reported
- The release claims performance comparable to Jev on computer-use, gaming, and tool-calling tasks with up to 9x lower latency; it gives no per-task accuracy, confidence interval, or evaluation protocol
- The Dino Run demo, zero-shot on a 4090 GPU, reports 16 ms average latency and a score of 00052 for CLM against 150 ms and 00010 for Jev
- Fine-tuned as a trajectory reward model, CLM sets a new SOTA on DeepSWE at 81.6% and Terminal Bench 2.1 at 87.6%; baseline values, run counts, and variance are absent
- The authors report scaling laws: test contrastive loss falls as a power law with training compute, model size, and dataset size; no fitted exponents or plots appear
- The infrastructure claim is architectural, not benchmarked: disaggregated state and action embeddings are cached and reused independently as the basis of serving efficiency
- No calibration evaluation is reported: the softmax distribution appears once in a diagram (left 5%, jump 80%, right run 15%), but there is no expected calibration error, Brier score, negative log-likelihood, reliability diagram, or risk-coverage analysis
- The source is a short article-style slide deck (Stanford, NVIDIA Research, Sep 23, 2026) on Notion; it is not peer-reviewed, has no methods section or compute budget, and reads as a release announcement

**Key takeaways**
- Use the dual-encoder retrieval pattern where decision latency dominates: dot-product scoring with cached state and action embeddings is a credible route to 16 ms per decision
- Treat "comparable to Jev" as a claim, not a measurement: rerun the comparison with fixed prompts, candidate sets, and scoring before using CLM as a control
- Add a calibration layer: similarity-derived softmax values are not calibrated probabilities, and the project's ECE, Brier, NLL, and risk-coverage harness is exactly the missing evaluation
- Fix and log the candidate set, since the softmax denominator depends on which alternatives are present; adding or removing candidates changes the reported probability for the same state
- Test out-of-distribution action descriptions before relying on zero-shot extension, because new actions are scored through the action encoder and depend on its generalization
- Keep the policy claim separate from the reward-model claim: the DeepSWE and Terminal Bench numbers come from trajectory-reward fine-tuning and do not establish the policy's accuracy
- Do not budget training from the scaling-law statement without local fits: the power-law form is stated, but the exponents and data are not published

**Relevance**
- Basal label smoothing (project question): no. The published basal fine-tuning code in the campaign copy of basal-engine v3.0.3, `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/basal/finetune.py` line 277, uses `F.cross_entropy` against the hard gold option index, with no label-smoothing term or coefficient; the model cards and engine docs make no smoothing statement, and the only "smoothing" strings in the source tree are CSS font-smoothing. The shipped basal-3.0 checkpoints have no published training recipe beyond "fine-tuned from Bielik v3.0 Instruct bases", so vendor-side smoothing cannot be confirmed or denied. This bears on E01-H5 in docs/experiments/decision-models-experiments.md: basal is not evidence for smoothing, and the 0.05-0.10 run remains our construction
- The article is a Family IV contrastive decision model (dual encoders, similarity decisions, calibration layer required), not the RLCD route registered as E01-H8 (ACC-DECIDE-69-HALLU-OBJ): its signal is InfoNCE over state-action pairs, and it reports no calibration result that could support ACC-DECIDE claims

**Tags**
#contrastive-learning
#system-one-models
#decision-models

**Source**
https://contrastive-lm.notion.site
