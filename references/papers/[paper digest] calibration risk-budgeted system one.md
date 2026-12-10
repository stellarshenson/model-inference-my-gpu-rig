**Calibration and Risk-Budgeted Decisions with System One Models (2026)**

The paper studies binary forced-action decisions made with System One models, compact models that map an input to a bounded decision score instead of generating text. Workflows such as moderation, safety gating and document reranking require an action for every input when human deferral is unavailable: a utility-maximizing action (allow a safe input, discard an irrelevant document) or a conservative fallback (block, retain). The problem is threshold choice. System One vendors claim well-calibrated probabilities, but calibration measured on one distribution does not carry to another, and setting the threshold at the risk budget alpha bounds the False Omission Rate (FOR) only under exact calibration. The authors specialize Learn Then Test (LTT), a finite-sample risk-control procedure, to certify thresholds whose conditional FOR stays below alpha with probability at least 1 - delta. They compare Naive (threshold = alpha) and Empirical selection against LTT across six datasets and nine scorers, including the local open-weights Kev-0.8B. A policy can then be certified without trusting the scores as true probabilities, at the cost of returning no policy when certification fails. The paper is an arXiv preprint (v1, 14 October 2026), not peer reviewed, so its numbers are the authors' unreplicated experiments.

**Key mechanism**

- A frozen scorer returns s(x) in [0, 1]; a threshold tau sends scores below tau to the utility-maximizing action (allow, discard) and the rest to the conservative fallback (block, retain), so the controlled risk is FOR = P(Y = 1 | accepted), the positive rate inside the accepted subset
- The objective maximizes the accepted measure mu(tau) = P(s(X) < tau) subject to R(tau) <= alpha, in finite samples phrased as P(R(tau) <= alpha) >= 1 - delta
- Naive thresholding assumes the identity R(tau) = E[S | S < tau] + E[m(S) - S | S < tau], where m is the true calibration function; exact calibration yields R(tau) <= tau so tau = alpha suffices, but any in-region calibration error enters directly
- LTT fixes up to 200 ordered candidate thresholds from fit-split score midpoints plus 0 and 1, independently of the calibration sample, then counts N_j accepted inputs and K_j positives per candidate
- Each candidate tests H_j: R(tau_j) > alpha with the exact binomial tail p_j = sum over k <= K_j of C(N_j, k) alpha^k (1 - alpha)^(N_j - k); the fixed-order walk stops at the first p_j > delta and keeps the certified prefix
- It returns the largest certified threshold or non-deployment; Theorem 1 bounds the probability that any certified threshold exceeds alpha by delta under i.i.d. calibration data, and support must reach ceil(log delta / log(1 - alpha)) accepted examples even with zero errors (45 at alpha = 0.05, 22 at alpha = 0.10)

**Main findings**

- Across 47 model-dataset pairs and six budgets (alpha from 0.05 to 0.50), Naive thresholds exceeded the target in 42.0% of settings with defined test risk (105 of 250; mean excess 7.09 points, maximum 73.26 at alpha = 0.05) and Empirical selection in 51.7% (108 of 209; mean excess 1.17 points)
- LTT exceeded in 7.8% (12 of 153; mean excess 0.10 points, maximum 3.47), achieved by returning non-deployment rather than an unsafe policy; certifications covered 21.3% of policies at alpha = 0.05 and 76.6% at alpha = 0.50
- Calibration varies by dataset: Jev's ECE runs from 0.034 on WildGuardMix to 0.29 on SciDocs (Brier 0.073 to 0.236), Span-01 reaches ECE 0.500 on Aegis and AUROC 0.288 on S-Labs, and no architecture dominates all six datasets
- Aggregate calibration does not predict viability: on StackOverflow Kev-base beats Kev-ft on ECE (0.051 versus 0.16) but loses on AUROC (0.599 versus 0.81), because risk depends on error inside the accepted subset, not average error
- Naive thresholds fail both ways: on Aegis at alpha = 0.15 Span-01 reaches 95.3% utility at 60.9% test FOR against a 15% budget, while on WildGuardMix Jev is over-conservative at 68.7% utility and 3.3% risk, and LTT safely lifts it to 96.8% utility at 12.8% risk
- General System One models are competitive when they certify: on WildGuardMix at alpha = 0.15 Jev and GPT-6-Luna reach 96.8% and 92.6% LTT utility versus Qwen3Guard's 95.1%, while Span-01 and Solar-Decide often return no certificate
- Fine-tuning Kev-0.8B on roughly 10k examples for 37 minutes on one RTX 5090 (rank-16 LoRA and a pointer head on frozen Qwen3.5-0.8B-Base) lifted LTT availability from 1 of 6 datasets to 6 of 6 at alpha = 0.15, and from 13 of 36 to 31 of 36 across budgets
- Cost and latency: Kev-ft runs at $0.0030 per 1,000 examples and 98 ms each, against Jev at $0.0216 and 383 ms and GPT-6-Luna at $0.0375 and 320 ms; PCA-Ridge is cheap per call ($0.0026) but averages 5,247 ms because every input passes through a Qwen3-8B embedding pipeline
- Limits: the guarantees assume i.i.d. calibration and deployment data; six English benchmarks, one seed, no shift or adversarial test; ATBench scores truncated trajectories and reranking uses constructed pairs; a low measured FOR is explicitly not an equity or safety endorsement

**Key takeaways**

- Do not set the operating threshold at the risk budget on the strength of a calibrated-probabilities claim; Jev's ECE varied roughly eightfold across datasets
- Select thresholds on held-out calibration data with a finite-sample procedure such as LTT, and report the non-deployment rate beside the certified operating point, since availability is the price of the guarantee
- Track conditional risk on the accepted subset, not only global ECE and Brier; Kev-base versus Kev-ft shows aggregate calibration and discrimination can diverge
- Size calibration sets for the tightest budget: at alpha = 0.05 and delta = 0.10, certification needs at least 45 accepted examples even with zero observed errors
- Treat non-deployment as a designed outcome with a named fallback action, and monitor how often and on which inputs it fires
- When a general interface fails to certify, fine-tuning a small local model recovers availability, at the cost of labeled data and training compute
- Prefer end-to-end small models over embedding-plus-classifier pipelines when latency matters; PCA-Ridge was roughly 50 times slower than Kev-ft
- Separate the transferable lesson (finite-sample threshold certification, subset-conditional risk) from benchmark-specific rankings, which shifted by dataset and model family

**Relevance**

- Directly applicable to the calibration-first scoring in the decision-model campaign: LTT is a concrete candidate for turning the risk-coverage analysis into a certified threshold at a stated hallucination-miss budget under ACC-DECIDE-69-HALLU-OBJ, once the positive class is defined as the harmful or hallucinated case that the utility-maximizing action would miss
- Not transferable as evidence: the paper evaluates moderation, safety and reranking datasets, not hallucination labels, uses no 2B model (Kev is 0.8B), and runs a single seed on English data, so its rankings should not choose or score the campaign's 2B decision models
- The paper does not evaluate RLCD or TypeSafe's RLCD definition; it only measures Jev as a probability interface, so it does not resolve the E01-H8 registration and should not be cited as doing so

**Tags**

- #calibration
- #risk-control
- #decision-models

**Source**

- https://arxiv.org/abs/2610.19811
