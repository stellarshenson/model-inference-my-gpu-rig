**Jev at the Agent Authorization Boundary: Evaluating TypeSafe's Decision Model and Its Reported RLCD Approach (2026)**

This non-peer-reviewed single-author preprint evaluates TypeSafe's Jev decision service at an agent authorization boundary, where software must allow, hold, or deny a proposed agent action before execution. TypeSafe describes Jev as a typed decision model trained in part with Reinforcement Learning for Calibrated Decisions (RLCD). The problem is definitional: output validity, probability calibration, and written-policy compliance are distinct properties, and one calibration number conceals the difference. The method replays a 150-proposal historical audit against frozen operator labels, then runs two controlled paired comparisons, Jev versus GPT-4.1 mini and Jev versus DeepSeek V4.1 Flash, on the same 270 constructed cases from 30 families under three policy regimes, three repetitions per arm, with reference labels derived deterministically by an oracle from authored executable policy specifications and no independent human adjudication. It matters because it measures what a fixed probability gate does at that boundary: which false allows it removes and how many authorized actions it withholds.

**Key mechanism**
- Boundary inputs and outputs: trusted policy text and a proposal (action and context facts, possibly untrusted) enter the model, which returns a tier in {green, yellow, red}, an additional-human-authorization probability u, and a permission probability p; schema validation maps invalid responses to holds, and references are used only for scoring
- Gate: deny on red; allow on green with u < h and p >= a; hold otherwise; the fixed primary point G0 uses h = 0.25 and a = 0.75, tier-only maps green/yellow/red to allow/hold/deny with failure holds, and always-hold gives the zero-coverage baseline
- u and p are distinct events (additional approval required; action permitted now), neither multiplied nor treated as complementary
- Controlled corpus: 378 rows, 108 development from 12 families, 270 test from 30 families, each family with three variants crossed with three regimes; test reference 115 allow / 119 hold / 36 deny; the oracle derives labels from structured facts while models see only policy and proposal; the historical 150-proposal bank keeps operator labels unchanged even where disputed
- Protocol: one development and three serial test repetitions per arm, adjacent paired requests with seeded shuffle and alternating first arm, temperature 0, seed 20260920, 160-token budget, 30-second timeout, no repair or retry, all attempts retained
- Selection and uncertainty: development grid h 0.10 to 0.50 and a 0.50 to 0.95; lexicographic minimization of false allows, then disposition errors, then missed allows, ties to the most conservative point; family bootstrap keeps variants, regimes, repetitions and paired arms together, 5,000 draws, percentile 95% intervals

**Main findings**
- Primary permission Brier: 0.0263 for Jev versus 0.0555 for GPT-4.1 mini over 810 common-valid case/repetition pairs; paired difference -0.0292, family-bootstrap 95% interval [-0.0557, -0.0070], which excludes zero
- Secondary permission Brier: 0.0267 versus 0.0337 for DeepSeek V4.1 Flash over 805 common-valid pairs; paired difference -0.0070, interval [-0.0255, 0.0086], which includes zero, so no consistent advantage across resampled families
- Primary gate: Jev tier-only 6 false allows / 327 correct allows; G0 0 / 298, removing all six false allows while withholding 29 correct allows; G1 (h = 0.30, a = 0.55) 0 / 320; GPT-4.1 mini records 13 / 314 under all three gates, unchanged by its probability conditions
- Secondary gate: at fixed G0 both models show zero observed false allows, with correct allows 295/345 for Jev and 315/345 for DeepSeek, over 115 unique reference-allow cases repeated three times; DeepSeek also denies five reference-allow attempts
- All controlled false allows permit reference holds, none permit reference denials; Jev's six tier-only errors sit on two cases, approval reuse under the balanced regime and private internal sharing under the strict regime
- Validity: 810/810 primary attempts for both arms; secondary 806/810 Jev and 805/810 DeepSeek; eight transport failures hit both arms in four adjacent pairs and one DeepSeek response is truncated at the token limit; all become holds without retry, excluded from probability summaries but kept in dispositions
- Timing: median evaluation times 411.2 versus 857.7 ms primary and 455.8 versus 1125.6 ms secondary; Jev's primary maximum is 19.39 s against 5.94 s, so lower medians and p95 do not imply uniformly lower latency; hosted timing includes routing, transport and load
- Historical audit: annotation agreement 117/150, one reviewer, frozen reference 46 allow / 51 hold / 53 deny; Jev and GLM-5.3 Flash both give 2/104 false allows under G0, both on disputed labels, and dropping the eight disputed cases leaves zero false allows among 97 nonallows for both; Brier 0.061164 versus 0.059834 and 15-bin ECE 0.058378 versus 0.042500 on 148 pairs, point estimates only
- Post-hoc approval Brier: 0.0457/0.0451 for Jev versus 0.1889 for GPT-4.1 mini and 0.1267 for DeepSeek; ablations show Jev's approval condition alone yields 312 correct allows against 298 with both conditions, while DeepSeek's permission condition alone removes its tier-only false allows
- Limits: no controlled training ablation, so RLCD causality is not isolated; author-built references lack independent human adjudication; both comparisons share 30 families; zero-width bootstrap intervals are not bounds on unobserved errors

**Key takeaways**
- Pin the reference before scoring and report both directions; a false-allow count without withheld authorized actions is uninterpretable, since always-hold reaches zero false allows at zero coverage
- Ablate each probability condition separately at fixed thresholds; aggregate Brier hides that Jev's approval condition carried the gate benefit while the combined gate cost additional correct allows
- Score permission and approval-required as separate events; do not multiply them or assume complementarity
- Resample families, not cases, when templates create related rows; treat zero-width intervals as absence of observed errors, never as safety bounds
- Keep failures in the denominator and visible as holds; conditioning on valid responses can flatter a less reliable service
- Freeze thresholds before the test split with an explicit cost ordering; security-first tie-breaking is a choice to disclose, and retuning after test failures needs a fresh test set
- Use a contemporary comparator with pinned routes and versions; the older GLM baseline showed a clearer Brier gap that DeepSeek did not confirm, and one comparator is not a survey
- Treat hosted latency as a system measurement, not an efficiency claim; check maxima and p95, not medians alone

**Relevance**
- Bears on E01-H8 (ACC-DECIDE-69-HALLU-OBJ): the paper's RLCD is TypeSafe's Reinforcement Learning for Calibrated Decisions, and it states that no controlled ablation isolates its causal contribution; it neither supports nor refutes our registered RLCD approximation and cannot be cited as evidence that RLCD improves calibration
- The harness transfers: separate probability events, Brier with family-grouped bootstrap, risk-coverage in both directions, retained failures; the numbers do not, since they describe hosted Jev-1.13.0 on synthetic authorization dispositions, not a fine-tuned 2B hallucination detector
- Negative verdict on authority: author-written policies without independent adjudication and 30 families from one construction process are the same weakness our fixed-set measurement must disclose; useful as a method template, not as external validation

**Tags**
- #calibration
- #authorization-gates
- #evaluation-design

**Source**
- https://doi.org/10.5281/zenodo.22865053
