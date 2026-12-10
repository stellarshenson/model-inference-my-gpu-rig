**Strictly Proper Scoring Rules, Prediction, and Estimation (2007)**

This paper studies scoring rules, the numerical rewards used to judge probabilistic forecasts, and establishes which rules make honest probability reporting optimal. A scoring rule is proper if a forecaster maximizes expected score by quoting her true predictive distribution, and strictly proper if that optimum is unique. The authors develop the theory on general probability spaces, characterize proper scores through convex entropy functions and Bregman divergences, and prove a rigorous version of the Savage representation for categorical variables. They review the logarithmic, spherical and quadratic (Brier) scores, present the continuous ranked probability score (CRPS) and its multivariate generalization the energy score, and construct scores from negative definite kernels. The framework extends to quantile and interval forecasts, where they propose the interval score, and to estimation, where maximizing a proper score gives a consistent estimator with maximum likelihood as a special case. A weather-forecast case study shows that intuitive but improper scores reward overconfident, nearly deterministic forecasts. The work supplies the mathematical basis for training and evaluating calibrated probabilities.

**Key mechanism**

- A scoring rule S(P, x) rewards forecast P when outcome x materializes; S(P, Q) is its expectation under Q. It is proper if S(Q, Q) >= S(P, Q) for all P and Q, and strictly proper if equality holds only at P = Q, so the unique expected-score maximum is the true belief
- Characterization (Theorem 2.2): a regular scoring rule is (strictly) proper if and only if S(P, omega) = G(P) - integral G*(P, omega) dP(omega) + G*(P, omega), where G is a (strictly) convex entropy function and G* is a subtangent of G at P; on a finite sample space with a smooth entropy function the divergence d(P, Q) = S(Q, Q) - S(P, Q) becomes a Bregman divergence
- Categorical case (Theorem 3.2, McCarthy-Savage representation): S(p, i) = G(p) - <G'(p), p> + G'_i(p) for a (strictly) convex G on the simplex and subgradient G'. The Brier score comes from G(p) = sum_j p_j^2 - 1, the log score from G(p) = sum_j p_j log p_j, and the spherical score from G(p) = (sum_j p_j^alpha)^(1/alpha)
- Density forecasts: quadratic score 2p(omega) - ||p||_2^2, log score log p(omega), pseudospherical score p(omega)^(alpha-1) / ||p||_alpha^(alpha-1). For CDF forecasts CRPS(F, x) = -integral (F(y) - 1{y >= x})^2 dy = (1/2) E|X - X'| - E|X - x|, the integral of Brier scores over all thresholds. The energy score replaces |.| with a beta power of a norm on R^m and is strictly proper for beta in (0, 2), becoming proper but not strictly proper at beta = 2. All are instances of a kernel construction: for a nonnegative continuous negative definite kernel g, S(P, x) = (1/2) E_P g(X, X') - E_P g(X, x) is proper
- Quantile and interval forecasts: for nondecreasing s, S(r; x) = alpha s(r) + (s(x) - s(r)) 1{x <= r} + h(x) is proper for the alpha-quantile; the interval score S_alpha(l, u; x) = -((u - l) + (2/alpha)(l - x) 1{x < l} + (2/alpha)(x - u) 1{x > u}) rewards narrow intervals and penalizes exceedances
- Estimation: the optimum score estimator maximizes the mean score over parameters, is consistent, and generalizes maximum likelihood, the special case of the log score; the general problem is M-estimation. This is the training signal: pick the proper score whose loss matches the task and maximize it

**Main findings**

- Several intuitive scores are improper: the linear score p(x) encourages overprediction at the modes of the true density and the probability score over a neighborhood is improper too, while the predictive model choice criterion -(E_F X - x)^2 - Var_F(X) is maximized by quoting a point measure at the predictive mean rather than the true distribution (theoretical)
- Case study: 16,015 records of 48-hour sea-level pressure forecasts over the North American Pacific Northwest in a six-month 2000 period from a five-member MM5 ensemble; ensemble-mean RMSE 3.30 mb against a square root of average ensemble variance of 2.13 mb, ratio 1.55, so the ensemble was underdispersive (measured)
- Proper scores selected inflation r > 1: quadratic 2.18, spherical 1.84, logarithmic 2.41, CRPS 1.62; the improper linear and probability scores selected r = 0.05 and 0.02, implying near-deterministic forecasts and a wrong conclusion (measured). The log score chose the largest inflation because it penalizes low-probability events harshly when ensemble spread collapses, while CRPS was less sensitive to extreme cases and the authors find it an attractive alternative (measured, one dataset)
- Nominal coverage was reached at r = 1.78 for 50% intervals and r = 2.11 for 90% intervals, while the interval score was maximized at r = 1.56 and 1.72; coverage and sharpness pull toward different inflations, which the interval score resolves (measured)
- Bilinear-process simulation, 100,000 one-step 95% intervals: the true conditional interval I scored coverage 95.01%, width 4.00 and interval score -9.55; the unconditional interval J scored 95.08%, 5.45 and -16.09; the minimum-width interval K scored 94.98%, 3.79 and -10.64. K was narrowest yet worse than I (simulation)
- Skill scores (S_fcst - S_ref)/(S_opt - S_ref) are generally improper even when the underlying score is proper; the Brier skill score is only asymptotically proper (Murphy 1973), and Mason's (2004) claim of exact propriety rests on unjustified approximations and is incorrect (theoretical)
- Caveat: the empirical support is one case study on one ensemble, region and season plus one synthetic simulation; the rest is mathematical theory or asymptotic equivalence. The digest follows the November 2005 University of Washington technical report (DTIC ADA454828), the preprint of the JASA 2007 article, which is peer reviewed

**Key takeaways**

- Train and select with the proper score you will report: minimizing mean Brier or log score is optimum score estimation, so the true conditional distribution is the population optimum, while accuracy-like or confidence-rewarding metrics can be reversed by misreporting, as the inflation experiment shows
- Use Brier for bounded probability outputs, since its divergence is squared Euclidean and it aggregates simply; use NLL when the likelihood is the object and expect more sensitivity to rare events
- Score distributional outputs with CRPS: strictly proper, in target units, equal to MAE for point forecasts, with closed forms for normal forecasts and Monte Carlo evaluation for ensembles; use the energy score for vector targets
- Score intervals with the interval score rather than width or coverage alone, and compare interval procedures at equal nominal coverage or equal width
- Match the score to the decision: for binary events the Savage representation assigns a weight measure over cost-loss ratios, uniform for Brier and concentrated near 0 and 1 for the log score
- Do not use the log score with continuous densities to judge discrete outcomes; density ordinates can be inflated at the target values, so use CDF-based scores or restrict the sample space
- Compare scores only over exactly the same forecast situations; pooling regions, seasons or folds while varying the situation set confounds intrinsic predictability with model quality
- Check propriety before adopting a metric: an improper metric can be improved by misreporting, so it belongs among diagnostics, not in model selection

**Relevance**

- The campaign's Brier and NLL metrics are Examples 3.3 and 3.5 of this paper, and the characterization theorem makes the true conditional distribution the population optimum of NLL and Brier, the premise of the calibration-first scoring in E01-H8 (ACC-DECIDE-69-HALLU-OBJ). The source does not treat ECE or binned calibration error, so keep ECE as a diagnostic and anchor calibration claims on Brier and NLL
- The comparability rule binds the campaign's arm and fold comparisons: every arm must be scored on exactly the same evaluation items, and skill scores do not repair a mismatched item set because they are generally improper
- The interval score maps onto risk-coverage threshold selection, but the source has no evidence on language models, hallucination detection or 2B decision models; it bears on the metric layer of the campaign, not on the RLCD approximation or the detection architecture

**Tags**

- #calibration
- #proper-scoring-rules
- #crps

**Source**

- https://doi.org/10.1198/016214506000001437
