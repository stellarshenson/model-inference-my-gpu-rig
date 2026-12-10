**On Calibration of Modern Neural Networks (2017)**

The paper studies confidence calibration in neural network classifiers: whether the probability attached to a predicted label matches the observed frequency of correctness, formally P(Y_hat = Y | P_hat = p) = p for all p. It reports that modern networks are markedly miscalibrated - almost always overconfident - unlike the LeNet-era networks that Niculescu-Mizil and Caruana found well calibrated in 2005. The authors connect the shift to increased model capacity, Batch Normalization and reduced weight decay, and show calibration error growing with depth and width while classification error falls. They then evaluate post-hoc calibration methods on held-out validation data with the network weights frozen: histogram binning, isotonic regression, Bayesian Binning into Quantiles (BBQ), Platt scaling and its multiclass extensions vector and matrix scaling, and temperature scaling, a one-parameter division of the logits by a learned scalar T. Temperature scaling wins or ties on nearly every vision task and is competitive on NLP. The result matters because a single scalar, fitted in under a second, recovers most of the calibration that accuracy-optimized training destroys, and it leaves the predicted class unchanged. The paper was published at ICML 2017 (PMLR 70) and is peer reviewed.

**Key mechanism**

- Setup: a multiclass network returns a class prediction Y_hat and confidence P_hat = max_k softmax(z)(k), where z is the logit vector. Calibration is measured against held-out samples with the network weights held fixed
- Expected Calibration Error (ECE) partitions predictions into M equal-width confidence bins (the paper uses M = 15), computes each bin's accuracy and mean confidence, and takes the sample-weighted sum of absolute gaps: ECE = sum_m (|B_m| / n) |acc(B_m) - conf(B_m)|. Maximum Calibration Error (MCE) is the single largest bin gap. Both approximate the deviation from the diagonal of a reliability diagram
- Non-parametric methods correct confidence directly: histogram binning assigns each bin a constant corrected probability (the bin's empirical positive rate, which minimizes bin-wise squared loss); isotonic regression jointly learns monotone bin boundaries and values; BBQ Bayesian-averages over all binning schemes with Beta priors on bin probabilities
- Parametric methods fit a map on logits by NLL on the validation set: Platt scaling learns scalars a, b and outputs sigmoid(a z + b); multiclass vector scaling applies a diagonal linear map W z + b; matrix scaling uses a full W whose parameter count grows quadratically with class count K
- Temperature scaling is the single-scalar case: q = softmax(z / T) with W = (1/T) I and b = 0, and T fitted by NLL. Since dividing by T cannot change the argmax, the predicted class and accuracy are exactly preserved
- The supplementary section proves temperature scaling is the unique solution to an entropy-maximization problem subject to the average true-class logit equaling the average weighted logit. T is a one-dimensional convex problem, solvable by conjugate gradient in about 10 iterations

**Main findings**

- Miscalibration is widespread: ECE (M = 15) is typically 4 to 10 percent across six vision and four NLP datasets, on ResNets, ResNets with stochastic depth, Wide ResNets, DenseNets, Deep Averaging Networks and TreeLSTMs, so it is not architecture-specific
- The 1998 LeNet is well calibrated while the 2016 ResNet is not: on CIFAR-100, ECE 4.85 percent for 5-layer LeNet against 16.53 percent for 110-layer ResNet, even though the ResNet is more accurate
- ECE grows with capacity: it rises steadily with depth up to 120 layers at 64 filters, and with width from 10 to 300 filters at fixed depth 14, on CIFAR-100
- Batch Normalization worsens calibration on a 6-layer ConvNet even as accuracy improves slightly, and less weight decay worsens it: ECE keeps improving as weight decay increases well past the setting that minimizes classification error
- The mechanism is NLL overfitting: after learning-rate drops, test NLL rises while 0/1 error keeps falling (CIFAR-100 test error 29 to 27 percent in the overfitting region). Capacity is spent sharpening probabilities, so overfitting shows up as probabilistic error rather than classification error
- Temperature scaling results on CIFAR-100: ResNet-110 16.53 to 1.26 percent, ResNet-110 with stochastic depth 12.67 to 0.96; CIFAR-10 ResNet-110 4.60 to 0.83; Birds ResNet-50 9.19 to 1.85; ImageNet ResNet-152 5.48 to 1.86; SVHN 0.44 to 0.17
- It beats strictly more general methods: vector scaling learns nearly constant entries, so it collapses to temperature scaling; matrix scaling overfits badly with many classes (CIFAR-100 25.49 percent, worse than the 16.53 uncalibrated) and fails to converge on 1000-class ImageNet; histogram binning beats isotonic regression and BBQ despite both being more general
- Binning methods can change class predictions and hurt accuracy (for example Birds 22.54 to 55.02 percent error under histogram binning), while temperature scaling leaves error exactly unchanged. On NLP, temperature scaling is comparable but not best (SST binary 6.63 to 1.84; 20 News 8.02 to 4.11); Reuters is already calibrated at 0.85 percent and no method clearly helps
- Cost scales as stated: temperature scaling takes a fraction of a second; histogram binning and isotonic regression take an order of magnitude longer, vector scaling two orders at K = 100, BBQ about three orders. MCE is highly sensitive to the binning scheme and poorly suited to small test sets

**Key takeaways**

- Fit temperature scaling as the last step on a held-out split before shipping any classifier whose probability feeds a threshold, a risk-coverage curve or a downstream decision. One parameter, no accuracy change, negligible cost
- Do not trust raw softmax scores after accuracy-focused training. Measure ECE and MCE and plot a reliability diagram; report the bin count and sample size with every ECE number, because the value depends on both
- Prefer the simplest calibrator that works. When the validation set is small, extra parameters in vector or matrix scaling, isotonic regression or BBQ buy overfitting, not calibration
- Treat the same-distribution assumption as a contract: every method here assumes validation and test come from one distribution, and none tests cross-distribution transfer. When deployment data differs, refit on local rows
- Watch validation NLL separately from validation accuracy. The paper shows NLL overfitting while 0/1 error improves, so an accuracy-based stopping rule can systematically pick the most overconfident checkpoint
- Do not select models on accuracy alone. Increased capacity can improve error and degrade calibration simultaneously; add a calibration metric to the selection criteria
- Treat weight decay and normalization choices as calibration hyperparameters, not only accuracy ones, when calibrated probability is the product
- Temperature scaling is a post-hoc patch, not a training objective. It is the cheapest baseline any calibration-aware training method must beat, because it sets a floor on achievable ECE at zero accuracy cost

**Relevance**

- The campaign's evaluation already uses this paper's metric family - top-label ECE (10 equal-width bins), Brier, NLL and risk-coverage in ACC-DECIDE-67-HALLU-EVAL and the E01 experiment log (docs/experiments/decision-models-experiments.md). Cite this paper as the definitional source for ECE, but do not compare campaign ECE values with the paper's: 10 bins versus 15 changes the number, so keep one binning fixed across all arms
- Temperature scaling is exactly the E01-H3 calibration-refit lever (one temperature per question type, Platt for binary items). The "calibration is intrinsically low dimensional" result predicts that a single scalar per question type is the correct parameter count; the campaign's own MedJev observation (a temperature fitted on MedQA worsening DiagnosisArena ECE from 0.07 to 0.11) lies outside this paper's same-distribution assumption and is the stronger evidence for refitting on local held-out rows
- Negative verdict on using the paper's depth, width, BatchNorm and weight-decay findings as design guidance for the 2B decision models: they are measured on CIFAR-scale image classifiers and the authors explicitly disclaim causality, so they do not transfer to a fine-tune. Also, temperature scaling changes no weights and therefore cannot satisfy the E01-H8 (ACC-DECIDE-69-HALLU-OBJ) calibration-objective claim; it is the baseline the RLCD approximation must beat, not an arm of that comparison

**Tags**

#calibration
#expected-calibration-error
#temperature-scaling

**Source**

https://arxiv.org/abs/1706.04599
