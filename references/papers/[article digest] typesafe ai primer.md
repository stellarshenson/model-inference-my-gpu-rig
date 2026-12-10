**TypeSafe AI Primer: Why TypeSafe Trains Decision Models with Calibrated Probabilities Instead of Optimizing for Generated Text (2026)**

The TypeSafe AI Primer is a four-page vendor concepts page, not a research paper, on how TypeSafe believes production automation models should be trained. Preference training optimizes outputs people like to read, while software needs a discrete decision and a probability it can threshold, log and test. The framework, Machine Native Intelligence, assumes large-scale automation will be closer to 99 percent machine-to-machine and 1 percent human, so the model interface must behave like software: structured, reliable, observable, testable, fast, consistent and low cost. TypeSafe names its path RLCD, reinforcement learning for calibrated decisions, and contrasts it with RLHF and RLVR as context. The primer matters as a statement of TypeSafe's output contract and its critique of preference optimization, but it reports no method, data or experiments and is not peer reviewed; every training claim is a vendor assertion.

**Key mechanism**
- The primer names no algorithm, base model, dataset, loss or training loop; it specifies only the output contract, so every element below is a vendor statement, not a described procedure
- RLCD "optimizes for a different output contract": "the model does not generate text. It returns decisions and probabilities"; it "trains Jev to return decisions and calibrated probabilities instead of generated text"
- Calibrated decisions and calibrated probabilities are not separate objects: a decision comes with a probability per allowed answer, and the act-or-escalate rule is deferred to a separate confidence page
- The calibration object is a frequency guarantee over prediction groups: probability 0.2 outcomes should occur about 20 percent of the time, 0.8 about 80 percent and 1.0 100 percent
- The contracts differ by optimization target: RLHF optimizes preferred responses, RLVR uses verifiable rewards on tasks such as mathematics, RLCD optimizes the decision probability; the page does not state what is held fixed or learned

**Main findings**
- TypeSafe presents RLCD as a third post-training approach alongside RLHF and RLVR and defines it as "reinforcement learning for calibrated decisions" that "trains Jev to return decisions and calibrated probabilities instead of generated text"; no loss, reward, dataset or optimization detail is given (vendor statement)
- RLHF and RLVR are context: RLHF trains models to prefer human responses and is credited with InstructGPT and ChatGPT (vendor statement); the page also credits co-invention to Diogo Almeida, a TypeSafe cofounder, with no citation. RLVR creates reasoning models strong at mathematics but slower and more expensive (vendor statement)
- Calibration is frequency matching over groups: 0.2 outcomes occur about 20 percent of the time, 0.8 about 80 percent, 1.0 100 percent, with the caveat that these rates describe groups, not single answers (vendor statement)
- RLHF is argued to reward sycophancy and confident-sounding hallucinations and to cause mode dropping, where a favored style such as instruction following reduces the probability of other outputs (vendor argument, no measurements); mode dropping is called a milder mode collapse
- The stated position is that RLHF remains a good fit for conversational models, while production automation needs an objective centered on constrained decisions and calibrated uncertainty (vendor position); the design target is roughly 99 percent machine-to-machine and 1 percent human interaction, under "Building prod, not God", a narrow, inspectable model rather than a general assistant
- The page has no datasets, benchmarks, model sizes, accuracy figures, calibration measurements or evaluation protocol; its only numbers are definitional probability examples, so no claim is empirically supported by this source

**Key takeaways**
- Treat the primer as an interface and positioning document, not a method or evidence source; it cannot reproduce RLCD, choose hyperparameters or support calibration numbers, since its probability examples are definitions
- If the product needs machine-consumable decisions, adopt the output contract: a decision plus a probability per allowed answer, logged together, and gate automation with an explicit act-or-escalate policy that reports coverage and observed error at each threshold
- Define calibration at the group level and measure it on held-out data with reliability diagrams and proper scoring rules; the source means frequency matching over groups, not per-item certainty
- Keep human-preference metrics separate from machine-trustworthiness metrics; the page's critique is that preference and reliability are different targets, so chat-style ratings are not valid decision-model evaluation
- Treat sycophancy and mode dropping as testable hypotheses, not facts; the source offers no measurement, and coverage or output diversity on adversarial inputs would test the claim
- Name TypeSafe's RLCD separately from the 2024 academic RLCD of the same acronym, and label any internal implementation an approximation, because the primer defines only the output contract

**Relevance**
- Bearing on E01-H8 (ACC-DECIDE-69-HALLU-OBJ): the primer confirms TypeSafe's RLCD is "reinforcement learning for calibrated decisions", not the academic RLCD (contrastive distillation); it publishes no objective or recipe, so it supports the naming and output-contract assumption only, not a method to copy
- The group-level calibration caveat is consistent with the campaign's calibration-first scoring (ECE, Brier, NLL, risk-coverage) and argues for coverage at certified thresholds, but without measured numbers it cannot update the recipe
- On the relayed basal question: this primer does not mention basal or label smoothing; the basal-3.0 cards, docs and source contain no label-smoothing statement, and the published basal-finetune loss is plain cross-entropy on the gold option with no smoothing term, so basal's vendor recipe is unpublished and no use of label smoothing can be confirmed

**Tags**
- #calibration
- #decision-models
- #vendor-documentation

**Source**
- https://docs.typesafe.ai/introduction/machine-learning-primer
