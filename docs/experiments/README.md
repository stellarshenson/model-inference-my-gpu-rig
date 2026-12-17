# Experiments

The campaign's evidence base - the append-only hypothesis ledgers, one benchmark specification and forward proposals.

- `quantized-inference-experiments.md` - **canonical experiments document (legacy cross-model log)**: 150 hypotheses across rounds E01-E32, each with byte-frozen Hypothesis / Prediction / Acceptance bar recorded before the run and a Verdict recorded after; never rewritten, superseded entries get a back-reference
- `decision-models-experiments.md` - decision-model campaign log: 38 hypotheses across E01-E06, which local decision model is accurate and calibrated enough to serve typed decisions on this rig, whether a calibration refit on local held-out rows improves it, and whether fine-tuning a 2B-class model on public decision data raises accuracy or lowers ECE
- `deepseek-v41-flash-1214-experiments.md` - DeepSeek V4.1 Flash-1214 log: 25 hypotheses across E01-E05, the 1017 probing ladder run on the full WaveCut 1214 IQ2_XXS NInfer artifact with the setups that won for 1017
- `qwen4-35b-a3b-experiments.md` - Qwen 4 35B-A3B deployment gate log: 25 hypotheses across E01-E02, whether the official FP8 build loads inside the card's CUDA budget, what it serves at one stream and at 32 lanes against the served DeepSeek V4.1 Coder, and whether FP8 holds quality and agentic work
- `glm-53-flash-experiments.md` - GLM-5.3-Flash screen log: 17 hypotheses across E01, whether a 3-bit-class checkpoint loads on the RTX PRO 6000 + RTX PRO 5000 pair, what it serves at one stream, and whether its measured speed and quality beat the served DeepSeek V4.1 Coder
- `speech-experiments.md` - speech track log: 4 hypotheses across E01, which model runs each speech job on this rig and the measured evidence for the choice
- `vision-video-experiments.md` - vision and video track log: 4 hypotheses across E01, extending a portrait photo to a landscape frame, restoring detail, animating subtle idle motion and making a short image-to-video clip, separate from the language-model hypotheses
- `e30-engine-challengers-proposal.md` - proposal (not pre-registered): four candidate inference engines (LMDeploy/TurboMind, ktransformers, MLC-LLM, mistral.rs) for a possible next round
- `e30-agentic-codegen-benchmark-spec.md` - specification (not pre-registered): a repeatable benchmark in which a locally served model, driven headlessly by the Meta-Harness agent, builds a JupyterLab 4 extension from a fixed task
- `flagged-hypotheses-backlog.md` - staging doc, not the canonical experiments log: pre-registered-but-unexecuted candidate rounds reserved as E33-E35 (H126-H137), pending the Star Colonel's run order
