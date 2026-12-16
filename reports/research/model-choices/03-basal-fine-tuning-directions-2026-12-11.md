# Basal-3.0 fine-tuning directions and the rerun decision

Status note (2026-12-11): this memo was written before the basal results landed. The measurement status lines below are superseded by reports 01 and 02, the SOTA and the decision-model ledger; the research reasoning and ranking stand.

Dated snapshot, 2026-12-11. This report answers one question: does basal-3.0 need a fine-tuning regime or technique that the campaign's trainer does not use, and if the evidence calls for a rerun, which direction is worth the GPU time. It reads the publisher's fine-tuning tool and documents, the campaign's trainer and metrics, and the public record. The sibling research checkpoints are `tmp/workflows/decision-models/basal-research/local.md` (publisher against campaign) and `tmp/workflows/decision-models/basal-research/web.md` (public record). The living campaign record is [the decision-model experiment document, E03 block](../../../docs/experiments/decision-models-experiments.md#e03---basal-finetune); the data and 2B comparison live in [the hallucination fine-tune recipe](../../../docs/recipes/models/jev-style-2b-hallucination-finetune.md); the model choice lives in [the Jev-Style 2B v4 recipe](../../../docs/recipes/models/jev-style-2b-decision-v4.md) and [the cross-model document](../../../docs/quantized-inference-sota.md#decision-models-2026-12-09-to-2026-12-10).

## 1. The answer in one paragraph

The published record names one regime element specific to basal-3.0: the two-way attention mask. The publisher's trainer refuses a two-way model because it would train it "under masks it is not served with" (FT:101-107), and the campaign's trainer implements the served mask; E03-H17 is Confirmed at a maximum absolute probability difference of 0.0241 on mini and 0.0094 on max, against the 0.06 bar, with 100 of 100 argmax agreement (LED:409). No published source names a specific loss, epoch count, learning rate, rank or data volume for basal-3.0. The campaign's remaining differences from the publisher's defaults are choices, and the sharp arm lifts held-out accuracy 9.02 points over its base with raw ECE 0.0743 and JevBench 0.7792 (MET-FT:13-15, 89, 454, 465). The one large untested difference is data scale: 14,450 kept rows against 64,879 (REC-SUB:8; LED:390). To change the binary claim-support row, basal-3.0-mini would need +1.95 points, from 0.8366 to jevstyle-sharp's 0.8561 (RECIPE:117; MET-FT:13), which is 350 of the 17,969 test rows. No published or inferred direction has a central expected effect near that. Recommendation: no rerun now. The smallest effect that would make the full-data regime worth adopting as the basal default is +0.5 points, 90 test rows, at 4.49 times the training rows and 4.55 times the measured training time; it changes no current model-choice row. The smallest effect that would change the binary claim-support row is +1.95 points, and the evidence does not predict it. Register nothing. The smoothing arm measured no measurable difference (E03-H18), the max size passed the gate and is base-scored but not trained, and the basal quantization arms are Confirmed (E02-H13 and E02-H14); none changes this recommendation.

## 2. The published regime

Table 1. `basal-finetune` 3.0.3, the publisher's own tool. Citation keys are defined in section 9.

| Item | Value | Citation |
|---|---|---|
| Scope | "`basal-finetune` trains a small LoRA adapter on **your own labelled decisions**" | FIN:3 |
| Input | the labelled JSONL `basal-calibrate` reads, one request per line, every question with a `"gold"` | FIN:19-20; FT:8-9 |
| Question types | "`choice`, `noul`, `score` and `act` questions are trained; `multi` questions are skipped (and counted)" | FIN:20-21 |
| Trainable layers | "LoRA (rank 16, the decoder's linear layers)"; `lora_targets()` returns the `layers.N.<module>` linears and excludes vision and audio towers | FIN:45; FT:110-114 |
| Rank, alpha, dropout | 16, 32, 0.05, each a flag | FT:175-177; FIN:47-48 |
| Loss and readout | "the loss on the option codes at the answer position, which is what the server reads"; cross-entropy against the gold index over the code logits | FIN:45-46; FT:277 |
| Option orders | "Each example is shown in the option order you wrote and in the reversed one, the two orders `basal-serve` averages"; each training draw picks one of the two at random | FIN:46-47; FT:89-97, 273 |
| Epochs | "Two epochs", default 2.0 | FIN:47-48; FT:171 |
| Batch | "16 examples per step"; "One example is run at a time and the gradients are accumulated, so the memory is of one prompt, not of a batch" | FIN:47-48, 72-73; FT:174, 269-278 |
| Learning rate | 1e-4, default | FIN:47-48; FT:173 |
| Schedule | linear warm-up over `max(1, steps // 20)` steps, then cosine to zero; AdamW with `weight_decay=0.0` | FT:260, 264-266 |
| Clipping | gradient norm 1.0 | FIN:48; FT:282 |
| Max length | "`--max-len 2048` skips the examples whose prompt is longer (they are counted in the output)" | FIN:72; FT:178 |
| Split | lines go by `group` or `id` into a training part and a held-out part, 25 percent (`--holdout`); held-out lines are written to `heldout.jsonl` | FIN:41-44; FT:42-45, 48-78, 239 |
| Merge | "`my-pico/` is a complete model (merged weights, tokenizer, `basal.json`) and the adapter alone is in `my-pico/lora/`"; `basal.json` gains a `"finetuned"` block and drops `test_metrics` | FIN:52-53; FT:297-307 |
| Calibration after adaptation | the folder starts with an uncalibrated `CALIBRATION.json`; "`basal-calibrate` on `heldout.jsonl` fits the temperatures and certifies the thresholds on decisions the training never saw" | FIN:54-58; FT:308-317 |
| dtype | `--dtype auto`: bfloat16 on a CUDA GPU with bf16, float16 on a T4, bfloat16 on Apple Silicon, float32 on CPU | FT:157-162 |
| Tested | "tested end to end on a Mac (Apple M4 Pro, MPS) with basal-omni-pico" | FIN:14-15, 96-98 |
| Untested | "a T4 or any CUDA GPU, float16, `--grad-checkpointing`, Gemma-based models (basal-omni-mini / max / ultra) and the basal-2.0 models, `multi` questions (skipped), images and audio (not trained)" | FIN:99-101 |
| basal-3.0 status | not named in either list; the tool refuses any model whose `basal.json` declares `two_way` or `option_isolation` | FIN:99-101; FT:101-107, 209-210 |
| Published basal-3.0 recipe | none. The cards name only the Bielik base: `speakleash/Bielik-4.5B-v3.0-Instruct` for mini and `speakleash/Bielik-PL-11B-v3.0-Instruct` for max | CARD-M:6, 20; web.md section 1.6, https://huggingface.co/Remek/basal-3.0-mini |

The publisher's coverage sentence, in full: "**Tested:** the whole route on a Mac (Apple M4 Pro, 24 GB, PyTorch 2.13, transformers 5.17, peft 0.21, MPS, bfloat16) with basal-omni-pico" (FIN:96-98), and "**Not tested:** a T4 or any CUDA GPU, float16, `--grad-checkpointing`, Gemma-based models (basal-omni-mini / max / ultra) and the basal-2.0 models, `multi` questions (skipped), images and audio (not trained)" (FIN:99-101). The 3.0 family is neither tested nor named in the guide; the code refuses it before loading weights. So the causal path is tested on a Mac with basal-omni-pico, the CUDA path is untested, and the 3.0 family is refused.

## 3. The campaign regime

Table 2. E03-H16 sharp, basal-3.0-mini.

| Item | Value | Citation |
|---|---|---|
| Model and data | bf16 `/home/lab/models/basal-3.0-mini`; the prepared hallucination rows, one binary `choice` question per row | TRAIN:43-47, 113; REC-SUB:4 |
| Subsample | "one epoch over a seeded 16,000-row random subsample (seed 0) of the 72,003 train rows"; `rows` 16000, `seed` 0 | LED:390; REC-SUB:7, 39 |
| Kept and skipped | `rows_kept` 14450; `rows_skipped` "longer than --max-len 2048 tokens": 1550 | REC-SUB:8-11 |
| Examples and steps | 28,900 examples in both option orders; 1,807 steps; `warmup_steps` 55 | REC-SUB:12-14 |
| Rank, alpha, dropout | 16, 32, 0.05 | TRAIN:423-425; REC-SUB:16-18 |
| Target modules | `finetune.lora_targets` asserted to be exactly `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` on every layer; 420 modules; 49,889,280 trainable parameters | TRAIN:257-260; REC-SUB:19-29 |
| Base and adapter dtype | `bfloat16` base; adapter parameters `float32` | TRAIN:113, 287; REC-SUB:30-31 |
| Two-way mask | `TwoWay` reads every token of a prompt within the `basal.json` `two_way` limits both ways, and a longer prompt causally; `causal=True` is the negative control | TRAIN:50-81, 250, 267 |
| Mask gate | E03-H17: "two-way max abs diff 0.0271 (unbatched 0.0241), argmax agreement 100 of 100, causal control max abs diff 0.516 and argmax 92 of 100" | LED:409 |
| Loss | "loss = cross-entropy over the option codes + --brier x the multiclass Brier of the same softmax"; `brier_weight` 0.1 | TRAIN:13-14, 195-200, 325, 430; REC-SUB:37 |
| Label smoothing | 0.0 (sharp); smoothing applies to the cross-entropy only, the Brier term keeps the hard one-hot | TRAIN:18-20, 431-432; the train command carries no `--label-smooth` (RUN-TRAIN:30-32) |
| Option orders | "every kept row in its option order and reversed (one example each)", seeded shuffle | TRAIN:13-14, 252-254, 320; REC-SUB:40 |
| Batch shape | effective batch 16 examples per optimizer step over micro-batches of 2 | TRAIN:16-17, 321-326, 428-429; REC-SUB:35-36 |
| Micro-batch reason | "micro 8 and 4 run out of memory on the 8 longest 2048-token examples, micro 2 peaks at 60.4 GiB" | LED:394 |
| Learning rate | 1e-4 | TRAIN:426; REC-SUB:32 |
| Schedule | linear warm-up then cosine to zero, warm-up share 0.03 = 55 steps; AdamW with weight decay 0.0 | TRAIN:256, 264-266, 427; REC-SUB:14, 33 |
| Clipping | gradient norm 1.0; a non-finite loss or gradient stops the run before the optimizer step | TRAIN:328-331; REC-SUB:34 |
| Max length | 2,048; a longer row is counted as skipped | TRAIN:433; REC-SUB:9-11, 38 |
| Merge | loads the base on the CPU, merges with PEFT `merge_and_unload`, keeps `basal.json` and `.gitattributes` unchanged, writes sharded bf16 safetensors | TRAIN:375-396 |
| Serving | `basal-serve --mode fast --llama-graph on --no-calibration --orders 1 --template-prefix off` | `tmp/workflows/decision-models/basal-ft/run_ft_mini.sh`:20 (the `SERVE` line) |
| Temperature fit | one scalar temperature fitted on the 12,090-row cal split with `fit_temperature`, then applied to test; `fitted_on` "cal", T 1.4768813891387644, fitted test ECE 0.03745327374224576 | `tmp/workflows/decision-models/basal-ft/score_basal_hallu.py`:126-170, 186-192; MET-FT:410-414 |
| Measured result | test accuracy 0.8366074906783906, raw ECE 0.07434183174201009, Brier 0.24745246527120107, NLL 0.40472816415105556; JevBench accuracy 0.7792207792207793 on 231 items | MET-FT:13-15, 89, 461-465 |
| Base | accuracy 0.7464522232734153, raw ECE 0.16012993692340777, Brier 0.4045544963890314; JevBench accuracy 0.8051948051948052 | MET-BASE:13-15, 89; MET-FT:474-476 |
| Lift | +9.015526740497526 accuracy points, ECE -0.08578810518139768, Brier -0.15710203111783033, JevBench -2.5974025974025983 points | MET-FT:454, 485 |

## 4. Material differences

Same across both regimes: decoder-linear LoRA only, rank 16, alpha 32, dropout 0.05, learning rate 1e-4, gradient clipping 1.0, max length 2,048, AdamW with zero weight decay, and a cross-entropy target on the option codes at the answer position (TRAIN:264, 328, 423-433; FT:171-178, 260, 277, 282).

Table 3. Differences only. "Forced" means the served reading of the 3.0 family leaves no valid alternative; "choice" means the campaign picked the value within the publisher's flags or outside them.

| Item | Publisher | Campaign | Forced or choice |
|---|---|---|---|
| Forward mask | plain causal; a model read another way is refused (FT:101-107) | two-way within the 4,096-token prompt limit, causal over it (TRAIN:50-81) | forced: the 3.0 family is served two-way (CARD-M:22; SERV:155-158) |
| Loss | cross-entropy on the option codes only (FIN:45-46; FT:277) | cross-entropy + 0.1 x multiclass Brier (TRAIN:195-200, 430) | choice: the project's 2B recipe weight (RECIPE:58) |
| Epochs | 2.0 (FT:171; FIN:47-48) | 1 (LED:390; REC-SUB:13) | choice: the 9 h budget (LED:390) |
| Train rows | the user's labelled file, 25 percent held out (FIN:41-44) | a seeded 16,000-row subsample of 72,003 (LED:390; REC-SUB:7) | choice: budget amendment (LED:390) |
| Option orders | both built, one drawn at random per training draw (FT:89-97, 273) | both orders as one example each, every epoch (TRAIN:252, 320) | choice |
| Warm-up | `steps // 20`, 5 percent (FT:264-266) | 3 percent, 55 steps (TRAIN:256, 427; REC-SUB:14) | choice |
| Batch forward shape | one example per forward with accumulation (FT:174; FIN:72-73) | micro-batches of 2 at effective batch 16 (TRAIN:428-429; REC-SUB:35-36) | choice: memory (LED:394) |
| Split | group or id, 25 percent holdout inside the tool (FIN:41-44) | source-component split fixed upstream; cal reserved (RECIPE:33; LED:390) | choice |
| Merge metadata | `basal.json` gains `"finetuned"` and drops `test_metrics`; uncalibrated `CALIBRATION.json` written (FIN:52-58; FT:297-310) | `basal.json` and `.gitattributes` kept unchanged; no calibration file (TRAIN:375-396) | choice, with one forced element: keeping `basal.json` keeps `"two_way"`, so the merged model is served two-way as trained |
| Calibration after adaptation | `basal-calibrate` on `heldout.jsonl`, per-type temperatures and certified thresholds (FIN:54-58) | one scalar temperature on cal, served with `--no-calibration` | choice: one binary question type; thresholds not certified |
| Platform | Mac M4 Pro MPS bf16 with basal-omni-pico only; CUDA, fp16, grad checkpointing, Gemma-based models and basal-2.0 untested (FIN:14-15, 96-101) | CUDA bf16, torch 2.11.0+cu128, on the RTX PRO 6000 at nvidia-smi index 1 (REC-SUB:41; RUN:19; LED:21) | forced: the publisher's tool refuses the family, so any training of it is outside the tested set; the rig is CUDA |

Two corrections to the assumed difference list, from the evidence.

- The LoRA targets are not a campaign choice. The campaign calls the publisher's own `finetune.lora_targets` and asserts the returned set is exactly the seven decoder linear kinds on every layer (TRAIN:257-260; FT:110-114). The rank 16, alpha 32 and dropout 0.05 are also the publisher's defaults (FT:175-177; TRAIN:423-425). The campaign did not change the adapter shape.
- The single temperature is a choice about the fit set and the certification, not about the count. Basal-3.0 is prompt format 2 (MINI-JSON:3), and `basal-calibrate` "uses basal-serve's default orders (two for prompt-format-1 models, one for prompt-format-2 models)" (CAL:25-27). The campaign's data has one binary `choice` question type, so a per-type fit would also produce one temperature for `choice`; the difference is that the campaign fits on the 12,090-row cal split and serves `--no-calibration`, while the publisher fits on heldout lines and certifies thresholds (FIN:54-58; CAL:25-27).

The mask is not a cosmetic difference. The causal control differs from the served engine by a maximum absolute probability of 0.5793 with argmax agreement 0.92 on the E03-H15 rows (LED:376), and by 0.516 with 92 of 100 argmax agreement on the E03-H17 rows (LED:409). Training under the causal forward would train a model under masks the engine never serves.

Why the publisher's tool cannot train basal-3.0: `refused()` returns "basal-finetune trains with the plain causal forward only; this model is served with other attention masks" (FT:101-107), and `main` raises it before training (FT:209-210). `derive.reading_refused` returns "it is read two-way (basal.json \"two_way\")" when the model declares `two_way` (DER:47-55). Both 3.0 builds carry `"two_way": {"max_prompt": 4096, "max_record": 8192}` in `basal.json` (MINI-JSON:11-13; CARD-M:22; MAX-JSON:11-13; CARD-X:22). The unit test pins the refusal: a `two_way` or `option_isolation` key is refused (TEST:138-143). The modelopt check separately refuses FP8 checkpoints (DER:87-98; LED:231).

## 5. The suspicion under test

The suspicion: basal-3.0 needs a specific fine-tuning regime or technique that the campaign's trainer does not use. The evidence is separated into published, inferred and unknown.

Published.

- The one published regime element specific to a two-way model is the forward mask. The commit subject is "fix(finetune): train the readout basal-serve serves; refuse two-way models", and its body says "Models read with other masks (basal.json "two_way", "option_isolation") are refused: training used the plain causal forward." (https://github.com/rkinas/basal/commit/e8d33c074191152991c8a55739f581fafbbcf29a, authored 2026-11-04). This is stated as a correctness limit of the trainer, not as advice against fine-tuning a 3.0 model (web.md sections 1.3 and 4).
- The 3.0 family is read two-way: the v3.0.3 release says "basal-3.0, built on Bielik v3.0 and read two-way" (https://github.com/rkinas/basal/releases/tag/v3.0.3), and the cards say "The model reads its prompt in both directions" with "up to 4,096 prompt tokens; longer prompts are read causally" (https://huggingface.co/Remek/basal-3.0-mini).
- No published basal-3.0 fine-tuning recipe exists. The cards name only the Bielik base; the README gives no training recipe, data volume, epochs or learning rate for basal-3.0; the issues and discussions contain nothing about training the 3.0 family, and the repository has discussions disabled (web.md sections 1.1, 1.6, 1.9; https://api.github.com/repos/rkinas/basal, `"has_discussions": false`).
- The vendor's published recipes are for other models or other generations. The 3.0.3 tool itself defaults to LoRA rank 16, two epochs, 1e-4 (FIN:45-48; FT:171-177). The basal-1.0 report used "LoRA (rank 32, all linear layers), one epoch, cross-entropy restricted to the option letters" and records "One epoch on 15k examples lifts the 4.5B model from 0.476 to 0.825-0.835" (https://github.com/rkinas/basal/blob/main/docs/basal-1.pdf, Step 5; Zenodo record https://zenodo.org/records/23022986). The same report records "At 10^-4 all runs on v2 diverged (loss collapse or NaN), although this rate was stable on v1. At 5 x 10^-5 every run was stable" (Step 7), and "Full fine-tuning of the base (pretrained) model ... 0.823 vs 0.876 for LoRA on the instruction model" (Step 7). The omni-pico card records full fine-tuning of a different 0.8B base on 1,428,543 rows at learning rate 5e-6 over 1.4 epochs (https://huggingface.co/Remek/basal-omni-pico).
- The 3.0.3 guide states its tested coverage: Mac MPS with basal-omni-pico only; a T4 or any CUDA GPU, float16, gradient checkpointing, Gemma-based models and basal-2.0 are not tested (FIN:14-15, 96-101). The 3.0 family is not named in the guide; the code refuses it.

Inferred.

- The campaign's trainer meets the one published specific requirement. It applies the two-way mask within the engine's limits and the engine's option-code readout; the E03-H17 gate on refreshed cal rows measures 0.0271 maximum absolute probability difference against the engine, 100 of 100 argmax agreement, with the causal control at 0.516 and 92 of 100 (TRAIN:50-81; LED:409). The gate's bar was 0.06 with 100 of 100 (LED:398-410).
- The campaign's other differences are choices: the 0.1 Brier term, one epoch, the 16,000-row subsample, both orders as separate examples, the 3 percent warm-up, micro-batches of 2, the source-held-out split, the one-scalar temperature fit on cal, and the hallucination binary-support data (Table 3; LED:386-414).
- The sharp arm shows the trainer works on basal-3.0. It lifts accuracy from 0.7465 to 0.8366, +9.015526740497526 points, with raw ECE falling from 0.1601 to 0.0743 and Brier from 0.4046 to 0.2475 (MET-FT:13-15, 89, 454).
- The campaign's regime sits at the vendor's published data scale for a 4.5B Bielik decision model: the vendor's published LoRA result used 15k examples for one epoch (basal-1.0 PDF, Step 5), and the campaign used 14,450 kept rows (REC-SUB:8). The outcomes are also similar: the vendor's 0.825-0.835 on its test and the campaign's 0.8366 on this test. The tests and data differ, so this is context, not a controlled comparison, but it does not support the claim that 14,450 rows is far below the published scale.
- The sharp arm's source-held-out dev accuracy is 0.962 on 1,000 rows of `prepared/dev.jsonl`, fold 0 of the source-grouped split and disjoint from train (REC-SUB:184, 188; RECIPE:33), while the held-out test accuracy is 0.8366. One epoch already generalizes to source-held-out dev rows at 0.962, so the dev number gives no evidence that more passes are needed on the training sources. The 12.5-point dev-versus-test difference has no established cause, so it also gives no measured reason to expect a second pass to close it.

Unknown.

- Whether the full 64,879 kept train rows beat the 14,450 subsample at the same recipe, and by how much. The registered full-data epoch did not complete: it was started unbatched and again batched with micro-batches of 2, and killed at step 200 of 8,110 both times, projected at 22.39 h and 13.01 h over the 9 h budget of the time; the amendment cut the data rather than the recipe (LED:390).
- Whether two epochs, rank 32 on all linear layers, a 5e-5 learning rate, CE only, or a single served option order would move test accuracy, calibration or JevBench. There is no published measurement of any of these on basal-3.0.
- Whether the CUDA bf16 forward's 0.0271 gap to the engine affects the learned adapter's quality. The gate certifies the forward's output on cal rows; it does not measure whether the remaining rounding changes what the fine-tune learns.
- Whether the sharp arm's 2.60-point JevBench drop (0.8052 to 0.7792, MET-FT:465, 474-476, 485) is intrinsic to the specialist task or could be reduced by a regime. The 2B specialists drop 15.15 to 22.08 points against their published general arms, 0.5281 against 0.7489 and 0.6277 against 0.7792 (RECIPE:117-121; SOTA:308-309), so the basal drop is the smallest of the measured specialists, but the cause is not measured.

The evidence does not show that basal-3.0 needs a technique the campaign's trainer lacks. It shows that the one published technique requirement is the mask, which the trainer has and the gate certifies. The remaining questions are ordinary hyperparameter and data-scale questions, and the campaign has not measured them.

## 6. Ranked research directions

Ranked by expected value per GPU hour, not by novelty. Costs use the measured rate: 1,807 steps project to 2.8606724928124083 h including 133 s of setup (REC-SUB:49-57), so one full subsample pass at the same recipe is about 2.86 h on the RTX PRO 6000; the full-data epoch is 8,110 steps, projected at 13.01 h (LED:390). Expected effects are inferred ranges, not measurements; the judgment column says how each would be decided.

Table 4. Directions, best expected value per GPU hour first.

| Rank | Direction: the difference it isolates | Cost | Expected effect | How it would be judged |
|---|---|---|---|---|
| 1 | Equal-data 2B control: train jevstyle 2B on the same 14,450 kept rows, not a basal arm. It isolates the data volume in the 2B against basal comparison. This is the owner's equal-data offer in `.claude/RECOVERY-STATE.md`; it was answered in section 10 | measured 63 steps in 14 min 59 s of training, not the plan's 79 steps at about 9.6 s per step; 14,450 of 72,003 rows of the 396-step full-data 2B arm, plus about 2 min of loading and merge, plus scoring; one card, card 2 is enough; the 2B run used a 40 GiB floor (RECIPE:52, 93-94). The 1.1 h figure is the full-data 2B arm's cost, not this control's | If jevstyle falls toward 0.8366, the current 1.95-point gap is mostly data and the full-data basal arm becomes the fair test; if jevstyle stays near 0.85, the gap is model and the full-data basal arm is not worth 13 h | Paired accuracy on the same 17,969 test rows against the full-data jevstyle-sharp 0.8561; the decision is a branch, not a confirm or refute of a basal hypothesis |
| 2 | Full 72,003 train rows, one epoch, same recipe: 64,879 kept rows and 8,110 steps against 14,450 kept rows and 1,807 steps. It isolates data scale, the largest untested difference | 13.01 h projected at micro 2, one RTX PRO 6000; 4.49 times the rows, 129,758 examples; the 9 h budget that forced the subsample is no longer the binding constraint but the card must be free (LED:390) | Inferred +0.3 to +1.2 points, central about +0.7; the vendor's 15k-example LoRA anchor suggests the curve may be flattening, the 4.49 times more groups suggests it may not | Paired accuracy on the 17,969 test rows against the sharp arm 0.8366 with a paired 95 percent bootstrap CI; fitted Brier no worse than 0.2475 by more than 0.005; JevBench no more than 1.0 point below 0.7792 |
| 3 | LoRA rank 32 on the same seven decoder linear kinds: rank is the only part of the vendor's basal-1.0 4.5B adapter shape the campaign did not carry over | 1,807 steps, about 2.86 h; adapter parameters double from 49,889,280 to 99,778,560 (computed); micro 2 peaked at 60.4 GiB at rank 16 (LED:394), so the memory margin is small but the adapter change is a fraction of that | Inferred -0.1 to +0.4, central about +0.15; the publisher's own 3.0.3 tool defaults rank 16, the vendor's prior 4.5B recipe used rank 32 | Same paired test and guards as rank 2 |
| 4 | Two epochs on the 16,000 subsample: the publisher's default epoch count against the campaign's one | 3,614 steps, about 5.72 h projected at the measured rate; same 14,450 rows | Inferred -0.3 to +0.3, central about 0; no measured evidence either way: one epoch already reaches 0.962 on source-held-out dev rows, and the dev-versus-test difference has no established cause (REC-SUB:184; RECIPE:33); the publisher's default is two epochs | Same paired test and guards as rank 2 |
| 5 | CE only, brier_weight 0.0: the 0.1 Brier term's effect | 1,807 steps, about 2.86 h | Inferred -0.2 to +0.2, central about 0: on the 2B arms the 1.0 against 0.1 Brier comparison was a wash, accuracy 0.8560 against 0.8561 and fitted ECE 0.0064 against 0.0060 (RECIPE:348), so removing the term is unlikely to move a 0.1 weight much | Same paired test and guards as rank 2 |
| 6 | Learning rate 5e-5: the vendor's stable basal-1.0 rate against the tool's 1e-4 default | 1,807 steps, about 2.86 h; a second rate at 2e-4 would add the same cost | Inferred -0.3 to +0.2, central about -0.05: at 5e-5 with one epoch the model likely underfits; the campaign's 1e-4 run was stable, unlike the vendor's v2 divergence | Same paired test and guards as rank 2 |
| 7 | Single served option order only: train only the order the prompt-format-2 server serves | about 904 steps, about 1.43 h; half the examples | Inferred -0.3 to +0.1; the both-orders training may act as an augmentation, and the publisher's rationale for both orders is that `basal-serve` averages them, which is not true for prompt format 2 (CAL:25-27; FIN:46-47) | Same paired test and guards as rank 2 |
| 8 | Per-type `basal-calibrate` after merge against one temperature on cal | minutes, no training: the fit is a grid search over the 12,090 cal predictions; the scoring run already spends 952 s on the whole cal split (MET-FT:428) | Accuracy and Brier unchanged in expectation: there is one binary `choice` type, so per-type is one temperature; the gains are the publisher's folder layout and certified thresholds, not a point | Report fitted ECE, the certified `max_error` thresholds, and the fit set; no accuracy verdict is possible because the model is unchanged |
| 9 | Full fine-tuning against LoRA | 4.5B parameters; bf16 weights 9 GB, gradients 9 GB and fp32 AdamW states 36 GB, about 54 GB before activations, so micro 1 with gradient checkpointing is required; at least twice the LoRA step time, so 26 h or more for the full data, and a memory or divergence failure is a real risk | Inferred negative: the vendor measured full fine-tuning at "0.823 vs 0.876 for LoRA on the instruction model" at its data scale (basal-1.0 PDF, Step 7); the omni-pico full fine-tune used 1,428,543 rows, about 99 times this campaign's rows, and a different 0.8B base | Paired test and guards; expected to be refuted, so it is not an early arm |
| 10 | Guarded training: skip steps with a non-finite loss or gradient instead of stopping the run | no extra GPU time; a trainer code change | No expected quality effect; the campaign's run had no non-finite step, so the guard is an operational robustness change, not a lever | Recorded as an operational difference; no accuracy verdict |

Two notes on the ranking.

- The equal-data 2B control first is not a basal arm and would not be registered in the E03 batch. It is the cheapest way to size the data effect that rank 2 would spend 13 h on, and the owner already offered it. Its result decides whether rank 2 is worth running, so it has the highest expected value per GPU hour.
- Directions 3 to 7 all cost between 1.4 and 5.7 h and have central expected effects below +0.4 points. None can change the binary claim-support row on its own. They are ordinary tuning, and the published record gives no basal-3.0-specific reason to prefer any of them.

## 7. Recommendation

No rerun now. Register nothing.

The reasoning, with the numbers.

- The current binary claim-support row is jevstyle-sharp 0.8561 against decider-sharp 0.8540 against basal-3.0-mini sharp 0.8366 on the same 17,969-row test split (RECIPE:115-121; MET-FT:13). The basal arm is 1.95 points behind the winner and 1.74 points behind the second, 350 and 312 test rows.
- The smallest effect that would change that row is +1.95 points for basal-3.0-mini, to 0.8561. A paired 95 percent CI would also have to clear 0. At a 5 to 20 percent discordance rate, the paired 95 percent half-width is about 0.33 to 0.65 points, so +1.95 is well outside the noise; the question is whether any direction can produce it, not whether the test could see it.
- The largest untested difference, the full 72,003 rows at 8,110 steps, is projected at 13.01 h and 4.49 times the training rows (LED:390; REC-SUB:8). Its inferred central effect is about +0.7 points, well short of +1.95. The vendor's own published 4.5B LoRA anchor used 15k examples for one epoch, which is the campaign's scale, so the public record does not predict a +1.95-point data-scale gain (basal-1.0 PDF, Step 5; REC-SUB:8).
- The smaller directions cost 1.4 to 5.7 h each and have central expectations below +0.4 points, with no published basal-3.0 measurement supporting more. Under the project rule to skip an arm that cannot change the verdict, none earns a run now (`~/.claude/projects/-home-lab-workspace-learning-projects-gpu-benchmark/memory/MEMORY.md`:9, "No arm that cannot change the verdict").
- The smallest effect that would make the full-data regime worth adopting as the basal default is +0.5 points, 90 of 17,969 test rows, with fitted Brier no worse and JevBench no more than 1.0 point lower. That is a policy bar at the high end of the noise band, not the statistical minimum: at 5 percent discordance the paired 95 percent half-width is 0.327 points, so a +0.4 gain can have a CI above 0. The +0.5 policy is chosen because 4.49 times the rows and 4.55 times the training time do not pay for a change near the noise floor. A +0.5 point confirmed gain would justify the one-time training cost, but it changes no current model-choice row. It does not make the run worth doing now.
- What would reopen the decision: if the equal-data 2B control shows the 2B advantage is mostly data volume, or if a future goal needs basal-3.0-mini as the claim-support model rather than a generalist, then the full-data one-epoch arm becomes the first basal run, with the +0.5 adoption bar and the +1.95 row bar stated above. Until then, the arms that were pending when this memo was written are now measured: E03-H18 smoothing returned no measurable difference, the E03-H16 max arm passed the gate and is base-scored but not trained, and E02-H13 and E02-H14 are Confirmed (`.claude/RECOVERY-STATE.md`; LED:411-419, 347-366).

The adoption policy, stated once for the record: a new basal-3.0-mini regime is worth adopting when it beats the sharp arm's 0.8366 by at least 0.5 points (0.8416, 90 test rows) with a paired 95 percent CI above 0 and fitted test Brier not higher than 0.2475 by more than 0.005, and JevBench not more than 1.0 point below 0.7792. It changes the binary claim-support row only at 0.8561 (+1.95 points, 350 rows). No untested direction has a published or inferred central effect at the second bar, and the first bar changes no model-choice row.

## 8. Limitations

- The expected effects in Table 4 are inferred from the published anchors and the measured campaign rate. They are not measurements; a direction can land anywhere in its stated range or outside it.
- The vendor's basal-1.0 numbers are on the vendor's data and test set, not this 17,969-row split. They bound direction, not magnitude.
- The 2B comparison uses jevstyle-sharp and decider-sharp trained on the full 72,003-row pool: 396 steps and 51,877,128 tokens at 1.0 passes (RECIPE:52, 93). The basal arm used 14,450 kept rows. The row comparison is therefore not equal-data. The equal-data 2B control in Table 4 was run and measured; section 10 records E = 0.706940 and the data branch.
- The sharp arm's E03-H16 is Confirmed: mini test accuracy 0.8366, +9.02 points over its base, raw ECE 0.0743, from `metrics-ft-mini.json` and the ledger.
- The smoothing arm E03-H18 measured no measurable difference: fitted Brier +0.00175 (95 percent CI -0.00139 to +0.00480), accuracy +0.09 points (McNemar p 0.66), JevBench 0.7792 to 0.7706; it does not change this comparison (`tmp/workflows/decision-models/basal-smooth/results.md`, `compare-mini.json`).

## 9. Citation keys

Local files are relative to the repository `/home/lab/workspace/learning/projects/gpu-benchmark` unless absolute. KEY:line citations use the snapshot line numbers named with the key, not the current file.

| Key | File |
|---|---|
| FIN | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/docs/FINETUNE.md` |
| FT | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/basal/finetune.py` |
| DER | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/basal/derive.py` |
| SERV | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/docs/SERVING.md` |
| CAL | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/docs/CALIBRATION.md` |
| TEST | `tmp/workflows/decision-models/basal/engine-src/basal-3.0.3/tests/test_finetune.py` |
| CARD-M | `/home/lab/models/basal-3.0-mini/README.md` |
| MINI-JSON | `/home/lab/models/basal-3.0-mini/basal.json` |
| CARD-X | `/home/lab/models/basal-3.0-max/README.md` |
| MAX-JSON | `/home/lab/models/basal-3.0-max/basal.json` |
| TRAIN | `tmp/workflows/decision-models/basal-ft/train_basal.py` |
| RUN | `tmp/workflows/decision-models/basal-ft/run_ft_mini.sh` |
| RUN-TRAIN | `tmp/workflows/decision-models/basal-ft/run_train_mini_sub.sh` |
| REC-SUB | `tmp/workflows/decision-models/basal-ft/train-mini-sub.json` |
| MET-FT | `tmp/workflows/decision-models/basal-ft/metrics-ft-mini.json` |
| MET-BASE | `tmp/workflows/decision-models/basal-ft/metrics-base-mini.json` |
| LED | `docs/experiments/decision-models-experiments.md`; KEY:line numbers refer to the 2026-12-11 19:35 snapshot at `tmp/workflows/decision-models/cv-jevstyle/before/decision-models-experiments.md` |
| RECIPE | `docs/recipes/models/jev-style-2b-hallucination-finetune.md`; KEY:line numbers refer to the 2026-12-11 19:42 snapshot at `tmp/workflows/decision-models/cv-jevstyle/before/jev-style-2b-hallucination-finetune.md` |
| SOTA | `docs/quantized-inference-sota.md` |
| LOCAL | `tmp/workflows/decision-models/basal-research/local.md` |
| WEB | `tmp/workflows/decision-models/basal-research/web.md` |

Web pages cited: https://github.com/rkinas/basal ; https://github.com/rkinas/basal/blob/main/docs/FINETUNE.md ; https://github.com/rkinas/basal/blob/main/docs/SERVING.md ; https://github.com/rkinas/basal/blob/main/docs/CALIBRATION.md ; https://github.com/rkinas/basal/commit/e8d33c074191152991c8a55739f581fafbbcf29a ; https://github.com/rkinas/basal/releases/tag/v3.0.3 ; https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_3.md ; https://github.com/rkinas/basal/blob/main/docs/basal-1.pdf ; https://zenodo.org/records/23022986 ; https://huggingface.co/Remek/basal-3.0-mini ; https://huggingface.co/Remek/basal-3.0-max ; https://huggingface.co/Remek/basal-omni-pico ; https://huggingface.co/speakleash/Bielik-4.5B-v3.0-Instruct ; https://api.github.com/repos/rkinas/basal ; https://github.com/rkinas/basal/issues/163 ; https://github.com/rkinas/basal/issues/164 ; https://www.noothropic.com/en/blog/basal-polish-decision-model

## 10. Equal-data 2B control (E), measured 2026-12-12

The control registered in `tmp/workflows/decision-models/equal-data-2b/plan.md` before training answers the first question in Table 4: is the 1.95-point A-B gap a data effect or a model effect. E uses the Jev-Style 2B v4 recipe and hyperparameters of A, unchanged except the pool, trained on exactly the 14,450 kept rows B trained on.

| Arm | Model and recipe | Train rows | Test accuracy |
|---|---|---:|---:|
| A | jevstyle-sharp, Jev-Style 2B v4 on the full pool | 72,003 | 0.856085 |
| B | basal-3.0-mini sharp, train_basal.py | 14,450 | 0.836607 |
| E | equal-data-2b, identical config to A except the pool | 14,450 | 0.706940 |

E against each control on the same 17,969 test rows; difference is E minus control, 95 percent CI from 10,000 paired bootstrap resamples (seed 0, temperature refitted on the resampled cal rows).

| Metric | E - A (95% CI) | E - B (95% CI) |
|---|---:|---:|
| Accuracy | -0.149146 (-0.156269 to -0.141967) | -0.129668 (-0.136847 to -0.122433) |
| Raw ECE, 10 bins | -0.000400 (-0.007540 to +0.005648) | -0.030413 (-0.037273 to -0.023599) |
| Fitted ECE, 10 bins | +0.026478 (+0.017311 to +0.033663) | -0.004994 (-0.013074 to +0.004720) |
| Raw Brier | +0.155394 (+0.148928 to +0.161861) | +0.119392 (+0.111842 to +0.126810) |
| Fitted Brier | +0.159857 (+0.154531 to +0.165154) | +0.131922 (+0.125629 to +0.138081) |
| Raw NLL | +0.205280 (+0.194561 to +0.215870) | +0.152515 (+0.140708 to +0.164224) |
| Fitted NLL | +0.211656 (+0.204425 to +0.218977) | +0.168657 (+0.160538 to +0.176723) |

In points, E is 14.91 below A (95 percent CI -15.63 to -14.20) and 12.97 below B (95 percent CI -13.68 to -12.24); both accuracy intervals lie wholly below zero. The exact McNemar p is printed as 0 for A (3,683 A-only rows against 1,003 E-only) and is 8.96e-264 for B (3,520 B-only against 1,190 E-only).

Branch, from the rule fixed in plan.md before training: E = 0.706940 is at most 0.8461, so the branch is data. The rule's expected case was E near B's 0.8366; E landed 12.97 points below B and 14.91 points below A, so the measured data dependence is larger than that expected case. The 2B advantage in A is tied to its full-row training, and the unequal-data A against B gap cannot be read as a model-class gap. The full-data basal arm is the fair next test: basal-3.0-mini sharp on the full 72,003-row pool, 64,879 kept rows and 8,110 steps, at the 13.01 h projection in section 6. It was started twice and killed at step 200 of 8,110 by the time budget; it is not completed.

Sources: plan and rule `tmp/workflows/decision-models/equal-data-2b/plan.md`; E `metrics.json` and `predictions-equal-data-2b-test.jsonl`; A `tmp/workflows/decision-models/hallu-eval/results.json` and `predictions-jevstyle-sharp-test.jsonl`; B `tmp/workflows/decision-models/basal-ft/metrics-ft-mini.json` and `predictions-ft-mini-test.jsonl`; pairwise result and tables `tmp/workflows/decision-models/equal-data-2b/compare.json` and `result.md`, produced by `tmp/workflows/decision-models/basal-smooth/compare_pair.py` unchanged.
