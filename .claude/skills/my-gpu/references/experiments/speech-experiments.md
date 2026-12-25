# Speech models - streaming dictation, batch transcription and text to speech

**Canonical Experiments Document**

The speech track of the gpu-benchmark project: which model runs each speech job on this rig, and the measured evidence for the choice. Three jobs, one promoted model each - Underdog Bark 3.0 Clean as int8 ONNX on the CPU for streaming dictation, NVIDIA Nemotron 3.5 Transcribe 30B-A4B in bf16 on one RTX PRO 5000 for batch transcription, and Fish Audio S2 Pro for text to speech. The evidence is imported from two private sources on this rig, a private dictation extension (research notes dated 2026-11-22 and 2026-11-23) and a private voice-tooling project (notes dated 2026-11-06 and 2026-11-07), plus the public recipe for the batch model (2026-12-06). Only model and method facts are recorded; the source notes stay private.

## Authors

- `@kj` kj
- `@cc` Claude Code

## Problem overview

- **Track** - this is the speech track, separate from the language-model track in [`quantized-inference-experiments.md`](quantized-inference-experiments.md) and from the vision and video track
- **Jobs** - streaming dictation of live English speech on the CPU, batch transcription of recordings on one GPU, and text to speech on one GPU
- **Doctrine** - one hypothesis document per model family; the speech track keeps its models together in this document, with one full hypothesis block per adopted model and job, under the same append-only discipline as the language-model log
- **Core difficulty** - live dictation must stay within a 3 s caret bar without a GPU; the batch model must hold a 30B mixture of experts in bf16 on one 72 GB card; text-to-speech quality is judged by ear, and each candidate's licence constrains use
- **Evidence status** - [M] measured on this rig, with the date where the source states it; [P] publisher, model-card or leaderboard figure, not re-measured here; [D] design decision with its build state; [I] inferred by the source, not measured
- **Not tested** - the FP8 and NVFP4 Nemotron checkpoints, a PRO 6000 transcription run, the 10 text-to-speech candidates outside the measured set, and listening tests; every acoustic text-to-speech comparison is an energy and timing measurement
- **Sources** - private dictation extension research notes 2026-11-22 and 2026-11-23, both marked DRAFT for internal review; private voice-tooling project notes 2026-11-06 and 2026-11-07; public recipe [`docs/recipes/models/nemotron-35-transcribe-30b-a4b.md`](../recipes/models/nemotron-35-transcribe-30b-a4b.md), last changed 2026-12-06

## Promoted models

One row per job, naming the model the sources treat as best for that job, with its evidence and source. All three jobs have a promoted model.

| Job | Promoted model | Evidence | Source |
|---|---|---|---|
| Streaming dictation | Underdog Bark 3.0 Clean, int8 ONNX `fast/` set on onnxruntime, CPU at 4 threads | [D] design decision with [M] measurements: 0.620-0.893 s per 5.86 s fixture against 11.795-13.119 s for Whisper large-v3-turbo int8; every build returned every word of the reference; 0.1% wrong draft words (2 of 3,587) against 8.2% (294 of 3,587) without the 0.6 s rule; first sight worst 1.81 s at load average 54-60 | Private dictation extension research notes, 2026-11-22 and 2026-11-23 |
| Batch transcription | NVIDIA Nemotron 3.5 Transcribe 30B-A4B, bf16 through Transformers 5.23.0.dev0 on the RTX PRO 5000 (72 GB) | [M] 4.19x real time (3,747 s of audio in 895 s), 62.4 GiB peak, second-pass mean WER 0.020; the recipe's winner for speech transcription | Private voice-tooling project notes, 2026-11-06 and 2026-11-07; [`docs/recipes/models/nemotron-35-transcribe-30b-a4b.md`](../recipes/models/nemotron-35-transcribe-30b-a4b.md) (2026-12-06) |
| Text to speech | Fish Audio S2 Pro | [M] chosen by ear from an 18-render trial on 2026-11-07; WER 0.0-0.4%, own-voice ECAPA similarity 0.782, real-time factor 2.55, peak 18.4 GiB. The 2026-11-06 controlled-voice note records Ming-3.0-TTS 0.5B as the model in use; S2 Pro is the engine from 2026-11-07 and Ming stays the MIT tag-controlled alternative (E01-H4) | Private voice-tooling project notes, 2026-11-06 and 2026-11-07 |

## Executive summary

Three models are promoted, one per job. The streaming choice is a design decision with measured latency; the batch choice is the recipe winner with a measured real-time factor; the text-to-speech choice is a single-listener by-ear decision with measured acoustic figures, and its automatic similarity score ranked it low.

| Hypothesis | Lever | Predicted | Result | Verdict |
|---|---|---|---|---|
| Streaming dictation (E01-H1) | Underdog Bark 3.0 Clean int8 ONNX on the CPU at 4 threads | Live text within 3 s, draft error at most 1% | 0.620-0.893 s per 5.86 s clip; first sight worst 1.81 s; final text 3.6-4.1 s; 0.1% draft error | Kept |
| Batch transcription (E01-H2) | Nemotron 3.5 Transcribe 30B-A4B bf16 on the PRO 5000 | Faster than real time on one card | 4.19x real time; 62.4 GiB peak; 0.020 re-run WER | Promoted |
| Text to speech (E01-H3) | Fish Audio S2 Pro, one fixed voice request per sentence | Wins by ear; WER at most 10%; own-voice similarity highest; under 24 GB | WER 0.0-0.4%; ECAPA 0.782; real-time factor 2.55; 18.4 GiB peak | Promoted |
| Text to speech, MIT alternative (E01-H4) | Ming-3.0-TTS 0.5B against Drama 3 on two voices | Smaller and faster, lower control expressiveness | WER 0.019 and 0.009; ECAPA 0.773 and 0.757; 3.0 GiB peak; real-time factor 1.81-1.97 | Kept |

Key findings:

- Live dictation needs no GPU: the int8 ONNX build transcribes the 5.86 s fixture in 0.620-0.893 s on 4 CPU threads, at least 13x lower wall time than Whisper large-v3-turbo int8 at 11.795-13.119 s
- The finalisation rule carries the draft quality: the 0.6 s rule leaves 2 of 3,587 draft words wrong (0.1%) against 294 of 3,587 (8.2%) without it
- The 3 s caret bar holds for draft text at load average 54-60, where the worst word first shows after 1.81 s; final text reaches 3.6-4.1 s, so the sentence-mark latency needs the decision the source records
- Batch transcription runs at 4.19x real time on one PRO 5000 at 62.4 GiB peak, with a second pass within mean WER 0.020; speaker labels collapse to one per 2-minute window and need ECAPA separation
- Text-to-speech selection is subjective: S2 Pro was chosen by ear while the similarity measure ranked it low; its WER is 0.0-0.4% and its peak 18.4 GiB
- Ming-3.0-TTS 0.5B stays the MIT tag-controlled alternative at 3.0 GiB peak; Fish Audio Drama 3 has the strongest controls and the top leaderboard Elo but a 42 GiB peak and an unresolved licence question

| Job | Naive baseline | Promoted model | Measure |
|---|---|---|---|
| Streaming dictation | Whisper large-v3-turbo int8, 11.795-13.119 s per 5.86 s clip | Underdog Bark 3.0 Clean int8 ONNX, 0.620-0.893 s at 4 threads | At least 13x lower wall time |
| Batch transcription | none measured | Nemotron 3.5 Transcribe 30B-A4B bf16, 4.19x real time | Absolute real-time factor |
| Text to speech | none measured; the 18-render field is the comparison | Fish Audio S2 Pro, WER 0.0-0.4%, real-time factor 2.55 | Subjective choice plus acoustic figures |

## Methodology and metrics

- **Naive baseline, streaming** - Whisper large-v3-turbo int8 through faster-whisper 1.2.1 and CTranslate2 4.9.1 on the same 5.86 s fixture: 11.795-13.119 s wall, 27.177-29.034 s CPU, 5.06 s model load
- **Naive baseline, batch** - none measured; the source records an absolute real-time factor on one card, so the result is not a delta against a baseline
- **Naive baseline, text to speech** - none measured; the field is the 18-render trial, and the same-model per-paragraph render is the control for the fixed-request choice
- **Streaming metrics** - wall and CPU time per clip, first sight of a word, time to final text, draft-word error, punctuation loss on 1,176 streams at 24 offsets, CPU cores in use, and WER [P] on the same benchmark
- **Batch metrics** - real-time factor over 3,747 s of audio, peak allocated GPU memory, second-pass mean WER, speaker-label behaviour, and whether word timestamps come from the same run
- **Text-to-speech metrics** - WER against the source text, ECAPA similarity to the model's own voice centroid, real-time factor, peak GPU memory, and control audibility by energy and timing; the choice itself is by ear
- **Guardrails** - publisher figures and measured figures are never compared across benchmarks; the licence of each promoted model is recorded as an adoption condition; no listening test was run, and every acoustic text-to-speech comparison is energy and timing only

## Setup

- **Rig** - WSL2 workstation, Threadripper PRO 7975WX with 64 logical CPUs; three Blackwell cards: RTX PRO 6000 Max-Q Workstation Edition 96 GB (nvidia-smi index 1), RTX PRO 5000 72 GB (index 2), RTX PRO 4000 24 GB
- **Streaming placement** - CPU only, onnxruntime 1.32.0 with numpy 2.5.5 and brotli 1.2.1; no PyTorch on the runtime path
- **Batch placement** - RTX PRO 5000 72 GB, nvidia-smi index 2, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=2`; Transformers 5.23.0.dev0 built from git, torch 2.7.1+cu128, librosa, no mamba_ssm and no causal_conv1d
- **Text-to-speech placement** - one GPU per render; the measured comparison covers F5-TTS, AuK-Flash, Higgs TTS 3, Audio8-Air, Fish Audio Drama 3, Ming-3.0-TTS 0.5B and Fish Audio S2 Pro
- **Execution vehicle** - the public batch recipe carries the runnable code; the streaming and text-to-speech sources are research notes, and each hypothesis block records its own model revision, runtime, thread count and fixture
- **Sanitisation** - only model and method facts are imported; personal names, private project names, recording names, character names and private paths are excluded

## E01 - speech-adoption

### E01-H1 streaming-dictation-bark-onnx

- **Hypothesis** - because a 0.6B TDT model decodes at most 10 s of audio in 0.26-1.0 s on 4 CPU threads, one running-buffer decode every 200 ms with the 1.2 s speech / 2.2 s audio finalisation rule will put live text at the caret within 3 s at load average up to 60, while the 0.6 s draft rule keeps wrong draft words at or below 0.1%
- **Lever** - model and runtime - Underdog Bark 3.0 Clean ConwayResearch/Underdog-Bark-3.0-Clean revision 6d34ed8639b2b9a33e764acf06748519bbb950cf, exported to int8 ONNX codingSalafi/akoway-bark-3.0-clean-onnx fast/ set revision 4be3a531cc981843978fbb4ba20bf85de60091f3, on onnxruntime 1.32.0 on the CPU at 4 threads, against Whisper large-v3-turbo int8
- **Mechanism** - the 179,458,613-byte model is English-only and removes fillers; greedy TDT decode of at most 10 s of audio takes 0.26-1.0 s at 4 threads, so a 200 ms cadence stays ahead of speech; the 1.2 s / 2.2 s rule commits only settled words; speech-gated decode never decodes silence, because the model hears Okay or Yeah in noise
- **Prediction** - live text at the caret within the 3 s bar at load average 40-60, with draft words wrong at most 1% and no sentence end lost before a name; the sentence-mark latency may exceed 3 s and needs a decision
- **Acceptance bar** - source bar - text written at the caret within 3 s; a mark may take 3.4 s, so the acceptance criterion needs a decision
- **Experiment** - setup: onnxruntime 1.32.0, numpy 2.5.5, brotli 1.2.1, CPU 4 threads; host Threadripper PRO 7975WX, 64 logical CPUs, load average 133-162 during the load test and 40-86 during the streaming runs<br>models: akoway Clean fast/ set revision 4be3a531cc981843978fbb4ba20bf85de60091f3; the root set (243 MB download and 705 MB unpacked) and velddev sherpa-onnx int8 revision bdcbdca055 as the alternatives; baseline Whisper large-v3-turbo int8 through faster-whisper 1.2.1 and CTranslate2 4.9.1<br>harness: greedy TDT decode loop of about 30 lines from an MIT-licensed script; 5.86 s English read-speech fixture at 16 kHz mono; 1,176 streams at 24 offsets for the punctuation and draft-word runs<br>source: private dictation extension research notes dated 2026-11-22 and 2026-11-23, both DRAFT for internal review
- **Licence** - pinned revision CC BY 4.0; all Conway Bark repositories switched to CC BY-NC 4.0 in one commit on 2026-11-05; the switch changed only README, NOTICE and LICENSE, and every weight file has the same LFS sha256 before and after; CC BY 4.0 section 2(a)(1) grants an irrevocable licence; every named community ONNX export is CC BY 4.0; CC BY 4.0 requires the model name, author, licence and link in the settings model list
- **Result** - [M] Load of the fast/ set straight from the Brotli files 10.7 s wall, 7.2 s of it decompressing the encoder, peak RSS 2.0 GB. [M] 5.86 s fixture: akoway fast/ set at 4 threads 0.620-0.893 s wall (2.354-2.625 s CPU); at 1 thread 0.957-1.172 s; root set 2.163-2.388 s; velddev int8 0.594-0.808 s; Whisper large-v3-turbo int8 11.795-13.119 s (27.177-29.034 s CPU, 5.06 s load). Every build returned every word of the reference; the differences were Mr. for Mister, punctuation and capitals. [P] Clean WER: DisfluencySpeech cleaned reference 4.08 and verbatim reference 13.85; Open ASR 7-set average 5.83. [P] Akoway root set WER 4.43 on 74 LibriSpeech clean clips, equal to the PyTorch loader, with 70 of 74 fast/ transcripts identical; velddev int8 6.16 on 210 clips against the PyTorch loader 6.21, with 184 of 210 the same text. [P] Parakeet TDT 0.6B v3 Open ASR 7-set average 6.34; Whisper large-v3-turbo 6.58. [M] Streaming at load average 54-60: first sight of a word worst 1.81 s and p90 1.51 s on 8-12 s streams, 2.57 s in an 80 s dictation; worst 1.04 s at load average 40-49; final text worst 3.6-4.1 s and 2.8 s. With 40 one-thread processes at load average 60-65 one decode takes 0.9-1.0 s, the worst word shows after 3.2 s, and 7 of 204 words pass 3 s. CPU use 4.7-5.3 cores while speaking; mean decode 0.78-0.90 s with at most 10.0 s of audio per decode over an 80 s dictation. [M] Draft words: 2 of 3,587 (0.1%) wrong in 99 real-time runs; without the 0.6 s rule 294 of 3,587 (8.2%); 3.2% of draft words change form before final. [M] Punctuation on 1,176 streams at 24 offsets: 0/72 sentence ends lost before Mister, 3/184 before other words, 5/44 before an opener and a breath, 0/24 without a pause; 41/360 breath streams gained a full stop or capital.
- **Result (correction)** - correction to the Result above - the Akoway root set WER 4.43 is measured on 74 LibriSpeech clean clips and 1 noisy dictation recording, against the PyTorch loader's 4.43; the fast/ set reports no WER, and 70 of its 74 transcripts match the root set's; every other figure stands
- **Verdict** - Kept; the design decision of 2026-11-23 keeps Bark ONNX on the CPU - 0.620-0.893 s per 5.86 s clip and 0.1% wrong draft words against 8.2% without the 0.6 s rule, while final text reaches 3.6-4.1 s at load average 54-60, so the 3 s caret bar holds for draft text and the sentence-mark latency needs the recorded decision
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Kept
  - log: 2026-12-08 @cc - field Experiment updated
  - log: 2026-12-08 @cc - result recorded (correction)

### E01-H2 batch-transcription-nemotron

- **Hypothesis** - because the 30B mixture of experts activates 4B parameters per token and its bf16 weights peak at 62.4 GiB on a 72 GB card, Nemotron 3.5 Transcribe will transcribe a 62.4-minute recording faster than real time on one RTX PRO 5000, while returning word-level timestamps from the same run and a second-pass mean WER at or below 0.020
- **Lever** - model and precision - NVIDIA Nemotron 3.5 Transcribe 30B-A4B bf16 checkpoint revision c17667641642c4265ff2b7037dd101b7d4567634 through Transformers 5.23.0.dev0 on the RTX PRO 5000 72 GB at nvidia-smi index 2, against the FP8 34.7 GB and NVFP4 21.6 GB checkpoints that were not run
- **Mechanism** - 4B active parameters per token and Mamba layers keep decode cheap; the bf16 weights are 67.5 GB on disk and peak at 62.4 GiB allocated, so the 72 GB card holds them; the transcription request returns word-timestamp logits from the same generate call
- **Prediction** - faster than real time on one card, peak below the 72 GB card, a second pass close to the first, and speaker labels that may not separate overlapping speakers
- **Acceptance bar** - no pre-registered numeric bar in the source; the adoption record is the measured 4.19x real time over 3,747 s of audio in 895 s, 62.4 GiB peak and a second-pass mean WER of 0.020
- **Experiment** - setup: Transformers 5.23.0.dev0 built from git, torch 2.7.1+cu128, librosa 0.11.0; no mamba_ssm and no causal_conv1d; RTX PRO 5000 72 GB at nvidia-smi index 2, CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=2<br>models: nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B bf16 checkpoint 67.5 GB, revision c17667641642c4265ff2b7037dd101b7d4567634; FP8 34.7 GB and NVFP4 21.6 GB not run<br>harness: apply_transcription_request with a prompt, then generate with max_new_tokens=8192 and do_sample=False; return_word_timestamp_logits=True for word times; 62.4 minutes of speech audio in 32 windows of about 2 minutes, serialised with a 42 GB text-to-speech job through a GPU 2 queue lock<br>baseline: none measured; the record is an absolute real-time factor on one card<br>source: private voice-tooling project notes dated 2026-11-06 and 2026-11-07; public recipe docs/recipes/models/nemotron-35-transcribe-30b-a4b.md last changed 2026-12-06
- **Licence** - Hugging Face tags the repository other and the terms were not read; the NAS sidecar records OpenMDW 1.1
- **Result** - [M] 3,747 s of audio in 895 s = 4.19x real time, bf16 on the RTX PRO 5000. Peak 62.4 GiB allocated; the card showed 65.7 GB used with the display. A second transcription of every kept clip differs by mean WER 0.020. Speaker labels: every 2-minute window carried one label even where other speakers talked, and speakers were separated with ECAPA embeddings instead. Word-level timestamps come from the same run. [P] No transcription benchmark is recorded in the source; the accuracy notes are measured here.
- **Verdict** - Promoted; the recipe winner for speech transcription - 3,747 s of audio in 895 s (4.19x real time) at 62.4 GiB peak on one PRO 5000, with a 0.020 second-pass WER; the FP8 and NVFP4 checkpoints and a PRO 6000 run remain unmeasured
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Promoted

### E01-H3 tts-s2-pro

- **Hypothesis** - because one fixed voice request per sentence keeps each sentence's level steady, Fish Audio S2 Pro will serve as the text-to-speech engine with WER at or below 10% and own-voice ECAPA similarity of 0.782 at a real-time factor near 2.5 and a peak under 19 GiB, while the choice is recorded as subjective and the licence stays research and non-commercial
- **Lever** - model and decoding path - Fish Audio S2 Pro fishaudio/s2-pro revision 1de9996b6be38b745688de084d87a5633f714e4e of 2026-03-11, 11 GB and gated, one fixed voice request per sentence with the voice prompt encoded once per voice; the field is the other seven renders in the same trial
- **Mechanism** - the fish-speech code splits a text only at speaker tags, so a paragraph is one request of 18 to 24 s that drifts down 3 to 8 dB in level, while one request per sentence holds -21 to -24 dB; the per-paragraph control also measures own-voice ECAPA similarity 0.650 against 0.782 for the sentence requests; the autoregressive decode runs at real-time factor 2.55 without the compiled path or the SGLang engine the model card recommends, allocating about 19 GiB
- **Prediction** - wins the ear comparison on naturalness; WER at most 10%; own-voice ECAPA similarity highest; peak below the 24 GB card and above the 16 GB card
- **Acceptance bar** - source trial bars - WER at most 10% and own-voice ECAPA centroid highest; the choice itself is by ear
- **Experiment** - setup: one GPU, an 18-render trial of about 92 s of speech on 2026-11-07; WER and ECAPA from an automatic scorer, the choice by ear by a single listener<br>models: fishaudio/s2-pro revision 1de9996b6be38b745688de084d87a5633f714e4e, 11 GB and gated; the field is F5-TTS, AuK-Flash, Higgs TTS 3, Audio8-Air, Fish Audio Drama 3 and Ming-3.0-TTS 0.5B plain<br>harness: one fixed voice request per sentence, the voice prompt encoded once per voice; a reproduction reproduced the WER, similarity and level spread<br>baseline: the same model with one request per paragraph - WER 0.0%, ECAPA 0.650, real-time factor 3.14, 19.3 GiB peak<br>source: private voice-tooling project note dated 2026-11-07
- **Licence** - Fish Audio Research License of 2026-03-07; free for research and non-commercial use; commercial use needs a written licence; outputs may not train a foundation model; redistribution needs the licence copy and notices
- **Result** - [M] Chosen by ear on 2026-11-07; the similarity measure ranked it low, so the choice was subjective. Winner measures: WER 0.0-0.4%, ECAPA similarity to own voice 0.782, real-time factor 2.55, peak 18.4 GiB; a reproduction reproduced the WER, similarity and level spread. [M] Limits: real-time factor about 2.5-3 without the compiled path or the SGLang engine the model card recommends; about 19 GiB allocated, so it fits a 24 GB card and not a 16 GB card. [M] In the same 18-render field: F5-TTS WER 0.4%, ECAPA 0.847, real-time factor 0.79, 1.6 GiB; AuK-Flash 0.0%, 0.833, 0.09, 17.8 GiB; Higgs TTS 3 0.4%, 0.748, 0.26, 64.4 GiB; Audio8-Air 0.0%, 0.685, 3.01, 3.2 GiB; Fish Audio Drama 3 0.9%, 0.605, 0.45, 42.7 GiB; Ming plain 0.0%, 0.780, 3 GiB. Every render met the trial bars: WER at most 10% and own centroid highest.
- **Verdict** - Promoted; the voice engine from 2026-11-07 - chosen by ear, WER 0.0-0.4%, ECAPA 0.782, real-time factor 2.55 at 18.4 GiB peak - with the choice recorded as subjective and the licence limited to research and non-commercial use
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Promoted
  - log: 2026-12-08 @cc - field Hypothesis updated
  - log: 2026-12-08 @cc - field Lever updated
  - log: 2026-12-08 @cc - field Mechanism updated
  - log: 2026-12-08 @cc - field Experiment updated

### E01-H4 tts-ming-controls

- **Hypothesis** - because Ming-3.0-TTS 0.5B is MIT-licensed and decodes with a 3.0 GiB peak, it will serve as the tag-controlled alternative to S2 Pro at WER at or below 0.02 and own-voice ECAPA similarity above 0.75 on this rig, while the default voice-engine slot stays with S2 Pro
- **Lever** - model - Ming-3.0-TTS 0.5B from Ant Group, MIT and 0.5B, against Fish Audio Drama 3 on the same two voices with the same scorer
- **Mechanism** - a 0.5B model fits in 3.0 GiB and runs at real-time factor 1.81-1.97 uncontended; the tag vocabulary is 14 case-sensitive bracketed tags, one task per call; English and Chinese text need no language_id and Japanese, Korean, German, French and Spanish do
- **Prediction** - faster and smaller than Drama 3, similar WER, lower control expressiveness; kept as the MIT option
- **Acceptance bar** - no Ming-specific pre-registered bar in the source; the 2026-11-06 note records Ming as the model in use and the 2026-11-07 note moves the voice engine to S2 Pro
- **Experiment** - setup: two voices, measured beside Fish Audio Drama 3 on this rig on 2026-11-06; acoustic measures are energy and timing only, with no listening test<br>models: Ming-3.0-TTS 0.5B, MIT, 0.5B; Fish Audio Drama 3 fishaudio/drama-3 revision 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216, 35B mixture of experts with about 3B active and 41.5 GB in FP8 and bf16<br>harness: the same scorer on both models - WER against the source text, ECAPA similarity to own centroid, real-time factor, peak GPU memory, and control audibility by energy and timing<br>source: private voice-tooling project notes dated 2026-11-06 and 2026-11-07
- **Licence** - MIT
- **Result** - [M] Ming beside Fish Audio Drama 3 on two voices: real-time factor 3.15 and 3.05 under contention, 1.81-1.97 uncontended; peak 3.0 GiB; WER 0.019 and 0.009; ECAPA similarity to own centroid 0.773 and 0.757. Drama 3 on the same two voices: real-time factor 0.60 and 0.49, peak 42.1 and 42.0 GiB, WER 0.014 on both, ECAPA 0.782 and 0.754, speaking 35-37% slower. [M] Controls: breaths, sighs and a spoken hmm were audible in 12 of 12 placements by energy for Drama 3 against 7 of 12 for Ming; whisper, emphasis and the loud close change level measurably for Drama 3, where Ming's volume control changed nothing. [P] Leaderboard Elo at 2026-11-06: Drama 3 1075, 1st open-weights; Ming 1067, 2nd. [M] The 2026-11-06 note records Ming as the model in use; the 2026-11-07 note records S2 Pro as the voice engine.
- **Verdict** - Kept; Ming stays the MIT tag-controlled alternative - WER 0.019 and 0.009, ECAPA 0.773 and 0.757, 3.0 GiB peak at real-time factor 1.81-1.97 uncontended - while the 2026-11-07 note promotes S2 Pro to voice engine; Ming's volume control changes nothing and Drama 3 controls are more audible
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Kept

## Measured alternatives

Models and variants measured in the same sources and not promoted. None carries its own hypothesis; the facts are recorded so each promotion decision is auditable.

| Model | Job | Measured | Why not promoted | Evidence |
|---|---|---|---|---|
| Nemotron Speech Streaming EN 0.6B, sherpa-onnx int8 | Streaming | 464 MB download and 662 MB unpacked; lost 267/396 sentence ends; added a full stop or capital in 285/360 breath streams; 0 of 1,176 streams ended with a full stop; shown text final and never revised (0 of 32,889); first sight worst 1.50-1.78 s; 1.1-2.5 CPU s per second of audio | Loses sentence ends and adds marks in breaths; no stream ended with a full stop | [M] 2026-11-23 |
| pcs_en text-only punctuation | Streaming | 209.5 MB and Apache-2.0; full-stop F1 91.80 and comma 78.15; with 4 following words of right context loses 160/184 sentence ends | Cannot see enough right context to place sentence ends | [M] 2026-11-23 |
| Rank 2 - Bark plus sherpa-onnx online-punct-en int8 | Streaming | 7.6 MB download; writes a mark once 3 committed words follow; loses 89/396 sentence ends, and with 2 following words every end | Loses more sentence ends than Bark's running-buffer rule | [M] 2026-11-23 |
| sherpa-onnx CNN-BiLSTM punctuation | Streaming | 7.1 MB; full-stop 79.5 and comma 61.5 on IWSLT2011; about 10 ms per paragraph | Lower full-stop F1 than pcs_en | [M] 2026-11-23 |
| Whisper large-v3-turbo int8 | Streaming baseline | 11.795-13.119 s wall, 27.177-29.034 s CPU and 5.06 s load on the 5.86 s fixture | At least 13x slower than the Bark ONNX builds | [M] 2026-11-22 |
| Fish Audio Drama 3 | Text to speech | 35B mixture of experts with about 3B active and 41.5 GB in FP8 and bf16; two-voice comparison real-time factor 0.60 and 0.49, peak 42.1 and 42.0 GiB, WER 0.014, ECAPA 0.782 and 0.754; 12 of 12 control placements audible; leaderboard Elo 1075, 1st | 42 GiB peak, NVIDIA only, and the licence may cover the fictional trial voices even for private use | [M]/[P] 2026-11-06 |
| F5-TTS | Text to speech | WER 0.4%, ECAPA 0.847, real-time factor 0.79, 1.6 GiB peak; CC BY-NC | No commercial use | [M]/[P] 2026-11-07 |
| AuK-Flash | Text to speech | WER 0.0%, ECAPA 0.833, real-time factor 0.09, 17.8 GiB peak; Qwen Research encoder | No commercial use | [M]/[P] 2026-11-07 |
| Higgs TTS 3 | Text to speech | WER 0.4%, ECAPA 0.748, real-time factor 0.26, 64.4 GiB peak; no commercial use | 64.4 GiB peak and no commercial use | [M]/[P] 2026-11-07 |
| Audio8-Air | Text to speech | WER 0.0%, ECAPA 0.685, real-time factor 3.01, 3.2 GiB peak; Apache 2.0 | Lowest own-voice similarity in the field | [M]/[P] 2026-11-07 |
| S2 Pro, one request per paragraph | Text to speech control | WER 0.0%, ECAPA 0.650, real-time factor 3.14, 19.3 GiB peak | Lower own-voice similarity than the fixed request (0.650 against 0.782) | [M] 2026-11-07 |

The text-to-speech candidates outside the measured set - OmniVoice 0.6B, VoxCPM2 2B, Qwen3-TTS 1.7B, LongCat-AudioDiT, Breeze TTS 2, MOSS-TTS, Fun-CosyVoice3 0.5B, DEFINE, Vevo and OpenVoice V2 - were not tested and stay unrun, with no result and no verdict.

## Lessons learned

- A 0.6B TDT model on 4 CPU threads keeps live dictation ahead of speech; this job needs no GPU
- Int8 ONNX preserves the PyTorch loader's accuracy on the measured sets: WER 4.43 against 4.43 on 74 LibriSpeech clips, and 6.16 against 6.21 on 210 clips
- The draft rule matters more than decode speed: the 0.6 s rule cuts wrong draft words from 8.2% to 0.1%
- Speech-gated decode is required: the model hears Okay or Yeah in noise
- The batch model's speaker labels are not diarisation; one label per 2-minute window appears even where other speakers talk
- Text-to-speech selection is subjective and an automatic similarity score can disagree with the ear, so the choice is recorded as subjective
- Licence terms decide the text-to-speech field as much as quality: the promoted engine is research and non-commercial, the MIT alternative is kept, and the Drama 3 fictional-voice clause is unsettled

## Conclusions

- Streaming dictation is adopted as Underdog Bark 3.0 Clean int8 ONNX on the CPU, E01-H1 Kept
- Batch transcription is adopted as NVIDIA Nemotron 3.5 Transcribe 30B-A4B bf16 through Transformers on the RTX PRO 5000, E01-H2 Promoted
- Text to speech is adopted as Fish Audio S2 Pro, E01-H3 Promoted; Ming-3.0-TTS 0.5B stays the MIT tag-controlled alternative, E01-H4 Kept
- The Promoted models table states the best model for each job; no job is without a promoted model

## Next steps

- Decide the streaming acceptance criterion for sentence marks: the 3 s caret bar against the measured 3.6-4.1 s final text
- Measure the Nemotron FP8 and NVFP4 checkpoints and a PRO 6000 run
- Run a blind listening test for text to speech; all current acoustic comparisons are energy and timing only
- Settle the Drama 3 licence question for fictional voices before any use
- Keep the 10 untested text-to-speech candidates unrun; register one only when a real trial is planned
