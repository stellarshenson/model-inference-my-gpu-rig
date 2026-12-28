# Music models - text-prompted accompaniment and artefact repair

**Canonical Experiments Document**

The music track of the gpu-benchmark project: which model runs each music job on this rig, and the measured evidence for the choice. Two jobs, one promoted model each - ACE-Step 1.5 as text-prompted music accompaniment and NVIDIA A2SB short-gap inpainting for music artefact repair - with a symbolic harmonize-and-render route kept as a measured alternative. The evidence is two trials on the 56.5 s solo flute recording (2026-12-27 and 2026-12-28), three model surveys (2026-12-27 and 2026-12-28), and the public accompaniment recipe (2026-12-28).

## Authors

- `@kj` kj
- `@cc` Claude Code

## Problem overview

- **Track** - this is the music track, separate from the language-model track in [`quantized-inference-experiments.md`](quantized-inference-experiments.md), from the speech track and from the vision and video track
- **Jobs** - text-prompted music accompaniment under an existing solo melody, and repair of a short local artefact in an existing music recording
- **Doctrine** - one hypothesis document per model family; the music track keeps its models together in this document, with one full hypothesis block per trial, under the same append-only discipline as the language-model log
- **Core difficulty** - no open-weight model read publishes or claims exact note-locked accompaniment of a solo flute, and the 56.5 s recording is expressive and rubato with no drum track, so tempo estimates span 100-199 bpm; a local 118 Hz thump sits in a phrase hand-off dip and must be removed without damaging the music around it; timbre and musical balance are judged by ear, and no listening test has been run
- **Evidence status** - [M] measured on this rig, with the date where the source states it; [P] publisher, model-card or leaderboard figure, not re-measured here; [D] design decision with its build state; [I] inferred by the source, not measured
- **Not tested** - a listening test of any mix or stem; ACE-Step tasks other than `lego` and `complete`, the XL 4B checkpoint, other prompts and seeds; every accompaniment model outside ACE-Step (Magenta RealTime 3, AnyAccomp, MusicGen Melody, ACE Music V1 Flash); SonicMaster is blocked by the gated `stabilityai/stable-audio-open-1.0` VAE (HTTP 403) and Matchering was not run
- **Sources** - [`docs/recipes/models/ace-step-15.md`](../recipes/models/ace-step-15.md) (2026-12-28); copied reports under [`reports/research/music/`](../../reports/research/music/): 01 audio enhancement survey 2026-12-27, 02 music enhancement survey 2026-12-27, 03 music accompaniment survey 2026-12-28, 04 music enhancement flute trial 2026-12-28, 05 music accompaniment flute trial 2026-12-28

## Promoted models

One row per job, naming the model the sources treat as best for that job, with its evidence and source. Both jobs have a promoted model.

| Job | Promoted model | Evidence | Source |
|---|---|---|---|
| Music accompaniment, text-prompted backing under a solo melody | ACE-Step 1.5, `acestep-v15-base`, task `lego` | [M] 19.7 s generation (9.9 s init) on the RTX PRO 5000 72 GB; isolated 48 kHz stereo stem, no flute (correlation 0.0030); C major Krumhansl r 0.9264, pitch-class cosine 0.945; tuning -5 to -3 cents; no beat or phrase lock; kept as the music accompaniment model on this rig | [`docs/recipes/models/ace-step-15.md`](../recipes/models/ace-step-15.md), [`05-music-accompaniment-flute-trial-2026-12-28.md`](../../reports/research/music/05-music-accompaniment-flute-trial-2026-12-28.md) |
| Music artefact repair, short local gap or thump | NVIDIA A2SB short-gap inpainting | [M] removed the 118 Hz thump at 53.15 s: 110-125 Hz peak -19.3 dB, 100-140 Hz peak -11.2 dB; output equal to the source outside the 53.092-53.301 s mask; replaces the hand-off with a synthetic continuation; mono output; NVIDIA OneWay NonCommercial licence; kept for music local-artefact repair | [`04-music-enhancement-flute-trial-2026-12-28.md`](../../reports/research/music/04-music-enhancement-flute-trial-2026-12-28.md), E01-H1 |

## Executive summary

One model is promoted per job. ACE-Step 1.5 is the only music accompaniment model run on the rig, and it returns an isolated in-key accompaniment stem that does not lock to the flute's beat or phrasing; A2SB short-gap inpainting is the only model candidate that removes the thump without altering the rest of the track, and the DSP 160 Hz high-pass control is the deterministic reference. The enhancement route did not fix the phrase hand-off dip.

| Hypothesis | Lever | Predicted | Result | Verdict |
|---|---|---|---|---|
| Music enhancement model trial (E01-H1) | A2SB, Cathar, Audio-Omni, Overtone, Mel-Band RoFormer Denoise, anvuew dereverb and a DSP control on the 53.084-53.364 s hand-off dip | A model removes the 118 Hz thump without altering the rest of the track | A2SB inpaint removed the thump (110-125 Hz peak -19.3 dB, 100-140 Hz peak -11.2 dB) and changed only inside the 53.092-53.301 s mask, with a synthetic hand-off; DSP control -19.6 dB and bit-identical outside 53.12-53.27 s; Cathar inpaint destroyed the hand-off; Cathar denoise added +3.5 dB gain and amplified the thump; Audio-Omni failed; four models had no effect on the thump | A2SB kept for music local-artefact repair |
| Text-prompted music accompaniment (E01-H2) | ACE-Step 1.5 `acestep-v15-base`, tasks `lego` and `complete`, seed 42, bpm 100, C major, 4/4, 50 steps, guidance 7.0 | An in-key soft backing stem under the flute without drums | `lego` 19.7 s and `complete` 23.9 s generation; isolated 48 kHz stereo stems with no flute; C major Krumhansl r 0.9264 and 0.8076, pitch-class cosine 0.945 and 0.925, frame-wise chroma cosine 0.354 and 0.383; tuning -5 to -3 and -4 to -2 cents against flute +20/+21; no beat or phrase lock; bass heavy | Kept as the music accompaniment model on this rig |
| Symbolic harmonize-and-render (E01-H3) | Rule-based harmonizer with `tinysoundfont` and MuseScore_General Warm Pad and Slow Strings, CPU only | In-tune harmony by construction with chord changes on melody onsets | Detected C major, tuning +20 cents, tempo 114.844 bpm, 41 melody notes; 23-bar progression; 94.60% melody chord-tone coverage; backing -16.00 dB under the flute; chroma profile r 0.9088, cosine 0.9672; 11 chord events on melody onsets within 1 ms | Kept as a measured alternative only |

Key findings:

- No open-weight model read publishes or claims exact note-locked accompaniment of a solo flute; ACE-Step's metadata is guidance rather than a lock
- ACE-Step `lego` returned an isolated 48 kHz stereo accompaniment stem at the source length in 19.7 s generation (9.9 s init) and did not return the flute; the tutorial does not state that `lego` or `complete` return only the new stem
- Both ACE-Step stems are in C major and tune matched only after a +19 cent shift (-5 to -3 and -4 to -2 cents against a flute at +20 to +21 cents); `lego` has the higher key match (0.9264 against 0.8076)
- Neither ACE-Step stem locks to the flute's beat or phrases: onset alignment is near chance, onset-strength cross-correlation is at most |r| 0.077, and the loudness envelope correlation is negative (-0.256 lego, -0.248 complete); the stems are bass-heavy pads that sustain through flute silences
- A2SB short-gap inpainting removes the 118 Hz thump at 53.15 s (110-125 Hz peak -19.3 dB, 100-140 Hz peak -11.2 dB) and leaves the track equal to the source outside its 53.092-53.301 s mask (r 1.0000, residual 0.00010 of source RMS, octave bands within 0.20 dB), but it replaces the hand-off with a synthetic continuation of the outgoing D4 phrase and a delayed C5 swell, and its output is mono and non-commercial
- The deterministic DSP control (160 Hz high-pass over 53.12-53.27 s) removes the thump by 19.6 dB and is bit-identical to the source outside that window, at the cost of attenuating all content below 160 Hz inside it
- Cathar inpaint, Cathar denoise, Audio-Omni, Overtone, Mel-Band RoFormer Denoise, anvuew dereverb and Cathar declick did not give an acceptable repair; SonicMaster is blocked by the gated VAE and Matchering needs a clean reference
- The symbolic route matches the flute's key, tuning and pitch-class profile (r 0.9088, cosine 0.9672) and places all 11 chord events on melody note onsets within 1 ms, with 94.60% melody chord-tone coverage; it is kept as a measured alternative, not a neural music model
- No listening test has been run on either mix or on A2SB; every verdict is numeric or read from the figures

| Job | Naive baseline | Promoted model | Measure |
|---|---|---|---|
| Music accompaniment | none measured; the symbolic rule-based route is the measured alternative | ACE-Step 1.5 `acestep-v15-base` `lego`, 19.7 s generation for 56.5 s | Generation wall time plus key, pitch-class and alignment metrics |
| Music artefact repair | DSP 160 Hz high-pass control over 53.12-53.27 s, 110-125 Hz peak -19.6 dB | NVIDIA A2SB short-gap inpainting, 110-125 Hz peak -19.3 dB | Thump-band peak reduction with source fidelity outside the mask |

## Methodology and metrics

- **Publication baseline** - none; no publisher benchmark for solo-flute accompaniment or for this local thump was found
- **Naive baseline, enhancement** - the source file itself; an unedited input row is the baseline for every anomaly metric
- **Naive baseline, accompaniment** - none measured for a neural model; the rule-based symbolic harmonize-and-render route is the measured alternative
- **Anomaly metrics** - window W = 53.08-53.37 s with flanks 52.58-53.08 s and 53.37-53.87 s; 4th-order zero-phase Butterworth band filters with Hilbert envelopes; 100-140 Hz envelope peak and narrower 110-125 Hz thump peak over 53.12-53.25 s; 100 ms sliding RMS dip level; excess and delta in dB against the source
- **Fidelity metrics** - region F = 0.5-50 s and 54-56 s: correlation with source and residual RMS divided by source RMS, per-octave Welch PSD change (31 Hz to 16 kHz), max >8 kHz 10 ms RMS and peak sample; local window metrics inside W
- **Key, tuning and harmony metrics** - CQT chroma (36 bins per octave, hop 512), each signal tuned by `librosa.estimate_tuning`; Krumhansl-Schmuckler key from the active tuned mean profile; pitch-class profile Pearson r and cosine; frame-wise chroma cosine over active frames; tuning offset in cents at n_fft 4096 (2048; 8192)
- **Alignment metrics** - `librosa.onset.onset_strength` and `onset_detect` over 0.5-50 s; nearest-onset distance to the 76 flute onsets against a random baseline of about 14% within 50 ms and 26% within 100 ms; onset-strength cross-correlation; onset autocorrelation peaks; 0.25 s block loudness envelope correlation
- **Generation metrics** - initialisation time, generation wall time, output format, frame count, duration, peak, RMS, clipping count
- **Guardrails** - publisher figures and measured figures are never compared across benchmarks; the licence of each promoted model is recorded as an adoption condition; no listening test was run, so timbre, musicality and balance remain unverified

## Setup

- **Rig** - WSL2 workstation, Threadripper PRO 7975WX with 64 logical CPUs; three Blackwell cards: RTX PRO 6000 Max-Q Workstation Edition 96 GB (nvidia-smi index 1), RTX PRO 5000 72 GB (index 2), RTX PRO 4000 24 GB (index 0, display)
- **Source** - the 56.5 s solo flute recording decoded from a user MP3: 44.1 kHz stereo float32, 2,491,776 frames, 56.502857 s, L = R bit-identical (dual mono); the decoded WAV is `source.wav` in `tmp/workflows/music-try-1227/`
- **Accompaniment placement** - ACE-Step 1.5 in its own repository virtual environment (`vendor/ACE-Step-1.5/.venv`, 7.6 GB) on the RTX PRO 5000 72 GB, nvidia-smi index 2, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`, one process at a time; a 48 kHz stereo copy `flute48k.wav` is the model input
- **Enhancement placement** - the trial on the RTX PRO 5000 72 GB, analysis CPU-only with `.venv-audio`; all full-length outputs decoded to mono float64 at 44.1 kHz for metrics
- **Symbolic placement** - CPU only (no GPU), `.venv-audio` Python 3.12.13 with numpy 1.26.4, scipy 1.17.1, librosa 0.11.0, soundfile 0.14.0, tinysoundfont 0.3.7 and `MuseScore_General.sf3`
- **Execution vehicle** - the public recipe [`docs/recipes/models/ace-step-15.md`](../recipes/models/ace-step-15.md) carries the runnable ACE-Step call; the trial reports carry the run scripts, commands and metric definitions
- **Sanitisation** - only model and method facts are recorded; the recording's file name and tag are not repeated here

## E01 - music-track

### E01-H1 enhancement-model-trial

- **Hypothesis** - a music enhancement model can remove the 118 Hz low-frequency thump at 53.15 s and the phrase hand-off dip at 53.084-53.364 s in the 56.5 s solo flute recording while leaving the rest of the track intact
- **Lever** - model or DSP repair - NVIDIA A2SB short-gap inpainting, Cathar 0.8.0 `inpaint`, `declick` and `denoise`, Audio-Omni Remove, Overtone, Mel-Band RoFormer Denoise (aufr33) and anvuew dereverb, against a deterministic 160 Hz high-pass DSP control and the unedited source
- **Mechanism** - the anomaly is a damped 118 Hz burst (onset about 53.133 s, peak 53.154-53.168 s, about 130 ms long, 100-140 Hz envelope peak -43.2 dBFS) exposed at the bottom of a 279 ms phrase hand-off dip from the outgoing D4 phrase to the incoming C major chord; a local repair must attenuate the low-frequency burst without altering the hand-off music or the rest of the track, and A2SB is purpose-built for short-gap inpainting
- **Prediction** - a local inpainting model removes the thump inside the mask and leaves the rest of the track unchanged, but replaces the hand-off content inside the mask; global enhancement passes may shift level or timbre without targeting the local transient
- **Acceptance bar** - source bar: remove the thump without degrading the rest of the track; no pre-registered numeric bar; the trial reports thump-band peak reduction, source fidelity outside the edit region and local music-band change
- **Experiment** - setup: source.wav 44.1 kHz stereo float32 dual mono, 2,491,776 frames; anomaly window W 53.08-53.37 s; 4th-order zero-phase Butterworth bands; no listening test<br>models: A2SB inpaint (`ckpt/A2SB_onesplit_0.0_1.0_release.ckpt`, `A2SB_twosplit_0.0_0.5_release.ckpt`, `A2SB_twosplit_0.5_1.0_release.ckpt`), mask 53.092-53.301 s; Cathar 0.8.0 `inpaint`, `declick`, `denoise`; Audio-Omni Remove (10 s excerpt); Overtone; Mel-Band RoFormer Denoise; anvuew dereverb; DSP control 4th-order 160 Hz high-pass over 53.12-53.27 s with 10 ms raised-cosine edges; SonicMaster blocked (gated `stabilityai/stable-audio-open-1.0` VAE, HTTP 403); Matchering not run (needs a clean reference recording and cannot repair a local transient)<br>harness: full-length outputs aligned by cross-correlation on source 5-15 s (all lag 0; Overtone trimmed 1 sample); Audio-Omni 10 s excerpt aligned at lag +8,077 samples (+0.1832 s); metrics in `work/verify/`<br>baseline: unedited source row<br>source: `03-music-accompaniment-survey-2026-12-28.md`, `04-music-enhancement-flute-trial-2026-12-28.md`, `01-audio-enhancement-survey-2026-12-27.md`
- **Licence** - A2SB weights and code are NVIDIA OneWay NonCommercial; Audio-Omni weights CC-BY-NC-4.0; Overtone Apache-2.0 code and weights; Mel-Band RoFormer Denoise checkpoint licence not stated; anvuew dereverb GPL-3.0; Cathar MIT OR Apache-2.0; Matchering GPL-3.0
- **Result** - [M] A2SB inpaint removed the thump: 110-125 Hz peak -19.3 dB, 100-140 Hz peak -11.2 dB (the remaining peak is the incoming chord bass near 53.32 s); equal to the source outside the 53.092-53.301 s mask (r 1.0000, residual 0.00010 of source RMS, octave bands within 0.20 dB, no >8 kHz transient); peak 0.6097; mono output; inside the mask it continues the outgoing D4 phrase (about 294 Hz) and delays the incoming C5 (523 Hz) swell (correlation in W 0.777). [M] DSP 160 Hz high-pass control: 110-125 Hz peak -19.6 dB, 100-140 Hz peak -11.11 dB; bit-identical to the source outside 53.12-53.27 s; 250-800 Hz music inside the window -0.02 dB; deepens the 100 ms dip floor by 1.42 dB and attenuates all content below 160 Hz in the window. [M] Cathar inpaint lowered the 100-140 Hz peak by 15.04 dB but destroyed the hand-off: constant-slope low-frequency ramp over 53.084-53.364 s (+0.018 to -0.043), 250-800 Hz music down 9.9 dB, source correlation 0.112 in W; not acceptable. [M] Cathar denoise added +3.5 dB gain on most octave bands (+2.8 to +3.5 dB) and amplified the thump by +3.5 dB (100-140 Hz peak 0.01031; peak sample 0.610 to 0.914). [M] Audio-Omni failed: the aligned excerpt is near-silent in the window after it destroyed the last 3-4 s; on the raw excerpt time axis it placed a full-scale transient at 53.123 s with a 100-140 Hz peak of 0.204 (+29.4 dB against the source thump) and added +22.4 dB max >8 kHz. [M] Overtone, Mel-Band RoFormer Denoise, anvuew dereverb and Cathar declick did not change the thump (all within 0.04-0.07 dB of the source 110-125 Hz peak); Overtone changed high-frequency detail locally (>8 kHz 10 ms RMS +17.6 dB at 43.21 s). [M] No listening test.
- **Verdict** - Kept A2SB for music local-artefact repair - 110-125 Hz thump peak -19.3 dB, 100-140 Hz peak -11.2 dB, equal to the source outside the 53.092-53.301 s mask, with a synthetic hand-off, mono output and a non-commercial licence - and the enhancement route did not fix the phrase hand-off dip
- **Log**
  - log: 2026-12-28 @cc - registered
  - log: 2026-12-28 @cc - result recorded
  - log: 2026-12-28 @cc - verdict recorded: Kept

### E01-H2 acestep-accompaniment

- **Hypothesis** - ACE-Step 1.5 `acestep-v15-base` with the text-prompted `lego` and `complete` tasks, given a 48 kHz stereo copy of the flute and music metadata, returns an in-key soft accompaniment stem under the solo flute that matches the tune's key and tuning and can be mixed under the untouched recording
- **Lever** - model and task - ACE-Music ACE-Step 1.5, commit `2e59c9d00d62c86ddb3d3b779203a20663f001f7`, checkpoint `acestep-v15-base` (2B DiT), tasks `lego` and `complete`, on the RTX PRO 5000 72 GB at nvidia-smi index 2, against no measured neural baseline; the symbolic route is the measured alternative
- **Mechanism** - `lego` adds new tracks to existing tracks and `complete` adds mixed accompaniment to a single track; both take `src_audio` and are direct-conditioning tasks that skip the 1.7B LM; caption, instruction, `bpm`, `keyscale`, `timesignature` and `duration` guide the generation while the source audio conditions the output; the model returns a new accompaniment stem at the source length
- **Prediction** - an in-key accompaniment stem with some harmonic correspondence to the flute; no guarantee of beat or phrase lock because the metadata is guidance
- **Acceptance bar** - no pre-registered numeric bar in the source; the trial records generation time, stem isolation, key match, tuning offset and onset alignment
- **Experiment** - setup: repo clone HEAD `2e59c9d00d62c86ddb3d3b779203a20663f001f7`, uv 0.14.0, CPython 3.12.13, torch 2.10.0+cu128, transformers 4.57.6, diffusers 0.37.1, soundfile 0.13.1, scipy 1.17.0, numpy 2.3.5; card 2 RTX PRO 5000 72 GB; runs serial<br>models: ACE-Music/Ace-Step1.5 and ACE-Music/acestep-v15-base; 6.2 GB loaded (base DiT 4.79 GB, Qwen3-Embedding-0.6B 1.19 GB, VAE 0.34 GB); `acestep-v15-turbo` and `acestep-5Hz-lm-1.7B` not downloaded via a one-line patch of `check_main_model_exists`<br>harness: `GenerationParams(task_type=task, src_audio=flute48k.wav, instruction=..., caption="soft ambient pads, warm strings, gentle piano, no drums, quiet gentle background accompaniment", lyrics="[Instrumental]", bpm=100, keyscale="C Major", timesignature="4/4", duration=56.5, repainting_start=0.0, repainting_end=-1, inference_steps=50, guidance_scale=7.0, seed=42, thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False)`; `GenerationConfig(batch_size=1, seeds=[42], use_random_seed=False, audio_format="wav32")`; instructions `Generate the strings track based on the audio context:` (lego) and `Complete the input track with strings and gentle piano:` (complete)<br>baseline: none measured for a neural model; symbolic harmonize-and-render is the measured alternative in E01-H3<br>source: `03-music-accompaniment-survey-2026-12-28.md`, `05-music-accompaniment-flute-trial-2026-12-28.md`, `docs/recipes/models/ace-step-15.md`
- **Licence** - MIT, code and weights; the model card warns of possible unintentional stylistic similarity or copyright issues
- **Result** - [M] Generation: `lego` 9.9 s init + 19.7 s generation; `complete` 5.2 s init + 23.9 s generation; both succeeded first try. [M] Outputs: 48 kHz stereo float32 WAV, 2,711,040 frames, 56.480000 s (22.857 ms shorter than the flute), peak 0.8913, RMS 0.09650 (`lego`) and 0.05947 (`complete`), 0 clips. [M] Stem isolation: no flute in either stem, correlation 0.0030 and 0.0010 over 0.5-50 s, 0 of 96 two-second windows above 0.5; the tutorial does not state that `lego` or `complete` return only the new stem. [M] Key and tuning over 0.5-50 s: C major Krumhansl r 0.9264 (`lego`) and 0.8076 (`complete`), pitch-class cosine 0.945 and 0.925, frame-wise chroma cosine 0.354 and 0.383; tuning -5 to -3 and -4 to -2 cents against the flute's +20/+21 cents. [M] Character: `lego` 25.7% of energy in 80-160 Hz; `complete` 41.4% in 80-160 Hz and 15.4% below 80 Hz; bass-heavy pads. [M] Alignment: no beat or phrase lock; nearest-onset match near chance (17.3% / 32.7% within 50 / 100 ms for `lego`; 16.7% / 25.0% for `complete`); onset-strength cross-correlation at most |r| 0.077; 0.25 s envelope correlation -0.256 and -0.248. [M] Mix `acestep_mix.wav`: `lego` resampled to 44.1 kHz, padded 1,008 frames, pitched +19 cents, at -16.00 dB stereo relative RMS under the untouched flute; 2,491,776 frames, peak 0.6371, 0 clips; mono fold-down -18.99 dB. [M] No listening test. [P] No numeric benchmark scores on the README or Hugging Face card.
- **Verdict** - Kept as the music accompaniment model on this rig - `acestep-v15-base` `lego` returned an isolated in-key 48 kHz stereo stem in 19.7 s generation for a 56.5 s flute backing (C major Krumhansl r 0.9264, pitch-class cosine 0.945, tuning -5 to -3 cents against +20/+21), with no beat or phrase lock and a bass-heavy pad character
- **Log**
  - log: 2026-12-28 @cc - registered
  - log: 2026-12-28 @cc - result recorded
  - log: 2026-12-28 @cc - verdict recorded: Kept

### E01-H3 symbolic-harmonize-render

- **Hypothesis** - a CPU-only rule-based pipeline that transcribes the flute, detects key and tuning, writes one chord per bar and renders the chords with a soft soundfont produces an in-tune backing whose chord changes sit on melody note onsets
- **Lever** - method, not a neural model - rule-based dynamic-programming harmonizer over 23 one-bar slots with 49 voiced diatonic states, rendered with `tinysoundfont` 0.3.7 and `MuseScore_General.sf3` (Warm Pad GM 89, Slow Strings GM 49); AccoMontage2 was cloned but its texture checkpoints (`model_master_final.pt`, `edge_weights_0714.npz`) were unavailable
- **Mechanism** - `librosa.pyin` transcribes 41 cleaned melody notes (C4-F5); the detected key is C major, tuning +20.0 cents, tempo 114.844 bpm; the harmonizer maximizes melody chord-tone duration minus a voice-leading penalty and fixes the final chord to C major; rendering at the flute's tuning and mixing at -16.00 dB under the untouched flute gives in-tune harmony by construction, and chord boundaries follow melody note onsets
- **Prediction** - in-tune harmony and chord-level alignment to the melody; the pad has no beat, so no beat-level alignment with a rubato performance
- **Acceptance bar** - no pre-registered numeric bar in the source; the trial records chord-tone coverage, chord-event onset alignment, chroma agreement and mix integrity
- **Experiment** - setup: CPU only, Python 3.12.13, numpy 1.26.4, scipy 1.17.1, librosa 0.11.0, soundfile 0.14.0, tinysoundfont 0.3.7, `MuseScore_General.sf3` (39,900,972 bytes), mido 1.3.3, pretty-midi 0.2.11.post0<br>pipeline: `librosa.pyin` (fmin C3 130.81 Hz, fmax C7 2093.0 Hz, frame_length 2048, hop_length 256) to melody notes; quantization to 16th notes on the 114.844 bpm beat grid; 23-bar rule-based harmonizer (exact dynamic programming, 49 states); 11 merged chord segments rendered at +21 cents with a 70 Hz high-pass, 3.6 kHz low-pass, 1.2 s convolution reverb and fade-out; backing at -16.00 dB stereo RMS under the untouched flute<br>baseline: none measured for a neural model; ACE-Step 1.5 is the model route in E01-H2<br>source: `03-music-accompaniment-survey-2026-12-28.md`, `05-music-accompaniment-flute-trial-2026-12-28.md`, `01-symbolic.md` in the accompaniment trial
- **Licence** - the Python components carry their own open licences; `MuseScore_General.sf3` has embedded metadata stating MIT (authors Frank Wen, Michael Cowgill and S. Christian Collins), the licence file itself was not downloaded; AccoMontage2 is MIT
- **Result** - [M] Detected C major (flute whole-tune Krumhansl r 0.8670), tuning +20.0 cents, tempo 114.844 bpm (103 beats, inter-beat CV 0.107), 41 cleaned melody notes. [M] Rule-based 23-bar progression: C | C | C | C | G | G | C | C | F | F | C | C | F | F | C | C | Dm | Dm | C | C | C | Dm | C; 94.60% melody chord-tone coverage (46.811 of 49.482 s). [M] Backing rendered with MuseScore_General Warm Pad and Slow Strings via `tinysoundfont`, mixed at -16.00 dB under the untouched flute; 2,491,776 frames, 44.1 kHz stereo float32, peak 0.0845 (backing) and 0.6505 (mix), 0 clips; mix minus flute equals the scaled backing within 2.98e-8. [M] Key C major r 0.9626; chroma profile with flute r 0.9088 and cosine 0.9672; frame-wise cosine mean 0.520; tuning +20.0 cents. [M] Alignment: all 11 chord events start on melody note onsets within 1 ms; chroma switch crossing mean +0.031 s; onset envelope correlation -0.212; `beat_track` returns 0 beats. [M] No listening test.
- **Verdict** - Kept as a measured alternative only - rule-based and not a music model; AccoMontage2's texture checkpoints were unavailable; in-tune chord-level alignment (94.60% chord-tone coverage, 11 chord events on melody onsets within 1 ms) with a 0.9088 chroma profile correlation
- **Log**
  - log: 2026-12-28 @cc - registered
  - log: 2026-12-28 @cc - result recorded
  - log: 2026-12-28 @cc - verdict recorded: Kept

## Measured alternatives

Models and tools measured in the same trials and not promoted. None carries its own hypothesis; the facts are recorded so each promotion decision is auditable.

| Model | Job | Measured | Why not promoted | Evidence |
|---|---|---|---|---|
| DSP 160 Hz high-pass control | Music artefact repair | 110-125 Hz peak -19.6 dB, 100-140 Hz peak -11.11 dB; bit-identical outside 53.12-53.27 s; 250-800 Hz in window -0.02 dB; dip floor -1.42 dB; processed stereo 44.1 kHz float32 | Deterministic, not a model; attenuates all content below 160 Hz in the window; a narrower 117.8 Hz notch is the suggested refinement | [M] 2026-12-28, 04 |
| Cathar 0.8.0 `inpaint` | Music artefact repair | 100-140 Hz peak -15.04 dB; constant-slope low-frequency ramp over 53.084-53.364 s; 250-800 Hz down 9.9 dB; correlation 0.112 in W | Destroys the hand-off music | [M] 2026-12-28, 04 |
| Cathar 0.8.0 `denoise` | Music artefact repair | +3.5 dB gain across all octave bands (+2.8 to +3.5 dB); thump amplified +3.5 dB; peak 0.9138 | Global gain, does not fix the anomaly | [M] 2026-12-28, 04 |
| Audio-Omni Remove | Music artefact repair | 10 s excerpt; aligned lag +0.1832 s, r 0.3804; window near-silent; raw excerpt transient at 53.123 s with 100-140 Hz peak 0.204 (+29.4 dB) and >8 kHz +22.4 dB | Failed edit; destroyed the last 3-4 s | [M] 2026-12-28, 04 |
| Overtone | Music artefact repair | 110-125 Hz peak -0.07 dB; >8 kHz 10 ms RMS +17.6 dB at 43.21 s; residual 1.15% of source RMS | No thump change; shifts high-frequency detail | [M] 2026-12-28, 04 |
| Mel-Band RoFormer Denoise | Music artefact repair | 110-125 Hz peak 0.00 dB; 31 Hz band -1.1 dB; residual 0.097% | No effect on the thump | [M] 2026-12-28, 04 |
| anvuew dereverb | Music artefact repair | 110-125 Hz peak 0.00 dB; 31 Hz band -0.36 dB; residual 0.138% | No effect on the thump | [M] 2026-12-28, 04 |
| Cathar 0.8.0 `declick` | Music artefact repair | 110-125 Hz peak 0.00 dB; 31 Hz band +1.3 dB; residual 0.095% | No effect on the thump | [M] 2026-12-28, 04 |
| SonicMaster | Music artefact repair | Blocked: required VAE `stabilityai/stable-audio-open-1.0` gated, download HTTP 403 | Blocked before any run | [M] 2026-12-28, 04 |
| Matchering | Music artefact repair | Not run: reference-based tonal and loudness matcher; no clean reference recording; cannot inpaint a local transient | Unsuitable for a local transient; needs a clean reference | [D] 2026-12-28, 04 |
| ACE-Step 1.5 `complete` | Music accompaniment | 23.9 s generation + 5.2 s init; C major Krumhansl r 0.8076, pitch-class cosine 0.925, frame-wise 0.383; 41.4% energy 80-160 Hz and 15.4% below 80 Hz; tuning -4 to -2 cents; peak 0.8913, RMS 0.05947 | Lower key match than `lego` and more sub-bass; raw stem not mixed | [M] 2026-12-28, 05 |

## Lessons learned

- No open-weight model read publishes or claims exact note-locked accompaniment of a solo flute; measure key, tuning and onset alignment before mixing any generated backing
- ACE-Step `lego` and `complete` return only the new accompaniment stem, which the tutorial does not state; check for the source presence before mixing
- The caption and metadata of ACE-Step are guidance rather than a lock: the stems share C major but sit -2 to -5 cents while the flute is at +20 to +21 cents, and they do not lock to the flute's beat or phrases
- The LM and turbo DiT are unnecessary for `lego` and `complete`, so only 6.2 GB of weights need downloading against 14.88 GB for the full official download
- A local repair is judged on the whole track, not only the edited window: A2SB removes the thump and leaves the rest of the track unchanged, but the hand-off inside the mask is synthetic
- The deterministic DSP high-pass removes the thump about as well as the model in-band and is bit-identical outside its window; it is the reference to beat
- Global enhancement models (denoise, declick, dereverb, codec repair) do not repair a local 118 Hz transient: Cathar denoise added +3.5 dB gain across all bands and amplified the thump, Mel-Band RoFormer Denoise lowered 31 Hz by 1.1 dB, anvuew dereverb lowered 31 Hz by 0.36 dB, Cathar declick raised 31 Hz by 1.3 dB, and Overtone changed high-frequency detail locally (+17.6 dB >8 kHz at 43.21 s)
- A symbolic rule-based pipeline guarantees in-tune harmony and chord-level alignment on this rubato flute, where audio models offer only probabilistic key match
- The 53.15 s thump may be an intentional arrangement element; no listening test has confirmed that removing it is desirable

## Conclusions

- Music accompaniment is adopted as ACE-Step 1.5 `acestep-v15-base` with the `lego` task on the RTX PRO 5000 72 GB, E01-H2 Kept
- Music artefact repair is adopted as NVIDIA A2SB short-gap inpainting, E01-H1 Kept; the DSP 160 Hz high-pass control is the deterministic reference
- The symbolic harmonize-and-render route is kept as a measured alternative only, E01-H3 Kept; it is rule-based, not a music model
- The Promoted models table states the best model for each job; both jobs have a promoted model

## Next steps

- Run a listening test of `acestep_mix.wav`, `symbolic_mix.wav` and A2SB against the source in 52.8-54.2 s; all current evidence is numeric
- Measure ACE-Step VRAM peak, the other tasks (text2music, cover, repaint, extract), the XL 4B checkpoint, and other prompts and seeds
- Try the surveyed accompaniment models (Magenta RealTime 3, AnyAccomp, ACE Music V1 Flash) when an NVIDIA offline path is confirmed (Magenta RealTime 3's documented path is MLX)
- Retry SonicMaster if access to the gated `stabilityai/stable-audio-open-1.0` VAE becomes available
- Check whether the 53.15 s thump is an arrangement element before applying any repair, and consider the narrower 117.8 Hz notch over 53.12-53.27 s
- Agree the ACE-Step output handling: the 22.857 ms short stem needs padding, and any mix needs a tuning shift

## Sources

- Copied research reports under [`reports/research/music/`](../../reports/research/music/):
  - [`01-audio-enhancement-survey-2026-12-27.md`](../../reports/research/music/01-audio-enhancement-survey-2026-12-27.md) - general audio enhancement survey
  - [`02-music-enhancement-survey-2026-12-27.md`](../../reports/research/music/02-music-enhancement-survey-2026-12-27.md) - music enhancement survey
  - [`03-music-accompaniment-survey-2026-12-28.md`](../../reports/research/music/03-music-accompaniment-survey-2026-12-28.md) - music accompaniment survey and the symbolic route recommendation
  - [`04-music-enhancement-flute-trial-2026-12-28.md`](../../reports/research/music/04-music-enhancement-flute-trial-2026-12-28.md) - music enhancement trial results
  - [`05-music-accompaniment-flute-trial-2026-12-28.md`](../../reports/research/music/05-music-accompaniment-flute-trial-2026-12-28.md) - accompaniment trial verification
- Recipe [`docs/recipes/models/ace-step-15.md`](../recipes/models/ace-step-15.md), last changed 2026-12-28
- Trial working reports and scripts under `tmp/workflows/music-try-1227/` (diagnosis `00-diagnosis.md`, scripts `scripts/`) and `tmp/workflows/music-accompaniment-try-1228/` (run reports `01-symbolic.md`, `02-acestep.md`, scripts `scripts/run_acestep.py`, `scripts/make_mix.py`)
