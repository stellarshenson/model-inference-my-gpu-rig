# Accompaniment trial verification and listening package

Date: 2026-12-28. Working directory: `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-accompaniment-try-1228`. CPU only; run outputs were not modified. Verification scripts, figures and logs are under `work/verify/` (`verify.py`, `extra.py`, `figures.py`, `verification.json`, `extra.json`).

## Result summary

- Both routes produced a usable 44.1 kHz stereo float32 mix under the untouched flute at -16.00 dB stereo relative RMS, exact flute length and zero clipping: `symbolic_mix.wav` and `acestep_mix.wav`. ACE-Step also produced a second raw stem, `acestep_complete.wav`, with no mix.
- All output SHA-256 hashes match the run reports. `acestep_backing.wav` is byte-identical to `acestep_lego.wav`. The raw ACE-Step stems contain no flute (0.5-50 s Pearson r 0.0030 lego, 0.0010 complete; 0 of 96 two-second windows above 0.5).
- Both routes' backings detect C major and match the flute tuning: symbolic +20.0 cents, lego -3 to -5 cents raw and +16 to +17 cents in its mix, complete -2 to -4 cents raw. Pitch-class profiles over 0.5-50 s agree with the flute at r 0.839 / cosine 0.941 for symbolic and r 0.840 / cosine 0.945 for lego; complete is lower at r 0.778 / cosine 0.925. Frame-wise chroma cosine is higher for symbolic (mean 0.520) than lego (0.354) or complete (0.383).
- Alignment: the symbolic backing puts all 11 chord events on melody note onsets (within 1 ms) and 94.60% of melody duration on chord tones; its chroma switches cross the slot boundary at mean +0.031 s. Neither backing shows a measurable beat or phrase lock by onset analysis: onset-strength cross-correlation is at most |r| 0.077, nearest-onset match rates are near chance, and 0.25 s loudness envelope correlation is negative (-0.212 symbolic, -0.256 lego, -0.248 complete).
- The flute is dual mono (L = R bit-identical); both mixes gain stereo width only from the backing (side/mid 0.064 symbolic, 0.111 acestep). A mono fold-down reduces the backing relative to the flute from -16.00 dB stereo to -16.79 dB (symbolic) and -18.99 dB (acestep).
- Recommendation: listen to `symbolic_mix.wav` first and keep `acestep_mix.wav` as the generative alternative. No listening test has been done.

## What was produced per route

### Symbolic route (primary)

- Pipeline: flute transcription with `librosa.pyin`, 41 cleaned melody notes (C4-F5), MIDI quantization to 16th notes on a 114.844 bpm beat grid; rule-based harmonizer with exact dynamic programming over 23 one-bar slots and 49 voiced diatonic states (AccoMontage2 was cloned but its texture checkpoints were missing, so it was not used). The tune is structurally 4/4 (2+2+4+4+4+8 bars) but performed with rubato.
- Detected key C major (flute whole-tune Krumhansl-Schmuckler r 0.8670, runner-up G major 0.8100); tuning offset +20.0 cents (A4 about 445 Hz); tempo 114.844 bpm (`librosa.beat.beat_track`, 103 beats; inter-beat CV 0.107).
- Chord progression, 23 slots of one bar: C | C | C | C | G | G | C | C | F | F | C | C | F | F | C | C | Dm | Dm | C | C | C | Dm | C. By phrase: P1 C-C, P2 C-C, P3 G-G-C-C, P4 F-F-C-C, P5 F-F-C-C, P6 Dm-Dm-C-C-C-Dm-C.
- Renderer: `tinysoundfont` 0.3.7 with `MuseScore_General.sf3` (Warm Pad GM 89, Slow Strings GM 49), rendered at the flute tuning (+21 cents), 70 Hz high-pass, 3.6 kHz low-pass, stereo convolution reverb, fade-out.
- Files: `outputs/symbolic_backing.wav`, `outputs/symbolic_mix.wav`, `outputs/melody.mid`, `outputs/melody_events.json`. Mix = untouched `flute.wav` + backing at -16.00 dB stereo RMS; max |mix - flute - backing| = 2.98e-8 (float32 rounding), residual correlation with backing 1.0000.

### ACE-Step 1.5 route (runner-up)

- Pipeline: `ACE-Step 1.5` model `acestep-v15-base`, tasks `lego` and `complete` on a 48 kHz stereo copy of the flute, fixed seed 42, 50 inference steps, guidance scale 7.0, duration 56.5 s; both returned an isolated accompaniment stem with no flute. `lego` was used for the mix; `complete` is a spare raw stem with no mix.
- Metadata and prompt: key C Major, 4/4, bpm 100 (from phrase-length and note-duration analysis; flute tempo estimates vary from 100 to 199 bpm because the playing is rubato and there is no drum track). Caption: "soft ambient pads, warm strings, gentle piano, no drums, quiet gentle background accompaniment". Instructions: lego "Generate the strings track based on the audio context:"; complete "Complete the input track with strings and gentle piano:".
- Files: `outputs/acestep_lego.wav`, `outputs/acestep_backing.wav` (byte copy of lego), `outputs/acestep_complete.wav` (raw 48 kHz stereo stems), `outputs/acestep_mix.wav`.
- Mix construction: resample lego 48 kHz to 44.1 kHz (147/160), pad 1,008 zero frames (22.857 ms), pitch shift +19 cents, then scale by 0.277672 (-11.13 dB) to -16.00 dB stereo RMS under the untouched flute. Mix minus flute equals 0.277672 times `work/backing44_tuned.wav` (correlation 1.0000, max error 3.16e-8); corr(mix, flute) 0.9938.

## Duration, levels and clipping

Analysis decode: mono float64 at 44.1 kHz (48 kHz files resampled with `scipy.signal.resample_poly` 147/160). Level and clipping columns are measured on the stored stereo floats; mono-decode values are given where they differ.

| file | format | frames / duration | vs flute | peak (stereo; mono decode) | RMS rel flute (stereo; mono decode) | clips >=1 / >=0.95 | width side/mid |
|---|---|---|---|---|---|---|---|
| `flute.wav` | 44.1 kHz stereo float32, dual mono | 2,491,776 / 56.502857 s | reference | 0.6099 | 0.112583 (ref) | 0 / 0 | 0.000 |
| `symbolic_backing.wav` | 44.1 kHz stereo float32 | 2,491,776 / 56.502857 s | 0 frames | 0.0845; 0.0806 | -16.00 dB; -16.79 dB | 0 / 0 | 0.446 |
| `symbolic_mix.wav` | 44.1 kHz stereo float32 | 2,491,776 / 56.502857 s | 0 frames | 0.6505; 0.6316 | mix +0.11 dB; residual -16.00 dB; -16.79 dB mono | 0 / 0 | 0.064 |
| `acestep_lego.wav` = `acestep_backing.wav` | 48 kHz stereo float32 | 2,711,040 / 56.480000 s | -1,008 frames (22.857 ms), padded 1,008 zeros after resample | 0.8913; 0.7320 | -1.34 dB; -3.22 dB | 0 / 0 | 0.737 |
| `acestep_complete.wav` | 48 kHz stereo float32 | 2,711,040 / 56.480000 s | -1,008 frames (22.857 ms), padded 1,008 zeros after resample | 0.8913; 0.8164 | -5.54 dB; -6.83 dB | 0 / 0 | 0.588 |
| `acestep_mix.wav` | 44.1 kHz stereo float32 | 2,491,776 / 56.502857 s | 0 frames | 0.6371; 0.6167 | mix +0.11 dB; residual -16.00 dB; -18.99 dB mono | 0 / 0 | 0.111 |

No file is longer than the flute; only the raw ACE-Step stems are 22.857 ms shorter (1412 latent frames at 25 Hz), padded with zeros at the end for analysis and for the mix. Mix residuals are the mix minus the flute.

## Key compatibility, tuning and key detection (0.5-50 s)

Method: CQT chroma (hop 512, 36 bins per octave), each signal tuned by `librosa.estimate_tuning(n_fft=4096)`; comparison window 0.5-50 s; active frames where both flute and signal exceed 5% of their window maximum RMS (3,612 of 4,263 window frames for symbolic and lego; 3,037 for complete). Krumhansl-Schmuckler key from the active tuned mean profile. Frame-wise cosine is the mean per-frame cosine over active frames.

| signal | detected key (KS r; runner-up r; margin) | tuning offset | profile Pearson r | pitch-class cosine | frame-wise cosine mean (median) |
|---|---|---|---|---|---|
| flute reference | whole file C major 0.8670; 0.5-50 s G major 0.8104, E minor 0.8082, C major 0.7897 (near tie) | +20.0 cents (2048: +21.0; 8192: +20.0) | - | - | - |
| `symbolic_backing` / `symbolic_mix` residual | C major 0.9626; G major 0.6365; 0.3261 | +20.0 cents (2048: +20.0; 8192: +18.0) | 0.8386 | 0.9410 | 0.520 (0.505) |
| `acestep_lego` raw | C major 0.9264; A minor 0.6645; 0.2619 | -5.0 cents at 4096 (2048: -3.0; 8192: -4.0) | 0.8404 | 0.9450 | 0.354 (0.290) |
| `acestep_complete` raw | C major 0.8076; E minor 0.7383; 0.0693 | -3.0 cents at 4096 (2048: -2.0; 8192: -4.0) | 0.7783 | 0.9247 | 0.383 (0.273) |
| `acestep_mix` residual (tuned lego) | C major 0.9222; A minor 0.7415; 0.1807 | +17.0 cents at 4096 (2048: +16.0; 8192: +14.0) | 0.8348 | 0.9411 | 0.367 |

- The symbolic residual is identical to the symbolic backing (float32 rounding only). Mix key detection on the full mixes gives C major for both: `symbolic_mix` r 0.9053 (runner-up E minor 0.7507), `acestep_mix` r 0.8690 (runner-up G major 0.7902); both tunes read +20.0 cents like the flute.
- Flute key ambiguity: the 0.5-50 s window excludes the last sustained C4 note (53.2-56.3 s) and closing cadence, so the flute alone ranks G major and E minor narrowly above C major. Over the whole file the flute detects C major r 0.8670, matching the run report. All three backings detect C major over 0.5-50 s; complete has a small margin (0.069).
- Run-report replication: whole-file active tuned chroma for `symbolic_backing` vs flute reproduces r 0.9088, cosine 0.9672, frame-wise cosine mean 0.5362 / median 0.5325 exactly. With default tuning and all window frames, lego gives r 0.8091, frame-wise 0.3938 (report 0.806 / 0.394) and complete gives 0.7853 / 0.4365 (report 0.784 / 0.437).
- Raw stems contain no flute: 0.5-50 s Pearson r 0.0004 (symbolic backing), 0.0030 (lego), 0.0010 (complete); projection of the flute onto each stem explains at most 8.7e-6 of its energy; maximum absolute 2 s-window correlation 0.124, 0.150, 0.044; 0 of 96 windows above 0.5. The acestep mix residual has r -0.0041 against the flute.

## Onset and beat alignment

Method: `librosa.onset.onset_strength` and `onset_detect` (hop 512), 0.5-50 s; 76 flute onsets are detected. Nearest-onset distance is from each backing onset to the nearest flute onset; the random baseline for 76 flute onsets in 49.5 s is about 14% within 50 ms and 26% within 100 ms. Onset-strength cross-correlation is scanned over +/-0.5 s; autocorrelation peaks are listed as lag (r, bpm equivalent).

| backing | onsets detected | nearest offset median (mean) | within 50 / 100 ms | onset-strength xcorr zero-lag / best | onset autocorr top peaks | RMS envelope corr (0.25 s blocks) | interpretation |
|---|---|---|---|---|---|---|---|
| `symbolic_backing` | 432 (pad swell ripple, not percussive) | 197.4 ms (259.9) | 17.4% / 28.5% | 0.012 / 0.038 at -0.244 s | 0.906 s (0.089), 0.406 s (0.076), 1.300 s (0.066), 2.426 s (0.058) | -0.212 | no beat lock; onset detector gives no beat; `beat_track` returns 0 beats |
| `acestep_lego` | 104 | 185.8 ms (252.6) | 17.3% / 32.7% | -0.022 / 0.058 at -0.267 s | 1.196 s (0.189, 50.2 bpm), 2.403 s (0.146), 0.743 s (0.073), 1.649 s (0.071) | -0.256 | no onset or phrase lock; weak 1.2 s / 2.4 s pulse; `beat_track` 129.2 bpm (unstable) |
| `acestep_complete` | 96 | 191.6 ms (239.2) | 16.7% / 25.0% | -0.010 / 0.077 at +0.430 s | 2.392 s (0.269, 25.1 bpm), 0.639 s (0.078, 94.0 bpm), 1.753 s (0.066), 1.544 s (0.063) | -0.248 | no onset or phrase lock; weak 0.64 s / 2.39 s pulse; `beat_track` 94.0 bpm |
| `acestep_mix` residual | 79 | 185.8 ms (228.2) | 13.9% / 31.6% | -0.007 / 0.065 at -0.267 s | 1.196 s (0.191), 2.403 s (0.136), 0.743 s (0.066), 0.313 s (0.063) | -0.273 | same as lego after pitch shift |

- For reference, the flute onset autocorrelation peaks are 1.207 s (0.070, 49.7 bpm), 1.498 s (0.066, 40.1 bpm), 1.997 s (0.043), 2.368 s (0.042); `beat_track` on the flute returns 198.8 bpm with 173 beats, another sign of rubato and unstable tempo estimation.
- The symbolic backing's alignment is chord-level, not beat-level: 11 chord events (opening C plus 10 transitions) all start on melody note onsets within 1 ms (checked against `outputs/melody_events.json`); independent chroma switch crossing times relative to slot start average +0.031 s (median +0.035 s); chord-tone coverage recomputed from `melody_events.json` and `harmony.json` slots is 46.811 / 49.482 s = 94.60%.
- Symbolic's 432 dense detections make its flute-recall of 94.7% within 100 ms uninformative; nearest-onset distances and envelope correlation show no meaningful pulse alignment. The same holds for the ACE-Step stems, whose match rates sit near the chance baseline.

## Mix integrity and the 53.15 s thump

- `symbolic_mix.wav` contains the untouched flute plus `symbolic_backing.wav` exactly: max |mix - flute - backing| 2.98e-8; corr(mix, flute) 0.9897; residual peak 0.0845.
- `acestep_mix.wav` contains the untouched flute plus the scaled tuned lego stem: residual peak 0.1958; gain 0.277672 (-11.13 dB) on `work/backing44_tuned.wav`; max error 3.16e-8; corr(mix, flute) 0.9938.
- Low-frequency check (20-120 Hz bandpass, 52.8-53.6 s): the flute thump peaks at 53.154 s with amplitude 0.00485. `symbolic_mix` peaks at 53.154 s at 0.00474 and correlates with the flute low band at 0.8405, so the thump stays clear. `acestep_mix` peaks at 53.175 s at 0.01441 and correlates only 0.1608 with the flute low band: the added backing's sub-bass dominates this band and partly masks the thump, although the flute component in the mix is untouched (algebraically `mix - residual` equals the flute). Raw lego has 3.2% of its energy below 80 Hz and 25.7% in 80-160 Hz.

## Figures and observations

- `images/chroma_comparison.png`: mean chroma bars and smoothed frame-wise cosine for flute vs each backing. Symbolic bars track the flute on C, D, E, G; it adds F and reduces A, consistent with C/F chords. Its frame-wise cosine stays mostly between 0.35 and 0.85 with dips at harmonic switches. ACE-Step lego and complete both peak on C, D, E, G with lower D and A than the flute; their frame-wise cosine swings between about 0.1 and 0.95, visibly lower and less stable than symbolic.
- `images/waveform_start.png`: 0-6 s. Flute attacks at about 0.55-0.6 s after silence; both mixes visually track the flute envelope. The symbolic residual fades in from about 0.3 s to about 0.04-0.06 peak by 1.5 s (pad attack) and stays continuous. The acestep residual starts at 0 s with small amplitude, then rises sharply at about 0.35-0.5 s to 0.04-0.06, with some energy before the flute entry.
- `images/waveform_53s.png`: 51-56.5 s. The flute has a silence/dip at about 51.2 s, the thump at 53.15 s and a sustained final note decaying to 56.4 s; both mixes follow it closely. The symbolic residual is steady pad with a smooth fade-out; the acestep residual shows larger low-frequency swells around 51-52 s and 53-56 s, matching the low-band masking found numerically. Residual levels are -16.00 dB stereo; mono downmix is -16.79 dB (symbolic) and -18.99 dB (acestep).
- `images/spectrogram_mix_vs_flute.png`: symbolic_mix vs flute, 0-4000 Hz. The flute shows clean harmonic note stacks with dark gaps between phrases. `symbolic_mix` adds continuous low-frequency pad and string bands (strong below about 600 Hz, weaker harmonics to about 1.5 kHz) under the notes and through the rests; content above 2.5-3 kHz is essentially unchanged, as expected from a low-passed backing at -16 dB.

## Listening package

Final mixes, ready to play with `jupyterlab_audio`:

- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-accompaniment-try-1228/outputs/symbolic_mix.wav` (44.1 kHz stereo float32, 56.502857 s, peak 0.6505, 0 clips)
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-accompaniment-try-1228/outputs/acestep_mix.wav` (44.1 kHz stereo float32, 56.502857 s, peak 0.6371, 0 clips)

Readiness: `jupyterlab_audio status` reports the extension installed (1.0.73) and `jupyterlab_audio player status` reports `sink ready`. Both files are under the running Jupyter root `/home/lab/workspace`. Playback requires an open JupyterLab tab with sound on; no audio was played during verification. Example command (not run here): `jupyterlab_audio player play learning/projects/gpu-benchmark/tmp/workflows/music-accompaniment-try-1228/outputs/symbolic_mix.wav`.

Supporting listening files (also under the Jupyter root and ready format-wise, but not final mixtures):

- `outputs/symbolic_backing.wav` (44.1 kHz stereo, backing only)
- `outputs/acestep_lego.wav` and `outputs/acestep_backing.wav` (48 kHz stereo stem, backing only, no flute)
- `outputs/acestep_complete.wav` (48 kHz stereo stem, backing only, no flute; not mixed)
- `outputs/melody.mid`, `outputs/melody_events.json`

No new mix or normalized copy was created: both routes already had mixes and they were left unchanged. The run agents' mixes pass the level, length and clipping checks.

## Failures and caveats

- No listening test: nothing was played back; timbre, musicality, balance and the audibility of the thump or of wrong notes are unverified. All claims above are numeric or read from the figures.
- Generative risk: `acestep_lego` and `acestep_complete` are model-generated audio. The ACE-Step model card warns about possible unintentional stylistic similarity or copyright issues. The prompt and metadata are guidance, not a lock; generated texture may contain unintended harmony or artifacts. Disclose AI involvement and verify originality before sharing.
- Phrase and tempo fit: neither backing locks to the flute beat or phrases. The flute is rubato and tempo estimates span 100-199 bpm depending on method; symbolic aligns chord changes to melody onsets (mean +0.031 s) but its pad swell has no beat, and the ACE-Step stems have weak 100 bpm-like pulses that do not align with flute onsets (median nearest onset 186-197 ms, envelope correlation negative). Slight drift or harmonic clashes may be audible at phrase boundaries in either mix, most likely in the ACE-Step mix.
- Mono source: the flute is dual mono (L = R bit-identical). Both mixes are stereo only through the backing. In a mono fold-down the backing level drops from -16.00 dB to -16.79 dB (symbolic) and -18.99 dB (acestep) relative to the flute; listen in stereo. The raw ACE-Step stems are wide stereo (side/mid 0.74 lego, 0.59 complete).
- Low end: the ACE-Step backing has bass weight (3.2% of raw lego energy below 80 Hz, 25.7% in 80-160 Hz) and its 20-120 Hz band around 53 s is about three times the flute thump amplitude with only 0.16 correlation to the flute low band; it partly masks the thump. The symbolic backing is high-passed at 70 Hz and stays close to the flute low band (correlation 0.84).
- Licences: ACE-Step 1.5 code is MIT (repo `LICENSE`), and the downloaded model-card README files state `license: mit` and commercial-ready use; no non-commercial restriction was found in the local ACE-Step files. `MuseScore_General.sf3` has embedded metadata stating "Released under the MIT license. Please see MuseScore_General-License.md" with authors Frank Wen, Michael Cowgill and S. Christian Collins, but the licence file itself was not downloaded (the saved `work/soundfont/README.txt` is an HTML directory listing that shows `MuseScore_General_License.md` exists in the mirror parent directory). Verify that licence file and include attribution before redistributing symbolic-backing audio; third-party soundfont sample rights are not verified locally and could carry non-commercial terms.
- Symbolic pipeline deviation: AccoMontage2 was cloned but its texture checkpoint `model_master_final.pt` and `edge_weights_0714.npz` were absent from the repo and the linked Drive folder inside the timebox, so the rule-based harmonizer produced the backing.
- ACE-Step raw stem length: both stems are 56.480000 s (22.857 ms shorter than the flute); zero-padding at the end was applied for analysis and for `acestep_mix.wav`. The sample/latent splice also truncated the source length in the ACE-Step log. `acestep_complete.wav` was not mixed and has lower key-compatibility numbers and a small key margin (0.069).

## Recommendation

Listen to `symbolic_mix.wav` first. It matches the flute's key and tuning, keeps the strongest time-wise pitch-class consistency (frame-wise cosine 0.520 vs 0.354 lego and 0.383 complete), has 94.60% chord-tone coverage, places every chord change on a melody onset (mean +0.031 s), adds no sub-bass at the 53.15 s thump and holds its level better in a mono fold-down. Keep `acestep_mix.wav` as the alternative if a fuller, bassier ambient pad is preferred: its global pitch-class profile matches equally well (r 0.835, cosine 0.941) and it is in tune after the +19 cent shift, but it has no phrase or beat lock, anti-correlates in loudness with the flute, adds low-frequency masking around 53 s and drops to -18.99 dB in mono. Final choice needs a listening test of both mixes, especially at the phrase boundaries; `acestep_complete.wav` is not recommended as a primary option (not mixed, lower profile r 0.778, small key margin).

DONE
