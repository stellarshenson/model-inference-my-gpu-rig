# 02 - Trial results: music anomaly candidates (music-try-1227)

Date: 2026-12-28
Source: `source.wav` (lossless decode of `source.mp3`), 44.1 kHz stereo float32, 2,491,776 frames, 56.502857 s, L = R bit-identical (dual mono)
Work dir: `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227`
All analysis was CPU-only, mono float64 at 44.1 kHz, and metric-based. No listening test was done.

## Summary verdict

- Ran and produced 8 model/tool outputs: A2SB inpaint (`a2sb_inpaint.wav`, mono), Audio-Omni Remove (`audioomni_remove.wav`, 10 s excerpt), Overtone (`overtone.wav`), Mel-Band RoFormer Denoise (`melband_denoise.wav`), anvuew dereverb (`anvuew_dereverb.wav`), and Cathar 0.8.0 `declick`, `denoise` and `inpaint` (3 WAV files). A deterministic DSP control (`dsp_hp160_window.wav`) was created as a non-model reference.
- Only A2SB and the DSP control substantially removed the 118 Hz thump while leaving the rest of the track intact: both lowered the 100-140 Hz envelope peak in 53.10-53.32 s by 11.1-11.2 dB and the narrower 110-125 Hz thump peak by 19.3-19.6 dB; the remaining 100-140 Hz peak is the incoming chord bass near 53.32 s, not the thump. A2SB changes only inside its 53.092-53.301 s inpaint mask (outside: r = 1.0000, residual 0.00010 of source RMS, octave bands within 0.20 dB) but replaces the hand-off with a synthetic continuation of the outgoing D4 phrase and a delayed C5 swell; its output is mono.
- The DSP control is bit-identical to the source outside 53.12-53.27 s and removes the thump, but it also attenuates everything below 160 Hz inside that 150 ms window (including the low ~123 Hz chord bass) and makes the 100 ms dip floor 1.4 dB deeper.
- Cathar inpaint lowered the 100-140 Hz peak by 15.0 dB but damaged the hand-off: it replaced 53.084-53.364 s with a constant-slope low-frequency ramp from about +0.018 to -0.043 (zero crossing near 53.16 s), dropped 250-800 Hz music energy inside the window by 9.9 dB, and has correlation 0.112 with the source there. It is not acceptable.
- Audio-Omni failed. After alignment (lag +8,077 samples = +0.1832 s, normalized r = 0.380), its window at source 53.08-53.37 s is near-silent because the model destroyed the last 3-4 s of the excerpt (raw 7.0-10.96 s near-silent). On the raw excerpt time axis it placed a full-scale transient at 53.123 s with a 100-140 Hz peak of 0.204 (29.4 dB louder than the source thump), changed the first 3 s, and added loud high-frequency content (+22.4 dB maximum >8 kHz).
- No thump change: Overtone, Mel-Band denoise, anvuew dereverb and Cathar declick (all within 0.04-0.07 dB of source thump). Overtone changes high-frequency detail locally (fills phrase gaps; >8 kHz 10 ms RMS +17.6 dB at 43.21 s; residual 1.15% of source RMS).
- Global sound changes: Cathar denoise amplifies the whole track by +3.5 dB (all octave bands +2.8 to +3.5 dB; peak 0.610 to 0.914) and amplifies the thump by +3.5 dB; it does not fix the anomaly. Audio-Omni changes the track grossly (outside correlation 0.436, residual 0.928, octave bands -10.5 to +26.9 dB). Cathar inpaint changes only the anomaly window, but destroys its music. Mel-Band lowers the 31 Hz band by 1.1 dB and 63 Hz by 0.24 dB; anvuew lowers 31 Hz by 0.36 dB; Cathar declick raises 31 Hz by 1.3 dB.
- Blocked or not run: SonicMaster is blocked by the gated `stabilityai/stable-audio-open-1.0` VAE (download returned HTTP 403). Matchering was not run because it needs a clean reference recording of the same song and cannot repair a local transient.
- Recommendation: for a model-based repair, A2SB inpaint is the only candidate that removes the thump without altering the rest of the track, with the caveats above (synthetic hand-off, mono, non-commercial licence). If a deterministic edit is acceptable, the DSP control is the lowest-risk option and can be narrowed to a 117.8 Hz notch to spare the chord bass. Neither was listening-tested, and the thump may be an intentional arrangement element.

## Alignment and method

- All full-length outputs were decoded to mono float64 at 44.1 kHz. Overtone was native 48 kHz, 2,712,138 frames; `resample_poly(147/160)` gave 2,491,777 frames at 44.1 kHz and the last 1 sample was trimmed to 2,491,776. All other full outputs were native 44.1 kHz, 2,491,776 frames, with no trim or pad.
- Alignment used cross-correlation on source 5-15 s. Every full-length output has lag 0 samples (overtone normalized correlation 0.99994; all others 1.00000), so no delay compensation was needed except the overtone trim above.
- Audio-Omni: 44.1 kHz stereo int16, 483,328 frames (10.9598 s) from the last 10.0 s excerpt (source frames 2,050,776-2,491,775, source time 46.502857-56.502857 s). Cross-correlation against the excerpt gave lag +8,077 samples (+0.1832 s), normalized correlation 0.3804; aligned excerpt = `out[8077:449077]`, discarding 34,251 tail samples. The alignment is valid only for the first ~2.5 s (lag-adjusted per-second correlation 0.564 at 1-2 s, 0.356 at 2-3 s, <=0.02 after 3 s); without lag compensation the correlation is -0.007. Its fidelity region below is the intersection of 0.5-50 s and 54-56 s with the excerpt: 46.503-50 s and 54-56 s.
- DSP control construction (deterministic, no model): `scipy.signal.butter(4, 160, btype='highpass', fs=44100, output='sos')` applied zero-phase with `scipy.signal.sosfiltfilt` to a padded stereo excerpt of source.wav from 52.87 to 53.52 s (0.25 s = 11,025 samples of padding each side, samples 2,331,567-2,360,231). The filtered segment 53.12-53.27 s (samples 2,342,592-2,349,207, 6,615 samples = 150 ms) was crossfaded into the source with 10 ms (441-sample) raised-cosine fade-in at 53.120 s and fade-out at 53.270 s (weight 1 in the middle). Both channels were processed identically and written as float32 stereo 44.1 kHz WAV with `scipy.io.wavfile.write` (2,491,776 frames, 19,934,266 bytes). Outside 53.12-53.27 s the output is bit-identical to the source (max abs difference 0.0); inside the window the maximum abs difference is 0.00747 and residual RMS is 0.00245.
- Anomaly metrics: window W = 53.08-53.37 s; flanks 52.58-53.08 s and 53.37-53.87 s. Band signals use 4th-order zero-phase Butterworth filters; envelopes are `abs(hilbert(band))`. dB excess = window level minus the RMS-equivalent average of the two flank levels (average power for RMS; average squared peak for envelope peak). A negative excess means the window is below its flanks. The 110-125 Hz peak over 53.12-53.25 s is reported to separate the 118 Hz thump from the incoming ~123 Hz chord bass; A2SB and the DSP control leave the chord bass, so their 100-140 Hz peak moves to about 53.32 s. Dip level is the minimum 100 ms sliding RMS with the window center in 53.05-53.40 s.
- Fidelity metrics use the region F = 0.5-50 s and 54-56 s (Audio-Omni: F intersected with the excerpt). Residual is the RMS of output minus source divided by source RMS on F. Octave bands are centered at 31, 63, 125, 250, 500, 1000, 2000, 4000, 8000 and 16000 Hz, with edges center/sqrt(2) to center*sqrt(2) (top clamped at Nyquist), computed from Welch PSDs on F. Peak sample is the global maximum absolute sample. The HF transient metric is the maximum 10 ms sliding RMS above 8 kHz (4th-order zero-phase Butterworth high-pass) on F, compared with the same metric on the source (-54.97 dBFS at 48.02 s), plus the local excess over source at the same time.

## Per-model anomaly, fidelity and output table

Values: amplitude/RMS in dBFS; changes and excess in dB relative to source; linear peak for the 100-140 Hz thump envelope. Source row is the baseline. `outputs/` paths are relative to `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/`.

| candidate | 80-160 RMS dBFS (excess; delta) | 80-160 env peak dBFS (excess; delta) | 100-140 thump peak dBFS (linear; delta) | 110-125 peak dBFS (delta) | 100 ms min RMS dBFS (delta) | fidelity r; resid/src | mean octave delta dB [min,max] | peak sample | HF >8 kHz max dBFS (delta; local excess @t) | output |
|---|---|---|---|---|---|---|---|---|---|---|
| source | -53.95 (+6.20; 0.00) | -42.28 (+8.68; 0.00) | -43.24 (0.00689; 0.00) | -46.4 (0.00) | -44.28 (0.00) | 1.00000; 0.00000 | 0.00 [0.00, 0.00] | 0.6099 | -54.97 (0.00; 0.00) | `source.wav` (input) |
| DSP control (reference) | -63.46 (-3.31; -9.51) | -54.01 (-3.05; -11.73) | -54.35 (0.00192; -11.11) | -66.0 (-19.61) | -45.70 (-1.42) | 1.00000; 0.00000 | 0.00 [0.00, 0.00] | 0.6099 | -54.97 (0.00; 0.00) | `outputs/dsp_hp160_window.wav` |
| A2SB inpaint | -63.93 (-3.78; -9.98) | -54.04 (-3.08; -11.76) | -54.41 (0.00190; -11.17) | -65.7 (-19.27) | -44.04 (+0.24) | 1.00000; 0.00010 | -0.02 [-0.20, 0.00] | 0.6097 | -54.97 (+0.00; +0.00 @11.71) | `outputs/a2sb_inpaint.wav` |
| Cathar inpaint | -55.22 (+4.54; -1.27) | -38.40 (+6.48; +3.88) | -58.28 (0.00122; -15.04) | -64.7 (-18.32) | -44.04 (+0.24) | 1.00000; 0.00000 | 0.00 [0.00, 0.00] | 0.6099 | -54.97 (0.00; +0.00 @47.71) | `outputs/cathar_inpaint.wav` |
| Cathar declick | -53.95 (+6.20; 0.00) | -42.28 (+8.68; 0.00) | -43.24 (0.00689; 0.00) | -46.4 (0.00) | -44.28 (0.00) | 1.00000; 0.00095 | +0.13 [0.00, +1.30] | 0.6099 | -54.97 (0.00; +0.05 @29.60) | `outputs/cathar_declick.wav` |
| Cathar denoise | -50.45 (+6.22; +3.50) | -38.77 (+8.70; +3.51) | -39.73 (0.01031; +3.51) | -42.9 (+3.51) | -40.78 (+3.50) | 1.00000; 0.49921 | +3.42 [+2.83, +3.52] | 0.9138 | -51.46 (+3.51; +3.51 @48.02) | `outputs/cathar_denoise.wav` |
| Mel-Band denoise | -53.96 (+6.20; -0.01) | -42.28 (+8.69; -0.01) | -43.25 (0.00688; -0.01) | -46.4 (0.00) | -44.28 (0.00) | 1.00000; 0.00097 | -0.14 [-1.08, +0.01] | 0.6096 | -54.97 (+0.00; +0.02 @46.59) | `outputs/melband_denoise.wav` |
| anvuew dereverb | -53.96 (+6.21; -0.01) | -42.29 (+8.67; -0.01) | -43.25 (0.00688; -0.01) | -46.4 (0.00) | -44.28 (0.00) | 1.00000; 0.00138 | -0.04 [-0.36, 0.00] | 0.6084 | -54.97 (+0.00; +0.00 @48.01) | `outputs/anvuew_dereverb.wav` |
| Overtone | -54.02 (+6.25; -0.07) | -42.31 (+8.83; -0.04) | -43.28 (0.00685; -0.04) | -46.5 (-0.07) | -44.40 (-0.12) | 0.99994; 0.01148 | +0.05 [-0.09, +0.78] | 0.6258 | -54.79 (+0.18; +17.60 @43.21) | `outputs/overtone.wav` |
| Audio-Omni aligned (lag +0.1832 s) | -69.48 (-40.39; -15.53) | -60.19 (-50.19; -17.91) | -66.12 (0.00049; -22.88) | -58.0 (-11.58) | -68.40 (-24.12) | 0.43632; 0.92846 | +6.82 [-10.53, +26.93] | 0.9998 | -32.53 (+22.43; +67.66 @46.84) | `outputs/audioomni_remove.wav` |

Notes on the table:
- Source 80-160 Hz flanks: before -70.72 dBFS, after -57.34 dBFS; source 80-160 Hz envelope peak -42.28 dBFS at 53.155 s; source thump peak -43.24 dBFS at 53.1655 s; source 100 ms dip minimum -44.28 dBFS at 53.1575 s.
- A2SB and DSP control 100-140 Hz peak times moved to 53.3195 s and 53.3185 s (residual chord bass); their thump at 53.12-53.25 s is removed by about 19 dB (110-125 Hz peak 0.00052 and 0.00050, down from 0.00478).
- Cathar inpaint 100-140 Hz peak is at 53.100 s (start edge of its interpolated span), not at the original thump.
- Audio-Omni aligned values are a consequence of its near-silent aligned window and failed edit; its flanks are contaminated by its own earlier transient and silent tail, so the excess values are not a meaningful thump removal measure. On the raw excerpt time axis (no lag), its 100-140 Hz peak is -13.82 dBFS (linear 0.20359, +29.42 dB vs source) at source time 53.129 s, 80-160 Hz envelope peak is -6.99 dBFS, 100 ms dip minimum is -68.13 dBFS (silent tail), fidelity r = -0.0072, residual/src = 1.213, octave bands -10.04 to +26.96 dB, and HF >8 kHz max is -32.53 dBFS (+22.43 dB).

## Local changes inside the anomaly window

Correlation and residual are computed on 53.08-53.37 s against source; 250-800 Hz is the music band inside the window. Max first-difference step compares with source 0.0046 at 53.349 s; values near it mean no click.

| candidate | window RMS dBFS (src -35.6) | 250-800 Hz RMS dBFS (src -36.6) | corr in W | residual/src in W | max step in W |
|---|---|---|---|---|---|
| DSP control (reference) | -35.6 | -36.6 | 0.994 | 0.106 | 0.0046 @53.349 |
| A2SB inpaint | -35.3 | -36.1 | 0.777 | 0.680 | 0.0046 @53.349 |
| Cathar inpaint | -33.1 | -46.5 | 0.112 | 1.584 | 0.0042 @53.080 |
| Cathar declick | -35.6 | -36.6 | 1.000 | 0.000 | 0.0046 @53.349 |
| Cathar denoise | -32.1 | -33.0 | 1.000 | 0.499 | 0.0068 @53.349 |
| Mel-Band denoise | -35.6 | -36.6 | 1.000 | 0.002 | 0.0046 @53.349 |
| anvuew dereverb | -35.6 | -36.6 | 1.000 | 0.002 | 0.0046 @53.349 |
| Overtone | -35.7 | -36.6 | 1.000 | 0.014 | 0.0046 @53.349 |
| Audio-Omni aligned | -67.4 | -85.6 | 0.003 | 1.000 | 0.0004 @53.126 |

- A2SB inside its mask (53.092-53.301 s) changes the hand-off content: it continues the outgoing D4 phrase (~294 Hz) and delays the incoming C5 (523 Hz) swell; correlation with source inside W is 0.777 and the source's 100 ms RMS levels in 53.1-53.2 s and 53.2-53.3 s shift by +7.4 dB and -5.5 dB (run-a2sb.md).
- Cathar inpaint filled 53.084-53.364 s with an interpolated constant-slope low-frequency ramp from about +0.018 at 53.084 s to -0.043 at 53.364 s (mean about -0.013 over W; zero crossing near 53.16 s), 250-800 Hz music down 9.9 dB, source correlation 0.112, and 80-160 Hz envelope peak increased to -38.40 dBFS at 53.364 s. It does not introduce a high-frequency click (HF max unchanged; in-window HF max -88.4 dBFS), but it destroys the musical hand-off and adds a low-frequency bump.
- DSP control leaves 250-800 Hz in the edited 53.12-53.27 s interval unchanged (-40.43 to -40.45 dBFS, -0.02 dB) and removes 80-160 Hz content there; local edit-window RMS falls from 0.01071 to 0.01032 (-0.3 dB overall).
- Audio-Omni aligned window is near-silent (-67.4 dBFS; 250-800 Hz -85.6 dBFS); the full-scale sample is at aligned 52.946 s (raw 6.626 s, source 53.129 s), the same raw transient described above.

## Per-octave band energy change (dB, outside anomaly)

F = 0.5-50 s and 54-56 s; Audio-Omni uses F intersected with its excerpt (46.503-50 s and 54-56 s).

| candidate | 31 | 63 | 125 | 250 | 500 | 1k | 2k | 4k | 8k | 16k |
|---|---|---|---|---|---|---|---|---|---|---|
| DSP control | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| A2SB inpaint | -0.2 | -0.0 | -0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.0 |
| Cathar inpaint | -0.0 | -0.0 | -0.0 | 0.0 | 0.0 | -0.0 | 0.0 | -0.0 | -0.0 | 0.0 |
| Cathar declick | +1.3 | -0.0 | -0.0 | 0.0 | 0.0 | -0.0 | -0.0 | -0.0 | -0.0 | 0.0 |
| Cathar denoise | +2.8 | +3.3 | +3.5 | +3.5 | +3.5 | +3.5 | +3.5 | +3.5 | +3.5 | +3.5 |
| Mel-Band denoise | -1.1 | -0.2 | -0.0 | 0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | 0.0 |
| anvuew dereverb | -0.4 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |
| Overtone | -0.0 | -0.0 | -0.1 | 0.0 | 0.0 | -0.0 | -0.0 | -0.0 | 0.0 | +0.8 |
| Audio-Omni aligned | +20.8 | +26.9 | +14.5 | -10.5 | -3.8 | +0.1 | +0.3 | +7.3 | +13.9 | -1.3 |

## Figures and what they show

All figures are under `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/images/results/`; I viewed each with the Read tool.

- `waveform_zoom_52.8-54.2.png`: 3x3 grid, source and each full output overlaid, 52.8-54.2 s, orange band 53.08-53.37 s. Cathar inpaint shows a sloping purple segment running from about +0.02 to -0.04 replacing the hand-off across the anomaly; Cathar denoise is visibly about 1.5x the source amplitude on both the dip and the chord; A2SB and the DSP control follow the source outside their edit regions and differ in the anomaly interval; Cathar declick, Mel-Band, anvuew and Overtone trace the source almost exactly. The 118 Hz thump is not resolvable at this +/-0.23 amplitude scale; it is visible in the spectrogram and metrics.
- `spectrogram_zoom_52.8-54.2.png`: 3x3 grid, 30 Hz-16 kHz log frequency, same window, shared -105 to -20 dBFS scale. Source shows the 118 Hz blob in the anomaly around 53.15-53.25 s below the 262 Hz chord line, plus the outgoing 294 Hz line fading and the incoming chord partials appearing. A2SB removes the 100-140 Hz blob and shows the 294 Hz continuation and later 523 Hz onset. DSP control shows a dark notch below 160 Hz from 53.12 to 53.27 s with the high partials unchanged. Cathar inpaint shows a near-black gap across the whole spectrum for 53.08-53.36 s with low-frequency ramp energy at the edges. Cathar declick, Mel-Band, anvuew and Overtone match the source spectrogram including the low blob; Cathar denoise matches but brighter (uniform +3.5 dB gain); Overtone has slightly more high-frequency texture in gaps. All panes show the codec roll-off above about 16 kHz.
- `band_energy_change.png`: left line plot per output, octave centers 31 Hz-16 kHz, outside anomaly; right horizontal bars with min-max whiskers. Cathar denoise is a flat +3.5 dB line across all bands (+2.8 at 31 Hz). Cathar declick is +1.3 dB at 31 Hz only. Mel-Band is -1.1 dB at 31 Hz and -0.24 dB at 63 Hz. Overtone is +0.78 dB at 16 kHz. A2SB is -0.20 dB at 31 Hz. DSP control and Cathar inpaint are zero on every band. Audio-Omni is omitted from this figure because its excerpt-based alignment fails; its values are in the table above.
- `audioomni_alignment.png`: top pane aligned to source (lag +0.1832 s): the output has a large burst around 52.94 s and is essentially flat through 53.08-54.2 s while the source chord continues. Bottom pane raw excerpt time (no lag): the large burst is at 53.123 s just before the orange anomaly band, then the output decays to near silence after about 53.5 s. This confirms the failed edit and why the aligned metric window shows silence.

## Blocked and not run

- SonicMaster: blocked. Its required VAE `stabilityai/stable-audio-open-1.0` is gated on Hugging Face and the download returned HTTP 403; no output exists.
- Matchering: not run. It is a reference-based tonal and loudness matcher that needs a clean reference recording of the same song (none available) and cannot repair or inpaint a local 0.28 s transient.
- No other candidate output is missing from `outputs/`; `cathar_inpaint.wav` was present.

## Recommendation for the Star Colonel

1. If a model-based repair is wanted: use A2SB inpaint as the only viable model output. It removes the 118 Hz thump (110-125 Hz peak -19.3 dB; 100-140 Hz peak -11.2 dB, residual peak is chord bass at 53.32 s), leaves the rest of the track unchanged outside 53.092-53.301 s (residual 1e-4 of source RMS, bands within 0.2 dB, no HF transient), and preserves peak level (0.610). Caveats: it replaces the hand-off inside 53.09-53.30 s with synthetic continuation of D4 and delayed C5; it is mono (the source is dual mono, so copying the mono result to both channels is exact); the mask ends at 53.30 s while the diagnosed dip ends at 53.364 s; licence is NVIDIA OneWay NonCommercial; no listening test was done.
2. If a deterministic edit is acceptable: use the DSP control, or re-run it as a narrower notch at 117.8 Hz (Q 3-4, -12 to -18 dB) over 53.12-53.27 s to avoid attenuating the chord bass below 160 Hz. The 160 Hz high-pass control is exact outside its 150 ms window, lowers the 110-125 Hz thump peak by 19.6 dB, deepens the 100 ms dip floor by 1.4 dB, and does not change 250-800 Hz content in the window (-0.02 dB), but it does reduce all sub-160 Hz content in 53.12-53.27 s.
3. Do not use Cathar inpaint (destroys the hand-off music and adds a low-frequency ramp), Cathar denoise (global +3.5 dB gain and amplifies the thump), Audio-Omni (destroys the excerpt, full-scale low-frequency hit, loud HF content), Overtone, Mel-Band, anvuew or Cathar declick (no effect on the thump; Overtone changes high-frequency detail locally).
4. Caveats on all results: these are metric-only results with no listening test; the 53.084-53.364 s event is a phrase hand-off dip containing the strongest 100-140 Hz envelope peak in the file, with similar weaker low-onset elements elsewhere (1.99 s, 51.80 s, and a steady ~123 Hz final chord bass), so the thump may be part of the arrangement rather than a defect. Listen to A2SB and the DSP control against the source in 52.8-54.2 s before choosing. No trial fixed the hand-off dip itself; both effective candidates reshape or attenuate its low-frequency content only.

## Output WAV paths

All existing output WAV files under the workflow directory (inputs `source.mp3` and `source.wav` excluded):

- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/a2sb_inpaint.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/anvuew_dereverb.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/audioomni_remove.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/cathar_declick.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/cathar_denoise.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/cathar_inpaint.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/dsp_hp160_window.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/melband_denoise.wav`
- `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/outputs/overtone.wav`

Derived analysis files are in `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/work/verify/` (`analyze.py`, `figures.py`, `metrics.json`, `aligned_signals.npz`, `offsets.json`). Figures are in `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/music-try-1227/images/results/`.

DONE
