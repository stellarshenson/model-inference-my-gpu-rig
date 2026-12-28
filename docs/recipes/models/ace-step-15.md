---
name: ace-step-15
description: "Use when generating text-prompted music accompaniment and backing tracks under a solo recording with ACE-Step 1.5 (ACE-Music, acestep-v15-base, lego and complete, music generation): Diffusion Transformer 2B on the RTX PRO 5000 72 GB."
---

# ACE-Step 1.5 on this rig

ACE-Music's ACE-Step 1.5, a 2B Diffusion Transformer music-generation model (`acestep-v15-base`; an XL 4B variant exists), MIT-licensed, with the audio-conditioned tasks text2music, cover, repaint, lego, complete and extract. On the RTX PRO 5000 72 GB, `acestep-v15-base` with the `lego` task returned an isolated 48 kHz stereo accompaniment stem for a 56.5 s solo flute recording in 19.7 s of generation (9.9 s init), in C major (Krumhansl r 0.9264). Last changed: 2026-12-28.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Text-prompted music accompaniment, backing under a 56.5 s solo flute | Setup 1, `acestep-v15-base`, task `lego`, 50 steps, guidance 7.0, seed 42, RTX PRO 5000 72 GB | 19.7 s generation + 9.9 s init; isolated 48 kHz stereo stem 2,711,040 frames / 56.480 s, no flute (correlation 0.0030); C major Krumhansl r 0.9264, pitch-class cosine 0.945, frame-wise chroma cosine 0.354; tuning -5 to -3 cents | in key and in tune after the mix shift; no pre-registered numeric bar | [Setup 1](#setup-1---ace-step-15-commit-2e59c9d-acestep-v15-base-rtx-pro-5000-72-gb) |
| Same, task `complete` (recorded alternative) | Setup 1, `acestep-v15-base`, task `complete` | 23.9 s generation + 5.2 s init; isolated 48 kHz stereo stem 2,711,040 frames / 56.480 s, no flute (correlation 0.0010); C major Krumhansl r 0.8076, pitch-class cosine 0.925, frame-wise chroma cosine 0.383; tuning -4 to -2 cents; raw stem, no mix | alternative; raw stem not mixed | [Setup 1](#setup-1---ace-step-15-commit-2e59c9d-acestep-v15-base-rtx-pro-5000-72-gb) |

## Model

| Build | Size | Fits | Status |
|---|---:|---|---|
| `acestep-v15-base` with the components `lego` and `complete` load | 6.2 GB: base DiT 4.79 GB, Qwen3-Embedding-0.6B 1.19 GB, VAE 0.34 GB | RTX PRO 5000 72 GB (nvidia-smi index 2) | run: 19.7 s `lego`, 23.9 s `complete` generation |
| Full `uv run acestep-download --model acestep-v15-base` | 14.88 GB: main repo 10.08 GB (10.09 GB in the trial) plus `acestep-v15-base` 4.79 GB; the main repo holds VAE 0.34 GB, Qwen3-Embedding-0.6B 1.19 GB, `acestep-v15-turbo` 4.79 GB and `acestep-5Hz-lm-1.7B` 3.71 GB | RTX PRO 5000 72 GB | not downloaded in the trial; `acestep-v15-turbo` and `acestep-5Hz-lm-1.7B` are not needed by `lego` or `complete` |
| XL 4B (`xl-base`) | about 9 GB weights | all three cards | not run |

- Repository - `ACE-Step/ACE-Step-1.5` (clone `https://github.com/ACE-Step/ACE-Step-1.5.git`); Hugging Face `ACE-Step/Ace-Step1.5` and `ACE-Step/acestep-v15-base` redirect (HTTP 307) to `ACE-Music/Ace-Step1.5` and `ACE-Music/acestep-v15-base`; neither is gated
- Revision - HEAD `2e59c9d00d62c86ddb3d3b779203a20663f001f7` (2026-12-14), shallow clone
- Tasks - text2music, cover, repaint, lego, complete, extract; `lego` adds new tracks to existing tracks and `complete` adds mixed accompaniment to a single track, and both run only on base or xl-base models
- Inputs - text caption plus optional instruction and lyrics, `bpm` (30-300), `keyscale` (for example "C Major, Am"), `timesignature` (4/4, 3/4, 6/8), `duration`, `seed`; `lego` and `complete` take `src_audio`
- Output - 48 kHz stereo float32 WAV measured here; duration 10 s to 600 s; the tutorial does not state the output sample rate or channels
- License - MIT (code and weights); the model card warns of possible unintentional stylistic similarity or copyright issues in generated audio
- Published quality - no numeric benchmark scores on the README or Hugging Face card; the solo flute case was unverified before this trial

## Setup 1 - ACE-Step 1.5 commit 2e59c9d, acestep-v15-base, RTX PRO 5000 72 GB

Status: winner for text-prompted music accompaniment

### Serve

Install the repo and the base model (official Quick Start commands):

```bash
git clone https://github.com/ACE-Step/ACE-Step-1.5.git
cd ACE-Step-1.5
uv sync
uv run acestep-download --model acestep-v15-base
uv run acestep        # Gradio at http://localhost:7860
uv run acestep-api    # API at http://localhost:8001
```

The trial cloned with `--depth 1` and ran `uv sync` in `$C/vendor/ACE-Step-1.5` (`$C` is the trial directory `tmp/workflows/music-accompaniment-try-1228`): uv 0.14.0, CPython 3.12.13, venv 7.6 GB, torch 2.10.0+cu128, transformers 4.57.6, diffusers 0.37.1, gradio 6.2.0, soundfile 0.13.1, scipy 1.17.0, numpy 2.3.5. Pin the card before importing torch with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` (nvidia-smi index 2).

Programmatic call, from `tmp/workflows/music-accompaniment-try-1228/scripts/run_acestep.py`. `C` is the trial directory, `task` is `lego` or `complete`, `seed` is 42, and the input `$C/work/flute48k.wav` is the 48 kHz stereo copy of the 44.1 kHz flute recording:

```python
from acestep.handler import AceStepHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
# Only the components initialize_service loads for acestep-v15-base were downloaded
# (base DiT, VAE, Qwen3 text encoder). The unused main-model turbo DiT and LM 1.7B
# were not downloaded; skip the main-model presence gate so initialize_service
# does not auto-download them. The loaders still fail if any loaded component is missing.
import acestep.core.generation.handler.init_service_downloads as isd
isd.check_main_model_exists = lambda *a, **k: True

dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=f"{C}/vendor/ACE-Step-1.5",
                                 config_path="acestep-v15-base", device="cuda")

if task == "lego":
    instruction = "Generate the strings track based on the audio context:"
else:
    instruction = "Complete the input track with strings and gentle piano:"

params = GenerationParams(
    task_type=task,
    src_audio=f"{C}/work/flute48k.wav",
    instruction=instruction,
    caption="soft ambient pads, warm strings, gentle piano, no drums, quiet gentle background accompaniment",
    lyrics="[Instrumental]",
    bpm=100, keyscale="C Major", timesignature="4/4", duration=56.5,
    repainting_start=0.0, repainting_end=-1,
    inference_steps=50, guidance_scale=7.0, seed=seed,
    thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
)
config = GenerationConfig(batch_size=1, seeds=[seed], use_random_seed=False, audio_format="wav32")

result = generate_music(dit, None, params, config, save_dir=outdir)
```

Run command as used in the trial (`ACESTEP_CHECKPOINTS_DIR` holds the 6.2 GB of downloaded components):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
ACESTEP_CHECKPOINTS_DIR=$C/checkpoints \
$C/vendor/ACE-Step-1.5/.venv/bin/python $C/scripts/run_acestep.py lego 42
```

### Measured

Measured on this workstation 2026-12-28 on the 56.5 s solo flute recording (decoded from the user MP3: 44.1 kHz stereo float32, 2,491,776 frames, 56.502857 s, L = R bit-identical dual mono). One process at a time on card 2 (RTX PRO 5000 72 GB); card showed 10.7 GB used during generation. Sources: `tmp/workflows/music-accompaniment-try-1228/02-acestep.md` and `03-results.md`.

| Task | Init | Generation | Output | Duration | Peak | RMS | Against flute |
|---|---:|---:|---|---:|---:|---:|---|
| `lego` | 9.9 s | 19.7 s | 48 kHz stereo float32, 2,711,040 frames | 56.480000 s | 0.8913 | 0.09650 | -1,008 frames (22.857 ms) |
| `complete` | 5.2 s | 23.9 s | 48 kHz stereo float32, 2,711,040 frames | 56.480000 s | 0.8913 | 0.05947 | -1,008 frames (22.857 ms) |

- Both outputs are 48 kHz stereo float32 WAV (`wav32`), peak 0.8913 (-1 dBFS from the default normalisation), 0 clips, and 22.857 ms shorter than the flute (1412 latent frames at 25 Hz)
- Isolated new stem, not a mix: no flute in either output; correlation with the flute over 0.5-50 s 0.0030 (`lego`) and 0.0010 (`complete`), 0 of 96 two-second windows above 0.5; the tutorial does not state which form the tasks return
- Key and tuning over 0.5-50 s (CQT chroma, each signal tuned by `librosa.estimate_tuning`; Krumhansl-Schmuckler key from the active tuned mean profile):

| Stem | Detected key (Krumhansl r; runner-up r) | Tuning at 4096 (2048; 8192) | Pitch-class Pearson r | Pitch-class cosine | Frame-wise cosine mean (median) |
|---|---|---|---|---|---|
| `acestep_lego` raw | C major 0.9264; A minor 0.6645 | -5.0 cents (-3.0; -4.0) | 0.8404 | 0.9450 | 0.354 (0.290) |
| `acestep_complete` raw | C major 0.8076; E minor 0.7383 | -3.0 cents (-2.0; -4.0) | 0.7783 | 0.9247 | 0.383 (0.273) |
| Flute reference | whole file C major 0.8670; 0.5-50 s G major 0.8104, E minor 0.8082, C major 0.7897 | +20.0 cents (2048: +21.0; 8192: +20.0) | - | - | - |

- Energy: `lego` 25.7% of its energy in 80-160 Hz and 35.4% in 160-500 Hz; `complete` 41.4% in 80-160 Hz and 15.4% below 80 Hz; both are continuous low pad/drone beds with bass weight
- Alignment: no beat or phrase lock; nearest-onset match near chance (lego 17.3% / 32.7% within 50 / 100 ms against a 14% / 26% random baseline; complete 16.7% / 25.0%); onset-strength cross-correlation at most |r| 0.077; 0.25 s loudness envelope correlation with the flute -0.256 (`lego`) and -0.248 (`complete`); both sustain through flute silences
- Listening mix `outputs/acestep_mix.wav`: `lego` resampled to 44.1 kHz (`scipy.signal.resample_poly` 147/160), zero-padded 1,008 frames (22.857 ms), pitch-shifted +19 cents (`librosa.effects.pitch_shift`), scaled to -16.00 dB stereo relative RMS under the untouched flute; 2,491,776 frames, 56.502857 s, peak 0.6371, 0 clips; mono fold-down -18.99 dB. `complete` is saved raw only and was not mixed

### Traps

- The caption is guidance, not a lock: the caption and the `bpm`, `keyscale` and `timesignature` metadata steer the output, and the stems still need key, tuning and alignment checks before mixing
- `lego` and `complete` output only the new accompaniment stem at the source length; the tutorial does not state whether the source is retained; measured here, neither output contains the flute
- The LM is skipped for `lego` and `complete` (direct conditioning tasks, `DIRECT_CONDITIONING_TASKS`), so the 1.7B LM and turbo DiT are not needed; the trial skipped 8.5 GB of unused weights (`acestep-v15-turbo` 4.79 GB and `acestep-5Hz-lm-1.7B` 3.71 GB) with a one-line patch of `check_main_model_exists`, while the official downloader fetches all of them
- Output is 22.857 ms short: 1412 latent frames at 25 Hz give 56.480 s against the flute's 56.502857 s; pad or trim before mixing
- Tuning offset: the stems sit -5 to -3 cents (`lego`) and -4 to -2 cents (`complete`) against a flute at +20 to +21 cents; the mix shifts `lego` by +19 cents
- Bass-heavy pads on a pad prompt: both stems carry much of their energy below 160 Hz, and in the mix the added sub-bass partly masks the flute's 53.15 s thump (20-120 Hz peak 0.01441 at 53.175 s, correlation 0.1608 with the flute low band)
- `lego` and `complete` run only on base or xl-base models
- `initialize_service` gates on the main-model presence check and would auto-download missing components; set `ACESTEP_CHECKPOINTS_DIR` and patch `check_main_model_exists` when only the loaded components are on disk (the loaders still fail if base DiT, VAE or text encoder is missing)

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| `complete` against `lego` on the same prompt, seed and metadata | Lower key match (Krumhansl r 0.8076 against 0.9264; pitch-class cosine 0.925 against 0.945) and more sub-bass (41.4% of energy in 80-160 Hz and 15.4% below 80 Hz); raw stem only, not mixed | E01-H2 | `lego` kept for the listening mix |

## Under test

None - the trial has no pending hypothesis.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| VRAM peak | not recorded; the card showed 10.7 GB used during generation | E01-H2 |
| Other tasks: text2music, cover, repaint, extract | not run | none |
| XL 4B (`xl-base`) | exists (about 9 GB weights); not run | none |
| Other prompts and seeds | one caption, seed 42, bpm 100, C major, 4/4 | none |
| Other music models (Magenta RealTime 3, AnyAccomp, MusicGen Melody, ACE Music V1 Flash) | surveyed only; not run | none |

## Sources

- [Music experiments log](../../experiments/music-experiments.md), E01-H2
- [Music accompaniment trial verification, 56.5 s flute, 2026-12-28](../../../reports/research/music/05-music-accompaniment-flute-trial-2026-12-28.md)
- [Music accompaniment model survey, 2026-12-28](../../../reports/research/music/03-music-accompaniment-survey-2026-12-28.md)
- Run report `tmp/workflows/music-accompaniment-try-1228/02-acestep.md` and verification `tmp/workflows/music-accompaniment-try-1228/03-results.md`
- Trial scripts `tmp/workflows/music-accompaniment-try-1228/scripts/run_acestep.py` and `make_mix.py`
