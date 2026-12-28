# Music enhancement of existing recordings - final decision report

Read 2026-12-27. Scope: removing room reverb and echo, microphone noise, hiss, hum, wind and handling artefacts, clicks, pops, clipping and codec damage, and improving overall sound quality of existing music recordings, typically a solo acoustic instrument such as a flute recorded with a microphone. Open-weight models runnable locally come first; cloud-only and proprietary tools are labelled.

Verification: 75 WebFetch calls to official Hugging Face cards and API file lists, GitHub READMEs and release APIs, arXiv pages and documentation, plus 1 WebSearch query to trace the dead MDX23C DeReverb link. Failed reads: 4 returned 404, 2 returned 401, 1 returned 429; the crates.io HTML page and two GitHub release HTML pages did not render their file lists, and their APIs supplied the facts. No GPU run, no sub-agents, no MCP tools, no git. "not stated" means the official page read does not give the value. Source URLs were read 2026-12-27.

Card fit: RTX PRO 4000 24 GB is the default target unless a row says otherwise. No candidate page mentions Blackwell sm_120; PyTorch on these cards needs CUDA 12.8+ wheels. VRAM is not stated for any candidate except FlashSR (about 6 GB), so card fit is inferred from parameter count and weight size. No model was run on the rig.

## 1. Ranked tables per music job

### 1.1 Noise, hiss and wind removal

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Music denoise, hiss | Mel-Band RoFormer Denoise (aufr33), normal and aggressive | aufr33, distributed via ZFTurbo MSST | repo MIT; weights licence not stated | single-stem music denoise; training domain not stated; weights downloadable on GitHub release v.1.0.7: `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt`, `denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt`, `model_mel_band_roformer_denoise.yaml` | 913,097,300 B each; 913 MB; VRAM not stated; RTX PRO 4000 24 GB by size | checkpoint filenames state SDR 27.9959 (normal) and 27.9768 (aggressive); ZFTurbo table prints "---" and names no dataset; used as the denoise stage of the 1st-place MSR Challenge 2025 X-LANCE system (MMSNR 4.4623, FAD 0.1988) | GitHub ZFTurbo MSST release v.1.0.7 API and pretrained_models.md; arXiv 2602.09042 (read 2026-12-27) |
| 2. Denoise fallback with official UVR weights | UVR-DeNoise / UVR-DeNoise-Lite | FoxJoy, UVR | UVR code MIT; per-weight licence not stated | vocal cleanup in UVR; weights downloadable from TRvlvr release `all_public_uvr_models` | 127,139,365 B / 17,922,277 B; any card | no published evaluation; `primary_stem` is "Noise", so use the secondary stem for clean audio | GitHub TRvlvr release API; UVR `model_data_new.json` (read 2026-12-27) |
| 3. Historical broadband hiss and transients | RESTORE | Meiying Chen, Benjamin R. Thompson, Michael C. Heilemann | code CC BY-NC 4.0; checkpoint licence not stated | 78 rpm historical music; six stems: vocals, music, broadband hiss, impulsive transients, residual, high-frequency extension; `checkpoint.th` in repo via Git LFS | 168 MB; VRAM not stated; RTX PRO 4000 24 GB by size | repo states no metrics; paper FAD 12.13 VGGish and 0.92 CLAP; 50x realtime on one unnamed GPU | github.com/MelissaChen15/restore; arXiv 2609.28683 (read 2026-12-27) |
| 4. Wind removal on music | none found | - | - | no open-weight music-trained wind model; wind handling exists only in speech-trained enhancement | - | - | checkpoints 01 and 04 |

Cathar (see 1.2) also provides a DSP `denoise` and `dewind` command with no benchmarks. Speech denoisers are not picks; see section 2.

### 1.2 Hum (50/60 Hz mains and harmonics)

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Hum and buzz removal | Cathar `dehum` (DSP, no neural model) | vbasky (open source) | MIT OR Apache-2.0 | any audio including music; source binary, no weights | CPU; pure Rust static binary | notch biquads (Q=30) at 50/60 Hz plus harmonics, `--adaptive` auto-picks mains frequency and tracks each line; no benchmarks; pre-1.0, version 0.8.0 updated 2026-09-21 | crates.io API; github.com/vbasky/cathar (read 2026-12-27) |
| 2. Neural hum removal | none found | - | - | no open neural hum-removal model found | - | - | checkpoint 01 |

A static notch close to a harmonic can remove music content near it; `@audio/denoise-dehum`, `audiolayer-studio`, `voho/podcare` and `BobbyESP/audio-cleanup` appeared in search only and were not re-verified.

### 1.3 Room reverb and echo removal

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Best measured open-weight reverb removal | anvuew Dereverb stereo BS-Roformer (`anvuew/dereverb_bs_roformer`) | anvuew | GPL-3.0 (repo; code and weights not separated) | vocal dereverb in music; README empty, training data not stated; weights: `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` + `config.yaml`, plus archive `deverb_bs_roformer_8_256dim_8depth.ckpt` (170.8 MB) and `8_384dim_10depth.ckpt` (361.5 MB); repo last modified 2026-02-13 | 204,496,717 B; VRAM not stated; RTX PRO 4000 24 GB by size | MVSEP validation (MUSDB18-HQ, 6 reverb scenarios): SDR 8.80 on 27 tracks with reverb on vocals only (best open-weight), 4.28 on 80 tracks with reverb on all stems; SDR 22.5050 appears only in the filename | HF API; mvsep.com/news/70 (read 2026-12-27) |
| 2. Music-domain (non-vocal) reverb removal | SonicMaster, prompt "reduce reverb" | AMAAI Lab | Apache-2.0 on HF card; GitHub code Apache-2.0, weights licence not stated there | music only; 19 degradations in 5 groups: EQ, dynamics, reverb, amplitude, stereo; noise not included; weights `model.safetensors`, repo last modified 2026-09-16 | 3.45 GB; 0.9B F32; 44.1 kHz stereo; VRAM not stated; RTX PRO 4000 24 GB by size | RemFX snippets SI-SDR 45.76 dB reverb vs 13.59 dB best baseline; own full-song reverb error regressed (Small 0.3667→0.3954, Big 0.3654→0.4511, Real 0.3852→0.4066); paper warns of "robotic vocals or muted instruments" | arXiv 2508.03448v5; HF API; GitHub (read 2026-12-27) |
| 3. Vocal dereverb with documented card | anvuew Mel-Band RoFormer (`anvuew/dereverb_mel_band_roformer`) | anvuew | GPL-3.0 | vocal dereverb; dry training on mono solo singing or speech; warns output tends to mono on stereo or layered vocals; weights: 3 ckpts, repo last modified 2025-02-11 | 913 MB each; VRAM not stated; RTX PRO 4000 24 GB | MVSEP vocals-only SDR 6.63 (v1) and 8.20 (v2); filename SDR 19.1729 / 18.8050 / 20.4029; checkpoint used by 1st-place MSR Challenge 2025 X-LANCE system | HF API; mvsep.com/news/70; arXiv 2602.09042 (read 2026-12-27) |
| 4. Mono room reverb | anvuew `dereverb_room` | anvuew | GPL-3.0 | mono vocal room reverb; trained on convolutional reverbs from pyroomacoustics only, no echo or delay; weights: `dereverb_room_anvuew_sdr_13.7432.ckpt` + yaml, repo last modified 2025-09-17 | 118,128,452 B; VRAM not stated; RTX PRO 4000 24 GB | SDR 13.7432 only in filename; MVSEP row blank | HF API; mvsep.com/news/70 (read 2026-12-27) |
| 5. Echo and reverb together | Sucial Dereverb-Echo Mel-Band Roformer V2 (`Sucial/Dereverb-Echo_Mel_Band_Roformer`) | SUC-DriverOld (Sucial) | CC-BY-NC-SA-4.0 (non-commercial) | sung vocals only; trained on opencpop and GTSinger; weights: V2 455,862,568 B, big/super 455,864,012 B each, fused 455,776,577 B, V1 835,997,896 B; repo last modified 2024-12-28 | 456 MB per V2 or big/super; VRAM not stated; RTX PRO 4000 24 GB | own validation dry SDR 13.4843 (V2) and 14.0030 (big reverb); MVSEP vocals-only SDR 4.94 (v2) | HF API; mvsep.com/news/70 (read 2026-12-27) |
| 6. Universal all-stem reverb removal, flagged | aufr33 + jarredou MDX23C DeReverb | aufr33, jarredou | not stated | described as universal across stem types; official weights unreachable on 2026-12-27: MVSEP link github.com/jarredou/models 404, author HF repo jarredou/aufr33_jarredou_MDXv3_DeReverb 401, no public models under author jarredou; third-party mirror comsharp/UVR_resources holds `MDX23C-De-Reverb-aufr33-jarredou.ckpt` + `config_dereverb_mdx23c.yaml`; audio-separator models.json lists the filename | 448,098,867 B; VRAM not stated | MVSEP best open-weight all-stem SDR 4.81 (6.18 vocals-only); usable only via third-party mirror | mvsep.com/news/70; comsharp/UVR_resources API; models.json (read 2026-12-27) |
| 7. UVR baseline | UVR-DeEcho-DeReverb / Reverb_HQ_By_FoxJoy.onnx | FoxJoy, UVR | UVR code MIT; per-weight licence not stated | vocal cleanup in UVR; weights downloadable from TRvlvr release `all_public_uvr_models` | 223,650,277 B / 66,780,123 B; any card | no published evaluation; DeEcho primary stem is "No Reverb" | GitHub TRvlvr release API; checkpoint 01 (read 2026-12-27) |

`dimakr169/drums_dereverb` is drums-only, has no stated licence and checkpoints only on Google Drive (44.1 kHz stereo, torch 2.9.0 cu128). SAM-Audio, AudioSep and FlowSep are prompted separators and do not target reverb. No open model was trained or evaluated for text-prompted dereverb.

### 1.4 Clicks, pops and crackle

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Clicks, pops, crackle (general music) | Cathar `declick` and `decrackle` (DSP) | vbasky | MIT OR Apache-2.0 | any audio; no weights | CPU | sliding-RMS click detection with autoregressive (Janssen) interpolation default, cubic alternative; no benchmarks; version 0.8.0 | crates.io API; github.com/vbasky/cathar (read 2026-12-27) |
| 2. Shellac crackle and surface noise | neural-denoiser v5 | batiste | code MIT; weight licence not stated | historical shellac and jazz music; checkpoint `outputs/neural_model_v5/denoiser.pt` in repo | 22.05 kHz mono; size not stated; any card or CPU | crackle and surface noise; pops not stated; six clean jazz tracks plus shellac transfers; no scores; README calls it a listening-oriented experiment | github.com/batiste/neural-denoiser (read 2026-12-27) |
| 3. Historical clicks and hiss stems | RESTORE transient stem | Meiying Chen et al. | code CC BY-NC 4.0; checkpoint licence not stated | 78 rpm historical recordings; `checkpoint.th` 168 MB | 168 MB; any card | transient clicks/thumps and broadband noise stems; no repo metrics | github.com/MelissaChen15/restore (read 2026-12-27) |

No open flagship neural declicker for full-band music was found.

### 1.5 Clipping (declip)

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Learned declip | SonicMaster, amplitude/clipping group | AMAAI Lab | Apache-2.0 on HF card | music only; `model.safetensors`, repo last modified 2026-09-16 | 3.45 GB; 44.1 kHz stereo; RTX PRO 4000 24 GB by size | clipping error x1000 5.122 → 1.506 on short snippets; full-song clipping improved; generative, paper warns of robotic vocals or muted instruments | arXiv 2508.03448v5; HF API (read 2026-12-27) |
| 2. Compound restoration including clipping | X-LANCE xlance-msr | SJTU X-LANCE | code MIT; checkpoints HF MIT | music source restoration over 8 instrument classes; weights downloadable on HF: `dereverb.pth`, `denoise.pth`, 8 instrument mss `.pth` files, repo last modified 2025-12-25 | dereverb.pth 913,021,667 B, denoise.pth 913,020,475 B, instrument mss 204 MB each; VRAM not stated; RTX PRO 5000 72 GB or RTX PRO 6000 96 GB safe, RTX PRO 4000 24 GB by size | 1st on all 3 objective and 3 subjective MSR Challenge 2025 metrics (MMSNR 4.4623, FAD 0.1988); restores stems from mixed songs; 8 instrument classes exclude solo flute | HF API; GitHub; arXiv 2602.09042 (read 2026-12-27) |
| 3. DSP declip | Cathar `declip` | vbasky | MIT OR Apache-2.0 | any audio; no weights | CPU | A-SPADE default; social sparsity, OMP, NMF and neural ISTA options; no benchmarks | crates.io API; github.com/vbasky/cathar (read 2026-12-27) |
| 4. Dedicated open music declipper | none found | - | - | speech declippers (AnyEnhance and search-only UniFE, VoiceRestore) are speech-only | - | - | checkpoint 02 |

### 1.6 Codec damage repair

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Codec restoration, permissive licence | Overtone | mrfakename; inference code fakerybakery | Apache-2.0 code and weights (HF tag, GitHub README) | music (music-restoration tag); MP3, AAC, Ogg Vorbis, Opus and low-passed stereo; weights `overtone-base.safetensors`, `overtone-small.safetensors`, repo last modified 2026-12-18 | 30.8M / 18.7M params; 61.6 MB / 37.4 MB; 48 kHz stereo; any card | 2 flow-matching steps; no quality benchmarks; experimental with audible artefacts possible; about 1.4x realtime base and 4.2x small on MPS FP16 | HF API; github.com/fakerybakery/overtone (read 2026-12-27) |
| 2. Established MP3 restoration baseline | Apollo | Kai Li (Tsinghua), Yi Luo (Tencent AI Lab) | CC BY-SA 4.0 | music; MP3 only, 24-128 kbps; trained on MUSDB18-HQ and MoisesDB; weights `pytorch_model.bin`, repo last modified 2024-09-06 | 66,541,845 B; sample rate and channels not stated; VRAM not stated; RTX PRO 4000 24 GB by size | ICASSP 2025; SDR, SI-SNR and ViSQOL shown in figures only, no numeric values in text | HF API; GitHub (read 2026-12-27) |
| 3. Newest MP3 research | MPASCNet | Xinlong Deng et al. | code Apache-2.0; HF weight tag CC-BY-4.0 | music; MP3 24-128 kbps; trained on MUSDB18-HQ and MoisesDB, evaluated on MedleyDB; weight file `best` on HF, last modified 2026-10-16 | 25,985,014 B; 6.49M params per paper abstract; sample rate not stated; RTX PRO 4000 24 GB by size | claims gains over Apollo and AEROMamba; no numbers in README text | HF API; GitHub (read 2026-12-27) |
| 4. Broad codec coverage | UnCodec | SmezMorePrakezz | none stated (no LICENSE, no HF licence tag) | music, tuned for modern pop, electronic, rock and vocal-heavy mixes; Opus 251, AAC 140, MP3 CBR, AAC-LC, Vorbis, PSX CD-XA; six `.pt` files on HF, last modified 2026-12-14 | 5.31M params; 96 MB per checkpoint; 48 kHz stereo; RTX PRO 4000 24 GB by size | no benchmarks; no licence; commercial use unresolved | HF API; GitHub (read 2026-12-27) |

UNlossifier (GPL-3.0 repo, weight licence not stated; per-bitrate MP3/AAC weights in repo) is a baseline from checkpoint 02: its README states lossy compression is irreversible and reconstructed frequencies may be hallucinated. AudioSR is not a codec pick because its README warns it was not trained for MP3 compression and leaves spectrogram holes.

### 1.7 Bandwidth extension and upscaling

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. 48 kHz stereo music BWE and codec repair | Overtone | mrfakename / fakerybakery | Apache-2.0 code and weights | music; 48 kHz stereo output; MP3, AAC, Vorbis, Opus, low-passed; weights on HF | 61.6 MB / 37.4 MB; 48 kHz stereo; any card | 2 flow steps; no benchmarks; experimental | HF API; GitHub (read 2026-12-27) |
| 2. Music BWE and gap inpainting | NVIDIA A2SB | NVIDIA | weights NVIDIA OneWay NonCommercial; code NVIDIA Source Code License - Non-Commercial | music only; single-channel 44.1 kHz; BWE above a user cutoff (example 4 kHz), gaps under 1 s, output up to 1 h; weights `ckpt/A2SB_onesplit_0.0_1.0_release.ckpt`, `A2SB_twosplit_0.0_0.5_release.ckpt`, `A2SB_twosplit_0.5_1.0_release.ckpt`, repo last modified 2025-08-01 | 2,262,312,618 B each, 6.80 GB total; VRAM not stated; RTX PRO 5000 72 GB for long clips, RTX PRO 4000 24 GB for short chunks | qualitative state-of-the-art claim; no numeric scores; card pins PyTorch 2.2.2 + CUDA 12.1, replace with CUDA 12.8+ wheels on Blackwell | HF API; modelcard.md; arXiv 2501.11311 (read 2026-12-27) |
| 3. General-audio super-resolution including music | UniverSR | Woongjib Choi et al. (ICASSP 2026) | weights CC-BY-4.0; code MIT | speech, music, sound effects; 8, 12, 16 or 24 kHz → 48 kHz; weights `pytorch_model.bin`, repo last modified 2026-03-18 | 229,072,395 B; CUDA ≥ 11.8, uv installs CUDA 12.8 PyTorch build; RTX PRO 4000 24 GB | no benchmarks on HF card or GitHub README; speech survey numbers only from checkpoint 02 | HF API; GitHub (read 2026-12-27) |
| 4. Fast general-audio super-resolution | FlashSR | Jaekwon Im, Juhan Nam (KAIST); LAION redistribution | LAION bundle code Apache-2.0; weights and original code licence not stated | speech, music, sound effects; any input rate resampled to 48 kHz output; fixed 5.12 s window (245,760 samples); weights `student_ldm.pth`, `sr_vocoder.pth`, `vae.pth` | 986 MB + 599 MB + 1.6 GB; about 6 GB GPU memory stated; RTX PRO 4000 24 GB | one-step distilled AudioSR; mono and stereo supported; no benchmarks on LAION card | HF LAION card; GitHub (read 2026-12-27) |
| 5. Music-only 11.025 → 44.1 kHz | AEROMamba | aeromamba-super-resolution project (UFRJ) | code CC0-1.0; weight licence not stated | music only (MUSDB18-HQ and a piano dataset); weights on SharePoint | VRAM not stated; pins Python 3.10, PyTorch 1.12.1, CUDA 11.3, mamba-ssm 1.1.3 | no README benchmarks; Blackwell rebuild required (unverified) | GitHub (read 2026-12-27) |
| 6. Generative EQ and BWE for historical music | BABE-2 | Aalto University | code MIT; checkpoint licence not stated | piano 22.05 kHz and singing voice 44.1 kHz; checkpoints at Aalto: MAESTRO 680 MB, VocalSet and singing-voice 632 MB each | 632-680 MB per checkpoint; about 40M params per paper; RTX PRO 4000 24 GB | 54 historical piano recordings: VGGish FAD 1.45 vs 2.37 original, LTAS distance -3.02 dB (checkpoint 03); not trained for flute; can hallucinate consonants | Aalto checkpoint page; GitHub; arXiv 2403.18636 (read 2026-12-27) |

AudioSR (MIT; any → 48 kHz) is a baseline: its README warns it fails on MP3-compression spectrogram holes, excessive noise and reverb. No runnable open weights above 48 kHz were found.

### 1.8 Tonal enhancement and mastering

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Reference-matching tonal balance and loudness | Matchering | sergree | GPL-3.0 | music; DSP, deterministic, non-neural; no weights | CPU only; 3.2 s and 1.08 GiB peak RAM for a 5-minute mix | matches loudness, tonal balance and stereo width to a reference; Benn Jordan 2024 blind test with 472 listeners: only two professional mastering engineers ranked above Matchering | github.com/sergree/matchering (read 2026-12-27) |
| 2. Learned restoration and mastering | SonicMaster (automatic or text prompt) | AMAAI Lab | Apache-2.0 on HF card | music only; `model.safetensors`, repo last modified 2026-09-16 | 3.45 GB; 0.9B F32; 44.1 kHz stereo; RTX PRO 4000 24 GB by size | 19 degradations; text relevance Amplitude 6.21, Stereo 5.75, Reverb 5.36; EQ had the worst preference ratings (non-significant); full-song SSIM 0.758 → 0.374; adds about 5.0 LU and lowers PLR 10.5 → 8.4 dB (Prism comparison) | arXiv 2508.03448v5; HF API; GitHub (read 2026-12-27) |
| 3. Generative equalization for historical music | BABE-2 | Aalto University | code MIT; checkpoint licence not stated | piano 22.05 kHz, singing voice 44.1 kHz; checkpoints on Aalto | 632-680 MB; RTX PRO 4000 24 GB | VGGish FAD 1.45 vs 2.37 original on 54 historical piano recordings (checkpoint 03); not for flute | Aalto checkpoint page; GitHub (read 2026-12-27) |
| 4. Best measured, not runnable on 2026-12-27 | Prism; AnyEnhance2 | Mehrish et al.; Zhang et al. | paper CC BY 4.0; code and weights not stated or pending | music only; no code or weights available on 2026-12-27 | - | Prism: PQ 5.364 → 5.873 on 574 real tracks, 79.3% improved, pass-through 0.978; AnyEnhance2: 500M params, MUSDB18 full-song FAD 0.084 and MOS 4.121 | arXiv 2612.37037; arXiv 2612.37562 (read 2026-12-27) |

### 1.9 Text-prompt music editing

| job | best runnable option | maker | licence | target domain and weights availability | size/VRAM | key evidence | source |
|---|---|---|---|---|---|---|---|
| 1. Text-prompt editor for music | Audio-Omni | HKUSTAudio / Zeyue Tian et al. (SIGGRAPH 2026) | weights CC-BY-NC-4.0 (non-commercial; commercial use needs written authorisation) | music, sound and speech; Add, Remove, Extract, Style Transfer; weights `model.ckpt`, `synchformer_state_dict.pth`, `Audio-Omni.json`, repo last modified 2026-06-17 | 22.22 GB + 0.95 GB; sample rate not stated; VRAM not stated; RTX PRO 5000 72 GB safe, RTX PRO 4000 24 GB tight by size | no benchmark numbers on HF page or arXiv abstract; AudioEdit dataset | HF API; HF page (read 2026-12-27) |
| 2. Prompted extraction or residual removal | SAM-Audio | Meta FAIR | SAM License; checkpoints gated with manual approval | general audio including music and instruments; text, visual and span prompts; outputs target and residual; small checkpoints `checkpoint.pt` 5.10 GB, large 14.86 GB, repo last modified 2025-12-30 | 5.10 GB small / 14.86 GB large; sample rate not stated; RTX PRO 5000 72 GB for small/base, RTX PRO 6000 96 GB for large | overall subjective scores: Music 4.11 small, 3.87 base, 4.22 large; no reverb or noise removal evaluation | HF API; GitHub (read 2026-12-27) |
| 3. Prompted extraction, permissive code | AudioSep | Audio-AGI (Surrey, ByteDance) | code MIT; weight licence not stated (demo card nielsr/audiosep-demo is Apache-2.0) | general audio and music, 32 kHz; checkpoint `checkpoint/audiosep_base_4M_steps.ckpt` on HF Space | 1,264,844,076 B; VRAM not stated; RTX PRO 4000 24 GB by size | MUSIC SDRi 10.508 and SI-SDR 9.425; VGGSound SDRi 9.144; extracts additive queried sounds, not reverb | HF Space tree; GitHub (read 2026-12-27) |
| 4. Music-specific prompted separation | FlowSep-LMSS | Alexander J. Bailey (Durham University) | Zenodo CC BY 4.0; code repo licence not stated | music; checkpoint `lmss_artificial_10k_real_1-5k.ckpt` 6.0 GB; Zenodo published 2026-09-09 | 6.0 GB; dataset parts 2.9 + 4.2 + 3.2 GB; sample rate not stated; RTX PRO 4000 24 GB by size | no benchmark numbers on record | Zenodo; GitHub (read 2026-12-27) |
| 5. Music prompt restoration | SonicMaster | AMAAI Lab | Apache-2.0 | music only; natural-language control of reverb, EQ, dynamics, clipping and stereo; `model.safetensors` 3.45 GB | 44.1 kHz stereo; RTX PRO 4000 24 GB by size | text relevance Reverb 5.36, Amplitude 6.21, Stereo 5.75; noise not included | arXiv 2508.03448v5; HF API (read 2026-12-27) |

AuK (Tencent Hunyuan, 1.5B, MIT repo, weights `tencent/AuK` and `AuK-Flash`, 24.78 GiB no offload / 16.75 GiB offload on A800 80 GB) is speech-trained with dereverb under speech enhancement; it is a caveat, not a music pick. Text-prompted reverb removal has no open model: reverb is not an additive source, so AudioSep, SAM-Audio and FlowSep prompts do not target it, and SonicMaster is the only open model with natural-language reverb control.

## 2. Recommended chain for solo flute recordings with microphone artefacts

No verified model was trained or evaluated on solo flute or a monophonic acoustic instrument. Every open music model read is trained on full mixes (Jamendo, MUSDB18, MoisesDB), singing or speech, or historical piano or 78 rpm music. Treat the chain below as an out-of-domain recipe: work on copies, keep the dry original, run short clips first, and A/B each stage for timbre, attack and decay tails. With a single instrument there is no mix to hide an artefact.

### Order of operations

1. Triage first. Inspect waveform and spectrum for flat-topped clipping, 50/60 Hz hum lines, click transients, noise floor in silent gaps, reverb decay and hard bandwidth cutoffs. Run only the stages the recording needs.
2. Declick and declip second (repair damaged transients before any neural model):
   - Clicks, pops, crackle: Cathar `declick` (DSP, MIT/Apache-2.0, CPU). There is no music-quality neural declicker.
   - Mild clipping: Cathar `declip` (DSP, A-SPADE default). Heavy clipping: SonicMaster with the amplitude or clipping prompt on a copy (paper clipping error x1000 5.122 → 1.506 on snippets), then check the waveform.
3. Dehum third: Cathar `dehum --adaptive` at 50 or 60 Hz with harmonics (Q=30 notches). Check that flute notes near a harmonic are not notched away. No neural hum model exists.
4. Denoise/hiss fourth: Mel-Band RoFormer Denoise (aufr33, `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt`, 913 MB) via ZFTurbo MSST or python-audio-separator. Compare against a lighter pass: UVR-DeNoise-Lite (17.9 MB) or Cathar `denoise`. Keep the pass that preserves breath noise and the attack. For wind, no music-trained model exists: try Cathar `dewind` or high-pass plus spectral gating; do not use speech wind models.
5. Dereverb and echo fifth, one model and one pass only, on a copy:
   - Room reverb: anvuew Dereverb stereo BS-Roformer (GPL-3.0, 204.5 MB, MVSEP vocals-only SDR 8.80, all-stems 4.28) or anvuew dereverb_room for mono room reverb (GPL-3.0, 118 MB, pyroomacoustics-only training). Listen for timbre damage, mono collapse and shortened decay tails.
   - Music-domain alternative: SonicMaster prompt "reduce reverb" (Apache-2.0, 3.45 GB, 44.1 kHz stereo). Its own full-song reverb error regressed, so treat it as a test candidate, not a default.
   - Echo or delay: Sucial Dereverb-Echo V2 (CC-BY-NC-SA-4.0, 456 MB, sung vocals) or UVR-DeEcho-DeReverb (weight licence not stated, 223.7 MB). Both are vocal-trained.
   - Do not stack two dereverb models; if reverb is still present, reduce the prompt or accept a second pass only after auditioning.
6. Codec repair and bandwidth extension sixth, only when the file has lossy codec damage or a hard bandwidth cutoff:
   - Codec damage: Overtone (Apache-2.0, 48 kHz stereo, 61.6 MB, 2 steps, experimental, no benchmarks) for MP3, AAC, Vorbis or Opus; Apollo (CC BY-SA 4.0, 66.5 MB) for MP3 only; UnCodec (no licence) for broader codec coverage.
   - Bandwidth only: UniverSR (CC BY 4.0, 229 MB, 8-24 kHz → 48 kHz) or NVIDIA A2SB (non-commercial, mono 44.1 kHz, 3 x 2.26 GB). Skip this stage for full-band lossless recordings; all of these are generative and can invent high-frequency content.
7. Tonal enhancement and mastering last: Matchering with a clean reference recording of the same flute (GPL-3.0, DSP, deterministic, CPU, 1.08 GiB RAM for 5 minutes) is the safe final step. SonicMaster on a copy is the learned alternative when no reference exists; skip EQ-heavy generative passes because SonicMaster's own EQ preference ratings were its weakest.

### What to avoid because it is speech-trained

- NVIDIA NemotronLabs RE-USE, Inworld Voice Isolator, Cisco PASE, Cisco StuPASE, ClearerVoice MossFormer2_SE_48K, DeepFilterNet3, GTCRN, StoRM: speech-trained enhancement models. The prior general report ranks RE-USE first for speech, not music. They can distort instrument timbre, remove musical content or apply speech priors.
- Adobe Podcast Enhance Speech and Auphonic: speech and podcast only; Adobe is reported to damage music.
- AuK (Tencent Hunyuan): speech-first, with dereverb only under speech enhancement.
- AnyEnhance (speech multi-distortion baseline) and MaskSR (speech): not music picks.

### What to avoid because it hallucinates or alters content

- Do not stack generative models (SonicMaster, Overtone, A2SB, AudioSR, BABE-2) on the same audio. Each can alter content; with a solo instrument there is no mix to mask an artefact.
- SonicMaster: paper warns the lossy latent can introduce "robotic vocals or muted instruments"; full-song SSIM fell 0.758 → 0.374; full-song reverb error regressed; adds about 5.0 LU and cuts PLR from 10.5 to 8.4 dB.
- UNlossifier: README states lossy compression is irreversible and reconstructed frequencies may be hallucinated.
- AudioSR: README warns it was not trained for MP3 compression and degrades with excessive noise or reverb.
- BABE-2: trained for piano and singing voice, not flute; can hallucinate consonants.
- anvuew Mel-Band Roformer: trained on mono solo singing or speech, warns output tends to mono on stereo or layered input, and the first two checkpoints had an alignment bug that removed strings and non-centre harmonies.
- UVR-DeNoise polarity trap: its `primary_stem` is "Noise"; the cleaned audio is the secondary stem, opposite to the DeEcho models whose primary stem is "No Reverb".
- Speech-trained models also carry speech-domain hallucination risk at low SNR (prior report).

### What has no open model

- Hum and buzz: no neural model; DSP notch or adaptive harmonic subtraction only (Cathar `dehum`).
- Clicks, pops and crackle: no music-quality neural model; DSP (Cathar `declick`), experimental neural-denoiser at 22.05 kHz mono for shellac, or RESTORE for 78 rpm historical material.
- Dedicated music declipper: none; DSP (Cathar `declip`) or all-in-one SonicMaster, or stem-output MSR systems.
- Wind removal on music: none.
- De-essing: none (prior report).
- Text-prompted reverb removal: none; sonic separation prompts cannot target reverb.
- Dropout repair with a music-domain benchmark: none; A2SB inpainting (non-commercial) and AIDD (24 kHz, weight licence not stated) report no numbers.
- Open weights above 48 kHz: none runnable.

## 3. Cloud-only, proprietary or non-runnable tools

| tool | type | what it does | why not a local pick | source |
|---|---|---|---|---|
| iZotope RX 12 | proprietary local, Windows and macOS | De-reverb, De-noise, De-click, De-clip, De-hum, Spectral Repair, Music Rebalance, De-bleed; RX 12 released 2026-04-29 per search coverage | not runnable on WSL2 Linux; official page returned HTTP 429 on 2026-12-27; features and prices from checkpoint 04 search coverage | checkpoint 04; izotope.com (429) |
| Steinberg SpectraLayers 13 | proprietary local, macOS and Windows | layer-based spectral editing; Unmix, reverb reduction, declip, declick, hum repair, Reconstruct | not runnable on WSL2 Linux; product page returned a navigation shell only | checkpoint 04; Production Expert roundup (read 2026-12-27) |
| Acon Digital Restoration Suite 3 / Acoustica | proprietary local, Windows and macOS | DeNoise 3, DeHum 3, DeClick 3, DeClip 3; no dereverb module in the suite; Acoustica adds DeVerberate 3 | not runnable on WSL2 Linux; no benchmark numbers on page | checkpoint 04 (acondigital.com read 2026-12-27) |
| CEDAR, Absentia DX, Extract:Dialogue 2, Waves Clarity Vx, Hush Pro, Accentize dxRevive, Supertone CLEAR, NoiseWorks VoiceAssist | proprietary local, mostly dialogue and post | dehiss, debuzz, declick, declip, spectral repair, speech denoise and dereverb | dialogue or post-oriented; Windows/macOS, Hush Pro Apple Silicon only; not runnable here | Production Expert roundup (read 2026-12-27) |
| Adobe Podcast Enhance Speech | cloud-only, proprietary | one-click speech cleanup | speech only; reports of metallic artefacts and damage to music | checkpoint 04 |
| Auphonic | cloud-only, proprietary | noise and reverb reduction, de-esser, de-plosive, clipping and codec repair, loudness; free up to 2 h per month | speech and podcast first; no local or on-premise option stated | auphonic.com (read 2026-12-27) |
| LANDR ReHance | cloud-only, browser, not a plugin | removes noise, pops, clicks, plosives, ambient reverb and echo, bleed; clipping reduced depending on severity | designed for vocals, sometimes guitar or piano; no benchmarks; LANDR Studio subscription | landr.com/vocal-enhancer (read 2026-12-27) |
| Music.ai / Moises | cloud platform | music separation and live control; no reverb or noise removal named on page | no open weights; no local option | checkpoint 04 (music.ai read 2026-12-27) |
| RoEx (Tonn API, Automix) | cloud API and web app | mix, master, enhance and audio cleanup | official site failed TLS on 2026-12-27; no local option | checkpoint 04 |
| MVSep | cloud web app and API | 100+ separation and restoration models; reverb removal, denoise, crowd removal, DeEffect vocals | MVSep-exclusive models cannot be downloaded; the same community models run locally via audio-separator or MSST | mvsep.com/news/70 (read 2026-12-27) |
| Prism, AnyEnhance2, LOUDAR, AutoEQ semantic | research, not runnable | music restoration and mastering | Prism weights "to be released upon publication"; AnyEnhance2 no code or weights stated; LOUDAR code without listed checkpoints; AutoEQ no code or weights | arXiv 2612.37037; arXiv 2612.37562; checkpoint 03 |
| DSME, ADNAC, NPU-ASLP system, FlowSep 2 | research, no public weights | dereverb, denoise, mobile-recording restoration, text-queried separation | no code or weights found on official pages read | checkpoint 01 |

## 4. Gaps, conflicts and confidence

### Conflicts and corrections found during verification

- MDX23C DeReverb official link is dead: the MVSEP row links github.com/jarredou/models release `aufr33-jarredou_MDX23C_DeReverb`, which returns 404; the author HF repo jarredou/aufr33_jarredou_MDXv3_DeReverb returns 401 and the public model list under author jarredou is empty. A third-party mirror comsharp/UVR_resources holds `MDX23C-De-Reverb-aufr33-jarredou.ckpt` (448,098,867 B) and `config_dereverb_mdx23c.yaml`. It was dropped as the primary pick and kept only as a flagged mirror-only row.
- SonicMaster is not a safe reverb remover: its paper's full-song results regress for Small, Big and Real reverb (0.3667 → 0.3954, 0.3654 → 0.4511, 0.3852 → 0.4066) and full-song SSIM (0.758 → 0.374), while snippet RemFX SI-SDR is strong (45.76 dB). Noise is not among its 19 degradation functions.
- anvuew/dereverb_bs_roformer has an empty README but real weights: HF API shows `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` (204.5 MB) + config.yaml and archive `deverb_bs_roformer_8_256dim_8depth.ckpt` / `8_384dim_10depth.ckpt`; last modified 2026-02-13. MVSEP's "DeReverb stereo by anvuew (BSRoformer)" links to this repo; "Reverb removal by anvuew (BSRoformer)" (0.89 / 6.67) does not name a file and is probably the archive checkpoints. The SDR 22.5050 appears only in the filename and cannot be compared with MVSEP's 8.80 / 4.28.
- anvuew/dereverb_room now has a visible checkpoint: `dereverb_room_anvuew_sdr_13.7432.ckpt` (118 MB) + yaml; checkpoint 01 said checkpoint filenames were not shown.
- RESTORE weights are confirmed: `checkpoint.th` 168 MB in the repo via Git LFS; code licence is CC BY-NC 4.0 (with vendored Demucs MIT). Checkpoint 01 said weights were not confirmed and code licence not stated.
- MPASCNet weight licence is shown as CC-BY-4.0 on the HF API tag, while code is Apache-2.0; checkpoint 02 said weights licence was not stated. The HF repo holds a single file `best` (25,985,014 B).
- SAM-Audio is gated with manual approval; small checkpoint is 5.10 GB and large is 14.86 GB (HF API). The card states no parameter counts, so the earlier 3.57B search snippet remains unverified.
- Audio-Omni's model.ckpt is 22.22 GB plus synchformer_state_dict.pth 0.95 GB (HF API), last modified 2026-06-17; checkpoint 03 said about 21 GB.
- A2SB HF card text lists no checkpoints, but the HF API and modelcard show three 2.26 GB checkpoints in `ckpt/` and specify single-channel 44.1 kHz, 1 h maximum output, gaps under 1 s and BWE above 4 kHz.
- ZFTurbo MSST v.1.0.7 release (published 2024-08-03) contains both denoise checkpoints (913,097,300 B each) and `model_mel_band_roformer_denoise.yaml`; the model table prints "---" and names no dataset while the filenames carry SDR 27.9959 and 27.9768.
- UVR/audio-separator model names: audio-separator models.json lists MDX23C De-Reverb and the Mel-Roformer denoise/echo/dereverb entries but has no URL fields and no distinct "de-echo" label; the UVR release `all_public_uvr_models` (published 2022-07-21) shows UVR-DeNoise 127,139,365 B, UVR-DeNoise-Lite 17,922,277 B, UVR-DeEcho-DeReverb 223,650,277 B, UVR-De-Echo-Normal and Aggressive 127,139,365 B each, Reverb_HQ_By_FoxJoy.onnx 66,780,123 B. `UVR-De-Reverb-aufr33-jarredou.pth` and MDX23C De-Reverb were not visible in the fetched release portions.
- UVR6 Linux is not yet released ("coming after the Mac version"); UVR5 v5.6 remains the Linux route. python-audio-separator is MIT, lists CUDA 11.8 and 12.2 support and PyTorch 2.3+, and its contributor lock pins PyTorch 2.13 CUDA 13.0.
- Cathar is a stronger DSP find than checkpoint 01 recorded: version 0.8.0 updated 2026-09-21, MIT OR Apache-2.0, pure Rust, commands include `dehum`, `declick`, `declip`, `dereverb`, `denoise`, `dewind`, `decrackle`; no benchmarks and pre-1.0. Checkpoint 01 cited version 0.7.6.
- Prism and AnyEnhance2 are the best measured music restoration models on 2026-12-27, but neither has released code or weights; their arXiv abstracts confirm only the headline numbers and demo links.

### Gaps

- Domain gap: no verified model was trained or evaluated on solo flute or a monophonic acoustic instrument. Music dereverb models are vocal-trained; SonicMaster and MSR systems use full mixes; BABE-2 uses piano and singing voice; Overtone and A2SB training data are not stated.
- Benchmark gap: MVSEP validation (MUSDB18-HQ 50-track test with 6 reverb scenarios, 80-track all-stem and 27-track vocals-only subsets) is the only common dereverb benchmark read. Filename SDRs (27.9959, 22.5050, 13.7432, 19.1729) are self-reported on unnamed data and cannot be compared with MVSEP numbers. No unified music restoration benchmark covers denoise, declip, declick, codec and mastering together; MSRBench covers 12 degradation conditions over 8 instrument classes without a solo flute class.
- Missing open models: hum (neural), music declip (dedicated), declick and crackle at full-band music quality, wind (music), de-esser, text-prompted dereverb, and runnable weights above 48 kHz.
- VRAM: not stated for any candidate except FlashSR (about 6 GB); card fit is inferred from parameter count and weight size. No model was run on the rig.
- Blackwell sm_120: no page read mentions it; PyTorch needs CUDA 12.8+ wheels. Pinned older stacks: A2SB (PyTorch 2.2.2 + CUDA 12.1), AEROMamba (PyTorch 1.12.1 + CUDA 11.3 + mamba-ssm 1.1.3), UnCodec README (cu124), AudioSR (Python 3.9), python-audio-separator README (CUDA 11.8 and 12.2). Their Blackwell installability is unverified.
- Licence gaps: weight licences are not stated for aufr33 denoise, UVR VR and FoxJoy models, anvuew archive checkpoints, AudioSep weights, BABE-2 checkpoints, AEROMamba weights, neural-denoiser weights and RESTORE checkpoints; UnCodec states no licence at all; FlowSep-LMSS code repo states no licence; SonicMaster's GitHub README omits the weights licence that the HF card gives as Apache-2.0. Non-commercial restrictions apply to A2SB, Sucial (CC-BY-NC-SA-4.0), Audio-Omni (CC-BY-NC-4.0) and RESTORE code (CC BY-NC 4.0).
- Generative risk: SonicMaster, Overtone, A2SB, UniverSR, FlashSR, AudioSR, BABE-2, MPASCNet, UnCodec and UNlossifier are generative or partly generative and can invent high-frequency content or alter timbre; no candidate page quantifies music hallucination.

### Confidence and method

- High confidence: existence, licences, downloadability, file sizes, sample rates and benchmark numbers read directly from official pages and HF or GitHub APIs on 2026-12-27.
- Medium confidence: relative model quality, because most scores are self-reported; only MVSEP reverb validation, the SonicMaster paper tables and the MSR Challenge 2025 results compare models on one dataset.
- Low confidence: flute performance, Blackwell installability, VRAM fit and every number marked search-only or carried from a prior checkpoint without re-reading.
- Verification budget: 75 WebFetch calls and 1 WebSearch query on 2026-12-27; 4 404s, 2 401s, 1 429; no GPU run, no sub-agents, no MCP tools, no git.

DONE
