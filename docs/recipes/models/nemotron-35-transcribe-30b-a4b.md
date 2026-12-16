---
name: nemotron-35-transcribe-30b-a4b
description: "Use when transcribing speech to text, batch transcription of recorded audio, or word-level timestamps with NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (Nemotron, Nemotron-3.5-Transcribe-30B-A4B, NVIDIA speech transcription, 40 languages): Transformers in bf16 on the PRO 5000 (72 GB)."
---

# NVIDIA-Nemotron-3.5-Transcribe-30B-A4B on this rig

NVIDIA's speech-transcription model, a 30B mixture of experts with 4B active parameters and Mamba layers, covering 40 languages. On the PRO 5000 it transcribes at 4.19x real time in bf16 through Transformers; word-level timestamps come from the same run. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Speech transcription, 2-minute windows | Transformers 5.23.0.dev0, bf16, PRO 5000 (72 GB) | 4.19x real time (3,747 s of audio in 895 s) | interactive transcription | [Setup 1](#setup-1---transformers-5230dev0-bf16-pro-5000-72-gb) |
| Word-level timestamps | Same setup, `return_word_timestamp_logits=True` | word times per chunk, no separate throughput measured | per-word start and end in seconds | [Setup 1](#setup-1---transformers-5230dev0-bf16-pro-5000-72-gb) |

## Model

| Checkpoint | Size | Fits | Status |
|---|---:|---|---|
| bf16 | 67.5 GB | PRO 5000 72 GB (GPU 2), PRO 6000 96 GB (GPU 1) | run: peak 62.4 GiB allocated, card showed 65.7 GB with the display |
| `-FP8` | 34.7 GB | GPU 2, GPU 1 | not run |
| `-NVFP4` | 21.6 GB | all three; only one for the PRO 4000 24 GB, little room left | not run |

- Repository - `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`
- Revision (bf16) - `c17667641642c4265ff2b7037dd101b7d4567634`
- License - the NAS sidecar says OpenMDW 1.1; the Hugging Face tag says `other`
- Archive - `/mnt/nas-shared/models/nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/`; inference loads from the local cache `~/.cache/huggingface/hub`, never from the share
- Published quality - no transcription benchmark recorded in the sources; the accuracy notes below are measured here

## Setup 1 - Transformers 5.23.0.dev0, bf16, PRO 5000 (72 GB)

Status: winner for speech transcription

### Serve

Environment - Transformers `5.23.0.dev0` built from git, torch `2.7.1+cu128`, `librosa` 0.11.0 (audio front end), installed with `make install` in the private speech project's virtual environment; no `mamba_ssm` and no `causal_conv1d`, so Transformers runs its slower reference Mamba code and the results are correct.

Pin the card before importing torch. One call per clip of up to about 2 minutes (`generate` with `max_new_tokens=8192` for long windows).

```python
import os
os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2", HF_HUB_OFFLINE="1")
import librosa, torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
REVISION = "c17667641642c4265ff2b7037dd101b7d4567634"
processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, revision=REVISION, device_map="cuda:0", dtype=torch.bfloat16)

samples, _ = librosa.load("clip.wav", sr=16000)          # WAV and MP3 both load (MP3 checked, 74 s clip)
inputs = processor.apply_transcription_request(samples).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
text = processor.decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
```

Custom prompt (speaker tags, fillers):

```python
processor.apply_transcription_request(samples, prompt="Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription.")
```
Word timestamps - add `return_word_timestamp_logits=True`; `generate` then returns an object, so slice `outputs.sequences`. Keep special tokens in the text for the aligner and strip the pad token.

```python
from pathlib import Path
from transformers import AutoProcessor, PreTrainedTokenizerFast

# The automatic load picks the wrong alignment tokenizer: load it from its subfolder.
processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
folder = Path.home() / ".cache/huggingface/hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / REVISION / "alignment_tokenizer"
processor.alignment_tokenizer = PreTrainedTokenizerFast.from_pretrained(folder)

outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False, return_word_timestamp_logits=True)
new = outputs.sequences[:, inputs.input_ids.shape[1]:]
text = processor.decode(new, skip_special_tokens=False)[0].replace(processor.tokenizer.pad_token, "")
aligned = processor.align_word_timestamps(
    [text], outputs.word_timestamp_logits.cpu(), inputs.input_features_mask.cpu(), outputs.speaker_logits.cpu()
)[0]
words = [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in aligned["chunks"]]  # seconds
```

Ready scripts in the private speech project, run in its virtual environment from the project folder:

- `score_words.py <gpu> out.json a.wav b.wav` - transcript per file
- `asr_words.py <gpu> out.json a.wav b.wav` - transcript and word times per file
- `transcribe.py <gpu> <voice> ...` - 2-minute windows cut at quiet points, resumable (skips existing `window-NNN.pt`)

One GPU 2 job at a time - Nemotron (about 62 GB) never shares GPU 2 with Fish Audio Drama 3 (about 42 GB); the private speech project's queue script serialises them with `flock` on a lock file, waits until GPU 2 shows under 2000 MiB, sets `CUDA_VISIBLE_DEVICES=2` and runs the command, with no deadline

```bash
cd <private-speech-project> && <queue-script> <venv>/bin/python asr_words.py 2 out.json a.wav 2>&1 | tee <log>
```

### Measured

Measured on this workstation 2026-11-06/07 in the private speech project: 62.4 minutes of speech audio, 32 windows of about 2 minutes, 3,747 s of audio transcribed in 895 s = 4.19x real time on GPU 2. Peak 62.4 GiB allocated (`torch.cuda.max_memory_allocated`); the card showed 65.7 GB used with the display (r14).

Accuracy, measured here:

- Two transcriptions of the same clips differ by a mean word error rate of 0.020
- Speaker labels: one label per 2-minute window (`<spk:0>`) even where several speakers talk; separate speakers with ECAPA embeddings
- Names misheard: four character names came out as different words; character names come out in lower case
- Scoring TTS: a spoken `[hmm]` counts as an inserted word

### Traps

- Offline load - the cache has no `refs/main`; pass `revision` with `HF_HUB_OFFLINE=1`, or the load fails with "couldn't find them in the cached files"
- Idle holder - a transcription job (`score_words.py` on GPU 1, pid 1937986) went idle and held 32 GB for over 16 hours; list holders with `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before a 62 GB load, and stop one only with the owner's word
- WSL2 reading - `nvidia-smi` memory.used includes the display and other tenants; the 62.4 GiB peak is the CUDA allocator's number, not the card reading

## Tested, no gain

None - no lever was registered against this model in the ledger.

## Under test

None - the model has no ledger hypothesis, so nothing is pending.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| `-FP8` checkpoint (34.7 GB) | Exists in the model family; not run | none |
| `-NVFP4` checkpoint (21.6 GB) | Exists; the only one that fits the PRO 4000 24 GB, with little room left; not run | none |
| PRO 6000 (96 GB) run | bf16 fits per the checkpoint table; no run recorded in the source | none |

## Sources

- Snapshot old recipe r14, `tmp/workflows/recipes-per-model/before/skill-recipes/r14-nemotron-transcribe.md`
- my-gpu SKILL snapshot, Recipe - speech transcription
- The private speech project's `score_words.py`, `asr_words.py` and `transcribe.py`
- The private speech project's GPU 2 queue script
- No ledger entry - the model was measured in the private speech project, outside the quantized-inference rounds
