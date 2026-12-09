# Vision and video models - the separate track

**Canonical Experiments Document**

Experiments log for the vision and video track on this rig: extending a portrait photo of a person to a landscape frame, restoring detail, animating subtle idle motion, and making a short image-to-video clip, with face identity as the invariant every job is judged on. The track is separate from the language-model hypotheses in [`quantized-inference-experiments.md`](quantized-inference-experiments.md) and the per-model language-model ledgers. The hypotheses and their evidence statuses were copied from the decision records and research notes of a private media project on this rig; the models and method facts are reproduced here and the private project is not named.

## Authors
- `@kj` Konrad Jelen
- `@cc` Claude Code

## Problem overview

The track covers four jobs on one portrait photo of a person, each with one adopted model and its control: extend the photo to a landscape frame, restore the extended frame, animate subtle idle motion, and make a short image-to-video clip.

- **Invariant** - face identity: the original photo rectangle is composited back after every generative step, a person gate rejects a frame whose added panels contain a face or person, and a changed face refutes a hypothesis regardless of detail gained
- **Rig and fit** - every model runs locally; a job must fit the 96 GB RTX PRO 6000 (nvidia-smi index 1) or the 72 GB RTX PRO 5000 (index 2); weights are open and downloadable with recorded files and sizes; the licence must permit private non-commercial home use
- **Core difficulty** - a 4:3 extension adds 371 pixels per side at 1704x1278, 43.5% of the final frame and above the 40% new-area guidance for a single masked fill; diffusion restoration and whole-frame animation can change a face; neither video graph has a camera parameter, so stillness and silence come from prompt structure
- **Evidence** - the source is a decision record and research notes, not a benchmark: the production pipeline names the FLUX 3 Klein frame step and the MiniMax H3 clip step, and no hypothesis here has a local quality measurement against its acceptance bar
- **Not tested** - the two-pass outpaint fallback, the upscaler's quality and VRAM, every animation clip on this rig, and the ranked image-to-video test plan
- **Not registered** - Funcraft, identified unconfirmed as an SDXL 1.0 plus LCM-LoRA 4-step still-image editor, was a research note only and is neither adopted nor tested here

## Setup

- **Rig** - WSL2 workstation with three Blackwell cards: RTX PRO 6000 96 GB (nvidia-smi index 1), RTX PRO 5000 72 GB (nvidia-smi index 2), RTX PRO 4000 24 GB; set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<nvidia-smi index>` before importing torch, because CUDA's default order is fastest first
- **Source** - a private media project on this rig, 2026-10-25; its decision records and research notes were read only and sanitised to model and method facts; the use case here is a portrait photo of a person
- **Serving** - ComfyUI servers bind to `127.0.0.1`; every model runs locally and nothing is sent to an external service
- **Environment** - ComfyUI needs a cu130 torch build on this hardware; run with `HF_HUB_OFFLINE=1` after downloads; offload modes are unreliable under WSL2's pinned-host-memory limit, so the Wan2.1 models run at full load on the 96 GB card; `torch.compile` stays off for the LivePortrait node because Triton finds no C compiler on this host
- **Weights** - no third-party weights in the repository; model files move through the object-storage model sync
- **Evidence status** - RIG is a number produced on this workstation by a run; DECISION is a selection or ranking from research with no local quality measurement; INVENTORY is a file or byte fact read from disk or the model hub; PLAN is a proposed test with no result; UNCONF is a claim the source marks unconfirmed

## E01 - vision-video-track

### E01-H1 flux3-klein-outpaint

- **Hypothesis** - FLUX 3 Klein (5.6B) with the ausboss Outpaint LoRA, generating only the added side panels and compositing the original photo pixels back bit-identically, extends a portrait photo from 962x1278 to a 4:3 frame at 1704x1278 (43.5% new scene) with the face unchanged and no invented person in the added panels
- **Lever** - model and mask strategy - FLUX 3 Klein with the outpainting LoRA on the two 371-pixel side panels, original interior pixels composited back; the mask-fill control is FLUX.1 Fill dev (12B), and the whole-canvas instruction editors (Qwen-Image-Edit-2511, FLUX.2 Klein 9B) are reserves
- **Mechanism** - a mask-based model keeps the photo out of the generated area, and the composite makes the face rule independent of the model behaviour; a person gate rejects a frame whose added panels contain a face or person and the next seed is tried
- **Prediction** - the face crop matches the source at 100% zoom, the added sides continue the same floor, wall, background and light, and no new person appears; the one-pass route holds at 43.5% new area, with a two-pass left/right fallback above the 40% guidance
- **Acceptance bar** - confirmed only when every model is local with open downloadable weights and recorded files and sizes; the job fits the 96 GB RTX PRO 6000 (nvidia-smi index 1) or the 72 GB RTX PRO 5000 (index 2); face, expression and body unchanged; the added sides continue the same floor, wall, background and light; the licence permits private non-commercial home use; 371 pixels added per side at 1704x1278. Refuted by a changed face, an invented person in the frame, or a seam that survives the two-pass fallback
- **Experiment** - setup: ComfyUI, ImagePadForOutpaint left 371, right 371, top 0, bottom 0, feather 8<br>sampler: KSampler steps 30, cfg 1.0, euler, normal, denoise 1.0, FluxGuidance 30, seed 42<br>prompt: describe the room and light visible in the photo and ask for the same floor, wall and light; state that existing people must not change and no new people may appear; keep the negative empty<br>composite: tone-match the render, paste the original photo at x=371 with an 8 px feather; interior pixels stay bit-identical<br>models: FLUX 3 Klein 5.6B plus the ausboss Outpaint LoRA 0.16 GB, 20.47 GB download, about 45-55 GB bf16 or 25-30 GB int8 at 1704x1278 (estimate), FLUX Kommunity License v1.0, gated<br>fallback: FLUX.1 Fill dev 34.17 GB, FLUX.1 [dev] non-commercial, about 25-35 GB bf16 (estimate); Qwen-Image-ControlNet-Inpainting 61.93 GB on disk, Apache-2.0; FLUX.2 Klein 4B plus the fal green-screen LoRA 16.04 GB, Apache-2.0; then two passes left and right
- **Evidence status** - RIG selection: the 2026-10-25 decision record names FLUX 3 Klein the bench-selected production extender and the production pipeline implements it; the record holds the chosen files and sidecars but no per-model bench scores; the LoRA own card reports 1 wrong result in 20 and training at 0.94-1.96 MP, below the 3.15 MP target
- **Result** - Decision record, 2026-10-25: FLUX 3 Klein plus the ausboss Outpaint LoRA was bench-selected as the extender the production run uses; the source records the choice and its files, not per-model scores; quality at 43.5% new area and 3.15 MP remains unmeasured here
- **Verdict** - Kept; production extender named by both the decision record and the production pipeline, with no per-model bench score recorded, so the selection stands on the record
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Kept

### E01-H2 seedvr2-upscale

- **Hypothesis** - SeedVR2 3B fp16, a one-step diffusion transformer trained adversarially for restoration, adds pore-level detail to the extended frame at 2048x1536 without changing the face, because the original photo rectangle is composited back after the upscale; HAT, an identity-safe transformer baseline, is the control
- **Lever** - restoration model - SeedVR2 3B fp16 at 2048x1536 with one sampling step and colour correction lab; HAT (0.17 GB) is the identity-safe control and HYPIR the first alternative
- **Mechanism** - one diffusion step restores detail from the frame; the composite pastes the original photo back resampled once, so identity does not depend on the upscaler; detail is judged on the new sides and at the seam
- **Prediction** - more pore, eyelash and fabric detail than the Lanczos source on the new sides, with the face crop unchanged; HAT adds no detail and changes nothing
- **Acceptance bar** - the face crop matches the source at 100% zoom; detail gain is visible on the new sides; no seam at the composite edge; the job fits the 96 GB RTX PRO 6000 or the 72 GB RTX PRO 5000; the licence permits private non-commercial home use. Refuted by an identity change that survives the composite or a visible seam
- **Experiment** - setup: resize the composited frame to 2048x1536 with Lanczos, SeedVR2Preprocess, VAEEncodeTiled, KSampler 1 step, cfg 1.0, euler, simple, denoise 1.0, seed 42, VAEDecodeTiled, SeedVR2PostProcessing with the resized input as original_resized_images and colour correction lab<br>composite: paste the original photo, resampled once to 1156x1536 with Lanczos, at x=446 with an 8 px feather<br>models: seedvr2_3b_fp16 6.78 GB plus seedvr2_ema_vae_fp16 0.50 GB, 7.29 GB download, Apache-2.0, not gated, about 12-18 GB VRAM at 2048x1536 (estimate); HAT 0.17 GB, Apache-2.0, about 4 GB with 512 px tiles
- **Evidence status** - DECISION: the 2026-10-25 decision record chooses SeedVR2 3B fp16 over HYPIR, VOSR 2.0, CCSR, HAT, SwinIR and the excluded SUPIR and InvSR; VRAM confidence low, identity confidence medium; no local run; the production pipeline names no upscaler, so local adoption is not confirmed
- **Result** - Decision record, 2026-10-25: SeedVR2 3B fp16 chosen as the restoration pass with 7.29 GB of weights and 12-18 GB VRAM estimated at 2048x1536; no quality number and no local run; the production pipeline names no upscaler
- **Verdict** - Kept; research decision only, with 0 local measurements, VRAM low confidence and identity medium confidence, so the selection stands pending the registered test
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - result recorded
  - log: 2026-12-08 @cc - verdict recorded: Kept

### E01-H3 liveportrait-animation

- **Hypothesis** - LivePortrait driven by edited-expression keyframes produces about 3 s of subtle idle motion (a blink, breathing, a slight head turn or smile, a little hair movement) from one portrait photo while keeping identity, because it warps the photo's own pixels and pastes back only a 512x512 region; FantasyPortrait, which regenerates the whole frame on Wan2.1-I2V-14B-720P, is the control and may change the face
- **Lever** - animation model and identity mechanism - LivePortrait via ComfyUI-AdvancedLivePortrait (implicit-keypoint warping, 512x512 paste-back) against FantasyPortrait (whole-frame Wan2.1-I2V-14B-720P regeneration) and FlashPortrait (Wan2.1 attention modules trained); a per-photo expression schedule and three test photos
- **Mechanism** - LivePortrait keeps every pixel outside the pasted 512x512 region original; the Wan2.1 models regenerate the whole frame, so hair and body can move but the face can change; the scored selection assessment ranks LivePortrait 84/100, FantasyPortrait 64 and FlashPortrait 57
- **Prediction** - LivePortrait keeps the face at 100% zoom in all three test photos with no seam; FantasyPortrait shows whole-frame motion and may change the face, especially in the close-up; the 512x512 paste-back may leave the close-up softer than the rest
- **Acceptance bar** - identity at 100% zoom; no seam where the face region is pasted back; motion limited to a blink, a small smile or turn and a little hair movement; clip about 3 s; every model local and fits the 96 GB RTX PRO 6000 or the 72 GB RTX PRO 5000; the licence permits private non-commercial home use. Refuted by a changed face or a visible paste-back seam in the close-up
- **Experiment** - models: LivePortrait via ComfyUI-AdvancedLivePortrait, 0.53 GB (five safetensors 0.52 GB plus face_yolov8n.pt 6.2 MB), MIT weights, about 4 GB VRAM expected (not published), no compiled CUDA op, torch.compile off; FantasyPortrait 86.3 GB total (4.01 GB checkpoint plus the 82.2 GB Wan2.1 base), Apache-2.0, 40 GB full load on an A100; FlashPortrait 58.3 GB extra on the same base, Apache-2.0, about 60 GB full load for 10 s at 720x1280<br>schedule: photo (a), the close-up, uses editor 1 smile 0.2, rotate_yaw 3, rotate_pitch -1, crop_factor 1.7, other sliders 0, and editor 2 adds blink -18, with frame schedule 0=1:14, 1=15:10, 2=3:2, 1=3:29 giving 77 frames at 25 fps, 3.08 s; photo (b), the three-person photo, gets one rectangle per face - left 0=1:6, 1=15:10, 2=3:2, 1=3:37, middle as above, right 0=1:24, 1=15:10, 2=3:2, 1=3:19; photo (c), the seated person, uses both editors with smile 0.15 and no rotation, plus blink -18 in editor 2<br>sample: three test photos - a smiling close-up 1034x1374, a three-person photo 962x1278, a seated person with curly hair 1500x2000<br>harness: ComfyUI nodes for LivePortrait; the Wan2.1 models use Python 3.12, torch 2.7 or newer from cu128, bf16, seed 42; FantasyPortrait runs the code's fixed 30 steps, and FlashPortrait uses 4-step sampling with its step-distillation LoRA (steps 1000, 750, 500, 250)
- **Evidence status** - DECISION from a scored assessment, not a measurement: LivePortrait 84/100, FantasyPortrait 64, FlashPortrait 57; expression values, multi-face rectangle compositing and VRAM/time figures are PLAN, low confidence and untested; no Blackwell frame exists for any of the three models
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - field Lever updated
  - log: 2026-12-08 @cc - field Experiment updated

### E01-H4 minimax-h3-i2v

- **Hypothesis** - MiniMax H3 with the three-field prompt, the positive-only guider and an explicit non-verbal soundscape animates a portrait frame into a clip that holds identity, performs one action with a visible start and end, keeps the camera static and produces no speech; LTX-2.5 with its negative branch and separate video, audio and modality guidance is the alternative arm
- **Lever** - video model and prompt structure - MiniMax H3 image-to-video with a three-field structured prompt and cfg 1.0 (positive-only) against LTX-2.5 image-to-video with a negative branch, video cfg 3.0-3.5, audio cfg 7.0 and modality guidance 3.0
- **Mechanism** - H3 writes video and audio jointly under a positive-only guider, so negation needs structure rather than a ban list; speech is requested by a speaker ID plus a <d> line and silence is the same structure without them; neither graph has a camera parameter, so camera stillness is prompt text
- **Prediction** - the clip holds the first-frame identity, shows one action and a static camera, and carries room tone with no speech; repeated no-dialogue wording does not stop speech, so only the structural silence route is predicted to hold
- **Acceptance bar** - no speech; the face crop matches the source at 100% zoom; one action with a visible start and a clear end; camera static; frames on the model grid at about the requested length; every model local and fits the 96 GB RTX PRO 6000 or the 72 GB RTX PRO 5000. Refuted by speech, a new person, camera drift or identity drift that survives the prompt levers
- **Experiment** - setup: H3 at 24 fps on the 17k+5 frame grid, 141 frames (5.875 s) or 158 frames (6.583 s), res_multistep simple, 20 steps, cfg 1.0, the full Qwen3-VL-32B text encoder; alignment sentence names the picture at 0.00 seconds, then integrated_multimodal_description, overall_soundscape and non_diegetic_music; overall_soundscape 1-4 sentences; non_diegetic_music 1-3 sentences or N/A; no speaker ID and no <d> for a silent shot<br>alternative: LTX-2.5 on 32-pixel multiples with 8k+1 frames, 121 frames (5.04 s), 30 local steps, video cfg 3.0-3.5, audio cfg 7.0, modality guidance 3.0, STG 1.0 at block 28, strength 1.0<br>cost: one H3 render 11-23 minutes locally; motion per second on four of ten stems 1.19x, 1.24x, 0.33x and 0.19x against the same stem's 5 s clip, with a plateau at 8.3 s (unconfirmed)
- **Evidence status** - research synthesis: the 2026-10-26 prompt synthesis and the 2026-10-25 draft playbook supply the levers; the production pipeline names the H3 clip step; RIG render times and motion ratios exist on four of ten stems, and the source marks the motion ratios unconfirmed; the ranked test plan is PLAN and untested, and several playbook claims have no verifiable source
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - field Mechanism updated
  - log: 2026-12-08 @cc - field Experiment updated
  - log: 2026-12-08 @cc - field Experiment updated
  - log: 2026-12-08 @cc - field Evidence status updated
