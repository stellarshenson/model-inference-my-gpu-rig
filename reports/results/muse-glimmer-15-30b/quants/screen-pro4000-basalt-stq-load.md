# Basalt Muse Glimmer 1.5 30B - PRO 4000 STQ-2.50bpw-Attn3.00 - load ladder log

Engine: Basalt 0.11.0 (commit 14a54d7236), binary `vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt`. Build: `models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt`, 13,305,826,627 B (12.39 GiB; STQ avg 2.59 bpw with DFlash-2 drafter and vision tower). Card: RTX PRO 4000 Blackwell (nvidia-smi index 0, UUID GPU-58ae1f45-295c-681b-60ad-843265f52997), port 8115. `CUDA_VISIBLE_DEVICES` unset for Basalt (`--gpu` uses nvidia-smi numbers).
- Gate check: 2026-12-27T08:17:08Z, host load 3.54 5.05 6.03 6/9114 2731502, port 8115 open? 0, `nvidia-smi -i 0` memory.used 1191 MiB / free 22825 MiB / temp 41.60C, `src/scripts/gpu_holders.sh` only pre-existing btop-web, hard booking 263 on the PRO 4000 to 2026-12-29T08:15:51Z.

## Attempt 1 (prompted launch with --draft-vocab none (--kv nvfp4, context 1,048,576))

- Time: launched 2026-12-27T08:17:08Z; host load 3.54 5.05 6.03 3/9104 2731515; `nvidia-smi -i 0` memory.used 1191 MiB, temp 41.60C
- Command: `/home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve /home/lab/workspace/learning/projects/gpu-benchmark/models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --alias muse-glimmer-1.5-30b --gpu 0 --host 127.0.0.1 --port 8115 --max-context 1048576 --kv nvfp4 --max-running 1 --spec 16 --answer-room 0 --thinking-loop-tokens 0 --draft-vocab none --vision dynamic`; log: `logs/muse-glimmer-pro4000-basalt-stq-quants-full.log`
- Outcome: FAILED (exit code 2); port 8115 open? 0.
- Exact log lines of the attempt:
  ```
  === attempt 1: prompted launch with --draft-vocab none (--kv nvfp4, context 1,048,576); launch 2026-12-27T08:17:08Z, card 0: 1191 MiB used, load 3.54 5.05 6.03 3/9104 2731510 ===
  command: /home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve /home/lab/workspace/learning/projects/gpu-benchmark/models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --alias muse-glimmer-1.5-30b --gpu 0 --host 127.0.0.1 --port 8115 --max-context 1048576 --kv nvfp4 --max-running 1 --spec 16 --answer-room 0 --thinking-loop-tokens 0 --draft-vocab none --vision dynamic
  [server] legend   pp=prompt read  tg=generation  c=cached  acc=drafts accepted  dl=tokens per window  hit=expert cache  pcie=routed experts over PCIe
  [server] ready    http://127.0.0.1:8115/v1  openai+anthropic  stats http://127.0.0.1:8115/
  [server] error: model 'muse-glimmer-1.5-30b': /home/lab/workspace/learning/projects/gpu-benchmark/models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt: unknown argument: --draft-vocab (requested --kv nvfp4)
  [server] error: no model passed its checks: /home/lab/workspace/learning/projects/gpu-benchmark/models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt: unknown argument: --draft-vocab (requested --kv nvfp4)
  [server] stopped
  ```

## Attempt 2 (prompted launch without --draft-vocab none (--kv nvfp4, context 1,048,576))

- Time: launched 2026-12-27T08:17:11Z; host load 3.54 5.05 6.03 3/9104 2731583; `nvidia-smi -i 0` memory.used 1191 MiB, temp 41.50C
- Command: `/home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve /home/lab/workspace/learning/projects/gpu-benchmark/models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --alias muse-glimmer-1.5-30b --gpu 0 --host 127.0.0.1 --port 8115 --max-context 1048576 --kv nvfp4 --max-running 1 --spec 16 --answer-room 0 --thinking-loop-tokens 0 --vision dynamic`; log: `logs/muse-glimmer-pro4000-basalt-stq-quants-full.log`
- Outcome: LOADED at context requested; ready 2026-12-27T08:17:19Z after 7741 ms; `nvidia-smi -i 0` at ready: 14366 MiB, 24467 MiB, 9650 MiB, 31.40 W, 145.00 W, 43.60, 2062 MHz

## Result

- Loaded on attempt 2: context 1048576, kv nvfp4.
