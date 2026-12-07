# DeepSeek V4.1 Flash-1017 ISTA 2.25 bpw on the PRO 6000 and PRO 5000 pair in llama.cpp, 2026-12-04

2026-12-04. Question: does the ISTA-DASLab 2.25 bpw set serve faster across both cards than on the PRO 6000 alone, and what does the PRO 5000's host display reservation cost? Answer: yes, by 1.34 to 1.63 times, with 0 failures in 192 requests; the reservation takes 9.02 GB from the PRO 5000's budget and leaves 3.0 GiB free during the run.

llama.cpp served the ISTA-DASLab IQ2_XS 2.25 bpw set across the RTX PRO 6000 Blackwell Max-Q and the RTX PRO 5000 72GB with `-ts 96,72 --n-cpu-moe 6`. Single-stream decode reached 40.87 tok/s at its best round and 35.02 tok/s mean over three rounds, against 30.51 and 25.53 on one card. The 32-request aggregate reached 179.1 tok/s against 109.8, and the server answered both arithmetic probes and stopped cleanly with both cards back at their baselines.

Every number below was measured on this rig on 2026-12-04 unless the text labels it as the 2026-12-03 one-card bar, as a projection, or as reported externally.

## Setup

The pair is nvidia-smi index 1, the RTX PRO 6000 Blackwell Max-Q, as CUDA0 and index 2, the RTX PRO 5000 72GB, as CUDA1. GPU 0 held another project's 21.6 GB and was not part of the run.

| GPU | nvidia-smi index | Total MiB | Baseline MiB | Baseline GB | 90 percent line GB | Budget GB |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q | 1 | 97,887 | 64 | 0.07 | 92.40 | 92.33 |
| RTX PRO 5000 72GB | 2 | 73,415 | 8,602 | 9.02 | 69.28 | 60.26 |

- **GPU 1 baseline** - 64 MiB, under the 2,048 MiB gate; no other process held the card
- **GPU 2 baseline** - 8,602 MiB of host display memory, the 8.6 GiB figure in the campaign brief; 8,602 MiB is 8.4 GiB and 9.02 GB, so the 90 percent line of 69.28 GB leaves a budget of 60.26 GB
- **Device order** - `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2` puts the PRO 6000 on CUDA0 and the PRO 5000 on CUDA1, confirmed with `--list-devices`
- **Split** - `-ts 96,72` normalizes to 24 of 41 layer units on CUDA0: blocks 0-23 on the PRO 6000, blocks 24-39 plus the output layer on the PRO 5000; 91.57 GB against 63.19 GB of weight bytes, 59.2 and 40.8 percent
- **Boundary warning** - the log reports `layer 24 is assigned to device CUDA1 but fused DeepSeek V4 HC pre is assigned to device CUDA0`, so the fused DeepSeek V4 HC pre op was disabled; warning only
- **Expert split** - `--n-cpu-moe 6` keeps the expert tensors of blocks 0-5 on the CPU, 21.02 GB; it was the first candidate because the two-empty-card plan used `--n-cpu-moe 2` and the PRO 5000 carried the 8,602 MiB baseline
- **Why 6** - it loaded on the first attempt and passed both probes, so 4 and 2 were not tried; under this split the flag applies to blocks 0-23 on CUDA0, so it changes GPU 1 only and buys no GPU 2 headroom
- **Fit check** - 91.57 GB minus the 21.02 GB of CPU experts plus 1.02 GB of KV and about 1.4 GB of buffers gives 72.97 GB, against 69,596 MiB (72.98 GB) measured on GPU 1
- **Slots** - `n_slots = 32`, `n_ctx_slot = 4096`, `kv_unified = false`

The exact command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
/home/lab/src/llama.cpp/build/bin/llama-server \
  -m /home/lab/models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf \
  -ngl 99 -fit off -fa on -ts 96,72 --n-cpu-moe 6 --no-op-offload -lm none \
  -c 131072 -b 2048 -ub 512 -np 32 -t 16 \
  --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

## Measured here

The server ran the 128-token single-stream benchmark and the 256-token concurrency sweep. 0 of 192 requests failed. The stop returned both cards to their baselines.

### Correctness

| Question | Reply | Required |
|---|---|---|
| What is 2+2? Answer with one number. | 4 | 4 |
| What is 1234*2? Answer with one number. | 2468 | 2468 |

- **Conditions** - `stream=false`, `max_tokens=64`, `temperature=0`
- **Probe timing** - 35.9 and 41.4 tok/s eval over 22 and 23 completion tokens; the probe is not the benchmark method
- **Scope** - the two replies check that the pair loads and computes; they do not measure 2.25 bpw output quality

### Single stream

Three rounds of one request at `temperature=0` and 128 completion tokens:

| Round | TTFT s | Total s | tok/s |
|---:|---:|---:|---:|
| 1 | 2.290 | 5.421 | 23.61 |
| 2 | 0.084 | 3.132 | 40.87 |
| 3 | 0.075 | 3.153 | 40.59 |
| **Mean** | **0.816** | **3.902** | **35.02** |

- **Max and mean** - the best round is round 2 at 40.87 tok/s; the three-round mean is 35.02
- **Cold round** - round 1 paid 2.290 s of prompt processing and decoded at 23.61 tok/s
- **Warm rounds** - rounds 2 and 3 hit the prefix cache with 0.075-0.084 s TTFT and decoded at 40.87 and 40.59 tok/s

### Concurrency curve

Three rounds per level at 256 completion tokens per request; aggregate tok/s is the completion tokens in a round divided by the longest request's elapsed time:

| level | requests | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 43.2 | 41.7 | 41.7 | 41.9 | 0.2 |
| 2 | 6 | 55.6 | 55.0 | 27.5 | 27.7 | 0.1 |
| 4 | 12 | 79.5 | 76.9 | 19.3 | 19.3 | 0.2 |
| 8 | 24 | 106.6 | 99.8 | 12.5 | 12.4 | 0.4 |
| 16 | 48 | 156.1 | 155.5 | 9.7 | 9.7 | 0.4 |
| 32 | 96 | 179.1 | 159.4 | 5.0 | 4.8 | 2.8 |

- **Maximum** - 179.1 tok/s at level 32; the three level-32 rounds measured 145.1, 179.1 and 154.1
- **Saturation** - the mean rises to 155.5 tok/s at level 16 and flattens; level 32 trades per-request rate, 5.0 against 9.7 tok/s, for a higher peak round
- **Failures** - 0 of 189 requests; every CSV row has an empty error column
- **TTFT** - 0.1-0.4 s through level 16 and 2.8 s at level 32

### Per-card VRAM

Sampled every 2 s during the sweep with `nvidia-smi -i 1` and `-i 2`, 171 samples:

| State | GPU 1, PRO 6000 MiB | GPU 1 percent | GPU 2, PRO 5000 MiB | GPU 2 percent |
|---|---:|---:|---:|---:|
| After probes | 69,586 | 71.1 | 70,373 | 95.9 |
| Sweep | 69,596-69,598 | 71.1 | 70,395-70,397 | 95.9 |
| After stop | 64 | 0.1 | 8,568 | baseline |

- **Flat allocation** - both cards moved by 2 MiB or less across all sweep levels; concurrency does not grow the allocation
- **GPU 2 server allocation** - 70,395-70,397 MiB minus the 8,602 MiB baseline gives 61,793-61,795 MiB (64.79 GB), 4.5 GB above the 60.26 GB budget, with 3,020 MiB free
- **WSL2 accounting** - llama.cpp's device query read 71,244 MiB free on the PRO 5000 where nvidia-smi reported 63,568 MiB used, so the CUDA runtime in this distro does not see the host reservation; the measured free figure is the real margin
- **Load** - the host 1-minute load average rose from 14.4 at level 1 to 33.1 at level 32; the load includes the server's 32 slots and foreign host work

### Ready time and stop

- **Ready** - launch at 2026-12-04T03:21:42Z, `/health` ok 174 s later; the log records `model loaded` at 2 min 51.71 s
- **Against one card** - the one-card load on 2026-12-03 took 159 s, so the pair adds 15 s, 9.4 percent
- **Stop** - SIGTERM to PID 1,103,883 at 2026-12-04T03:33Z; the process exited 9 s later, GPU 1 read 64 MiB, GPU 2 read 8,568 MiB against its 8,602 MiB baseline, and no `llama-server` remained
- **Not sampled** - GPU temperature and power; the loaded run lasted about 11 minutes, against the 30-minute thermal caution for the 300 W Max-Q

## Comparison

The pair beats the one-card bar on all four throughput metrics. The projection was written for a two-card server at `--n-cpu-moe 2`, and its evidence came from a different model.

| Metric | One card, 2026-12-03 | Two cards, 2026-12-04 | Ratio | Projection (twogpu.md) |
|---|---:|---:|---:|---:|
| Single-stream max tok/s | 30.51 | 40.87 | 1.34 | 38-57, central 47 |
| Single-stream mean tok/s | 25.53 | 35.02 | 1.37 | 38-57, central 47 |
| Aggregate max at 32 requests, tok/s | 109.8 | 179.1 | 1.63 | not projected |
| Aggregate mean at 32 requests, tok/s | 109.0 | 159.4 | 1.46 | not projected |

- **Projection caveat** - the 38-57 tok/s projection was arithmetic on this rig, but the two-card llama.cpp reports behind it (34.1-41.7 tok/s at 4.39 bpw, 46 normal, 75-130 with DSpark or MTP on 2 x RTX PRO 6000) are DeepSeek V4 Flash 284B and V4-Flash-0731, not V4.1 Flash-1017
- **Configuration caveat** - the projection assumed `--n-cpu-moe 2`; this server ran `--n-cpu-moe 6`, four more expert layers on the CPU, so the projection is an upper bound relative to this configuration
- **Landing** - the measured best round sits at the low end of the projected range and the mean falls below it; the central projection of 47 tok/s is 15 percent above the best round and 34 percent above the mean
- **Aggregate** - twogpu.md did not project the aggregate; the 179.1 max and 159.4 mean are the first two-card aggregate numbers for this checkpoint
- **Thread caveat** - the one-card single-stream bar ran at `-t 16`; the one-card aggregate bar ran on the server default of 32 threads, while the two-card sweep ran `-t 16`

## Verdict

The pair is worth serving for this checkpoint when both cards are free and the PRO 5000 can run at 95.9 percent of its memory. It beat the one-card bar by 1.34 to 1.63 times across single-stream and aggregate throughput, with 0 failures in 192 requests.

- **Best split** - `-ts 96,72` with `--n-cpu-moe 6`: blocks 0-23 on the PRO 6000 and blocks 24-39 plus output on the PRO 5000. It is the only configuration measured; 4 and 2 were not tried, so the decode cost of the four extra CPU expert layers is unknown
- **Baseline cost** - the 8,602 MiB host allocation removes 9.02 GB from the PRO 5000's 90-percent line, leaving 60.26 GB. The server allocated 64.79 GB, 4.5 GB over that budget, and held with 3.0 GiB free because WSL2's CUDA runtime does not see the host reservation
- **Baseline lever** - below 24, `--n-cpu-moe` applies only to blocks on CUDA0 under this split, so raising it from 6 cannot reduce the PRO 5000's use; the split boundary is the only weight lever for GPU 2, and any growth in the display allocation risks WDDM eviction
- **Serving limit** - temperature and power were not sampled, and the 11-minute run does not settle the 30-minute thermal caution for the Max-Q; the checkpoint's task-level quality at 2.25 bpw is still unmeasured

<!-- complete -->
