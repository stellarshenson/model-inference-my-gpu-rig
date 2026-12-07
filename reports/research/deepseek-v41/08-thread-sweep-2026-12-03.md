# DeepSeek V4.1 Flash-1017 ISTA 2.25 bpw: single-stream decode against CPU thread count, 2026-12-03

llama.cpp served the ISTA-DASLab IQ2_XS 2.25 bpw set with `--n-cpu-moe 20` on one RTX PRO 6000 and decoded one request at a time at `-t 1, 2, 4, 8, 16, 32` and `64`. The best mean was at 16 threads: 25.53 tok/s over three rounds, with a best round of 30.51 tok/s. The default thread count is 32, which measured 23.1 tok/s mean and 26.8 tok/s maximum in its baseline run, so the default does not match the best.

Every number below is measured on this workstation on 2026-12-03 unless the text labels it as a different model. Each row is one server load, a correctness reply of 4 to "What is 2+2? Answer with one number.", and three rounds of one request at 128 completion tokens and temperature 0. Round 1 carries the cold prefill; rounds 2 and 3 reuse the prefix cache. The TTFT mean includes all three rounds.

## Table

All figures in this table are measured here on 2026-12-03. The host CPU is a Threadripper PRO 7975WX, 32 physical cores and 64 logical threads, under WSL2.

| threads | requests | tok/s mean | tok/s max | tok/s per thread | TTFT mean s | verdict |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 3 | 3.36 | 4.19 | 3.36 | 15.25 | floor; unusable for serving |
| 2 | 3 | 5.73 | 7.05 | 2.87 | 8.37 | 1.71 times `-t 1` |
| 4 | 3 | 10.04 | 12.55 | 2.51 | 4.40 | 2.99 times `-t 1` |
| 8 | 3 | 16.48 | 20.05 | 2.06 | 2.40 | 4.90 times `-t 1`; 65% of the best |
| 16 | 3 | 25.53 | 30.51 | 1.60 | 1.23 | best mean and best single round |
| 32 | 3 | 23.65 | 26.97 | 0.74 | 1.08 | 7.4% below `-t 16` |
| 64 | 3 | 0.92 | 0.95 | 0.014 | 2.52 | collapse; not viable |
| 32 (default, no `-t`) | 3 | 23.1 | 26.8 | 0.72 | 1.23 | reference; 9.5% below `-t 16` |

- The default row is the separate baseline run in `tmp/workflows/deepseek-v41-ista225-test/l1-ncm20.md`; the baseline server log prints `n_threads = 32`, matching the physical core count
- The mean is the arithmetic mean of the three rounds; the max is the best round
- The 64-thread max of 0.95 and the 1-thread max of 4.19 have the same meaning as the other max values: the fastest of the three measured rounds

## Saturation

The curve rises with every doubling from 1 to 16 threads. Mean tok/s: 3.36, 5.73, 10.04, 16.48, 25.53. The marginal gains of each doubling:

| doubling | mean before | mean after | gain | gain percent |
|---|---:|---:|---:|---:|
| 1 to 2 | 3.36 | 5.73 | +2.37 | +70.5% |
| 2 to 4 | 5.73 | 10.04 | +4.31 | +75.2% |
| 4 to 8 | 10.04 | 16.48 | +6.44 | +64.1% |
| 8 to 16 | 16.48 | 25.53 | +9.05 | +54.9% |
| 16 to 32 | 25.53 | 23.65 | -1.88 | -7.4% |
| 32 to 64 | 23.65 | 0.92 | -22.73 | -96.1% |

The knee is at 16 threads. The 8-to-16 doubling adds the largest absolute gain and produces both the highest mean and the highest single round. The next doubling subtracts throughput, and 64 threads lose almost all of it. Mean tok/s per thread falls from 3.36 at 1 thread to 2.06 at 8, 1.60 at 16, 0.74 at 32 and 0.014 at 64.

The 16-versus-32 order is consistent across the measured rounds. The two steady rounds at 16 measured 29.17 and 30.51 tok/s; the two steady rounds at 32 measured 26.90 and 26.97; the separate default run measured 26.5 and 26.8. Both 16-thread rounds are above all four 32-thread rounds. Round 1 is prefill-bound and nearly equal at the two settings: 16.90 at 16 threads against 17.09 at 32 threads.

More than the physical 32 does not help. `-t 32` is the default and covers all physical cores, and it is 7.4% below 16 on the mean. `-t 64` covers all 64 SMT threads and collapses to 0.92 mean. The peak at 16 is half the physical core count, so one stream stops scaling before the physical cores are exhausted, and the SMT half of the machine adds nothing measurable.

The foreign CPU load is reported per run:

| run | /proc/loadavg, 1-minute |
|---|---|
| 1 | 13.97 minimum, 22.79 peak, 20.26 at the end |
| 2 | mean 23.27, minimum 21.21, maximum 24.82 |
| 4 | mean 13.96, 12.61 rising to 15.90 |
| 8 | mean 20.27, 19.02 rising to 21.71 |
| 16 | 22.4 rising to 25.7 |
| 32 | mean 26.25, 22.37 rising to 29.72 |
| 64 | mean 66.53, minimum 40.25, maximum 77.14 over 91 samples |
| 32 default (baseline) | 30.12 at the end of the bench, one sample |

The 64-thread run is the only one whose load never fell below 40 and whose mean load exceeded its own thread count by a wide margin. Its slowdown was already present in the correctness request before the bench, so the whole run was slow, not one round. The loadavg includes the server's own threads and other sessions running on GPUs 0 and 2, so it does not separate the server from foreign work. The 64-thread figure is therefore a floor under heavy host load, not an idle-host measurement of `-t 64`. Both effects point the same way: 64 threads on a 64-thread host share SMT siblings and compete with foreign runnable tasks, and llama.cpp's per-token thread barriers make the slowest thread set the pace.

Load does not explain the rest of the curve. The 16 and 32 runs had similar 1-minute ranges (22.4 to 25.7 against 22.37 to 29.72), so load does not explain why 16 beat 32. The 4-thread run had the lowest load of all (mean 13.96) and still followed the thread curve, so load does not explain the rise below the knee. The round-1 outliers in every row are cold prompt processing, not foreign load.

## Recipe consequence

Add `-t 16` to the serve command, where the command currently has no `-t`:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp/build/bin/llama-server -m /home/lab/models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf -ngl 99 -fit off -fa on --n-cpu-moe 20 --no-op-offload -lm none -c 131072 -b 2048 -ub 512 -np 32 -t 16 --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

The measured value at `-t 16` is 25.53 tok/s mean and 30.51 tok/s maximum, with steady rounds of 29.17 and 30.51. The default of 32 threads measured 23.1 mean and 26.8 maximum in the baseline run, and 23.65 mean and 26.97 maximum with an explicit `-t 32`. The default does not match the best: it is 9.5% below the `-t 16` mean against the baseline and 7.4% below against the explicit 32-thread run. The gain of `-t 16` over the default baseline is +10.5% on the three-round mean and +13.8% on the maximum.

One server run per thread count. The 16-versus-32 gap is 1.9 tok/s of mean and rests on six steady rounds, two at 16 and four at 32, all ordered the same way; a repeat is the check if that difference matters for a deployment.

## Different model, not in the table

On the deleted UD-Q4_K_XL set (`--n-cpu-moe 30`, Q6_K Engram through `--ple`), `-t 1` measured 3.04 and 3.05 tok/s in the two cached rounds, a three-round mean of 2.24 with a 0.63 tok/s cold first round, and a cold TTFT of 161.5 s (`tmp/workflows/deepseek-v41-threads/t1.md`, measured here on 2026-12-03). The model, split and command differ from the ISTA set, so this figure is not comparable with the rows above and is not part of the table.

Data: `logs/ista-thread-1.csv` through `logs/ista-thread-64.csv`, `logs/ista-thread-64.loadavg`, `logs/ista225-l1-ncm20.csv`, `logs/ista225-ncm20.log`, and the per-run records in `tmp/workflows/deepseek-v41-threads-ista/`.

<!-- complete -->
