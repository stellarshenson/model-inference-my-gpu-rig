# DeepSeek V4.1 Flash - workstation survey

Survey of the workstation for serving a 500 GB-class mixture-of-experts model with experts split across GPU VRAM, host RAM and disk. Inventory and measurements ran on 2026-10-16 between 18:43 and 18:57 (local time, UTC+2); the 18:43-18:50 results come from the first run's logs and were reused, the 18:53-18:57 results are new. Every measured number below was measured by this survey on this workstation unless the row says otherwise.

## Summary

- **VRAM** - the RTX PRO 6000 Max-Q (index 1) and the RTX PRO 5000 72GB (index 2) are published at 1,792 and 1,344 GB/s; at 18:53 about 69.9 GiB was free on the PRO 6000 (another project holds 26,336 MiB) and about 68.8 GiB on the PRO 5000 after a 2 GiB display reserve
- **PCIe, one card at a time** - pinned host-to-device copies measured 56.7 GB/s on the PRO 6000 (Gen5 x16) and 28.8 GB/s on the PRO 5000 (Gen5 x8), about 90% of the link rate in both cases; pageable copies measured 10.5-12.6 GB/s on both cards
- **PCIe, both cards at the same time** - the two links share an upstream limit: the sum measured 71.7-73.2 GB/s against 83.6-84.9 GB/s for the two cards measured alone in the same runs; the PRO 5000 kept its 28.8 GB/s and the PRO 6000 fell to 44.1-44.6 GB/s (two runs)
- **Host RAM** - 149.6 GB/s best read with 32 threads on a 4 GiB buffer, 18.5 GB/s with one thread
- **Disk** - the cache disk is a Hyper-V virtual disk; sequential direct reads measured 3.3-4.2 GB/s; no NVMe device is visible from WSL2
- **Pinned host memory** - 46.84 GiB pinned in one allocation is proven on this host (Strata); the limit was not probed
- **PRO 6000 background load** - the 43-46% / 195 W load seen at 18:46 with no WSL process cannot be isolated any more: since about 18:48 another project's process (pid 1591809) runs on the card, and bursts of 32-60% utilization at 195-236 W alternate with idle phases; the two sources cannot be told apart from WSL

## Corrections to the 2026-09-15 note

The prior note is `references/[research] DeepSeek V4.1 Flash.md`.

| Item | Prior note or task brief | Found on 2026-10-16 | Source |
|---|---|---|---|
| RTX PRO 5000 72GB | "not yet installed" | installed at nvidia-smi index 2, 73,415 MiB, PCIe Gen5 x8 of x16, drives the display | `nvidia-smi --query-gpu=...` (gpu log) |
| Free space on the cache disk | 1.2 TB | 1.3 TB available of 2.5 TB (49% used) | `df -h /home/lab/.cache` (disks log) |
| torch in the base conda python3 | 2.12.0+cu130 (task brief) | 2.14.1+cu130, CUDA 13.0, cuDNN 92400 | `/opt/conda/bin/python3 -c "import torch; ..."` (gpu log) |
| Cache disk type | "NVMe" | Hyper-V virtual disk `sdd` (vendor Msft, model Virtual Disk); the physical drive model is not visible | `lsblk`, `/sys/block/sd*/device/model` (disks log) |
| `/dev/shm` | not stated | 64 MiB; round E23 needed it remounted to 4 GiB for NCCL, and that remount does not survive a restart | `df -h /dev/shm` (memory log); `docs/experiments/quantized-inference-experiments.md` line 1345 |
| L3 cache | not stated | lscpu reports 32 MiB in 1 instance under Hyper-V; AMD publishes 128 MB for the 7975WX | `lscpu` (cpu log); AMD spec page, see Sources |

## Environment

| Property | Value | Source command |
|---|---|---|
| Kernel | 6.18.54.1-microsoft-standard-WSL2 | `uname -a` (memory log) |
| Container | Docker container on WSL2: `/.dockerenv` exists, PID 1 is `tini -- jupyterhub-singleuser`, cgroup `memory.max` is `max` | `ls -la /.dockerenv`, `ps -p 1`, `cat /sys/fs/cgroup/memory.max` (memory log) |
| Windows drive | `/mnt/c` is not mounted in this container | `ls /mnt/c` (memory log) |
| NVIDIA driver | KMD 616.92, NVIDIA-SMI 615.71.08, CUDA UMD version 13.4 | `nvidia-smi` header (gpu log) |
| CUDA toolkit | nvcc 13.2.86 at `/usr/local/cuda/bin/nvcc` | `nvcc --version` (gpu log) |
| PyTorch | 2.14.1+cu130 in `/opt/conda/bin/python3` | gpu log |

## GPUs

All three cards are sm_120. `nvidia-smi topo -m` prints "nvidia-smi topo is not supported on WSL.", so the PCIe topology between the cards is not visible.

| Index | Name | UUID | PCI bus id | VBIOS |
|---|---|---|---|---|
| 0 | NVIDIA RTX PRO 4000 Blackwell | GPU-58ae1f45-295c-681b-60ad-843265f52997 | 00000000:21:00.0 | 98.03.9a.00.02 |
| 1 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5 | 00000000:E1:00.0 | 98.02.6a.00.03 |
| 2 | NVIDIA RTX PRO 5000 72GB Blackwell | GPU-1223ff00-ce71-874f-592e-a4429e9f47ba | 00000000:E2:00.0 | 98.02.9f.00.01 |

| Index | PCIe gen max / current | Width max / current | Power limit | Max SM clock | Max memory clock | Memory total | Memory used 18:43 | Memory used 18:53 | Published memory bandwidth |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 5 / 5 | 16 / 16 | 145 W | 3,090 MHz | 14,001 MHz | 24,467 MiB | 20,490 MiB | 20,490 MiB | 672 GB/s [1] |
| 1 | 5 / 5 | 16 / 16 | 300 W | 3,090 MHz | 14,001 MHz | 97,887 MiB | 1,030 MiB | 26,336 MiB | 1,792 GB/s [2] |
| 2 | 5 / 5 | 16 / 8 | 300 W | 3,090 MHz | 14,001 MHz | 73,415 MiB | 917 MiB | 917 MiB | 1,344 GB/s [3] |

- Source of the first table and the measured columns: `nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,power.limit,clocks.max.sm,clocks.max.mem,memory.total,memory.used --format=csv` and `nvidia-smi --query-gpu=index,driver_version,vbios_version,... --format=csv` (logs `deepseek-v41-survey-gpu.log`, `deepseek-v41-survey-gpu-load.log`)
- `pcie.link.gen.hostmax` reports 5 for all three slots (gpu log)
- The PRO 5000 link stayed at Gen5 x8 before and after its copy test (pcie-copy-pro5000 log)
- The published bandwidth column is claimed by NVIDIA; the NVIDIA page for the PRO 5000 gives one figure for the 48 GB and 72 GB variants

### Free VRAM for this model at survey time

| Card | Free at 18:53 | Reserve | Usable (estimate) |
|---|---|---|---|
| PRO 6000 (index 1) | 71,551 MiB (69.9 GiB) | none; the other project's 26,336 MiB is not ours to stop | 69.9 GiB while that process runs, about 94.6 GiB without it (97,887 − 1,030 MiB) |
| PRO 5000 (index 2) | 72,498 MiB (70.8 GiB) | about 2 GiB for the Windows display | about 68.8 GiB |
| PRO 4000 (index 0) | 3,977 MiB | held by another project | 0 |

### Load on the cards

The first run saw 43-46% utilization and 195.7-197.7 W on the PRO 6000 at 18:46 with 1,030 MiB used and no WSL process on the card. At 18:53-18:57 the card carried a different, WSL-visible load.

| Time | PRO 6000 utilization | PRO 6000 power | PRO 6000 memory used | Visible process | Source |
|---|---|---|---|---|---|
| 18:46:48-18:46:59 | 43-46% | 195.7-197.7 W | 1,030 MiB | none | pcie-copy log |
| 18:53:19 | 0% | 23.3 W | 26,336 MiB | pid 1591809 | `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw --format=csv` (not logged) |
| 18:53:34-18:53:39 (6 samples, 1 s apart) | 39-59% | 204.6-225.3 W, P1, SM 2,197-2,250 MHz | 26,336 MiB | pid 1591809 | gpu-load log |
| 18:56:12-18:57:28 (500 ms samples) | bursts of about 10 s at 32-60% and 195-236 W, separated by idle phases at 0% | | 26,336 MiB | pid 1591809 | pcie-concurrent-repeat-smi log |

- pid 1591809 is `.venv-moge/bin/python src/smoke.py saint` at 101% CPU; `ps` gave an elapsed time of 05:08 at 18:53:40, so it started at about 18:48:32, after the 18:46 observation (`ps -eo pid,pcpu,rss,etime,args --sort=-pcpu`, gpu-load log)
- The `nvidia-smi` process table lists pid 1591809 on all three cards (GPU 0, 1 and 2); per-process memory is "N/A" under WSL (`nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv`, gpu-load log)
- Whether the 18:46 load (no WSL process, 1,030 MiB) is still present cannot be decided: its utilization and power match the bursts seen since pid 1591809 started, per-process utilization is not reported under WSL, and a Windows-side process is not visible from WSL
- The PRO 4000 stayed at 0% and 3.5-4.9 W (P8) with 20,490 MiB held since 18:43, before pid 1591809 started, so the holder of that memory is not visible from this container
- The PRO 5000 stayed at 1-2% and 23-26 W (P8) outside this survey's copy tests
- Host load average at 18:53:40 was 22.53 / 23.13 / 23.41 on 64 logical CPUs (`cat /proc/loadavg`, gpu-load log)

## CPU

| Property | Value | Source |
|---|---|---|
| Model | AMD Ryzen Threadripper PRO 7975WX 32-Cores (family 25, model 24) | `lscpu` (cpu log) |
| Sockets / cores / threads | 1 / 32 / 64 | `lscpu`, `nproc` |
| NUMA nodes | 1 (node0 CPUs 0-63) as presented by Hyper-V | `lscpu`, `ls /sys/devices/system/node/` |
| L1d / L1i / L2 | 1 MiB / 1 MiB / 32 MiB (32 instances each) | `lscpu` |
| L3 | 32 MiB in 1 instance as reported under Hyper-V; 128 MB claimed by AMD [4] | `lscpu`; [4] |
| Memory platform | 8 DDR5 RDIMM channels, up to 5,200 MT/s, claimed by AMD [4]; the DIMM population is not visible (no `/sys/class/dmi/id`, no `dmidecode`) | [4]; `ls /sys/class/dmi/id`, `which dmidecode` |
| PCIe lanes | 128 PCIe 5.0 lanes (148 total, 144 usable), claimed by AMD [4] | [4] |
| Hypervisor | Microsoft, full virtualization | `lscpu` |

| Flag | Present | Flag | Present |
|---|---|---|---|
| avx512f | yes | amx_tile | no |
| avx512_bf16 | yes | amx_bf16 | no |
| avx512_vnni | yes | amx_int8 | no |
| avx512_fp16 | no | avx_vnni | no |
| avx512bw | yes | avx512vl | yes |
| avx2 | yes | | |

Source: `grep -o` over the flags line of `/proc/cpuinfo` (cpu log). CPU-side expert kernels on this host have AVX-512 BF16 and VNNI paths; AMX kernels (Intel) do not apply.

## Memory

| Property | Value | Source |
|---|---|---|
| MemTotal | 527,649,344 kB (503.2 GiB) | `/proc/meminfo` at 18:43 (memory log) |
| MemAvailable | 470,347,960 kB (448.6 GiB) | `/proc/meminfo` |
| MemFree / Cached | 71,087,104 kB (67.8 GiB) / 363,058,076 kB (346.2 GiB) | `/proc/meminfo` |
| Mlocked / Unevictable | 0 kB / 0 kB | `/proc/meminfo` |
| HugePages_Total / Free / Rsvd / Surp | 0 / 0 / 0 / 0, Hugepagesize 2,048 kB | `/proc/meminfo` |
| Transparent hugepages | enabled `[madvise]`, defrag `[madvise]` | `/sys/kernel/mm/transparent_hugepage/{enabled,defrag}` |
| Locked-memory limit | unlimited (soft and hard) | `ulimit -l`, `ulimit -Hl` |
| `/dev/shm` | 64 MiB tmpfs, 4.4 MiB used | `df -h /dev/shm` |
| Swap | 128 GiB on `/dev/sdc`, 589 MiB used; swappiness 60 | `swapon --show`, `/proc/sys/vm/swappiness` |
| `.wslconfig` | not readable: `/mnt/c` is not mounted in this container, `/mnt/c/Users/*/.wslconfig` does not exist here, and `/etc/wsl.conf` is absent | `ls /mnt/c/Users/*/.wslconfig`, `cat /etc/wsl.conf` |
| Container memory limit | none (`memory.max` = `max`) | `cat /sys/fs/cgroup/memory.max` |

### Pinned host memory

The limit was not probed. Known evidence from this host:

| Engine | Host memory | Pinned | Source |
|---|---|---|---|
| Strata (Qwen3.8-Flash-Next) | 46.84 GiB expert arena, engine resident set 52-53 GB | yes: the engine logged `cudaHostRegister PORTABLE ok` for the arena; it also logged "MAP_HUGETLB unavailable (needed 23983 2 MiB pages, vm.nr_hugepages=0)" | `docs/recipes/r13-qwen38-flash-next-strata.md` lines 54, 60-61 |
| FreeToken (Qwen3.8-Flash-Next) | 63.3 GiB of expert banks held in host RAM | the recipe records "no pinned-memory error under WSL2"; it does not state how much of the 63.3 GiB was pinned | `docs/recipes/r11-qwen38-flash-next-freetoken.md` line 27 |
| This survey | 2 GiB pinned buffer per process, two processes at the same time | yes (`is_pinned()` True) | pcie-copy and pcie-concurrent logs |

FreeToken PR #233 (probe the real WSL pin budget instead of assuming 40% of RAM) is open according to the same recipe (line 45).

## Disks

| Property | Value | Source |
|---|---|---|
| Device holding `/home/lab/.cache` | `/dev/sdd`, ext4, Docker volume `stellars-tech-ai-workbench_jupyterlab_konrad-2ejelen_cache`; the same device holds `/home` and `/home/lab/workspace` | `findmnt -T /home/lab/.cache`, `mount` (disks and memory logs) |
| `/dev/sdd` | 2.5 TB, vendor Msft, model Virtual Disk, 4,096-byte physical sectors, max_hw_sectors_kb 8,192, nr_requests 5,068 | `lsblk`, `/sys/block/sdd/device/{vendor,model}` |
| Free space | 1.3 TB available, 1.2 TB used, 49% (`/` overlay shows the same figures) | `df -h / /home/lab/.cache /mnt/nas-shared` |
| Other virtual disks | `sdc` 128 GB swap, `sdf` 1 TB not mounted, `sda` 722.9 MB, `sdb` 97 MB, `sde` 140 MB | `lsblk` |
| NVMe model | not visible: no `/dev/nvme*`; every block device is a Hyper-V virtual disk; the rotational flag is 1 on all of them, which describes the virtual device, not the physical medium | `ls /dev/nvme*`, `/sys/block/sd*/queue/rotational` |
| `/mnt/nas-shared` | NFS v3, soft mount, 22 TB, 6.4 TB used, 16 TB available | `df -h`, `mount` |

## Measurements

GB = 10^9 bytes. All copies use `/opt/conda/bin/python3` with torch 2.14.1+cu130 and `CUDA_DEVICE_ORDER=PCI_BUS_ID` plus `CUDA_VISIBLE_DEVICES` exported before the import; each script confirmed `torch.cuda.get_device_name(0)` before measuring. Script sources are printed in the logs.

### Host RAM bandwidth

Method: torch CPU tensors, two 4 GiB float32 arrays, 5 repetitions per thread count; read = `src.sum()`, copy = `dst.copy_(src)` counted as read plus write bytes. Measured 18:45 by the first run (`timeout 110 /opt/conda/bin/python3 scratchpad/ram_bw.py`, log `deepseek-v41-survey-ram-bw.log`). The host load during this test was not recorded.

| Threads | Read best | Read median | Copy best | Copy median |
|---|---|---|---|---|
| 1 | 18.5 | 18.1 | 21.1 | 20.5 |
| 8 | 74.6 | 68.9 | 87.9 | 73.1 |
| 16 | 131.0 | 122.4 | 122.0 | 111.2 |
| 32 | 149.6 | 135.9 | 132.7 | 128.7 |
| 64 | 130.6 | 109.5 | 122.4 | 113.1 |

Values in GB/s. A check with the same reductions on a 16 MiB cache-resident buffer reached 735.5 GB/s (sum) and 757.6 GB/s (amax) at 32 threads against 144.8 and 143.0 GB/s on 4 GiB, so the 4 GiB figures are limited by memory, not by the reduction kernel (`scratchpad/ram_bw_check.py`, same log). If all 8 channels hold DDR5-5200, the platform peak is 8 × 5,200 MT/s × 8 bytes = 332.8 GB/s (estimate from [4]); the best measured read is 45% of that figure.

### Disk sequential read

Method: `timeout 115 dd if=/home/lab/.cache/strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf of=/dev/null bs=64M count=256 iflag=direct` with the `skip=` value below; the file is 54,817,524,224 bytes; nothing was written. Measured 18:45:57-18:46:18 by the first run (log `deepseek-v41-survey-nvme-read.log`).

| Run | Offset | Bytes | Time | Rate |
|---|---|---|---|---|
| 1 | 0 | 16 GiB | 5.133 s | 3.3 GB/s |
| 2 | 16 GiB (`skip=256`) | 16 GiB | 4.722 s | 3.6 GB/s |
| 3 | 32 GiB (`skip=512`) | 16 GiB | 4.070 s | 4.2 GB/s |
| 4 | 0 (`skip=0`, repeat of run 1) | 16 GiB | 4.862 s | 3.5 GB/s |

`iflag=direct` bypasses the Linux page cache. Run 4 re-read the range of run 1 at a similar rate, which gives no sign that the Windows host cached the virtual disk file. This is one sequential stream with 64 MiB blocks; parallel or expert-sized random reads were not measured.

### Host-device copies, one card at a time

Method: 2 GiB pinned and 2 GiB pageable host buffers, one warm-up copy, then 10 synchronous copies per direction (`copy_` followed by `torch.cuda.synchronize()`), timed with `time.perf_counter`. Aggregate = 10 × 2 GiB divided by the wall time of the 10 copies.

| Card | Direction, buffer | Min | Median | Max | Aggregate |
|---|---|---|---|---|---|
| PRO 6000, Gen5 x16 | H2D pinned | 56.42 | 56.72 | 56.92 | 56.69 |
| PRO 6000 | D2H pinned | 56.10 | 56.19 | 56.37 | 56.19 |
| PRO 6000 | H2D pageable | 8.39 | 12.10 | 12.60 | 11.17 |
| PRO 6000 | D2H pageable | 9.95 | 10.49 | 10.97 | 10.47 |
| PRO 6000 | D2D copy, read + write bytes | 1,017.65 | 1,107.10 | 1,161.04 | 1,092.58 |
| PRO 5000, Gen5 x8 | H2D pinned | 28.81 | 28.84 | 28.86 | 28.84 |
| PRO 5000 | D2H pinned | 28.63 | 28.67 | 28.69 | 28.66 |
| PRO 5000 | H2D pageable | 11.86 | 12.26 | 14.13 | 12.63 |
| PRO 5000 | D2H pageable | 9.79 | 10.96 | 11.48 | 10.77 |
| PRO 5000 | D2D copy, read + write bytes | 947.01 | 1,076.91 | 1,092.37 | 1,055.10 |

Values in GB/s.

- PRO 6000: measured 18:46:48-18:46:59 by the first run, `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; timeout 110 /opt/conda/bin/python3 scratchpad/pcie_bw.py`, device name "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", bus 225 (0xE1), 1,030 MiB used and 43-46% utilization from an unidentified load at the time (log `deepseek-v41-survey-pcie-copy.log`)
- PRO 5000: measured 18:54:02-18:54:12 by this run, same script with only the device-name check changed, `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2; timeout 110 /opt/conda/bin/python3 -c "<script>" 'RTX PRO 5000'`, device name "NVIDIA RTX PRO 5000 72GB Blackwell", bus 226 (0xE2), 71.67 GiB total (log `deepseek-v41-survey-pcie-copy-pro5000.log`)
- The PCIe 5.0 rate is 32 GT/s per lane with 128b/130b encoding, 3.94 GB/s per lane per direction, so 63.0 GB/s for x16 and 31.5 GB/s for x8 (computed); pinned copies reached 90.0% (PRO 6000) and 91.6% (PRO 5000) of those figures
- The D2D figure is a `copy_` between two device buffers, not a peak-bandwidth kernel; it reaches 61% (PRO 6000) and 79% (PRO 5000) of the published bandwidth

### Host-to-device copies on both cards at the same time

Method: a parent process (no torch import) starts one worker process per card with a common wall-clock start time 15 s ahead. Each worker allocates a 2 GiB pinned host buffer and a 2 GiB device buffer, does one warm-up copy, waits for the start time, then runs synchronous pinned H2D copies for 4 s and records the start and end of each copy with `time.time()`. The same parent first runs each card alone with the same worker. For the joint run, the overlap window is from the later first-copy start to the earlier last-copy end; only copies wholly inside the window count. Command: `WORKER="<worker>" timeout 115 /opt/conda/bin/python3 -c "<parent>"`; sources in the log.

| Run | PRO 6000 alone | PRO 5000 alone | PRO 6000 joint | PRO 5000 joint | Joint sum | Alone sum | Overlap window | Start skew |
|---|---|---|---|---|---|---|---|---|
| 1 (18:54:59-18:55:59) | 57.32 (median 57.54) | 27.61 (median 28.82) | 44.59 (median 43.91) | 28.64 (median 28.65) | 73.23 | 84.93 | 3.998 s | 0.5 ms |
| 2 (18:56:12-18:57:13) | 57.20 (median 57.34) | 26.40 (median 28.85) | 44.14 (median 44.19) | 27.59 (median 28.83) | 71.73 | 83.61 | 4.038 s | 0.0 ms |

Values in GB/s; the first figure in each cell is the aggregate over the span, the median is per copy. Logs: `deepseek-v41-survey-pcie-concurrent.log` (run 1), `deepseek-v41-survey-pcie-concurrent-repeat.log` (run 2, identical sources), `deepseek-v41-survey-pcie-concurrent-repeat-smi.log` (500 ms `nvidia-smi` samples during run 2).

- Both runs give the same result: the joint sum is 71.7-73.2 GB/s, 11.7-11.9 GB/s (about 14%) below the sum of the cards alone
- The PRO 5000 (x8) keeps its alone rate; the PRO 6000 (x16) loses 22-23% (median per copy 57.3-57.5 → 43.9-44.2 GB/s)
- The test shows a shared limit upstream of the two slots for simultaneous host-to-device traffic; it cannot show where the limit sits (CPU root complex, host-memory read path for DMA, or the WSL2 GPU paravirtualization layer), because `nvidia-smi topo` is not available under WSL
- Disturbance: in run 2 the 500 ms samples show the PRO 6000 at 99% and about 100 W during the joint window (18:57:08.5-18:57:12.5), the same signature as its alone window, and the background bursts (32-60%, 195-236 W) fell outside both PRO 6000 windows; run 1 had no parallel sampling. PCIe traffic of pid 1591809 or of any Windows-side process is not observable from WSL
- Not measured: device-to-host copies on both cards at the same time, and bidirectional traffic

## Bandwidth tiers for a decode-speed estimate

| Tier | Figure to use | Status | Source |
|---|---|---|---|
| VRAM, PRO 6000 | 1,792 GB/s published; about 1,140-1,170 GB/s effective in decode | published by NVIDIA; effective figure derived by this project from a 72B Q4_K_M (about 41 GB) decode at 28.5 tok/s | [2]; `docs/experiments/quantized-inference-experiments.md` lines 1345, 1436 (E22-H73) |
| VRAM, PRO 5000 | 1,344 GB/s published; about 855-878 GB/s effective | published by NVIDIA; effective figure is an estimate that scales the PRO 6000 ratio (0.64-0.65) to the published figure | [3]; this report |
| PCIe, PRO 6000 alone | 56.7 GB/s H2D, 56.2 GB/s D2H pinned; 11.2 / 10.5 GB/s pageable | measured, this survey | pcie-copy log |
| PCIe, PRO 5000 alone | 28.8 GB/s H2D, 28.7 GB/s D2H pinned; 12.6 / 10.8 GB/s pageable | measured, this survey | pcie-copy-pro5000 log |
| PCIe, both cards H2D at once | 71.7-73.2 GB/s total: PRO 6000 44.1-44.6, PRO 5000 27.6-28.6 | measured, this survey, two runs | pcie-concurrent logs |
| Card to card | no peer-to-peer; NCCL through host shared memory, busbw 25.5-25.8 GB/s, 74 us latency floor; needs `/dev/shm` larger than the current 64 MiB | measured by this project, round E23 (PRO 4000 + PRO 6000) | `docs/experiments/quantized-inference-experiments.md` lines 1345-1346 |
| Host RAM read | 149.6 GB/s best, 135.9 GB/s median at 32 threads; 18.5 GB/s at 1 thread; 332.8 GB/s platform peak if 8 channels of DDR5-5200 are populated | measured, this survey (4 GiB buffer); peak is an estimate from AMD's figures | ram-bw log; [4] |
| Disk read | 3.3-4.2 GB/s sequential, one stream, 64 MiB direct reads | measured, this survey | nvme-read log |
| Pinned host memory | at least 46.84 GiB in one allocation | measured by this project (Strata recipe r13); limit not probed | `docs/recipes/r13-qwen38-flash-next-strata.md` line 54 |

## Logs

All under `/home/lab/workspace/learning/projects/gpu-benchmark/logs/`.

| Log | Content | Written |
|---|---|---|
| `deepseek-v41-survey-cpu.log` | lscpu, flags, NUMA | first run, 18:43 |
| `deepseek-v41-survey-disks.log` | lsblk, df, findmnt, device models | first run, 18:43 |
| `deepseek-v41-survey-gpu.log` | nvidia-smi inventory, driver, nvcc, torch | first run, 18:43-18:50 |
| `deepseek-v41-survey-memory.log` | free, meminfo, ulimit, shm, THP, swap, container | first run, 18:43 |
| `deepseek-v41-survey-ram-bw.log` | host RAM bandwidth | first run, 18:45 |
| `deepseek-v41-survey-nvme-read.log` | disk sequential read | first run, 18:46 |
| `deepseek-v41-survey-pcie-copy.log` | PRO 6000 copies | first run, 18:46 |
| `deepseek-v41-survey-gpu-load.log` | utilization, power, processes for all cards | this run, 18:53 |
| `deepseek-v41-survey-pcie-copy-pro5000.log` | PRO 5000 copies | this run, 18:54 |
| `deepseek-v41-survey-pcie-concurrent.log` | joint H2D run 1 | this run, 18:55 |
| `deepseek-v41-survey-pcie-concurrent-repeat.log` | joint H2D run 2 | this run, 18:56-18:57 |
| `deepseek-v41-survey-pcie-concurrent-repeat-smi.log` | 500 ms nvidia-smi samples during run 2 | this run, 18:56-18:57 |

## Sources

All web sources were read on 2026-10-16.

1. NVIDIA RTX PRO 4000 Blackwell product page: 24 GB GDDR7 with ECC, 672 GB/sec, 145 W - https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4000/
2. NVIDIA RTX PRO 6000 Blackwell Max-Q product page: 96 GB GDDR7 with ECC, 1,792 GB/sec, 300 W - https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/
3. NVIDIA RTX PRO 5000 Blackwell product page: 48 GB and 72 GB GDDR7 with ECC, 1,344 GB/sec, 300 W - https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-5000/
4. AMD Ryzen Threadripper PRO 7975WX specifications: 32 cores, 128 MB L3, DDR5 RDIMM, 8 channels, up to 5,200 MT/s, PCIe lanes 148 total / 144 usable / 128 PCIe 5.0 - https://www.amd.com/en/products/processors/workstations/ryzen-threadripper/7000-wx-series/amd-ryzen-threadripper-pro-7975wx.html; two direct fetches timed out, so these figures come from a web search result that quoted this page
<!-- complete -->
