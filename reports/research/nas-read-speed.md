# NAS shared-volume read speed

Date 2026-12-03. Scope: `/mnt/nas-shared` (NFSv3), the Windows/WSL port proxy and the Ugreen DXP6800 NAS. Evidence: `tmp/workflows/nas-read-speed/baseline.md` (measurements), `tmp/workflows/nas-read-speed/experiments.md` (mount-option tests), `reports/research/nas-read-speed-web.md` (literature).

Label convention: **measured** = taken inside this container on 2026-12-03; **claimed** = user-reported or external report, not reproduced here; **projected** = arithmetic over measured or claimed values, untested.

## Verdict

- The fastest measured configuration is the existing mount, unchanged: 1.323 MB/s on a single O_DIRECT stream (measured).
- The 6.8 MB/s 256 MB read from earlier today was not reproduced from this container (claimed).
- No mount-option change could be tested: `mount(2)` fails with EPERM in this container because CAP_SYS_ADMIN is absent (measured). There is no after-rate, so no option set is ranked by measurement.
- The immediate ceiling is the NFS client: `sunrpc.tcp_slot_table_entries=2`, 1 MiB per READ (measured). Throughput is 2 MiB divided by per-READ completion time; at the measured 792 ms that is 2.65 MB/s, and at the claimed 0.3 s it is 6.7 MB/s, which matches the claimed 6.8 MB/s.
- The second ceiling is the Windows user-mode port proxy (`iphlpsvc`), claimed at about 2 Gbps (about 250 MB/s) against about 20 Gbps direct in one iperf3 report.
- The NAS is not the limit: claimed CIFS reads of 420 to 800 MB/s.

## Topology

- Data path: container -> host WSL network namespace NFS client -> 172.23.255.253:2049 -> NAS LAN 192.168.1.2 -> disk (measured from `/proc/mountinfo` and `/proc/mounts`; the proxy step is inferred from the address pattern, not read from the Windows configuration).
- `/mnt/nas-shared`: NFSv3 over TCP, `rsize=1048576`, `wsize=1048576`, `soft`, `timeo=50` (5 s), `retrans=2`, `nolock`, `noacl`, `lookupcache=pos`, `sec=sys` (measured).
- Server address 172.23.255.253, export path `/` (measured).
- Seven shares use seven consecutive addresses 172.23.255.248 to 172.23.255.254, one per share; nas-shared uses .253 (measured). This matches a Windows/WSL-side NFS bridge with one endpoint per share.
- The mount is a propagated slave of the WSL host mount namespace (mountinfo master:489); the NFS client runs in the host network namespace, not in this container (measured).
- The container has no route to 172.23.255.0/24 and TCP connect to 172.23.255.253:2049 times out (measured). The container cannot run the mount.
- Direct NFS to the NAS LAN address is refused from the container: 192.168.1.2:2049 and :111 refused; ports 80, 443, 139 and 445 open (measured). Whether the WSL host itself can reach 192.168.1.2:2049 is untested.

## Measured rates before

Source file for all reads: `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017/model-00002-of-00048.safetensors`, 1,323,858,272 bytes (measured).

| Test | Rate | Basis |
|---|---|---|
| 1 MiB `dd` at offset 0 | 1.4 GB/s | measured, page cache |
| 1 MiB `dd` at offset 256 MiB | 342 MB/s | measured, page cache |
| 1 MiB `dd` at offsets 511 to 1000 MiB | 428 to 840 kB/s | measured, cold server reads |
| Stage A: buffered `dd` 512 MiB, single stream | 1.0 MB/s overall; 0.503 MB/s marginal from server | measured |
| Stage B: 8 parallel `dd` 64 MiB streams | 0.344 MB/s aggregate; every stream ended EIO | measured |
| Stage C: `dd` 256 MiB, O_DIRECT, `bs=1M` | 1.323 MB/s (1.26 MiB/s) | measured |
| 256 MB read earlier today | 6.8 MB/s | claimed |
| rsync copy | 2.0 MB/s, estimate 64 to 66 h | claimed |
| Earlier today | 4.1 MB/s, 0.85 MB/s, 65 kB/s with I/O errors | claimed |

Mountstats per interval (measured):

| Interval | READ ops | Retransmissions | Timeouts | Errors | Avg queue | Avg RTT |
|---|---|---|---|---|---|---|
| Stage A, 530.8 s | 509 | 132 | 0 | 0 | 1,318 ms | 2,817 ms |
| Stage B, 57.9 s | 52 | 43 | 27 | 27 | 4,155 ms | 2,052 ms |
| Stage C, 219.2 s | 256 | 0 | 0 | 0 | 13 ms | 792 ms |

- Stage C issued exactly 256 READ RPCs of 1 MiB, one per second of wall time; the 792 ms RTT equals 1.26 MiB/s for one synchronous stream (measured).
- Stage B drove the soft mount past `timeo=50,retrans=2` (about 15 s) and every stream returned EIO; the claimed 65 kB/s with I/O errors is the same failure mode (measured mechanism, claimed occurrence).
- Load average was 18 to 20 during the run: an unsloth DeepSeek V4.1 Flash GGUF download with 16 workers, a llama.cpp build, and a JupyterLab process reading the same mount (measured). All rates may be depressed by that load.

## Mount-option experiments (after)

Five option sets were attempted: `nconnect=8`, `nconnect=16`, `vers=4.1`, `rsize=262144`, and `nconnect=8` with 1 MiB transfers (measured attempts). Every one failed inside `mount(2)` with EPERM before any RPC reached the server. After-rate: not measured.

Cause (measured):

- Capability sets are `00000000a80405fb`; CAP_SYS_ADMIN is not present, and passwordless sudo inherits the same bounding set.
- `unshare -Ur -m` fails with EPERM (seccomp mode 2); `/dev/fuse` is absent.
- No mount path exists in this container. The existing mount was not disturbed, and no test mount remains.

The commands were run against `/mnt/nas-readtest` with source `172.23.255.253:/`. Logs: `mount-attempt-1.log` to `mount-attempt-5.log` in `tmp/workflows/nas-read-speed/`.

## Best mount options and exact command

No option set is ranked by measurement. The configuration below follows the literature (`nas-read-speed-web.md`) and is untested. Run it on the WSL host, which owns the mount namespace and the NFS client, not in this container.

```bash
# 1. Slot table first: it applies only to mounts made after it is set.
sudo sysctl -w sunrpc.tcp_slot_table_entries=128
sudo sysctl -w sunrpc.tcp_max_slot_table_entries=128

# 2. Remount with a hard mount and multiple TCP connections.
sudo umount /mnt/nas-shared
sudo mount -t nfs -o vers=3,proto=tcp,rsize=1048576,wsize=1048576,nconnect=4,nolock,hard,timeo=600,retrans=2 172.23.255.253:/ /mnt/nas-shared

# 3. Read-ahead after the mount exists.
echo 15360 | sudo tee /sys/class/bdi/$(mountpoint -d /mnt/nas-shared)/read_ahead_kb

# 4. Verify.
grep ' /mnt/nas-shared ' /proc/mounts
cat /proc/sys/sunrpc/tcp_slot_table_entries
cat /sys/class/bdi/$(mountpoint -d /mnt/nas-shared)/read_ahead_kb
```

- `umount` interrupts every process reading the mount; a JupyterLab server was reading a file from it during the baseline (measured). Stop such readers before the remount.
- `soft,timeo=50,retrans=2` gives up after about 15 s and returns EIO; use `hard` for a bulk copy (claimed mechanism, matches the measured Stage B EIO).
- `nconnect=4` first; test `nconnect=8` after 4 is stable (claimed recommendation). Through the proxy every connection shares one user-mode relay, so test nconnect separately.
- `rsize` and `wsize` stay at 1 MiB: already negotiated and already the client maximum (measured and claimed).
- If the direct path is proven open from the WSL host, replace 172.23.255.253 with 192.168.1.2 in the mount command. WSL2 NAT normally source-NATs to the host LAN address, which the NAS already permits (claimed). This path is untested.

Persistent forms (claimed): `/etc/sysctl.d/90-nfs.conf` with `sunrpc.tcp_slot_table_entries=128` and `sunrpc.tcp_max_slot_table_entries=128`; fstab line with the same mount options; the udev rule in `nas-read-speed-web.md` section 2 for `read_ahead_kb`.

## Where the ceiling is

- **Client, immediate cap (measured).** The mount has 2 RPC slots and 128 KiB read-ahead, both kernel defaults. With 1 MiB READs the client ceiling is 2 MiB per per-READ completion. At the measured 792 ms this is 2.65 MB/s; at the claimed 0.3 s it is 6.7 MB/s, matching the claimed 6.8 MB/s. The claimed 4.1 MB/s and 0.85 MB/s fit 0.5 s and 2.4 s completions. A single synchronous O_DIRECT stream cannot use even the 2 slots, which is why Stage C measured 1.323 MB/s.
- **Proxy, second cap (claimed).** `netsh interface portproxy` is a user-mode TCP relay in `iphlpsvc`, not kernel forwarding. One WSL2 iperf3 report claims about 2 Gbps through portproxy against about 20 Gbps direct, a 10x drop. About 250 MB/s is far above the current 1 to 7 MB/s, so the proxy is not the present limit; it is the next cap after the client defaults are fixed.
- **NAS, not the limit (claimed).** ComputerBase measured CIFS reads of 420.68 MB/s for a 5.9 GB file, 320.17 MB/s for a 15 GB folder, 761.46 MB/s on the SSD volume, and 1,055.91 MB/s with 2 x 10GbE link aggregation. No NFS-specific DXP6800 benchmark was found.
- The measured 792 ms to 2.8 s per 1 MiB READ is the symptom all three layers share: the 2-slot client amplifies each round trip, and the soft timeout turns a slow round trip into EIO.

## What to change on the Windows host if the proxy is the limit

- Check the proxy rules: `netsh interface portproxy show all` (claimed syntax). Each share has one rule.
- Test the direct path from the WSL host: `timeout 3 bash -c '</dev/tcp/192.168.1.2/2049'` (claimed). If it opens, mount 192.168.1.2 directly and drop the proxy.
- If direct routing fails, enable mirrored networking: `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`, Windows 11 22H2 or later, WSL 2.0 or later (claimed). It removes the NAT boundary and gives WSL2 the host LAN identity; it also changes firewall exposure.
- Replace the user-mode relay with kernel forwarding if the relay is saturated: RRAS/NAT, a Hyper-V external switch, or a small Linux router VM (claimed). Do not add another user-space relay (SSH, socat); it copies bytes in user space as well.
- Disable Large Send Offload version 2 on the `vEthernet (WSL)` adapter: `Disable-NetAdapterLso -Name "vEthernet (WSL)" -IncludeHidden` (claimed WSL2 low-throughput fix).
- Watch `iphlpsvc` CPU on the Windows host during a transfer; saturation confirms the relay is the cap (claimed method).

## What to change on the NAS if the proxy is the limit

- Confirm the NFS export and client rule permit the Windows host LAN address. UGOS is NFSv3 only, AUTH_SYS (claimed). Direct NFS on 192.168.1.2:2049 is refused from this container (measured); a host-side test decides whether that is the container source address or the NAS export rule.
- Raise nfsd threads: the Linux default is 8, low for a 10GbE server (claimed).
- Check for competing NAS work: RAID scrub or rebuild, indexing, antivirus, containers, background copy jobs (claimed checklist).
- SMB is open on 192.168.1.2:445 and :139 (measured) and has claimed read capability of 420 to 800 MB/s. A CIFS mount from the WSL host or Windows is the fallback with demonstrated NAS throughput.

## Copy time for 510 GB

510 GB decimal (510 x 10^9 bytes). A 510 GiB figure is 7.4 percent larger.

| Rate | Basis | Time |
|---|---|---|
| 65 kB/s | claimed, with I/O errors | about 91 days |
| 1.0 MB/s | measured, Stage A buffered | 142 h (5.9 days) |
| 1.323 MB/s | measured, Stage C O_DIRECT | 107 h (4.5 days) |
| 2.0 MB/s | claimed, rsync | 71 h (3.0 days); the request's 64 to 66 h implies 2.15 to 2.21 MB/s |
| 6.8 MB/s | claimed, best observed today | 21 h |
| 169 MB/s | projected, 128 slots x 1 MiB at the measured 792 ms RTT, latency assumed unchanged | 50 min |
| 250 MB/s | claimed proxy ceiling (about 2 Gbps) | 34 min |

- At the best measured rate today the 510 GB copy takes 107 h, which is why a 510 GB copy is dead on this mount.
- At the best claimed observed rate, 6.8 MB/s, it takes 21 h.
- If the recommended untested configuration reaches its projection, the copy takes about 50 min; the claimed proxy ceiling of about 250 MB/s bounds it at about 34 min. Both are untested.

## Evidence

- `tmp/workflows/nas-read-speed/baseline.md` - topology, rates, mountstats, logs index
- `tmp/workflows/nas-read-speed/experiments.md` - five mount attempts, cause, candidate command
- `reports/research/nas-read-speed-web.md` - literature and sources, 21 references
- `tmp/workflows/nas-read-speed/mountstats-*.txt`, `A-single.log`, `B-parallel-*.log`, `C-odirect.log`, `mount-attempt-*.log`

<!-- complete -->
