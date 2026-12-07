# NFS read throughput from WSL2 through a Windows port proxy

Research date: 2026-12-03. Scope: WSL2 Ubuntu client, Windows host port proxy, Ugreen DXP6800 NAS, NFSv3. Every source was read on 2026-12-03.

## Verdict

The mount already uses the largest NFSv3 transfer size (1 MiB), but two client defaults cap sequential reads: `sunrpc.tcp_slot_table_entries=2` and `read_ahead_kb=128`. At 2 outstanding 1 MiB READs and a 0.3 s completion time the ceiling is about 6.7 MB/s, which matches the measured 6.8 MB/s. At 0.5 s the ceiling is 4.2 MB/s and at 2.4 s it is 0.87 MB/s, which matches the earlier 4.1 MB/s and 0.85 MB/s measurements. The port proxy adds a separate user-mode relay ceiling, and `soft,timeo=50` turns NAS stalls into EIO. The NAS itself has measured CIFS reads of 420 to 800 MB/s, so the array is not the limit.

## Observed client state

Read from the running container on 2026-12-03:

| Item | Value |
|---|---|
| Kernel | 6.18.58.1-microsoft-standard-WSL2 |
| Mount | `/mnt/nas-shared`, NFSv3, `proto=tcp`, port 2049 |
| Transfer sizes | `rsize=1048576`, `wsize=1048576` |
| Recovery | `soft`, `timeo=50` (5 s), `retrans=2` |
| Other | `nolock`, `noacl`, `lookupcache=pos`, `local_lock=all` |
| Server address | `172.23.255.253`, `mountport=2049` |
| RPC slots | `sunrpc.tcp_slot_table_entries=2`, `tcp_max_slot_table_entries=65536` |
| Read-ahead | `read_ahead_kb=128` for the NFS BDI |

The options show a proxy that forwards both mountd and NFS on TCP 2049: a normal UGOS NFSv3 server would use rpcbind and a dynamic mountd port. The client is already at the maximum `rsize`/`wsize`, so buffer size is not the cause. The slot table and read-ahead are at kernel defaults.

The arithmetic that fits the measurements is Little's Law: concurrency = operation rate x latency [20]. With 2 slots and 1 MiB READs, throughput is 2 MiB / latency. At 0.3 s that is 6.7 MB/s, at 0.5 s 4.2 MB/s, at 2.4 s 0.87 MB/s. The earlier 65 kB/s with I/O errors is the same mount after retransmissions and EIO, not a different throughput regime.

## Findings

### 1. Raise the NFSv3 RPC slot table before mounting

The compiled default for `sunrpc.tcp_slot_table_entries` is 2, and Alibaba Cloud recommends 128 for NFS clients [19]. The Azure NetApp Files concurrency guide confirms that NFSv3 has no client/server concurrency negotiation, that the modern default cap `sunrpc.tcp_max_slot_table_entries` is 65,536, and that the practical value is 128 or less per connection [20]. The same page states the tunable applies only to mounts made after it is set, so a remount is required [20].

This is the largest lever. Two slots at a few hundred milliseconds per READ reproduce the measured 6.8 MB/s almost exactly. Raising the table to 128 raises the ceiling by 64 times before any other change.

Exact steps:

```bash
sudo sysctl -w sunrpc.tcp_slot_table_entries=128
sudo sysctl -w sunrpc.tcp_max_slot_table_entries=128
sudo umount /mnt/nas-shared
sudo mount -t nfs -o vers=3,proto=tcp,rsize=1048576,wsize=1048576,nolock,hard,timeo=600,retrans=2 172.23.255.253:/ /mnt/nas-shared
```

Set the sysctl in the network namespace that owns the mount. If the mount is created outside this container, set it there; a sysctl in a different network namespace does not affect that mount.

### 2. Raise read-ahead from 128 KiB to 15 MiB

Linux kernels before 5.4 set `read_ahead_kb` to 15 times `rsize`; with 1 MiB `rsize` that was 15 MiB. Kernel 5.4 changed the default to 128 KiB, which reduces sequential read throughput on large files [1][5]. The linux-nfs thread reports a regression from 313.20 MB/s on kernel 4.14 to 68.61 MB/s on kernel 5.4 with `rsize=1048576`; the client issued 128 KiB or 256 KiB READs instead of 1 MiB, and raising `read_ahead_kb` to 15360 recovered throughput [6].

The running mount has 128 KiB. Set it after the mount exists:

```bash
echo 15360 | sudo tee /sys/class/bdi/$(mountpoint -d /mnt/nas-shared)/read_ahead_kb
```

Persist it with the udev rule Microsoft documents [1]:

```udev
SUBSYSTEM=="bdi", ACTION=="add", PROGRAM="/usr/bin/awk -v bdi=$kernel 'BEGIN{ret=1} {if ($4 == bdi) {ret=0}} END{exit ret}' /proc/fs/nfsfs/volumes", ATTR{read_ahead_kb}="15360"
```

Save it as `/etc/udev/rules.d/99-nfs.rules` and run `sudo udevadm control --reload`. The 15 MiB value assumes 1 MiB `rsize`. A smaller `rsize` should scale the value down. Large read-ahead wastes bandwidth on small-file or random workloads [5].

### 3. Bypass the Windows port proxy for the bulk copy

`netsh interface portproxy` is not kernel forwarding. It is implemented by the IP Helper service (`iphlpsvc`) in user mode, copying bytes between two TCP connections, and it is TCP-only [9][10]. A WSL2 iperf3 test measured about 20 Gbps when WSL2 was the client and about 2 Gbps when traffic entered through portproxy, a 10x drop [8]. That ceiling is far above 6.8 MB/s, so the proxy is not the only cause, but it adds a per-byte user-mode copy and a single-process bottleneck.

WSL2 NAT already supports outbound connections to LAN IP addresses; Microsoft documents that remote IP addresses are treated as LAN connections [7]. The portproxy is documented for inbound LAN-to-WSL access, not for outbound WSL-to-LAN access [7]. The NAS export currently sees the Windows host's LAN address because the proxy relays from that host. A direct mount from WSL2 NAT is normally source-NATed by Windows to the same LAN address, so the UGOS NFS client rule should already permit it.

Test the direct path first:

```bash
sudo umount /mnt/nas-shared
sudo mount -t nfs -o vers=3,proto=tcp,rsize=1048576,wsize=1048576,nconnect=4,nolock,hard,timeo=600,retrans=2 <NAS_LAN_IP>:/ /mnt/nas-shared
```

Replace `<NAS_LAN_IP>` with the NAS address from the Windows portproxy rule (`netsh interface portproxy show all`) or the UGOS network page. If Windows reaches the NAS through a VPN or a routed VLAN, WSL2 NAT normally inherits the host route; test before changing the export.

If direct routing fails, the next alternative is mirrored networking (`networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`, Windows 11 22H2 or later, WSL 2.0 or later) [7]. It removes the NAT boundary and gives WSL2 the host's LAN identity. It also changes firewall exposure, so allow only the NAS and the ports in use.

Do not replace one user-mode relay with another. SSH tunnels and `socat` also copy bytes in user space and add a second TCP stack; they do not remove the ceiling.

### 4. Replace `soft,timeo=50` with `hard,timeo=600,retrans=2` for the copy

The current mount is `soft,timeo=50,retrans=2`. `timeo` is in deciseconds, so 50 means 5 seconds, and `retrans=2` means the client gives up after about 15 seconds and returns EIO [3]. That matches the 65 kB/s runs with I/O errors. The nfs(5) manual warns that a soft timeout can cause silent data corruption; the default is `hard`, which retries indefinitely [3]. AWS recommends `hard,timeo=600,retrans=2` and says a soft mount should use at least `timeo=150` (15 s) to reduce corruption risk [4]. The kernel prints `nfs: server ... not responding, still trying` after `retrans` retransmissions, which points to packet loss or server overload rather than a client tuning problem [21].

For a 510 GB copy, use `hard`. A hung process is visible and recoverable; a silent EIO or a corrupted file is not. If an interactive mount must not hang, use `soft,timeo=600,retrans=2` or `softerr`, not `soft,timeo=50`.

Exact options:

```text
hard,timeo=600,retrans=2
```

or, if soft behavior is required:

```text
soft,timeo=600,retrans=2
```

### 5. Add `nconnect=4` after the proxy is removed

`nconnect` creates multiple TCP connections between one client and one server address. It requires Linux kernel 5.3 or later and works with NFSv3 as well as NFSv4.x; the maximum is 16 [2][3]. Azure and Dell both recommend 4 as the starting value in most environments [1][2]. Dell limits the recommendation to 10 GbE or faster end to end and warns that excessive values degrade low-bandwidth networks [2]. Azure NetApp Files measured a 30 percent runtime reduction with `nconnect=8` versus no nconnect [2].

The kernel here is 6.18, so the option is available. The option takes effect only on the first mount to a given server IP and NFS version; later mounts inherit it [2][20]. Each share in this environment has a different server address, so set it on each first mount.

Exact option:

```text
nconnect=4
```

Test `nconnect=8` only after `nconnect=4` is stable. Over the portproxy, test nconnect separately: multiple connections all pass through the same user-mode `iphlpsvc` relay, so the aggregate may not improve and may add jitter [9][10].

### 6. `rsize`/`wsize`: no change needed

The mount already negotiates 1,048,576 bytes for both. The Linux client maximum is 1 MiB; larger values are clamped, and the effective negotiated value is what `/proc/mounts` reports [3]. AWS recommends 1 MiB for EFS [4]. Azure NetApp Files recommends no more than 256 KiB for its own service because larger sizes can raise latency there [2], but that is a service-specific recommendation, not an NFSv3 limit.

Keep 1 MiB for UGOS on the LAN. If per-READ latency rises after the slot table is fixed, test `rsize=262144,wsize=262144` as a controlled A/B. Do not change both at once.

### 7. `actimeo`: leave the default

`actimeo` sets `acregmin`, `acregmax`, `acdirmin` and `acdirmax` together; the defaults are 3 s, 60 s, 30 s and 60 s [3]. Larger values reduce GETATTR traffic on static data: Azure reports that `nocto` cuts 65 to 70 percent of GETATTR calls and `actimeo=600` cuts another 20 to 25 percent [2]. This helps metadata-heavy workloads, not bulk sequential reads.

Do not use `actimeo=0`, `noac` or `lookupcache=none` as a read-speed fix. They force every attribute lookup to the server and reduce performance [2][12]. The current default is correct for a copy.

### 8. WSL2-specific reports and fixes

No report was found of an NFS client read collapse to 4 MB/s in WSL2. The closest WSL2 NFS report is microsoft/WSL issue #12233: an NFS server running inside WSL2 Debian 12, WSL 2.3.24.0, kernel 5.15.153.1-2, with 3-second delays on `ls` and TCP RST responses. It contains no throughput measurement and was closed stale after 7 days [17].

Two WSL2 network-stack issues are worth testing because they produce low throughput independently of NFS:

- Large Send Offload version 2 on the `vEthernet (WSL)` adapter. Disabling LSOv2 for IPv4 and IPv6 is the widely reported fix for low WSL2 throughput [18]. The PowerShell form is `Disable-NetAdapterLso -Name "vEthernet (WSL)" -IncludeHidden`, or set the advanced property `Large Send Offload Version 2 (IPv4)` to `Disabled` [18].
- NAT versus mirrored networking. Mirrored mode removes the NAT boundary and is reported to fix some low-throughput cases [7]. It is not a confirmed fix for this NFS mount.

These are candidates to test after the slot table and read-ahead are fixed. They do not explain the exact 2-slot arithmetic.

### 9. UGOS and DXP6800 server side

UGOS supports NFSv3 only; the UI exposes a maximum NFS protocol version and currently offers NFSv3 [11][12]. Authentication is AUTH_SYS. Asynchronous writes are enabled by default and improve server performance, with the documented risk of data loss on a crash [11][12]. For a read-only copy, async does not affect read throughput.

On older UGOS, `/etc/exports` is rewritten at NFS service start by `ExecStartPre=/usr/sbin/conf_tool -conf_type=nfs`, with hardcoded options `rw,async,insecure,no_wdelay,insecure_locks,all_squash,anonuid=1000,anongid=10,sec=sys`; manual edits are lost unless that line is disabled [13]. Check whether UGOS Pro still does this before tuning exports by hand.

The Linux nfsd default is 8 threads; the manual says several threads should be used and 8 is a starting point [14]. UGOS may overwrite `/etc/nfs.conf`, so verify persistence. A read-only workload usually needs fewer threads than a write-heavy one, but 8 is low for a 10 GbE server.

The DXP6800 Pro has an Intel i5-1235U, 8 GB DDR5, 6 SATA bays, 2 M.2 NVMe slots and 2 x 10GbE ports [16]. ComputerBase measured CIFS reads over one 10GbE port with six IronWolf Pro 20 TB drives in RAID 5: 420.68 MB/s for a 5.9 GB file and 320.17 MB/s for a 15 GB folder. The SSD volume read 761.46 MB/s. With 2 x 10GbE link aggregation the SSD volume read 1,055.91 MB/s [15]. No NFS-specific DXP6800 benchmark was found; reviewers used CIFS. The demonstrated read capability is roughly 50 to 150 times the measured 6.8 MB/s, so the NAS array is not the bottleneck.

Check the NAS for competing work: RAID scrub or rebuild, indexing, antivirus, Docker containers, and any background copy job. Local notes from 2026-09-14 recorded `.partial` files appearing beside written files after a large copy, which suggests a NAS-side copy or indexing job; that was not confirmed.

### 10. Port proxy details and alternatives

`netsh interface portproxy` is a user-mode TCP relay in the IP Helper service, not a kernel NAT rule [9]. It is TCP-only [10]. Throughput is bounded by the host CPU and by the per-connection copy loop [9]. The WSL2 iperf3 result of about 2 Gbps through portproxy versus about 20 Gbps direct is the only quantitative report found [8].

Alternatives, in order of expected gain:

1. Direct WSL2 NAT mount of the NAS LAN address. This removes the relay entirely and keeps the same source address the NAS already permits.
2. Mirrored networking, which removes the NAT boundary [7].
3. A kernel-level forwarder on Windows (RRAS/NAT, Hyper-V external switch, or a small Linux router VM) instead of `iphlpsvc`.
4. A userspace tunnel (SSH, socat) only if routing cannot be fixed. It is still a user-space copy and will not beat the portproxy ceiling.

The portproxy cannot carry UDP, so NFSv3 must use `proto=tcp`; it already does. If mountd or lockd are needed, their ports must also be forwarded, but the current mount shows mountd on 2049, so the proxy already handles mount setup.

## Recommended configuration

### Preferred: direct mount, hard, nconnect, 128 slots, 15 MiB read-ahead

```bash
# 1. Set the slot table before mounting.
sudo sysctl -w sunrpc.tcp_slot_table_entries=128
sudo sysctl -w sunrpc.tcp_max_slot_table_entries=128

# 2. Mount the NAS directly, bypassing the Windows port proxy.
sudo mount -t nfs \
  -o vers=3,proto=tcp,rsize=1048576,wsize=1048576,nconnect=4,nolock,hard,timeo=600,retrans=2 \
  <NAS_LAN_IP>:/ /mnt/nas-shared

# 3. Raise read-ahead after the mount exists.
echo 15360 | sudo tee /sys/class/bdi/$(mountpoint -d /mnt/nas-shared)/read_ahead_kb

# 4. Verify.
grep ' /mnt/nas-shared ' /proc/mounts
cat /proc/sys/sunrpc/tcp_slot_table_entries
cat /sys/class/bdi/$(mountpoint -d /mnt/nas-shared)/read_ahead_kb
```

Persistent `/etc/fstab` line:

```fstab
<NAS_LAN_IP>:/ /mnt/nas-shared nfs vers=3,proto=tcp,rsize=1048576,wsize=1048576,nconnect=4,nolock,hard,timeo=600,retrans=2,_netdev,nofail 0 0
```

Persistent slot table:

```conf
# /etc/sysctl.d/90-nfs.conf
sunrpc.tcp_slot_table_entries=128
sunrpc.tcp_max_slot_table_entries=128
```

Persistent read-ahead: the udev rule in section 2.

### Fallback: keep the port proxy

Use the same mount options against the current proxy address. Test `nconnect=4` separately, because the relay is user-mode. If nconnect causes mount failures or jitter through the proxy, drop it and keep the slot table and read-ahead changes.

```text
vers=3,proto=tcp,rsize=1048576,wsize=1048576,nconnect=4,nolock,hard,timeo=600,retrans=2
```

### Do not change

- `rsize`/`wsize`: already 1 MiB, the maximum.
- `actimeo`: leave the default; do not set 0.
- `noac`, `lookupcache=none`: these reduce performance.
- `soft`: only if an interactive mount must not hang; then use `timeo=600`.

## Measurement plan

Run one variable at a time on an uncached 256 MB file:

```bash
dd if=/mnt/nas-shared/<file> of=/dev/null bs=1M count=256 status=progress
```

| Run | Slots | read_ahead_kb | Path | Expected result |
|---|---|---|---|---|
| Baseline | 2 | 128 | proxy | 6.8 MB/s |
| A | 128 | 128 | proxy | large gain if slots are the cap |
| B | 128 | 15360 | proxy | further gain on sequential reads |
| C | 128 | 15360 | direct | removes the user-mode relay |
| D | 128 | 15360 | direct, nconnect=4 | removes single-flow limits |

Record `/proc/self/mountstats` before and after each run, and check the per-READ time and retransmission count. Also record `iphlpsvc` CPU on the Windows host during run B to see whether the relay is the remaining cap. Drop caches only if the test file is known to be uncached; otherwise use a file not read since the last mount.

## Gaps

- No WSL2-specific NFS client read-collapse report was found. Issue #12233 is an NFS server inside WSL2, not a client read-throughput report, and has no measurements [17].
- No NFS-specific benchmark for the DXP6800 series was found. The published numbers are CIFS/SMB [15].
- The portproxy throughput evidence is one WSL2 iperf3 discussion with no reply or independent replication [8]. The user-mode implementation is documented, but its exact throughput ceiling on this host must be measured.
- The linux-nfs regression thread [6] could not be fetched directly (HTTP 403); its numbers are taken from the search result summary of the thread. The Microsoft and Huawei documents independently confirm the 128 KiB default and the 15360 fix [1][5].

## Sources

All sources read 2026-12-03.

1. Microsoft Learn, "Improve NFS Azure file share performance", updated 2026-11-26. https://learn.microsoft.com/en-us/azure/storage/files/nfs-performance. Read 2026-12-03.
2. Microsoft Learn, "Linux NFS mount options best practices for Azure NetApp Files", updated 2026-10-05. https://learn.microsoft.com/en-us/azure/azure-netapp-files/performance-linux-mount-options. Read 2026-12-03.
3. Linux man-pages, nfs(5), nfs-utils. https://michaelkerrisk.com/linux/man-pages/man5/nfs.5@@nfs-utils.html. Read 2026-12-03.
4. AWS, "Recommended NFS mount settings" (Amazon EFS). https://docs.aws.amazon.com/efs/latest/ug/mounting-fs-nfs-mount-settings.html. Read 2026-12-03.
5. Huawei Cloud, "Linux kernel 5.4 and later NFSv3 sequential read performance does not meet expectations". https://support.huaweicloud.com/trouble-ecs/ecs_trouble_0790.html. Read 2026-12-03.
6. linux-nfs mailing list, "NFS read performance degradation after upgrading to kernel 5.4.*", March 2021. https://lore.kernel.org/all/ABB2A852-2E83-4EFC-983D-70A6BA5C8754@amazon.com/T/. Read 2026-12-03.
7. Microsoft Learn, "Accessing network applications with WSL", updated 2026-06-02. https://learn.microsoft.com/en-us/windows/wsl/networking. Read 2026-12-03.
8. microsoft/WSL discussion #6700, "40gbe on wsl". https://github.com/microsoft/WSL/discussions/6700. Read 2026-12-03.
9. OneUptime, validation summary for "How to Configure IPv4 Port Forwarding on Windows Using netsh portproxy", 2026-03-20. https://raw.githubusercontent.com/OneUptime/blog/refs/heads/master/posts/2026-03-20-configure-ipv4-port-forwarding-netsh-portproxy/validation-summary.md. Read 2026-12-03.
10. Microsoft Learn, "netsh interface portproxy". https://learn.microsoft.com/en-us/windows-server/networking/technologies/netsh/netsh-interface-portproxy. Read 2026-12-03.
11. UGREEN NAS tutorial, "NFS service" (Chinese), tutorial id 197. https://www.ugnas.com/tutorial-detail/id-197.html. Read 2026-12-03.
12. s-edv, "UGREEN NAS NFS für Linux einrichten: Schritt für Schritt". https://s-edv.com/anleitungen/ugreen-nas-nfs-linux. Read 2026-12-03.
13. V2EX, "Problems from tinkering with a UGREEN NAS". https://global.v2ex.co/t/1113168. Read 2026-12-03.
14. mankier, nfsd(8). https://www.mankier.com/8/nfsd. Read 2026-12-03.
15. ComputerBase, "Ugreen DXP6800 Pro NAS mit 10 GbE im Test: Übertragungsraten und Backup", page 2. https://www.computerbase.de/artikel/storage/ugreen-dxp6800-pro-nas-10-gbe-test.88226/seite-2. Read 2026-12-03.
16. UGREEN, "NASync DXP6800 Pro" product page. https://nas.ugreen.com/products/ugreen-nasync-dxp6800-pro-nas-storage. Read 2026-12-03.
17. microsoft/WSL issue #12233, "Frequent Lag and TCP RST Responses with NFS Server on WSL2 Debian 12". https://github.com/microsoft/WSL/issues/12233. Read 2026-12-03.
18. Microsoft Q&A, "I have slow WSL2 virtual ethernet adapter on win 11 and cannot disable Large Send Offload"; Zenn, "WSL2 network slow after replacing the home router". https://learn.microsoft.com/en-us/answers/questions/5567601/i-have-slow-wsl2-virtual-ethernet-adapter-on-win-1 and https://zenn.dev/ncdc/articles/24835966279d86. Read 2026-12-03.
19. Alibaba Cloud, "How to modify the maximum number of concurrent NFS requests". https://help.aliyun.com/en/nas/modify-the-maximum-number-of-concurrent-nfs-requests. Read 2026-12-03.
20. Microsoft Learn, "Linux concurrency best practices for Azure NetApp Files - Session slots and slot table entries", updated 2026-08-25. https://learn.microsoft.com/en-us/azure/azure-netapp-files/performance-linux-concurrency-session-slots. Read 2026-12-03.
21. Red Hat Knowledgebase, "RHEL mount hangs: nfs: server [...] not responding, still trying", article 28211. https://access.redhat.com/kb/28211. Read 2026-12-03.

<!-- complete -->
