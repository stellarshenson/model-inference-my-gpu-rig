---
name: mistral-5-nano
description: "Use when serving Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview, NemoChonk Nano, 95B-A7B mixture-of-experts, MXFP4) at 1,048,576 context for one agent at the highest speed (Basalt 0.11.0, one RTX PRO 6000), for several agents at once, 16 with at least 70 tok/s each (NVIDIA Flare 0.7.11, one RTX PRO 6000), or for coding work (Basalt, 1 slot); also holds Basalt with 16 slots, the second choice for several agents, vLLM nightly, the third, Basalt on the RTX PRO 5000, Eke Hive and NInfer-all."
---

# Mistral 5 Nano on this rig

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) is a mixture-of-experts model with 95.2B parameters, 6.7B active per token, and a built-in drafter, under the Mistral 5 Ecosystem Open-Weight License. On one RTX PRO 6000 Basalt gives one agent 330.4 tok/s. For several agents NVIDIA Flare gives the highest total: 1,211.7 tok/s with 16 agents, 78.1 tok/s for each agent, at temperature 1.0. Basalt with 16 slots is second: 971.6, 918.5 and 876.1 tok/s with 12 agents in three measurements at temperature 0. As a coding agent the one-slot Basalt server passed 8 of 8 runs of the agent task. Every speed here is at 1,048,576 context. Last changed: 2026-12-25.

- **Status** - final since 2026-12-25: the campaign is closed and the picks are final. Only a new hypothesis that beats the setup of a pick changes that pick
- **Rule for several agents** - an agent count passes when the mean speed is at least 70 tok/s per agent. The highest total at a passing count wins. The Star Colonel decided this on 2026-12-25 for this model. Before, each agent also had to keep half of the one-agent speed; the half-rate point is now only a reported value
- **Agent count of the winner** - 18 agents also pass in the mean, with 1,218.1 tok/s total and 70.1 for each agent. This is the highest total at a passing count, 0.5 % above 16 agents, but only 11 of 18 rounds reached 70 tok/s per agent. With 16 agents 19 of 19 rounds did. Use 16 agents
- **Limits of the winner** - the temperature is fixed at 1.0. Flare needs a helper library to start on this WSL2 driver. The owner must approve the publisher key, because the package holds executable code. The start does not ask the hub about the card, so book the card through the hub first ([Setup 5](#setup-5---flare-0711-signed-flare-package-rtx-pro-6000))
- **When Basalt with 16 slots is the better choice** - when a request needs another temperature than 1.0 and the agents together need at most one full context. At temperature 1.0 and host load 40 to 58 it missed 70 tok/s per agent with 12, 14 and 16 agents in every round. Of the other temperatures only 0 was measured
- **When vLLM is the better choice** - when a request needs another temperature than 1.0 and the agents together need more than 1,048,576 tokens of context: the vLLM pool holds 4.16 full contexts, the Basalt pool one. The Flare pool holds 4.67. Also when a steady 70 tok/s at temperature 0 counts more than the total: with 10 agents vLLM passed in 50 of 50 rounds at host load 15 to 70, Basalt in 18 of 20 at host load 28 to 97. Above host load 70 vLLM was not measured with 10 agents
- **Flare against Basalt** - both engines ran at temperature 1.0 in the same half hour. Flare had more total at 12 and at 16 agents, and the ranges do not overlap. The numbers are in [Flare against Basalt](#flare-against-basalt-at-temperature-10)
- **Basalt against vLLM** - at the same host load of 26 to 35 Basalt had the higher mean total at 10 and at 12 agents and kept 70 tok/s per agent. The order is proven at 10 agents and not at 12. Over all measurements at temperature 0 the lowest Basalt mean at 12 agents is 876.1 tok/s and the highest vLLM mean 856.6; the host load differed and the ranges overlap. The numbers are in [Basalt against vLLM](#basalt-against-vllm-at-10-and-12-agents)
- **Two cards** - the PRO 6000 is the Max-Q with 96 GB at 300 W, the PRO 5000 has 72 GB. Only Basalt ran on both
- **Host load** - other projects used the processor during all runs. The tables name the 1-minute load average on 64 threads. Speeds measured at different host load are not a proven ranking

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| One agent | Basalt 0.11.0, 1 slot, PRO 6000 | 330.4 tok/s mean at 512 tokens (308.6 to 363.5, 10 rounds, host load 38); first run 333.9 (3 rounds, host load 60) | 140 tok/s, reached in every round | [Setup 1](#setup-1---basalt-0110-mxfp4-pack-rtx-pro-6000-and-rtx-pro-5000) |
| Several agents | Flare 0.7.11, server with 32 requests, PRO 6000, temperature 1.0 | 1,211.7 tok/s total at 16 agents (1,121.0 to 1,283.0), 78.1 tok/s per agent; 19 of 19 rounds at 70 or more, host load 27 to 68. With 18 agents: 1,218.1 total (936.6 to 1,303.9), 70.1 per agent, 11 of 18 rounds | winner: highest total at a passing agent count | [Setup 5](#setup-5---flare-0711-signed-flare-package-rtx-pro-6000) |
| Several agents, recorded second; first choice for another temperature than 1.0 | Basalt 0.11.0, 16 slots, PRO 6000 | At temperature 0: 971.6 tok/s total at 12 agents (894.8 to 1,079.6), 81.1 tok/s per agent; 10 of 10 rounds at 70 or more, host load 29 to 43. Second measurement: 918.5 total (570.4 to 1,075.4), 76.9 per agent; 15 of 20 rounds at 70 or more, host load 28 to 97. Third measurement: 876.1 total (763.2 to 1,007.0), 73.2 per agent; 14 of 20 rounds at 70 or more, host load 48 to 109. 13 agents miss the limit by 0.14 tok/s, which proves no order of 12 and 13 agents. With 10 agents: 880.7 total, 88.2 per agent, 18 of 20 rounds. At temperature 1.0: 658.8 total at 12 agents, 57.5 per agent, 0 of 8 rounds, host load 40 to 58 | passes at temperature 0; lower total than Flare | [Setup 1](#setup-1---basalt-0110-mxfp4-pack-rtx-pro-6000-and-rtx-pro-5000) |
| Several agents, recorded third; first choice for another temperature than 1.0 and more than one full context together | vLLM nightly, 12 slots, MTP 3, drafter output layer in FP8, PRO 6000 | 841.8 tok/s total at 12 agents (781.3 to 968.5), 74.0 tok/s per agent; 9 of 10 rounds pass, host load 25 to 70. Second measurement: 856.6 total (782.6 to 983.0), 75.0 per agent; 19 of 20 rounds pass, host load 15 to 63. On 16-slot servers a pass at host load 32 to 102 gave 65.1 tok/s per agent and ten rounds at host load 95 to 113 gave 62.0; both missed. With 10 agents: 729.8 and 740.8 total, 76.6 and 77.4 per agent, 50 of 50 rounds pass | passes; lower total than Flare and Basalt | [Setup 4](#setup-4---vllm-nightly-official-checkpoint-rtx-pro-6000) |
| Up to 4 agents with more speed for each | Eke Hive, 6 slots, `batch_rows` 32, PRO 6000 | 560.5 tok/s total at 4 agents (521.8 to 641.2, 35 rounds, host load 16 to 95), 143.9 tok/s per agent | passes; lower total than Flare, Basalt and vLLM | [Setup 2](#setup-2---eke-hive-42696b1-official-checkpoint-rtx-pro-6000) |
| Coding work, one agent | Basalt 0.11.0, 1 slot, PRO 6000 | agent task `jupyterlab-hello-anim`: 8 of 8 runs passed, 108.1 to 326.7 s per run, median 162.6 s, host load 26 to 60; 5 of 5 tool-call tests passed; coding task 5/5 checks in 3 of 3 runs, mean 39.8 s per run; one Claude Code session with a file edit passed | at least 7 of 8 runs, reached | [Coding work](#coding-work) |
| One agent, PRO 5000 | Basalt 0.11.0, 1 slot | 282.1 tok/s mean at 512 tokens (279.7 to 283.5, 3 rounds, host load 58 to 71) | 140 tok/s, reached | [Setup 1](#setup-1---basalt-0110-mxfp4-pack-rtx-pro-6000-and-rtx-pro-5000) |
| Several agents, PRO 5000 | Basalt 0.11.0, 16 slots | 641.9 tok/s total at 8 agents (571.3 to 688.5), 80.4 tok/s per agent; one run of 3 rounds, host load 102 to 110 | highest total at a passing agent count; not repeated, more than 8 agents not measured with 16 slots | [Setup 1](#setup-1---basalt-0110-mxfp4-pack-rtx-pro-6000-and-rtx-pro-5000) |
| Highest total without the limit of 70 tok/s | Flare 0.7.11, server with 32 requests, PRO 6000, temperature 1.0 | 1,877.9 tok/s total at 32 agents (1,832.9 to 1,901.6, host load 27 to 32), 60.3 tok/s per agent | outside the limit | [Setup 5](#setup-5---flare-0711-signed-flare-package-rtx-pro-6000) |

## Start

This section gives the start commands of the two winning profiles and of the second and third choice for several agents. All use the PRO 6000 and no two fit on it together, so start one server at a time and stop it before you start another one.

- **One agent** - for one person or one coding agent that sends one request at a time and needs the shortest waiting time. The server runs one request at a time
- **Several agents** - Flare, for up to 16 agents that work at the same time, at temperature 1.0. Up to 32 agents are possible with less than 70 tok/s each. One agent alone had 182.2 tok/s on this server
- **Several agents, another temperature** - Basalt with 16 slots, the recorded second, for up to 12 agents. One agent alone had 297.1 tok/s on this server at temperature 0
- **Several agents, another temperature and more context** - vLLM, the recorded third. Use it when the agents together also need more than 1,048,576 tokens. One agent alone gets only 105.9 tok/s from this server

```bash
# Profile "one agent": Basalt, one slot. Script and installation in Setup 1. Port 8110, model name mistral-5-nano
./basalt-serve.sh 1
curl -s http://127.0.0.1:8110/health         # wait for "loaded": true

# Profile "several agents": Flare, 16 agents. Script, helper library and package in Setup 5. Port 8150, model name NemoChonk-Nano-95B-A7B-Preview
# First book the card through the hub: this start does not ask the hub
./flare-serve.sh 32
curl -s http://127.0.0.1:8150/health         # ready: {"status":"ok"}

# Several agents, another temperature than 1.0: Basalt, 16 slots, up to 12 agents. The same script, port and model name as for one agent
./basalt-serve.sh 16
curl -s http://127.0.0.1:8110/health         # wait for "loaded": true

# Several agents, another temperature than 1.0 and more than one full context together: vLLM, 12 slots. Script, helper file and environment in Setup 4. Port 8130, model name mistral-5-nano
SPEC='{"method":"mtp","num_speculative_tokens":3,"draft_lm_head_quantization":"fp8"}' ./vllm-serve.sh 12
curl -s http://127.0.0.1:8130/v1/models      # ready when it answers
```

- **Stop** - the scripts stay in the foreground: press Ctrl+C, then check with `nvidia-smi -i 1` that the card is empty. NInfer-all needs Ctrl+C twice within 5 seconds
- **Start time** - the four start commands of this section ran as written on 2026-12-25 at host load 89 to 121. The servers were ready after 42, 69, 33 and 189 s, in the order above, and each answered a short question correctly
- **Context for several agents** - each request can use up to 1,048,576 tokens, but the agents share one KV pool. The Flare pool holds 4.67 full contexts, about 305,000 tokens for each of 16 agents by calculation. The Basalt pool holds one full context, about 87,000 tokens for each of 12 agents by calculation. The vLLM pool with 12 slots holds 4.16. The speed runs used short prompts

## Comparison on the PRO 6000

This section puts the best result of each engine side by side, to show why Basalt was picked for one agent and Flare for several agents. The engines ran at different host load. Flare ran at temperature 1.0, the other engines at temperature 0.

| Engine | One agent | Passing count with the highest total | Total at that count | Per agent | Correct answers with several agents | Full contexts in the KV pool |
|---|---:|---:|---:|---:|---|---|
| Flare 0.7.11 | 194.6 tok/s | 18 agents; 16 recommended | 1,218.1 tok/s; 1,211.7 with 16 | 70.1 tok/s; 78.1 with 16 | 60 of 60 | 4.67 |
| Basalt 0.11.0 | 330.4 tok/s | 12 agents | 971.6 tok/s, then 918.5, then 876.1 | 81.1 tok/s, then 76.9, then 73.2 | 60 of 60 | 1 |
| Eke Hive 42696b1, `batch_rows` 32 | 261.5 tok/s | 6 agents | 673.7 tok/s | 116.1 tok/s | 60 of 60, two servers | about 5, calculated |
| NInfer-all 2026-12-24.5 | 211.7 tok/s | 2 agents | 310.1 tok/s | 155.4 tok/s | 60 of 60 | one for each slot, at most 7 slots |
| vLLM nightly | 105.9 tok/s | 12 agents | 841.8 tok/s, then 856.6 | 74.0 tok/s, then 75.0 | 60 of 60 | 4.16 with 12 slots |

- **One agent** - the lowest Basalt round, 308.6 tok/s, lies below the highest Eke Hive round, 316.0 tok/s. The two engines did not run in alternation
- **vLLM against Eke Hive** - measured in alternating blocks. With 12 slots the lowest vLLM round at 12 agents, 781.3 tok/s, is above the highest Eke Hive round at 6 agents, 739.2 tok/s. An older Eke Hive ladder with default `batch_rows` had 677.2 tok/s total at 8 agents

### Flare against Basalt at temperature 1.0

This section compares the winner for several agents with the second choice under equal sampling. Flare always uses temperature 1.0, so Basalt also ran at 1.0, with top_p 1.0 and min_p 0.005. Basalt had its server with 16 slots, Flare its server with 32 requests. 512 output tokens, built-in prompt and three other prompts. 2026-12-25, E10-H42.

| Agents | Flare, rounds | Flare, total tok/s | Flare, per agent | Basalt, rounds | Basalt, total tok/s | Basalt, per agent |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19 | 182.2 (149.0 to 197.0) | 182.2 | 8 | 256.6 (215.8 to 286.4) | 256.6 |
| 12 | 8 | 984.2 (952.6 to 1,034.0) | 84.5 | 8 | 658.8 (586.8 to 713.6) | 57.5 |
| 14 | 0 | not measured | not measured | 8 | 717.9 (685.0 to 791.4) | 53.7 |
| 16 | 19 | 1,211.7 (1,121.0 to 1,283.0) | 78.1 | 8 | 756.1 (699.0 to 811.8) | 49.5 |

Order and host load of the blocks:

| Block, in order | Agent counts | Host load, range | Host load, mean |
|---|---|---:|---:|
| Flare, server with 1 request | 1 | 34 to 41 | 37 |
| Flare, ladder | 1 to 32 | 27 to 32 | 30 |
| Flare, scan | 18 to 26 | 28 to 47 | 37 |
| Flare, block A | 1, 12, 16 to 20 | 36 to 68 | 41 |
| Basalt, block A | 1, 12, 14, 16 | 43 to 58 | 49 |
| Flare, block B | 1, 12, 16 to 20 | 35 to 52 | 42 |
| Flare: quality, coding task, near-1M prompt | - | 35 to 51 | - |
| Flare, block C | 1, 16, 18 to 20 | 43 to 48 | 46 |
| Flare, block D | 1, 16, 18 to 20 | 38 to 47 | 43 |
| Basalt, block B | 1, 12, 14, 16 | 40 to 48 | 45 |

- **Several agents** - Flare had 49 % more total at 12 agents and 60 % more at 16. The ranges do not overlap
- **One agent** - Basalt had more speed. The 1-request server of Flare gave 194.6 tok/s (180.9 to 232.9), whose range overlaps with that of Basalt. The 330.4 tok/s of Basalt are from its 1-slot server at temperature 0; that server has no speed measurement of this kind at 1.0
- **Against Basalt at temperature 0** - the lowest Flare round at 16 agents, 1,121.0 tok/s, is above the highest Basalt round at 12 agents, 1,079.6. Basalt with 32 slots and 16 agents had 1,152.2 to 1,183.0 tok/s in the three rounds of its ladder, below the Flare mean; five later rounds had 564 to 887
- **Against vLLM at temperature 0** - the lowest Flare round at 16 agents is above the highest vLLM round at 12 agents, 983.0 tok/s. vLLM has no speed ladder at temperature 1.0
- **Basalt at 0 and at 1.0** - with 16 slots and 12 agents it had 971.6, 918.5 and 876.1 tok/s total at temperature 0 (host load 29 to 43, 28 to 97 and 48 to 109) and 658.8 at temperature 1.0 (host load 40 to 58). One agent had 297.1 and 256.6 tok/s. The cause is not proven: the temperature and the host load both differ
- **Block order** - the tests and the blocks C and D of Flare ran between Flare block B and Basalt block B

### Basalt against vLLM at 10 and 12 agents

This section compares the two engines in alternating blocks, to show which one is faster with several agents. Basalt ran with 16 slots and vLLM with 12 slots. Each block had a new server and 10 rounds per agent count: 4 with the built-in prompt and 2 with each of the three other prompts. No request failed. 2026-12-24, E08-H34, E08-H35.

| Block, in order | Host load | 10 agents, total tok/s | Per agent | Rounds at 70 or more | 12 agents, total tok/s | Per agent | Rounds at 70 or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Basalt, pass 1 | 89 falling to 47 | 969.7 (873.4 to 1,015.5) | 97.1 | 5 of 5 | 1,051.9 (1,009.5 to 1,075.4) | 88.0 | 5 of 5 |
| 1. Basalt, pass 2 | 44 rising to 97 | 765.2 (614.9 to 927.9) | 76.7 | 3 of 5 | 640.8 (570.4 to 743.9) | 53.7 | 0 of 5 |
| 2. vLLM | 63 falling to 15 | 742.7 (698.3 to 809.1) | 77.4 | 10 of 10 | 865.1 (782.6 to 983.0) | 75.4 | 9 of 10 |
| 3. Basalt | 28 to 35 | 894.0 (829.7 to 995.1) | 89.6 | 10 of 10 | 990.7 (918.2 to 1,049.4) | 82.9 | 10 of 10 |
| 4. vLLM | 26 to 33 | 738.8 (684.8 to 821.7) | 77.5 | 10 of 10 | 848.1 (794.2 to 946.2) | 74.5 | 10 of 10 |
| **All Basalt rounds** | 28 to 97 | 880.7 (614.9 to 1,015.5) | 88.2 | 18 of 20 | 918.5 (570.4 to 1,075.4) | 76.9 | 15 of 20 |
| **All vLLM rounds** | 15 to 63 | 740.8 (684.8 to 821.7) | 77.4 | 20 of 20 | 856.6 (782.6 to 983.0) | 75.0 | 19 of 20 |

- **Same host load, blocks 3 and 4** - Basalt had 21 % more total at 10 agents, and the ranges do not overlap. At 12 agents it had 17 % more, but the ranges overlap, so the order is not proven from all rounds together. For each single prompt the ranges do not overlap at 10 or 12 agents, with 2 to 4 rounds per prompt
- **Changing host load** - over all blocks the ranges overlap at both agent counts, so no order is proven
- **Rising host load** - Basalt missed 70 tok/s per agent in pass 2 of block 1, in all rounds at 12 agents and in 2 of 5 rounds at 10. The load is the probable cause, not proven. vLLM had no block with rising high load here; with 16 slots it also missed 70 tok/s at host load 32 to 102 and at 95 to 113 ([Setup 4](#setup-4---vllm-nightly-official-checkpoint-rtx-pro-6000)). A comparison in alternating blocks at the same high load does not exist
- **Winner** - over all rounds Basalt has the higher mean total at 12 agents, 918.5 against 856.6 tok/s, and the mean of both engines is above 70 tok/s per agent. Between these two engines Basalt with 12 agents wins
- **Half rate** - reported, no limit. One agent had 297.1 tok/s on the Basalt server and 106.6 on the vLLM server. Basalt is below its half rate of 148.5 tok/s at 10 and 12 agents, vLLM is above its half rate of 53.3
- **Single requests** - the rounds are judged by their mean. At 12 agents 25 of 240 vLLM requests were below 70 tok/s (lowest 65.2) and 60 of 240 Basalt requests (lowest 47.5)
- **Repeat** - start each server as in its setup, then run `bench_saturation.py` two times with `--levels 1,10,12 --repeats 2` and, for each of the three other prompts, two times with `--repeats 1 --prompt <file>`

## Model

- **Official checkpoint** - `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, four weight files of 63.29 GB, experts in MXFP4 as released. Local path `models/mistralai--NemoChonk-Nano-95B-A7B-Preview`. Used by Eke Hive and vLLM
- **Basalt pack** - `jesdga/Mistral-5-Nano-Basalt`, revision `3a5683425369909fd2b9cb48fb8793567c6e156b`, 59,214,119,810 bytes, sha256 `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`. Local path `models/jesdga--Mistral-5-Nano-Basalt`
- **NInfer build** - `WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all`, revision `42599cd29695a7633f5e2bbd416a6aac703db790`, 61,109,582,336 bytes, sha256 `338618b4d8ea0ba27971d6a056d34973370f1146a64d50aefc6ea2430c1f4792`. Local path `models/WaveCut--NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all`
- **Flare package** - `eidonix/NemoChonk-Nano-95B-A7B-Preview-FLARE`, branch `gb202`, commit `3b75ad26eac84766e3d10f6cd7741be177f50682`, 159 files, 64,211,576,051 bytes. It holds the weights, kernels and graphs, signed by `eidonix`. Same license as the model. Local path `models/eidonix--NemoChonk-Nano-95B-A7B-Preview-FLARE`
- **Storage** - the builds are not in `models/` any more. The NAS keeps one build, the Basalt pack, in `/mnt/nas-shared/models/jesdga--Mistral-5-Nano-Basalt`: winner for one agent and coding, second for several agents, measured at temperature 0 and 1.0 (decided on 2026-12-25). The official checkpoint, the NInfer build and the Flare package are no longer on the NAS; download them from Hugging Face at the pinned revision. Basalt and Flare both stay state of the art, each for its workload. The local paths above are the folders that the commands below fill
- **Reasoning** - the model always reasons; the effort is `low`, `high` or `max`. Every measurement here uses `high`
- **Sampling** - the publisher recommends temperature 1.0, top_p 1.0, min_p 0.005
- **License** - Mistral 5 Ecosystem Open-Weight License. An organisation above USD 1 billion yearly revenue and a model-as-a-service business need a separate agreement; internal testing is exempt
- **Published quality** - Artificial Analysis Intelligence Index v5.0.2 35.6 and Coding Agent Index v2.1 31.1, both at effort `max` (model card). Not measured here. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort max): 34, with AA-Briefcase v1.1 1590, AutomationBench-AA v1.5 75.2%, Terminal-Bench 4.1 33.8%, Terminal-Bench-Science 0.1 19.0%, FrontierCode-AA 2.0 28.2%, FrontierPhysics 2.9%, GDP.pdf v1.1 45.6%, HLE-Diamond 24.6%, MMMU-Pro 78%, CritPt v2 Hard Subset 40.0%, AA-Omniscience v1.1 accuracy 19.67% and non-hallucination rate 82.37%, output speed 291 tok/s (hardware not named).

Copy Basalt from the NAS. Download the other builds; the Flare revision is the pinned commit of branch `gb202`:

```bash
cp -r /mnt/nas-shared/models/jesdga--Mistral-5-Nano-Basalt models/
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18 --local-dir models/mistralai--NemoChonk-Nano-95B-A7B-Preview
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all --revision 42599cd29695a7633f5e2bbd416a6aac703db790 --local-dir models/WaveCut--NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all
hf download eidonix/NemoChonk-Nano-95B-A7B-Preview-FLARE --revision 3b75ad26eac84766e3d10f6cd7741be177f50682 --local-dir models/eidonix--NemoChonk-Nano-95B-A7B-Preview-FLARE
# Basalt without the NAS
hf download jesdga/Mistral-5-Nano-Basalt --revision 3a5683425369909fd2b9cb48fb8793567c6e156b --local-dir models/jesdga--Mistral-5-Nano-Basalt
```

### Quality

Questions of `src/scripts/quality_items.jsonl` at effort `high` with an output limit of 8,192 tokens. Every engine has a setting with 60 of 60. A score of 100 % cannot show a small difference between the setups. Forced drafting on Eke Hive gives wrong answers with several agents.

| Setup | Card | Slots, setting | Questions at the same time | Correct | Longest answer |
|---|---|---|---:|---:|---:|
| Flare 0.7.11 | PRO 6000 | 32 requests, temperature 1.0, host load 35 to 36 | 16 | 60 of 60 | 604 tokens |
| Basalt 0.11.0 | PRO 6000 | 32 slots | 8 | 60 of 60 | 611 tokens |
| Basalt 0.11.0 | PRO 6000 | 16 slots, host load 102 to 108 | 12 | 60 of 60 | 611 tokens |
| Basalt 0.11.0 | PRO 5000 | 1 slot | 1 | 60 of 60 | 611 tokens |
| Basalt 0.11.0 | PRO 5000 | 16 slots, host load 88 to 92 | 8 | 60 of 60 | 611 tokens |
| vLLM nightly | PRO 6000 | 12 slots, MTP 3, drafter output layer in FP8 | 8 | 60 of 60 | 688 tokens |
| vLLM nightly | PRO 6000 | 16 slots, MTP 3, drafter output layer in FP8, `b12x` kernel, host load 91 to 93 | 12 | 60 of 60 | 623 tokens |
| vLLM nightly | PRO 6000 | 8 slots, MTP 3 | 8 | 60 of 60 | 570 tokens |
| Eke Hive 42696b1 | PRO 6000 | 6 slots, `batch_rows` 32, two servers | 6 | 60 of 60 and 60 of 60 | 764 tokens |
| Eke Hive 42696b1 | PRO 6000 | 8 slots, `batch_rows` 8 | 8 | 60 of 60 | 490 tokens |
| Eke Hive 42696b1 | PRO 6000 | 6 slots, forced drafting, two servers | 6 | **50 of 60 and 45 of 60** | 8,192 tokens, cut at the limit |
| NInfer-all 2026-12-24.5 | PRO 6000 | 2 slots, MTP 2 | 2 | 60 of 60 | 784 tokens |
| NInfer-all 2026-12-24.5 | PRO 6000 | 7 slots, no drafting | 7 | 60 of 60 | 784 tokens |

### Prompt near 1M tokens

Every engine answered `7391` correctly to a prompt of 1,034,999 tokens. The answers have 48 to 71 tokens, too few for a decode rate.

| Setup | Card | Server | First token | Prefill | Highest card memory |
|---|---|---|---:|---:|---:|
| Basalt 0.11.0 | PRO 6000 | 1 slot | 148.1 s | 7,042 tok/s | 62,074 MiB |
| Basalt 0.11.0 | PRO 5000 | 1 slot | 176.3 s | 5,897.4 tok/s | 63,949 MiB |
| Eke Hive 42696b1 | PRO 6000 | 1 slot | 159.4 s | 6,493 tok/s | 65,646 MiB |
| NInfer-all 2026-12-24.5 | PRO 6000 | 1 slot | 143.3 s | 7,229.7 tok/s | 66,648 MiB |
| vLLM nightly | PRO 6000 | 1 slot, MTP 3 | 272.5 s | 3,798 tok/s | 94,906 MiB |
| Basalt 0.11.0 | PRO 6000 | 16 slots, host load 37 to 42 | 146.6 s | 7,103.5 tok/s | 62,528 MiB |
| Basalt 0.11.0 | PRO 5000 | 32 slots, host load 15 to 32 | 171.4 s | 6,063.2 tok/s | 62,479 MiB |
| Basalt 0.11.0 | PRO 5000 | 16 slots, host load 66 to 92 | 173.6 s | 6,038.8 tok/s | 62,315 MiB |
| Eke Hive 42696b1 | PRO 6000 | 6 slots, `batch_rows` 32, host load 34 to 37 | 147.7 s | 7,009 tok/s | 65,344 MiB |
| Flare 0.7.11 | PRO 6000 | 32 requests, temperature 1.0, host load 44 to 51 | 98.1 s | 10,589.6 tok/s | 96,594 MiB |
| vLLM nightly | PRO 6000 | 12 slots, MTP 3, drafter output layer in FP8, `b12x` kernel, host load 34 to 50 | 265.1 s | 3,904 tok/s | 94,618 MiB |
| vLLM nightly | PRO 6000 | 12 slots, MTP 3, drafter output layer in FP8, `flashinfer_cutlass` kernel of Setup 4, host load 85 to 121 | 267.4 s | 3,870 tok/s | 94,540 MiB |

- **One prompt alone** - on the servers with several slots the prompt was the only request (E09-H38, E10-H43, E11-H47)
- **vLLM kernels** - only the rows and tables that name `b12x` come from that kernel. All other vLLM results come from `flashinfer_cutlass`
- **Prefill** - Basalt, NInfer-all and Flare report it. For Eke Hive and vLLM it is the prompt tokens divided by the time to the first token
- **Two agents at once** - NInfer-all with 2 slots answered two near-1M prompts at the same time, first token after 144.9 s, 73,118 MiB. The prompts were identical, so the second one used the prefill of the first. Two different prompts were not measured

## Coding work

This section gives the start commands and the client settings for one or two coding agents. For one agent use Basalt with one slot: it had the shortest time in the coding task, and it passed the agent task in 8 of 8 runs. No other setup ran the agent task.

```bash
./basalt-serve.sh 1                                          # one coding agent; script in Setup 1, port 8110
KV_MIB=0 ./ninfer-serve.sh 2 --spec mtp --draft-tokens 2     # two coding agents at the same time; script in Setup 3, port 8140
```

- **Two agents** - NInfer-all and Basalt with 2 slots gave each agent nearly the same speed in the coding task, 145.2 to 158.8 tok/s. NInfer-all gives each agent its own cache of 1,048,576 tokens; with Basalt both agents share one
- **Three agents or more** - Flare had the highest speed for each agent with three coding tasks at the same time, 163.9 to 169.3 tok/s, at temperature 1.0 like all runs of this task. It ran one tool call and its result round. The agent task, a streamed call, two calls in one reply and the Anthropic route were not tested on Flare
- **Output limit** - set at least 32,768 tokens in the client. Complete answers needed 11,350 to 26,303 tokens, most of them reasoning. A limit of 16,384 cut all three answers of Eke Hive
- **Effort and sampling** - `high`, temperature 1.0, top_p 1.0; min_p 0.005 is the default of each server here

Coding task `src/scripts/qbench_codegen.py`, effort `high`, temperature 1.0, 1,048,576 context, 8,655 prompt tokens (8,656 on NInfer-all):

| Setup | Card | Runs at the same time | Output limit | Checks per run | Output tokens | Decode tok/s | Time per run | Mean time |
|---|---|---|---:|---|---|---|---|---:|
| Basalt, 1 slot | PRO 6000 | seeds 1, 2, 3 one after another | 32,768 | 5/5, 5/5, 5/5 | 15,537 / 11,350 / 16,168 | 361.1 / 363.3 / 365.7 | 43.8 / 31.3 / 44.3 s | 39.8 s |
| Basalt, 2 slots | PRO 6000 | seeds 1 and 3 together | 32,768 | 5/5, 5/5 | 15,537 / 16,168 | 154.0 / 157.7 | 102.5 / 103.3 s | 102.9 s |
| Basalt, 32 slots | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 15,537 / 11,350 / 16,168 | 91.4 / 86.9 / 94.7 | 172.4 / 133.0 / 173.1 s | 159.5 s |
| Basalt, 16 slots: the recorded second for several agents | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 15,537 / 11,350 / 16,168 | 109.9 / 108.0 / 115.2 | 142.1 / 107.6 / 142.9 s | 130.9 s |
| NInfer-all, 2 slots, MTP 2 | PRO 6000 | seeds 1 and 2 together, then 3 | 32,768 | 5/5, 5/5, 5/5 | 21,005 / 26,303 / 12,111 | 145.2 / 158.8 / 223.8 | 145.6 / 165.7 / 54.1 s | 121.8 s |
| Flare, 32 requests: the winner for several agents | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 17,986 / 14,939 / 15,268 | 169.3 / 169.3 / 163.9 | 107.8 / 89.8 / 94.8 s | 97.5 s |
| Eke Hive, 8 slots, `batch_rows` 32 | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 15,349 / 22,614 / 16,766 | 120.7 / 139.0 / 125.0 | 128.2 / 164.6 / 134.9 s | 142.6 s |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8: the recorded third for several agents | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 20,434 / 20,680 / 19,773 | 113.3 / 109.3 / 108.5 | 181.6 / 190.5 / 183.4 s | 185.2 s |
| vLLM, 8 slots, MTP 3, without the FP8 drafter output layer | PRO 6000 | seeds 1, 2, 3 together | 32,768 | 5/5, 5/5, 5/5 | 16,182 / 24,846 / 15,736 | 99.9 / 104.0 / 101.8 | 163.3 / 239.3 / 155.2 s | 185.9 s |
| Basalt, 1 slot | PRO 5000 | one after another, seed 0 each time | 16,384 | 5/5, 5/5, 5/5 | 14,230 in each run | 290.8 / 268.2 / 290.9 | 56.7 / 53.1 / 49.0 s | 52.9 s |
| Eke Hive, 1 slot | PRO 6000 | one after another | 16,384 | 0/5, 5/5, 0/5, all cut at the limit | 16,384 in each run | 185.2 / 198.6 / 180.6 | 89.2 / 82.6 / 90.7 s | no rank, answers cut |

- **Not a proven ranking** - the number of runs at the same time, the seeds, the answer lengths and the host load differ (Basalt on the PRO 6000 33 to 41 with 1 slot, 36 to 47 with 2, 89 to 114 with 16 and 53 to 81 with 32; NInfer-all 23 to 33, Flare 35 to 47, vLLM 14 to 33 with 12 slots and 43 to 52 with 8, Eke Hive 172 to 184 with 8 slots and 170 to 193 with 1)
- **Basalt on the PRO 5000** - the three runs have one seed and are one sample of quality
- **Tool calls, all engines** - Basalt, NInfer-all, Eke Hive, vLLM and Flare each returned a valid `get_weather {"city": "Warsaw"}` call and used the tool result correctly, on the OpenAI route. Basalt ran this test on the PRO 6000, NInfer-all on its 1-slot server and Flare on its server with 1 request
- **Open NInfer-all issues** - 1284: a call without its last brackets returns as text; its repair was merged after this release. 1309: a call without an opening quote returns as text and the later calls are lost
- **What the checks cover** - the five checks read the content of the files. They do not build the extension. The agent task below builds it
- **Not measured** - the agent task on any setup except Basalt with 1 slot, and effort `low` and `max`

### Agent task

This section shows whether the setup for one coding agent can complete a whole task with tools. The agent is DeepSeek Harness 0.1.5-rc.1. The task `jupyterlab-hello-anim` asks for a JupyterLab extension; a run passes with reward 1 when 6 of 6 checks pass, and one check is the build. 2026-12-24, Basalt with 1 slot, PRO 6000, 1,048,576 context, E09-H37:

| Run | Reward | Checks | Time of the run | Requests | Generated tokens | Largest prompt | Host load |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 | 6/6 | 159.4 s | 22 | 8,776 | 49,266 tokens | 38 to 48 |
| 2 | 1 | 6/6 | 318.2 s | 46 | 17,071 | 80,613 tokens | 43 to 51 |
| 3 | 1 | 6/6 | 108.1 s | 21 | 7,090 | 48,375 tokens | 27 to 44 |
| 4 | 1 | 6/6 | 161.8 s | 33 | 12,011 | 58,131 tokens | 26 to 32 |
| 5 | 1 | 6/6 | 150.0 s | 28 | 8,797 | 59,520 tokens | 32 to 49 |
| 6 | 1 | 6/6 | 326.7 s | 36 | 14,683 | 66,683 tokens | 35 to 60 |
| 7 | 1 | 6/6 | 163.3 s | 28 | 10,320 | 52,549 tokens | 34 to 47 |
| 8 | 1 | 6/6 | 166.0 s | 31 | 16,135 | 76,296 tokens | 35 to 43 |

- **Result** - 8 of 8 runs passed; the bar is 7 of 8. Median 162.6 s, mean 194.2 s for each run
- **Time of the run** - it includes the start of the container, the agent and the build in the check
- **Requests** - 245 requests, all with HTTP status 200. The largest prompt had 80,613 tokens, so the task does not test a long context
- **Settings** - effort `high`, top_p 1.0 and min_p 0.005 came from the server flags, because the harness sends none of them. The relay wrote temperature 1.0 into each request. Output limit 65,536 tokens
- **No screenshots** - the screenshot step downloads software and was turned off with `UV_OFFLINE=1`. It is not part of the reward

Install once. harbor, daytona, litellm and the DeepSeek Harness have the versions of the measured runs:

```bash
make create_environment && make requirements   # installs Harbor in .venv
mkdir -p tmp/agent-bench/jobs tmp/agent-bench/dsh && cd tmp/agent-bench/dsh && echo '{"private":true}' > package.json
npm install --ignore-scripts --save-exact @deepseek-ai/dsh@0.1.5-rc.1
python3 ../../../src/scripts/dsh_headless_goal_patch.py .
tar czf dsh-0.1.5-rc.1-offline.tgz package.json package-lock.json node_modules && cd -
# the task image; skip this line when `docker images` shows it
DOCKER_BUILDKIT=0 docker build -t hb__gpu-benchmark-jupyterlab-hello-anim src/scripts/codegen_task/harbor/jupyterlab-hello-anim/environment
# copy of the task that starts from this image, so that a run does not build it again
T=tmp/agent-bench/nano-task; cp -r src/scripts/codegen_task/harbor/jupyterlab-hello-anim $T
echo 'FROM hb__gpu-benchmark-jupyterlab-hello-anim:latest' > $T/environment/Dockerfile
sed -i 's#"gpu-benchmark/jupyterlab-hello-anim"#"gpu-benchmark/nano-jupyterlab-hello-anim"#' $T/task.toml
```

`agent-run.sh`, one run without internet access for the agent:

```bash
#!/bin/bash
# Usage, from the project root: agent-run.sh <run id>   Start the model server first. One run at a time
# URL=<model server>, default Basalt on port 8110. OUT=<folder of the result file>
set -eu
I=${1:?usage: agent-run.sh <run id>}
URL=${URL:-http://127.0.0.1:8110}; OUT=${OUT:-reports/results/mistral-5-nano}; TOKEN=tmp/agent-bench/relay.token
HOST=$(ip -4 -o addr show eth1 | awk '{split($4,a,"/"); print a[1]}')   # address of this computer that containers reach
[ -s $TOKEN ] || (umask 077; openssl rand -hex 32 > $TOKEN)
export RELAY_TOKEN; RELAY_TOKEN=$(cat $TOKEN)
trap 'kill $(jobs -p); docker rm -f hb-nano-forwarder; docker network rm hb-nano-offline' EXIT
# The task container is on a network without internet. A second container passes port 8093 to the relay on this computer.
docker network create --internal hb-nano-offline
docker run -d --name hb-nano-forwarder --entrypoint node hb__gpu-benchmark-jupyterlab-hello-anim -e \
  "const n=require('net');n.createServer(c=>{const u=n.connect(8093,'$HOST');c.on('error',()=>u.destroy());u.on('error',()=>c.destroy());c.pipe(u).pipe(c)}).listen(8093)"
docker network connect hb-nano-offline hb-nano-forwarder
FWD=$(docker inspect hb-nano-forwarder --format '{{(index .NetworkSettings.Networks "hb-nano-offline").IPAddress}}')
python3 -u src/scripts/openai_relay.py --listen "$HOST:8093" --upstream "$URL" --token-env RELAY_TOKEN --temperature 1.0 \
  --log logs/mistral-5-nano-coding-relay.jsonl >> logs/mistral-5-nano-coding-relay.log 2>&1 &
sleep 1
UV_OFFLINE=1 HARBOR_DOCKER_NETWORK=hb-nano-offline .venv/bin/python src/scripts/qbench_agent.py --agent dsh \
  --url "$URL" --agent-url "http://$FWD:8093" --model mistral-5-nano --task tmp/agent-bench/nano-task \
  --agent-timeout 3600 --max-output 65536 --context 1048576 --temperature 1.0 \
  --label "mistral-5-nano-hello-anim-r$I" --out "$OUT/coding-hello-anim-r$I.json"
```

```bash
./basalt-serve.sh 1                  # in another terminal; wait for "loaded": true
./agent-run.sh 9                     # runs 1 to 8 are in git at commit b4b7389; read "reward" and "verifier" in the result file
curl -s 'http://127.0.0.1:8110/metrics?format=prometheus' | grep '^basalt_generation_tokens_total'   # before and after a run
```

- **Token counts** - the result file shows 0 requests and 0 tokens with Basalt, because `qbench_agent.py` reads the counter names of vLLM. Use the counter above. Without `?format=prometheus` Basalt answers in JSON
- **State of these commands** - on 2026-12-25 the task copy and `agent-run.sh` ran once against a test server without a model: the harness reached the server and the script removed its network. That run and the eight measured runs used a Python environment made by hand; some other packages in it had newer versions. The eight measured runs used an earlier script with the same settings. `make requirements` installed Harbor in `.venv` on 2026-12-25; no agent run has used it yet. The `npm` and image commands were not run in this form

### Tool calls

This section shows that the setup for one coding agent returns valid tool calls in each form that a coding agent uses. 2026-12-24, Basalt with 1 slot, PRO 6000, temperature 1.0, top_p 1.0, one request for each test, E09-H36:

| Test | Route | Result |
|---|---|---|
| One tool | `/v1/chat/completions` | passed, `get_weather {"city": "Warsaw"}` |
| Round with the tool result | `/v1/chat/completions` | passed, the answer uses the result |
| Two tools in one reply | `/v1/chat/completions` | passed, `get_weather {"city": "Warsaw"}` and `get_time {"city": "Tokyo"}` with different ids |
| One tool, streamed | `/v1/chat/completions` | passed, the call arrives in 2 parts |
| One tool | `/v1/messages`, the Anthropic route | passed, stop reason `tool_use` |

```bash
R=reports/results/mistral-5-nano/coding-toolcalls
for t in one result-round two stream; do curl -s http://127.0.0.1:8110/v1/chat/completions -H 'Content-Type: application/json' -d @$R-$t-request.json; echo; done
curl -s http://127.0.0.1:8110/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d @$R-anthropic-request.json
# expected: finish_reason tool_calls, for result-round stop; stop_reason tool_use on the Anthropic route
```

The one-tool test of the first four engines used this request at temperature 0, and Flare a request with the same text and tool at 1.0. Change the port and, for Eke Hive, the model name `hive`, for Flare `NemoChonk-Nano-95B-A7B-Preview`:

```bash
curl -s http://127.0.0.1:8110/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"mistral-5-nano","max_tokens":2048,"temperature":0,"reasoning_effort":"high","messages":[{"role":"user","content":"What is the weather in Warsaw? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
# expected: finish_reason tool_calls, arguments {"city": "Warsaw"}
```

### Claude Code start script

`src/scripts/claude-mistral-5-nano.sh` starts Claude Code against the server on port 8110. One real session on 2026-12-25 passed: Claude Code corrected a wrong result in a small Python file on Basalt with 1 slot (E11-H46). The script follows the [launcher recipe](../shared/claude-code-launcher.md).

```bash
./basalt-serve.sh 1                                                                  # in another terminal
src/scripts/claude-mistral-5-nano.sh                                                 # Basalt, port 8110
MISTRAL_5_NANO_BASE_URL=http://127.0.0.1:8130 src/scripts/claude-mistral-5-nano.sh   # vLLM, port 8130
```

- **Measured session** - Claude Code 2.1.358, 9.7 s for the whole command, 3 requests, one file read and one file edit, host load 69 to 77. The program printed 7.5 before and 5.0 after, the correct value. The requests generated 928, 281 and 432 tokens at 320.2, 335.6 and 365.9 tok/s; the largest prompt had 13,462 tokens
- **Messages** - two messages at the start did not stop the session: the claude.ai connectors are off, and `unrecognized_model` for `mistral-5-nano[1m]`
- **Not tested** - the script against vLLM, a long session and the automatic compaction
- **Effort** - the script sets `high`, the effort of all measurements here. The launcher recipe would set `max`, the highest effort of the model
- **Compact window** - 1,015,808 tokens, the context minus 32,768 output tokens

## Measurement method

This section states how the speed tables were made, so that a repeat gives comparable numbers.

- **Request** - `src/scripts/bench_saturation.py`, 512 output tokens, temperature 0, effort `high`, one discarded warm-up. Every Flare speed, and the Basalt speeds of the comparison with Flare, are at temperature 1.0. No request in the tables failed, and every reply has its full length
- **Total** - mean of the rounds. The range is the lowest and highest round, calculated from the CSV as tokens divided by the longest request; it differs by up to 4 tok/s from the total of the script
- **Host load** - the load of a table is the range during the measured rounds. For the repeats of vLLM and Eke Hive with blocks it is the range of the whole blocks, with server starts. For some tables of the PRO 5000, Eke Hive and NInfer-all it is the range of the whole test section and can be wider than during the rounds
- **Prompts** - the ladders repeat one built-in prompt, so its tokens are cached in later rounds. Repeats also use three other prompts, which stand in the [experiment ledger](../../experiments/mistral-5-nano-experiments.md#other-prompts)
- **Paths** - run the scripts below from the project root. They stay in the foreground and write to `logs/`

```bash
U=http://127.0.0.1:8110; M=mistral-5-nano; R=reports/results/mistral-5-nano; T=engine-card-ctx1048576-slots1
.venv/bin/python src/scripts/bench_saturation.py --base-url $U --model $M --reasoning-effort high --levels 1,2,4,8,16,32 --max-tokens 512 --repeats 3 --csv-out $R/$T-ladder-512.csv --md-out $R/$T-ladder-512.md
KEY=none .venv/bin/python src/scripts/run_quality.py --base-url $U/v1 --model $M --api-key-env KEY --reasoning-effort high --out $R/$T-quality.csv
.venv/bin/python src/scripts/run_context_1m.py --base-url $U --model $M --context 1048576 --out $R/$T-context1m.json
.venv/bin/python src/scripts/qbench_codegen.py --url $U --model $M --label $T --reasoning-effort high --repeats 1 --seed 1 --max-tokens 32768 --temperature 1.0 --top-p 1.0 --work-dir tmp/codegen --out $R/$T-codegen-seed1.json
```

For speeds at temperature 1.0 make a copy of the speed script that sends 1.0, top_p 1.0 and min_p 0.005, and run it with the same options:

```bash
mkdir -p tmp
sed 's/"temperature": 0,/"temperature": 1.0, "top_p": 1.0, "min_p": 0.005,/' src/scripts/bench_saturation.py > tmp/bench_t1.py
curl -s -X POST http://127.0.0.1:8150/v1/cache/reset     # Flare only: empties the prefix cache, done before each result file
.venv/bin/python tmp/bench_t1.py --base-url http://127.0.0.1:8150 --model NemoChonk-Nano-95B-A7B-Preview --reasoning-effort high --levels 1,2,4,8,16,32 --max-tokens 512 --repeats 3 --csv-out $R/$T-ladder-512.csv --md-out $R/$T-ladder-512.md
```

## Setup 1 - Basalt 0.11.0, MXFP4 pack, RTX PRO 6000 and RTX PRO 5000

Status: winner for one agent on both cards. Recommended for one coding agent, with 1 slot on the PRO 6000: 8 of 8 runs of the agent task passed. Recorded second for several agents on the PRO 6000, with 16 slots and 12 agents at temperature 0, behind Flare. It missed 70 tok/s per agent while the host load rose from 44 to 97, in the two passes at host load 64 to 109, and in all rounds at temperature 1.0. On the PRO 5000 16 slots and 8 agents have the highest passing total, from one run.

### Serve

Install, in its own folder; `/vendor/` is not in git:

```bash
mkdir -p vendor/basalt-0.11.0 && cd vendor/basalt-0.11.0
curl -fsSL -O https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz
echo "393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc  basalt-v0.11.0-linux-x64.tar.gz" | sha256sum -c && tar xzf basalt-v0.11.0-linux-x64.tar.gz
cd basalt-v0.11.0-linux-x64 && env -u VIRTUAL_ENV uv sync && bin/basalt doctor
```

`basalt-serve.sh`, with the flags of all measured servers:

```bash
#!/bin/bash
# Usage, from the project root: basalt-serve.sh <slots> [extra basalt flags]   CTX=<n> sets a fallback context
# GPU=<nvidia-smi index>: 1 = PRO 6000 (default), 2 = PRO 5000. PORT=<n>, default 8110
set -eu
SLOTS=${1:?usage: basalt-serve.sh <slots> [extra flags]}; shift
GPU=${GPU:-1}
unset CUDA_VISIBLE_DEVICES   # --gpu counts within this variable
exec vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve \
  models/jesdga--Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  --alias mistral-5-nano --gpu "$GPU" --host 127.0.0.1 --port "${PORT:-8110}" \
  --max-context "${CTX:-1048576}" --kv int8 --max-running "$SLOTS" --spec 4 \
  --reasoning-effort high --answer-room 0 \
  --temperature 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 \
  --totals-file none "$@" >> "logs/mistral-5-nano-basalt-gpu$GPU-$SLOTS.log" 2>&1
```

```bash
./basalt-serve.sh 1                      # one agent, PRO 6000
./basalt-serve.sh 16                     # several agents, up to 12, PRO 6000: the recorded second
GPU=2 PORT=8120 ./basalt-serve.sh 1      # one agent, PRO 5000
GPU=2 PORT=8120 ./basalt-serve.sh 16     # several agents, up to 8, PRO 5000
curl -s http://127.0.0.1:8110/health     # wait for "loaded": true
```

- **Proof in the log** - `slots 32 × up to 1048576 ctx` with the slot count of the start, and in each request line `hit=100.0% pcie=0.0%` and `acc=` above 0. The line `14848 of 14848 copy slots filled` is in the engine log. The script log names this file in the line `engine log:`; all starts write to the same file, so read the last such line

### Measured on the PRO 6000

2026-12-24, PRO 6000, 1,048,576 context. E06-H24 to E06-H28, E08-H34, E08-H35. The third measurement with 16 slots and its 13 to 15 agents are from 2026-12-25, E11-H44. 23 server starts before the coding tests, all loaded at this context at the first try. No request failed.

One agent, 1-slot server:

| Prompt | Output tokens | Rounds | Mean tok/s | Range | Host load |
|---|---:|---:|---:|---:|---:|
| Built-in and three others, second server | 512 | 10 | 330.4 | 308.6 to 363.5 | 38 |
| Built-in, first server | 512 | 3 | 333.9 | 329.1 to 336.9 | 60 |
| Built-in, first server | 128 | 3 | 343.1 | 342.2 to 344.2 | 59 |

In the ten rounds the built-in prompt gave 324.6 and the three other prompts 334.2 tok/s.

Ladder, 32-slot server, host load 26 to 37:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 302.7 | 297.0 to 310.1 | 302.7 | one agent |
| 2 | 289.7 | 281.7 to 303.2 | 145.4 | yes |
| 4 | 492.4 | 457.6 to 526.3 | 123.2 | yes |
| 8 | 736.1 | 692.6 to 760.3 | 92.2 | yes |
| 16 | 1,169.5 | 1,152.2 to 1,183.0 | 73.2 | yes, but not with the repeats below |
| 32 | 1,289.8 | 1,248.4 to 1,339.0 | 40.4 | no, below 70 |

- **Peak** - 1,289.8 tok/s total at 32 agents; half-rate point 1 agent in this ladder, 2 agents in the repeats below

Repeats with the built-in prompt and three other prompts. "Half" is half of one agent on the same server, a reported value and no limit:

| Slots | Agents | Rounds | Total tok/s | Per agent tok/s | Half | Host load | Passes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 2 | 25 | 329.6 (258.0 to 380.5) | 164.9 | 157.7 | 24 to 60 | yes |
| 32 | 2 | 30 | 323.0 (266.1 to 368.2) | 161.7 | 152.0 | 22 to 62 | yes |
| 8 | 2 | 25 | 318.9 (240.4 to 377.3) | 159.6 | 155.0 | 29 to 56 | yes |
| 2 | 2 | 10 | 310.8 (284.2 to 341.2) | 155.6 | 155.7 | 34 to 36 | yes |
| 3 | 2 | 10 | 259.6 (208.2 to 292.7) | 129.9 | 151.7 | 42 to 47 | yes |
| 8 | 3 | 25 | 439.6 (394.3 to 502.6) | 146.7 | 155.0 | 28 to 54 | yes |
| 4 | 3 | 25 | 434.7 (355.2 to 485.6) | 145.2 | 157.7 | 23 to 59 | yes |
| 8 | 8 | 15 | 811.2 (724.3 to 868.9) | 101.5 | 155.0 | 28 to 51 | yes |
| 32 | 8 | 15 | 639.3 (334.6 to 792.4) | 80.2 | 152.0 | 44 to 69 | yes, 13 of 15 rounds at 70 or more |
| 16 | 12 | 10 | 971.6 (894.8 to 1,079.6) | 81.1 (74.7 to 90.1) | not measured | 29 to 43 | yes, 10 of 10 rounds at 70 or more |
| 16 | 12 | 20 | 918.5 (570.4 to 1,075.4) | 76.9 (48.0 to 90.0) | 148.5 | 28 to 97 | yes, 15 of 20 rounds at 70 or more |
| 16 | 10 | 20 | 880.7 (614.9 to 1,015.5) | 88.2 (61.7 to 101.6) | 148.5 | 28 to 97 | yes, 18 of 20 rounds at 70 or more |
| 16 | 16 | 10 | 1,050.4 (975.0 to 1,116.5) | 65.8 (61.1 to 69.9) | not measured | 29 to 37 | no, below 70 |
| 16 | 12 | 20 | 876.1 (763.2 to 1,007.0) | 73.2 (63.9 to 84.1) | 151.8 | 48 to 109 | yes, 14 of 20 rounds at 70 or more |
| 16 | 13 | 20 | 906.1 (763.7 to 1,050.3) | 69.86 (58.9 to 80.9) | 151.8 | 48 to 109 | no, 0.14 below 70; 10 of 20 rounds at 70 or more |
| 16 | 14 | 20 | 938.8 (771.7 to 1,085.1) | 67.2 (55.2 to 77.6) | 151.8 | 48 to 109 | no, 7 of 20 rounds at 70 or more |
| 16 | 15 | 20 | 938.4 (728.0 to 1,094.3) | 62.7 (48.8 to 73.0) | 151.8 | 48 to 109 | no, 1 of 20 rounds at 70 or more |
| 16 | 16 | 20 | 983.4 (847.4 to 1,164.8) | 61.6 (53.1 to 73.0) | 151.8 | 48 to 109 | no, 2 of 20 rounds at 70 or more |

- **12 or 13 agents with 16 slots** - 13 agents miss the limit by 0.14 tok/s per agent. The standard error of this mean is 1.33, so the order of 12 and 13 agents at the limit is not proven. In passes 1 to 3, at host load 48 to 77, 13 agents had 939.5 tok/s total and 72.4 per agent, 12 agents 920.3 and 76.9. In passes 4 and 5, at host load 64 to 109, no count from 12 to 16 reached 70 in the mean; 12 agents had 68.5 and 66.8. Use 12 agents
- **One agent with 16 slots** - 297.1 tok/s (170.6 to 337.7, 20 rounds, host load 28 to 97) and 303.5 (196.5 to 352.6, 100 rounds, host load 48 to 109). The round of 170.6 ran while the host load rose; the next lowest of that measurement is 273.3
- **16 agents with 32 slots** - they pass in the three rounds of the ladder only. With the five repeat rounds the mean is 58.0 tok/s per agent, so the count does not pass
- **2 agents give no more total than one** - 329.6 against 330.4 tok/s of the 1-slot server. In the coding task 2 agents had 43 % of the one-agent speed each
- **Host load** - it changes the speed of several agents. With 32 slots, 4 agents had 527.5 tok/s total at host load 21 to 23 and 380.5 at 44 to 46; 16 agents had 1,169.5 in the ladder and 778.5 at host load 49 to 54. One agent did not change in these 32-slot runs. With 16 slots, 12 agents had 1,051.9 tok/s total while the load fell from 89 to 47 and 640.8 while it rose from 44 to 97
- **Memory** - 53,384 MiB after loading with 1 slot, 53,516 MiB with 16 slots, up to 56,344 MiB in the 16-slot runs, 62,074 MiB with the near-1M prompt and 62,528 MiB with that prompt on 16 slots. A second copy of the experts, 46.31 GiB, is in host memory
- **Card** - 266 W mean, up to 90.3 C
- **Temperature 1.0** - the tables above are at temperature 0. With 16 slots at temperature 1.0 and host load 40 to 58, 12, 14 and 16 agents had 57.5, 53.7 and 49.5 tok/s each and miss 70 ([Flare against Basalt](#flare-against-basalt-at-temperature-10))
- **Not measured** - 2 to 11, 13 and 15 agents at 1.0, drafting off

### Measured on the PRO 5000

2026-12-24, PRO 5000, 1,048,576 context. E01-H1, E01-H2, E02-H10 to E02-H13. Another job held 2,034 MiB of the card and computed in short bursts during all runs.

One agent, 1-slot server, host load 58 to 71:

| Prompt | Output tokens | Rounds | Mean tok/s | Range |
|---|---:|---:|---:|---:|
| Built-in | 128 | 3 | 290.2 | 288.6 to 292.4 |
| Built-in | 512 | 3 | 282.1 | 279.7 to 283.5 |
| Three other prompts, first use | 512 | 3 | 277.7 | 259.5 to 297.2 |

Ladder, 32-slot server, host load 56 to 84:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 238.0 | 234.6 to 241.7 | 238.0 | one agent |
| 2 | 259.5 | 240.2 to 286.4 | 130.1 | yes |
| 4 | 322.5 | 313.6 to 330.1 | 80.7 | yes |
| 8 | 463.1 | 406.1 to 505.2 | 58.1 | no, below 70 |
| 16 | 824.6 | 770.1 to 861.6 | 51.7 | no, below 70 |
| 32 | 972.6 | 958.6 to 992.4 | 30.5 | no, below 70 |

- **Peak** - 972.6 tok/s total at 32 agents; half-rate point 2 agents
- **Level 32 depends on the text and the cache** - later rounds gave 702.1 (other prompt 1, one round), 878.5 and 891.0 (other prompt 2) and 829.0 tok/s (built-in prompt, not cached), host load 77 to 105
- **Two agents against the 1-slot server** - half of 282.1 is 141.1 tok/s, which 130.1 per agent does not reach. The half-rate point of 2 agents holds only against the 32-slot server's own 238.0
- **Memory** - 55,201 MiB after loading with 1 slot, 55,497 MiB with 32 slots, up to 60,171 MiB in the 32-slot runs. A full copy of the experts, 47.7 GiB, is also in host memory

Settings for 2 to 8 agents, total / per agent in tok/s, mean of three rounds, one server start each. The loads are those of the whole run:

| Setting | Host load | 1 agent | 2 agents | 4 agents | 8 agents | 2 agents keep the half rate |
|---|---:|---:|---:|---:|---:|---|
| 32 slots, control | 97 to 109 | 204.3 | 216.6 / 108.5 | 391.9 / 98.0 | 498.0 / 62.4 | yes |
| 32 slots, control again | 130 to 138 | 239.9 | 257.2 / 128.7 | 357.5 / 89.5 | 484.8 / 60.7 | yes |
| 4 slots | 103 to 125 | 237.3 | 276.3 / 138.2 | 439.1 / 110.0 | 429.4 / 79.5 | yes |
| 8 slots | 91 to 115 | 256.3 | 240.4 / 120.3 | 453.1 / 113.6 | 671.1 / 84.1 | no |
| 8 slots, full ladder | 93 to 181 | 198.8 | 165.7 / 83.0 | 384.2 / 96.2 | 507.9 / 63.6 | no |
| 16 slots | 102 to 110 | 245.5 | 272.6 / 136.4 | 369.1 / 92.4 | 641.9 / 80.4 | yes |
| `--spec 0`, drafting off | 105 to 127 | 154.8 | 134.7 / 67.4 | 186.6 / 46.7 | 319.6 / 40.0 | no |
| `--spec 2` | 87 to 92 | 225.5 | 227.2 / 114.0 | 346.8 / 86.8 | 507.0 / 63.5 | yes |
| `--spec 3` | 92 to 108 | 220.3 | 239.1 / 119.8 | 339.3 / 85.0 | 504.3 / 63.1 | yes |
| `--spec 8` | 89 to 108 | 240.3 | 258.8 / 129.5 | 345.0 / 86.3 | 436.6 / 54.7 | yes |
| `--pool-workers 4` | 83 to 94 | 251.9 | 267.6 / 134.2 | 331.7 / 83.0 | 482.3 / 60.4 | yes |
| `--reproducible` | 100 to 110 | 254.5 | 246.2 / 123.1 | 361.2 / 90.5 | 481.6 / 60.3 | no |
| `BASALT_EXP_DRAFT_COST=1` | 111 to 140 | 252.5 | 230.5 / 115.3 | 340.6 / 85.2 | 416.4 / 52.3 | no |
| `--draft-vocab none` | 67 to 103 | 246.8 | 260.8 / 130.4 | 387.1 / 96.8 | 558.5 / 69.9 | yes |
| 8 slots, `--draft-vocab none` | 52 to 99 | 242.9 | 262.5 / 131.3 | 418.7 / 104.8 | 580.5 / 72.7 | yes |

- **8 slots against 32 slots, 8 agents** - four runs each: 581.3 against 491.7 tok/s total on average (runs 507.9 to 671.1 against 483.5 to 500.6), 72.9 tok/s per agent, 7 of 12 rounds at 70 or more. The count of 8 agents misses the half rate in every run. At 16 and 32 agents 8 slots gave 484.8 and 557.6 tok/s total
- **16 slots, 8 agents** - the highest total with at least 70 tok/s per agent in the mean: 641.9 tok/s (571.3 to 688.5), 80.4 per agent, 3 of 3 rounds at 70 or more. It is one run and was not repeated. This setting answered 60 of 60 questions and the near-1M prompt correctly (E11-H47). 8 slots had 671.1 in their best run and 581.3 on average
- **Two agents** - the highest total is 276.3 tok/s with 4 slots, one run; the 32-slot control gave 216.6 and 257.2 tok/s, and with trace flags 241.3 and 282.9 tok/s. No setting is proven better

### Traps

- **One shared pool** - the pool holds one conversation of the full context, for all slots together. `slots 16 × up to 1048576 ctx` in the log does not mean 16 full contexts. Two agents cannot fill 1,048,576 tokens each
- **Default context 32,768** - always set `--max-context`
- **Early end of reasoning** - `--answer-room auto`, the default, closes the reasoning early to keep room for the answer. The script sets 0
- **`--kv-pool` with a number** - refused at the start for this model
- **Host load, PRO 5000** - equal settings differed by up to 45 % between runs at host load 52 to 181. The card waited for the host: with 2 agents a shared step took 11.2 ms, of which the card needed 3.1 ms

## Setup 2 - Eke Hive 42696b1, official checkpoint, RTX PRO 6000

Status: recorded with `batch_rows` 32 - 6 agents pass with 673.7 tok/s total, below Flare, Basalt and vLLM; 4 agents have 560.5 tok/s total and 143.9 each; one agent 261.5 tok/s, below Basalt. Not recommended with forced drafting - wrong answers with several agents, 50 and 45 of 60 questions correct.

### Serve

Build from source, natively. The configure command was not recorded; the one below gives the values of the CMake cache of the measured build and was not run in this form.

```bash
git clone https://github.com/yepapa-nest/eke-hive vendor/eke-hive && cd vendor/eke-hive
git checkout 42696b1f65c3a110161e2355021c70eadbd886b0
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt cmake ninja
# libnuma headers are not on this host: take numa.h, numaif.h and numacompat1.h from the numactl v2.0.18 source into .deps/numa/include,
# and link .deps/numa/lib/libnuma.so to the installed libnuma.so.1
CUDA_VISIBLE_DEVICES="" .venv/bin/cmake -S engine -B engine/build -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CXX_FLAGS=-I$PWD/.deps/numa/include -DCMAKE_CUDA_FLAGS=-I$PWD/.deps/numa/include -DNUMA_LIB=$PWD/.deps/numa/lib/libnuma.so
CUDA_VISIBLE_DEVICES="" .venv/bin/ninja -C engine/build -j 8 hived_ml5
```

The measured build used CUDA 13.5.79, GCC 13.3.0, Python 3.12, torch 2.16.0+cpu and transformers 5.27.1.

`hive-serve.sh`:

```bash
#!/bin/bash
# Usage, from the project root: hive-serve.sh <slots, 1 to 8> [extra hived_ml5 flags]
# CTX=<n> sets a fallback context. STAGE = drafts of the first stage, BK = drafts per agent with several agents.
# Stop with: kill -TERM $(cat vendor/eke-hive/run/<slots>/pid)
set -eu
SLOTS=${1:?usage: hive-serve.sh <slots> [extra flags]}; shift
HIVE=$PWD/vendor/eke-hive
MODEL=$PWD/models/mistralai--NemoChonk-Nano-95B-A7B-Preview
LOG=$PWD/logs/mistral-5-nano-hive-$SLOTS.log
RUN=$HIVE/run/$SLOTS   # the socket path must stay below 108 characters
mkdir -p "$RUN"
set -a
. "$HIVE/config/ml5.env"
HIVE_MAX_BATCH=$SLOTS
HIVE_MTP_DRAFT_STAGE=${STAGE:-2} HIVE_ML5_MTP_BATCH_K=${BK:-3}
HIVE_ML5_TRUNK_MXFP8=${TRUNK:-2} HIVE_ML5_LM_HEAD_INT8=${HEAD_INT8:-1} HIVE_ML5_DRAFT_HEAD_Q4=1
# The language filter changes token probabilities: off, and its container paths removed.
HIVE_HANJA_FILTER_DEFAULT=0
HIVE_REQUEST_LOG=$PWD/logs/mistral-5-nano-hive-$SLOTS-requests.jsonl
set +a
unset HIVE_ML5_TOKEN_MASK HIVE_ML5_TOKEN_CTX HIVE_ML5_TOKEN_MASK_KOR HIVE_ML5_TOKEN_MASK_GLUE HIVE_ML5_TOKEN_MASK_ENG
echo $$ > "$RUN/pid"
trap 'trap - EXIT TERM INT; kill -TERM $(jobs -p) 2>/dev/null || true; wait || true; echo "=== $(date -Is) stopped" >> "$LOG"' EXIT
trap 'exit 143' TERM INT
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$HIVE/engine/build/hived_ml5" \
  --ckpt "$MODEL" --sock "$RUN/hive.sock" --cache-state "" \
  --max-ctx "${CTX:-1048576}" --max-chunk 4096 --max-batch "$SLOTS" \
  --cpu-threads 16 --host-session-mb 65536 "$@" >> "$LOG" 2>&1 &
CUDA_VISIBLE_DEVICES="" "$HIVE/.venv/bin/python" "$HIVE/server/hive_server.py" \
  --ckpt "$MODEL" --sock "$RUN/hive.sock" --host 127.0.0.1 --port 8160 >> "$LOG" 2>&1 &
wait -n   # when one process ends, the other is stopped
```

```bash
./hive-serve.sh 1                                          # one agent
HIVE_ML5_MTP_BATCH_ROWS=32 ./hive-serve.sh 6               # up to 4 agents, setting C
curl -s http://127.0.0.1:8160/health                       # wait for "ok":true; the model name is hive
```

- **Proof in the log** - `ctx 1048576 | mtp on`, `expert cache: 14848 / 14848 slots`, `all_resident=1`; in the request log `decode_cpu` 0

### Measured

2026-12-24, PRO 6000, 1,048,576 context. E01-H3, E01-H4, E03-H14 to E03-H16, E07-H29, E07-H30. The engine takes at most 8 agents, so the ladder ends at 8.

Repeats in four blocks, `batch_rows` 32, 35 rounds per row, host load 16 to 95 over the blocks. These are the numbers to use:

| Server | Agents | Total tok/s | Per agent tok/s | Passes |
|---|---:|---:|---:|---|
| 1 slot | 1 | 261.5 (229.2 to 316.0) | 261.5 | one agent |
| 6 slots | 1 | 257.4 (219.6 to 307.9) | 257.4 | one agent |
| 6 slots | 4 | 560.5 (521.8 to 641.2) | 143.9 (132.6 to 178.9) | yes |
| 6 slots | 5 | 618.0 (577.0 to 683.9) | 126.3 (118.1 to 139.0) | yes |
| 6 slots | 6 | 673.7 (634.6 to 739.2) | 116.1 (107.5 to 129.3) | yes |

- **Half rate** - 130.8 tok/s. 4 agents keep it and 5 agents miss it, with the built-in prompt (139.9 and 125.0 against 129.6) and with the three other prompts (146.5 and 127.1 against 131.6)

The tables below are the older runs of the same day at higher host load.

One agent, 512 tokens, 1-slot server, engine default:

| Rounds | Mean tok/s | Range | Host load |
|---|---:|---:|---:|
| 14 rounds, four prompts, in alternation with another setting | 216.8 | 124.9 to 272.9 | 147 to 181 |
| Built-in prompt, 8 of these 14 | 206.4 | 124.9 to 232.9 | same |
| Three other prompts, 6 of these 14 | 230.7 | 194.8 to 272.9 | same |
| First server, 3 rounds | 202.8 | 195.5 to 207.6 | 156 to 196 |

At 128 tokens the first server gave a mean of 172.4 tok/s (152.4 to 183.7).

Ladder, 8 slots, default `batch_rows` 8, host load 169 to 186:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 202.1 | 188.3 to 210.9 | 202.1 | one agent |
| 2 | 307.3 | 302.1 to 312.7 | 159.8 | yes |
| 4 | 428.8 | 401.6 to 464.3 | 109.8 | yes |
| 6 | 540.4 | 456.0 to 598.1 | 91.6 | yes |
| 8 | 677.2 | 665.9 to 696.5 | 85.5 | yes |

A repeat on the same server gave 529.5 tok/s total at 5 agents, 107.9 per agent, and 204.4 for one agent.

Ladder, 8 slots, `HIVE_ML5_MTP_BATCH_ROWS=32`, host load 161 to 191:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 206.2 | 168.0 to 238.0 | 206.2 | one agent |
| 4 | 491.6 | 432.8 to 533.3 | 125.9 | yes |
| 5 | 548.0 | 543.5 to 558.8 | 111.7 | yes |
| 6 | 566.8 | 508.2 to 600.4 | 96.5 | yes |
| 8 | 614.3 | 567.5 to 642.4 | 78.2 | yes |

Ladder, 6 slots, `HIVE_ML5_MTP_BATCH_ROWS=32`, host load 167 to 175:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 226.3 | 222.9 to 231.0 | 226.3 | one agent |
| 2 | 349.5 | 331.2 to 371.3 | 176.7 | yes |
| 4 | 484.9 | 441.3 to 508.1 | 124.7 | yes |
| 5 | 574.4 | 547.6 to 620.6 | 120.0 | yes |
| 6 | 589.1 | 574.6 to 608.6 | 100.6 | yes |

- **Peak** - 677.2 tok/s total at 8 agents with 8 slots and default `batch_rows`; half-rate point 5 agents in these runs, 4 agents in the repeats above

Alternating repeats, 6 slots, 12 rounds per cell, host load 134 to 183, total and per agent in tok/s:

| Setting | 5 agents, total | 5 agents, per agent | 6 agents, total | 6 agents, per agent |
|---|---:|---:|---:|---:|
| D: default, `batch_rows` 8 | 523.0 (471.6 to 574.1) | 106.8 | 569.3 (512.0 to 605.0) | 96.7 |
| C: `batch_rows` 32 | 540.8 (490.2 to 581.7) | 110.6 | 591.0 (545.4 to 638.0) | 100.7 |
| F: C with forced drafting, 2 drafts per agent - **wrong answers, not usable** | 552.3 (516.6 to 587.0) | 113.4 | 583.0 (470.7 to 647.8) | 100.2 |

- **Setting F is not a result** - it gave 50 and 45 of 60 correct answers with 6 questions at the same time; settings C and D gave 60 of 60. Its speeds do not count
- **Memory** - 57,398 MiB after loading with 1 slot, 57,806 MiB with 8 slots, up to 59,650 MiB in the 6-slot repeats, 65,646 MiB after the near-1M prompt. The daemon also keeps 46.22 GiB of experts in host memory
- **Card** - at the 300 W limit with 8 agents, up to 90.1 C in all runs
- **Published, not measured here** - at 350 W, 295.3 / 420.0 / 596.6 / 820.9 tok/s at 1 / 2 / 4 / 8 agents. The publisher's own benchmark gave 172.7 / 413.2 / 592.2 tok/s here at 1 / 4 / 8 agents (8 slots, `batch_rows` 32, host load near 180). Host load, power limit and WSL2 differ; the cause of the difference was not isolated

### Traps

- **Forced drafting gives wrong answers** - do not set `HIVE_MTP_BATCH_FULL=1 HIVE_MTP_FIXED_K=3 HIVE_ML5_MTP_BATCH_K=2` (setting F) with several agents. 5 and 6 of 60 replies ran to the 8,192-token limit, others had no answer line or a wrong value. Four of these questions, sent one at a time, were answered correctly. Which variable is the cause was not isolated
- **At most 8 slots** - and at 8 active agents the default `batch_rows` 8 stops drafting
- **Full contexts** - KV memory grows with use. By calculation about 5 full contexts of 1,048,576 tokens fit, not 8
- **Dense layers in BF16** - `HIVE_ML5_TRUNK_MXFP8=0` is the default of `config/ml5.env`. The script sets MXFP8 for the dense layers and INT8 for the output layer, an additional quantization of the checkpoint
- **Language filter** - on by default; it changes token probabilities. The script turns it off
- **Card not empty at the start** - the daemon then keeps fewer than 14,848 experts on the card and runs slowly. Read the `cache fit` line
- **Prefix cache** - `curl -s -X POST 'http://127.0.0.1:8160/flush_cache?timeout=60'` empties it

## Setup 3 - NInfer-all 2026-12-24.5, .ninfer build, RTX PRO 6000

Status: recommended for two coding agents at the same time, because each one has its own cache of 1,048,576 tokens. Recorded for one agent and for several agents, where 2 agents have the highest passing total, 310.1 tok/s. The 32-slot server with a shared pool is not recommended - 75.3 tok/s for one agent.

### Serve

Install; the release needs version 2026-12-18.10 or later for this model:

```bash
B=ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-5ee8ce9e6f4b; V=$PWD/vendor/ninfer-all-2026-12-24.5
mkdir -p $V/dl $V/unpacked && cd $V/dl
curl -fL -O https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-24.5/$B.tar.zst.001
echo "39f4277d9c9f3c7aff809e4da6f6c587cd40f6ecc2d815d70d5e4655d689d55a  $B.tar.zst.001" | sha256sum -c && zstd -dc $B.tar.zst.001 | tar -x -C $V/unpacked
```

`ninfer-serve.sh`:

```bash
#!/bin/bash
# Usage, from the project root: ninfer-serve.sh <slots> [extra ninfer-serve flags, for example --memory-plan]
# CTX=<n> sets a fallback context. KV_MIB=0 gives each slot its own cache; another value is the size of one shared pool.
set -eu
SLOTS=${1:?usage: ninfer-serve.sh <slots> [extra flags]}; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
POOL=()
# One whole context takes 8 layers x 656 B x 1,048,576 = 5,248 MiB; the default pool holds five of them.
[ "$SLOTS" -gt 1 ] && POOL=(--kv-page-budget "${KV_MIB:-26240}")
# No --spec: with one slot the engine drafts by itself (MTP, 2 drafts, lookup 8), with more it does not.
exec vendor/ninfer-all-2026-12-24.5/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-5ee8ce9e6f4b/ninfer-serve \
  models/WaveCut--NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --model-id mistral-5-nano --host 127.0.0.1 --port 8140 \
  --max-context "${CTX:-1048576}" --max-concurrency "$SLOTS" "${POOL[@]}" \
  --expert-residency device --kv-dtype fp8 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 \
  --default-reasoning-effort high --thinking-answer-reserve 0 \
  --request-log-jsonl "logs/mistral-5-nano-ninfer-$SLOTS-requests.jsonl" \
  "$@" >> "logs/mistral-5-nano-ninfer-$SLOTS.log" 2>&1
```

```bash
./ninfer-serve.sh 1                                          # one agent
KV_MIB=0 ./ninfer-serve.sh 2 --spec mtp --draft-tokens 2     # two agents, coding work
curl -s http://127.0.0.1:8140/health                         # wait for "status":"ok"
```

- **Proof** - log line `CUDA graphs ready`; with `--spec mtp` also `Mistral 5 uses MTP`, and with one slot `mtp accepted 18/24` with the counts of the request in each request line; `/props` with `n_ctx` 1048576 and `total_slots`; `/metrics` with `requests_deferred` 0

### Measured

2026-12-24, PRO 6000, 1,048,576 context. E01-H5, E01-H6, E04-H17 to E04-H20.

Alternating repeats, 18 rounds per cell (built-in prompt 6, three other prompts 4 each), host load 24 to 37, tok/s:

| Setting | 1 agent, all prompts | 1 agent, built-in | 1 agent, other prompts | 2 agents, total | 2 agents, per agent |
|---|---:|---:|---:|---:|---:|
| 1 slot, engine default | 211.7 (196.2 to 249.1) | 202.9 | 216.1 | not possible | not possible |
| 2 slots, MTP 2 | 209.5 (198.6 to 233.6) | 205.4 | 211.5 | 310.1 (278.6 to 345.1) | 155.4 (140.4 to 172.6) |
| 2 slots, MTP 2, `--lookup-ngram 8` | 209.8 (194.5 to 247.0) | 202.4 | 213.4 | 308.7 (284.8 to 349.8) | 154.7 (143.6 to 174.9) |

- **2 agents pass** - every round of both 2-slot settings is above 70 tok/s per agent, and above the half rate of 105.9
- **One agent at 128 tokens** - 209.8 tok/s (186.4 to 223.2, 3 rounds, 1 slot, host load 108 to 123)

3 slots and 4 slots with MTP 2, built-in prompt, 3 rounds each, total / per agent in tok/s:

| Server | Host load | 1 agent | 2 agents | 3 agents | 4 agents |
|---|---:|---:|---:|---:|---:|
| 3 slots | 24 to 31 | 204.7 | 229.1 / 115.2 | 250.2 / 83.5 | not possible |
| 4 slots, `NINFER_CUDA_SYNC=spin` | near 33 | 200.3 | 225.1 / 112.6 | 235.4 / 78.6 | 241.2 / 60.4 |

3 agents pass, with a lower total than 2 agents on the 2-slot server. At 2 agents both servers are slower than the 2-slot server.

Ladder, 32 slots with a shared pool of 26,240 MiB, no drafting, host load 59 to 142 - not recommended:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 75.3 | 71.4 to 79.2 | 75.3 | one agent |
| 2 | 128.7 | 121.0 to 133.3 | 64.4 | no, below 70 |
| 4 | 171.5 | 157.0 to 184.6 | 42.9 | no, below 70 |
| 8 | 215.5 | 194.5 to 231.8 | 27.0 | no, below 70 |
| 16 | 233.0 | 214.1 to 264.6 | 14.6 | no, below 70 |
| 32 | 294.8 | 277.9 to 308.1 | 9.2 | no, below 70 |

Ladder, 7 slots with separate caches, no drafting, two rounds, host load 24 to 31:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 159.4 | 157.4 to 161.5 | 159.4 | one agent |
| 2 | 185.9 | 185.2 to 186.6 | 93.0 | yes |
| 3 | 235.1 | 232.1 to 238.3 | 78.5 | yes |
| 4 | 262.5 | 254.9 to 270.2 | 65.7 | no, below 70 |
| 5 | 276.9 | 272.8 to 281.2 | 55.4 | no, below 70 |
| 6 | 293.6 | 290.7 to 296.5 | 49.0 | no, below 70 |
| 7 | 297.0 | 296.4 to 297.8 | 42.5 | no, below 70 |

- **Highest passing total in this table** - 235.1 tok/s at 3 agents, below the 310.1 of the 2-slot server. The half rate is 105.9 tok/s from the 1-slot server, which 2 agents miss
- **Host load** - the same 7-slot server gave 154.5 / 137.6 / 174.7 / 177.4 / 194.1 / 236.4 / 261.9 tok/s total at 1 to 7 agents at host load 60 to 112
- **Peak** - 310.1 tok/s total at 2 agents; 32 agents gave 294.8 tok/s at the higher host load. Half-rate point 2 agents
- **Memory** - 66,646 MiB with 1 slot, 73,118 MiB with 2 slots, 79,734 MiB with 3, 86,318 MiB with 4, 93,702 MiB with 7. 8 separate caches do not fit by calculation
- **Published, not measured here** - 300.0 tok/s at 1 agent (600 W card); in another test 167.9 / 275.1 / 403.7 / 564.6 tok/s at 1 / 2 / 4 / 8 agents (power not stated)

### Traps

- **More than 2 slots** - only slots 0 and 1 have CUDA graphs for decoding and drafting (engine document `docs/mistral5.md`). Other batch sizes start each kernel separately
- **Drafting is off with more than one slot** - unless `--spec mtp` is given. With 4 or more active agents it drafts nothing
- **Shared pool** - the 32-slot server with the pool gave 75.3 tok/s for one agent, the 7-slot server without it 154.5
- **Default context 8,192** - always set `--max-context`
- **Reserve for the answer** - the default ends the reasoning 512 tokens before the output limit. The script sets 0

## Setup 4 - vLLM nightly, official checkpoint, RTX PRO 6000

Status: recorded third for several agents on the PRO 6000, with 12 slots, MTP 3 and the drafter output layer in FP8. Recommended when a request needs another temperature than 1.0 and the agents together need more than one full context. Not recommended for one agent - 105.9 tok/s, below the target of 140.

### Serve

`make mistral_environment` creates `.venv-mistral` with vLLM `0.36.0rc1.dev801+g3f73d2829`, torch 2.14.0+cu130 and flashinfer-python 0.7.7. The kernel compiler variables come from [toolchain and environment](../shared/toolchain-env.md).

This setup runs without the CuTe-DSL kernels of vLLM. Error 999 was recorded for these kernels with other models and an older GPU booking library; with this model it was expected, not seen. Without CuTe-DSL vLLM stops at the start with `CuTe-DSL backend requested but CuTe-DSL is not available`. This file switches CuTe-DSL off and prevents this stop. It does not change the booking library or the environment. Save it as `vendor/no-cutedsl-cuda-quant/sitecustomize.py`:

```python
# With this folder on PYTHONPATH, `import cutlass` fails and vLLM selects kernels without CuTe-DSL.
# In addition: vLLM names backend="cute-dsl" in its MXFP8 quantize call;
# this sends that call to FlashInfer's own C++ kernel (backend="cuda"). Nothing in the booking library is changed.
import importlib.abc, importlib.util, sys

sys.modules["cutlass"] = None
NAME = "flashinfer.quantization.fp8_quantization"


class Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            quantize = module.mxfp8_quantize

            def cuda_quantize(*a, backend="auto", **k):
                return quantize(*a, backend="cuda" if backend == "cute-dsl" else backend, **k)

            module.mxfp8_quantize = cuda_quantize

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
```

`vllm-serve.sh`:

```bash
#!/bin/bash
# Usage, from the project root: vllm-serve.sh <slots> [extra vllm serve flags]
# CTX=<n> sets a fallback context. SPEC=<json> replaces the drafting configuration.
set -eu
SLOTS=${1:?usage: vllm-serve.sh <slots> [extra flags]}; shift
MTP3='{"method":"mtp","num_speculative_tokens":3}'
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=$PWD/vendor/no-cutedsl-cuda-quant
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs
export PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
exec .venv-mistral/bin/vllm serve "$PWD/models/mistralai--NemoChonk-Nano-95B-A7B-Preview" \
  --served-model-name mistral-5-nano --host 127.0.0.1 --port 8130 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --max-model-len "${CTX:-1048576}" --max-num-seqs "$SLOTS" --kv-cache-dtype fp8_ds_mla \
  --kernel-config.linear_backend_per_quant '{"mxfp8":"flashinfer_cutlass"}' \
  --speculative-config "${SPEC:-$MTP3}" \
  --enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral \
  --default-chat-template-kwargs '{"reasoning_effort":"high"}' \
  --override-generation-config '{"temperature":1.0,"top_p":1.0,"min_p":0.005}' \
  "$@" >> "logs/mistral-5-nano-vllm-$SLOTS.log" 2>&1
```

```bash
# several agents, up to 12: the recorded third
SPEC='{"method":"mtp","num_speculative_tokens":3,"draft_lm_head_quantization":"fp8"}' ./vllm-serve.sh 12
./vllm-serve.sh 8        # without the FP8 drafter output layer
./vllm-serve.sh 32       # highest vLLM total without the limit of 70 tok/s
curl -s http://127.0.0.1:8130/v1/models     # ready when it answers
```

- **Proof in the log** - `Resolved architecture: Mistral5MTP`, `Using max model len 1048576`, `Maximum concurrency for 1,048,576 tokens per request`, `FlashInferCutlassMxfp8LinearKernel`, `Graph capturing finished`; for the FP8 drafter output layer `CutlassFp8LinearKernel` with `lm_head`

### Measured

2026-12-24, PRO 6000, 1,048,576 context. E01-H7 to E01-H9, E05-H21 to E05-H23, E07-H31 to E07-H33, E08-H34, E08-H35. The table of the two kernels is from 2026-12-25, E11-H45.

The best vLLM setting for several agents, 12 slots, MTP 3, drafter output layer in FP8, built-in prompt and three other prompts. Three blocks for 1 to 10 agents, one block and one server start for 11 and 12 agents:

| Agents | Rounds | Total tok/s | Per agent tok/s | Rounds at 70 or more per agent | Host load of the blocks |
|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 105.9 (87.9 to 118.3) | 105.9 | 30 of 30 | 21 to 70 |
| 8 | 30 | 616.6 (557.6 to 691.8) | 80.8 (74.1 to 88.9) | 30 of 30 | 21 to 70 |
| 9 | 30 | 663.2 (600.6 to 736.6) | 77.0 (71.0 to 84.8) | 30 of 30 | 21 to 70 |
| 10 | 30 | 729.8 (674.2 to 825.9) | 76.6 (70.7 to 85.8) | 30 of 30 | 21 to 70 |
| 11 | 10 | 802.7 (752.7 to 889.9) | 75.9 (72.6 to 83.6) | 10 of 10 | 25 to 70 |
| 12 | 10 | 841.8 (781.3 to 968.5) | 74.0 (69.7 to 83.6) | 9 of 10 | 25 to 70 |

Second measurement of the same setting, two blocks with a new server each, host load 15 to 63:

| Agents | Rounds | Total tok/s | Per agent tok/s | Rounds at 70 or more per agent |
|---:|---:|---:|---:|---:|
| 1 | 20 | 106.6 (99.8 to 111.2) | 106.6 | 20 of 20 |
| 10 | 20 | 740.8 (684.8 to 821.7) | 77.4 (71.9 to 84.4) | 20 of 20 |
| 12 | 20 | 856.6 (782.6 to 983.0) | 75.0 (68.3 to 84.0) | 19 of 20 |

- **Half rate** - 53.0 and 53.3 tok/s; every count in both tables keeps it
- **Prompt groups** - both pass at every count. The lowest value is the built-in prompt at 12 agents, 71.1 tok/s per agent and 73.1 in the second measurement; the other prompts gave 75.9 and 76.2
- **12 agents are close to the limit** - 10 agents are the safer choice, because they passed in all 50 rounds of both measurements, up to host load 70. 12 agents passed in 28 of 30 rounds with 12 slots. With 12 slots no agent count was measured above that load; with 8 slots 8 agents passed in the mean at host load 61 to 94

The same setting with 16 slots, one server start, two passes of 5 rounds, total / per agent in tok/s:

| Pass | Host load | 11 agents | 12 agents | 13 agents | 14 agents |
|---|---:|---:|---:|---:|---:|
| 1 | 19 to 24 | 791.5 / 75.9 | 865.6 / 76.1 | 884.2 / 71.6 | 950.5 / 71.3 |
| 2 | 32 to 102 | 626.8 / 59.0 | 739.3 / 65.1 | 673.2 / 53.8 | 831.4 / 61.8 |

- **13 and 14 agents do not pass** - in pass 1 the built-in prompt gave 68.7 and 67.7 tok/s per agent. In pass 2 no count passes
- **Pass 2** - the speed fell when the host load rose. The load is the probable cause, not proven. 10 agents were not measured at that load
- **12 agents over this server and the first 12-slot measurement** - 20 rounds, 822.1 tok/s total, 72.3 per agent, 15 of 20 rounds at 70 or more. The built-in prompt misses with 68.1

Kernel `b12x` against `flashinfer_cutlass`, 16 slots, MTP 3, drafter output layer in FP8, blocks in the order `b12x`, `flashinfer_cutlass`, `b12x`, built-in prompt and three other prompts, total / per agent in tok/s:

| Kernel | Rounds per count | Host load | 1 agent | 12 agents | 14 agents | 16 agents |
|---|---:|---:|---:|---:|---:|---:|
| `b12x` | 20 | 62 to 102 | 103.8 | 791.3 (691.5 to 938.4) / 69.2 | 864.9 (748.5 to 977.1) / 64.9 | 942.1 (622.5 to 1,058.7) / 61.7 |
| `flashinfer_cutlass` | 10 | 95 to 113 | 87.8 | 709.8 (499.9 to 819.4) / 62.0 | 797.0 (678.7 to 960.0) / 59.7 | 888.1 (826.6 to 987.8) / 58.4 |

- **No gain is proven** - every difference is smaller than the distance between the lowest and highest round of `flashinfer_cutlass`, and that kernel ran at higher host load. In the rounds at host load 85 to 105 `b12x` had 3 % more total at 12 agents. This setup keeps `flashinfer_cutlass`
- **No count from 12 to 16 agents passes** - with both kernels the mean is below 70 tok/s per agent. With `b12x` 12 agents had 70 or more in 7 of 20 rounds
- **`b12x` ladder** - 79.4 / 143.9 / 279.2 / 472.6 / 735.3 / 591.8 tok/s total at 1 / 2 / 4 / 8 / 16 / 32 agents on 16 slots, three rounds, host load 79 to 115. At 32 agents 16 requests waited in a queue. 4 agents pass with 71.7 tok/s each, 8 agents miss with 62.0; 9 to 11 agents were not measured. Half-rate point 16 agents

The tables below are the older runs of 2026-12-24.

Ladder, 32 slots, MTP 3, host load 36 to 40:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 93.0 | 89.9 to 95.3 | 93.0 | one agent |
| 2 | 165.1 | 159.5 to 175.1 | 84.5 | yes |
| 4 | 323.7 | 315.2 to 330.9 | 82.2 | yes |
| 8 | 575.0 | 557.2 to 586.2 | 74.3 | yes |
| 16 | 908.8 | 889.3 to 941.4 | 59.2 | no, below 70 |
| 32 | 1,323.9 | 1,262.8 to 1,368.0 | 43.0 | no, below 70 |

- **Peak** - 1,323.9 tok/s total at 32 agents. Half-rate point 16 agents. In this ladder the limit of 70 tok/s ends the passing counts at 8 agents

Repeats, built-in prompt and three other prompts:

| Server | Agents | Rounds | Total tok/s | Per agent tok/s | Rounds at 70 or more per agent | Host load |
|---|---:|---:|---:|---:|---:|---:|
| 8 slots, MTP 3, drafter output layer in FP8 | 1 | 10 | 94.4 (84.5 to 103.0) | 94.4 | 10 of 10 | 61 to 94 |
| 8 slots, MTP 3, drafter output layer in FP8 | 8 | 20 | 577.1 (515.8 to 636.8) | 75.5 (69.0 to 82.1) | 19 of 20 | 61 to 94 |
| 32 and 8 slots, MTP 3, three servers | 1 | 30 | 93.3 (79.0 to 105.3) | 93.3 | 30 of 30 | 30 to 82 |
| 8 slots, MTP 3 | 7 | 15 | 477.2 (429.8 to 552.4) | 71.5 (65.5 to 83.0) | 9 of 15 | 51 to 82 |
| 32 and 8 slots, MTP 3, three servers | 8 | 30 | 545.0 (422.6 to 638.0) | 71.4 (54.6 to 81.5) | 22 of 30 | 30 to 82 |
| 32 slots, MTP 3 | 9 | 5 | 586.5 (531.8 to 616.0) | 68.0 (63.6 to 70.0) | 0 of 5 | 39 to 43 |
| 32 slots, MTP 3 | 10 | 5 | 618.9 (599.3 to 643.1) | 64.9 (61.8 to 67.8) | 0 of 5 | 39 to 43 |

- **8 agents pass in the mean in these repeats** - in both prompt groups, not in every round. One of the three servers without the FP8 drafter output layer gave 69.9 tok/s per agent alone (15 rounds) and missed the limit
- **One agent, 1-slot server** - 85.4 tok/s at 512 tokens (76.9 to 90.5, 3 rounds) and 79.2 at 128 tokens, host load 44 to 52
- **FP8 drafter output layer** - the quality set gave 60 of 60 with 12 slots and 8 questions at the same time, and the coding task 5/5 checks with seeds 1, 2 and 3. The model checks every draft with its own output layer in BF16
- **Memory** - vLLM takes the free memory of the card for its KV pool: 89,406 to 89,978 MiB after loading, 92,870 MiB in the speed runs of the 12-slot setting and 95,068 MiB in its coding task, at most 96,060 MiB in all runs (12 slots, MTP 2). The pool holds 4.16 full contexts with the 12-slot setting, 4.13 with 16 slots, 4.20 with 8 slots and the FP8 drafter output layer, 4.32 without it, 4.10 with 32 slots
- **Start time** - 2 min 35 s to 3 min with 8 slots, 1 min 41 s and 3 min 16 s with 12 slots; the first start took about 8 min, because vLLM compiled its kernels
- **Published, not measured here** - PRO 6000 Max-Q, 300 W, 1M context, default kernel: 97.7 / 413.1 / 581.1 tok/s at 1 / 8 / 16 agents

### Traps

- **Not every agent can fill its context** - the agents share 4.16 full contexts with 12 slots. 12 agents can use about 363,000 tokens each at the same time, by calculation
- **`b12x` kernel** - a CuTe-DSL kernel; the publisher states 22 % more speed. Three starts here without the file above ran without error 999. A gain is not proven, see the table of the two kernels in [Setup 4](#setup-4---vllm-nightly-official-checkpoint-rtx-pro-6000)
- **Slow first use of a prompt length** - the first request with a new prompt had 2.0 s to the first token, because one kernel was compiled in that request
- **Default of 1,024 slots** - always set `--max-num-seqs`

## Setup 5 - Flare 0.7.11, signed Flare package, RTX PRO 6000

Status: winner for several agents on the PRO 6000, with a server for 32 requests and 16 agents; 18 agents also pass in the mean. Recorded for one agent - 194.6 tok/s, below Basalt. It needs a helper library to start on this WSL2 driver, and its temperature is fixed at 1.0.

### Serve

- **Booking** - book the PRO 6000 through the hub before every start. The start script removes the hub token and all other variables from the environment, so the GPU booking library does not ask the hub about the card. The Star Colonel approved this start on 2026-12-25. The booking library stays loaded in the Flare process. Never remove it and never bypass its check
- **Publisher key** - the package holds executable GPU code, signed by the publisher `eidonix`. That code can read the data of the Flare process. The owner of the workstation must approve the key before the first start. The Star Colonel approved this publisher and this package on 2026-12-24. Another package or another key needs a new approval
- **Helper library** - Flare 0.7.11 did not start on this WSL2 driver in 2 of 2 starts: `host CUDA address collision at 0xc0000000000`. With `flare-va-guard.so` 4 of 4 starts worked

Install, in its own folder; `/vendor/` is not in git. The archive needs no install script:

```bash
mkdir -p vendor/flare-0.7.11/home && cd vendor/flare-0.7.11
curl -fL -O https://github.com/NVIDIA/hyperflare-inference/releases/download/v0.7.11/flare-linux-amd64.tgz
echo "42e323ca5b16674594d5176591e958c3f06c912770968f8cae5d0484741f4a03  flare-linux-amd64.tgz" | sha256sum -c && tar xzf flare-linux-amd64.tgz
```

The source of this version is tag v0.7.11, commit `bf94837e48acaba844eea1718be6f32c2115d4c2`. The download of the package is in [Model](#model).

`flare-va-guard.c`, saved in `vendor/flare-0.7.11/`:

```c
/* Refuses one page: Flare 0.7.11 puts a guard page at 0xc0000200000, directly above its 2 MiB host range.
 * The WSL2 driver then moves the reservation at 0xc0000000000 and Flare stops with "host CUDA address collision".
 * Flare skips a guard page it cannot place. Nothing else changes; dlopen, dlsym and cu* stay with the GPU booking library. */
#define _GNU_SOURCE
#include <errno.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
void *mmap(void *a, size_t n, int prot, int flags, int fd, off_t off) {
  if (a == (void *)0xc0000200000 && n == 4096 && prot == PROT_NONE) { errno = EEXIST; return MAP_FAILED; }
  return (void *)syscall(SYS_mmap, a, n, prot, flags, fd, off);
}
void *mmap64(void *a, size_t n, int prot, int flags, int fd, off_t off) { return mmap(a, n, prot, flags, fd, off); }
```

```bash
gcc -shared -fPIC -O2 -o vendor/flare-0.7.11/flare-va-guard.so vendor/flare-0.7.11/flare-va-guard.c   # from the project root
```

- **Reason** - Flare reserves host memory at the fixed address 0xc0000000000 and places a guard page directly above it. A small CUDA test on this card gave the same result: with the guard page the driver returned another address, without it the right one
- **Effect** - the library refuses this one guard page. Flare then continues without it. The library exports only `mmap` and `mmap64`

`flare-serve.sh`:

```bash
#!/bin/bash
# Usage, from the project root: flare-serve.sh <requests at the same time, 1 to 32> [extra flare run flags]
# Book the PRO 6000 (nvidia-smi index 1) through the hub first: no hub token is passed, so the booking library does not ask the hub.
set -eu
N=${1:?usage: flare-serve.sh <requests at the same time> [extra flags]}; shift
FLARE=$PWD/vendor/flare-0.7.11
MODEL=$PWD/models/eidonix--NemoChonk-Nano-95B-A7B-Preview-FLARE
[ "$N" = 1 ] && POLICY=interactive || POLICY=throughput
exec env -i HOME="$FLARE/home" PATH=/usr/bin:/bin LANG=C.UTF-8 LD_PRELOAD="$FLARE/flare-va-guard.so" \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_MAX_CONNECTIONS=32 \
  "$FLARE/flare/flare" run "$MODEL/model.safetensors" \
  --publisher-keys "$MODEL/publisher.json" \
  --dangerously-approve-key 99559bd5309d7415be1f863a4b2047f60ce4f794cc3d51e01517b596e766a90e \
  --dangerously-accept-publisher eidonix \
  --verify-weights --deployment gb202-tp1 --gpus 0 \
  --max-concurrency "$N" --scheduler-policy "$POLICY" \
  --kv-cache-limit memory --kv-cache-extend off \
  --no-advertise --host 127.0.0.1 --port 8150 "$@" >> "logs/mistral-5-nano-flare-$N.log" 2>&1
```

```bash
./flare-serve.sh 32                                                # several agents: the winner, 16 agents recommended
./flare-serve.sh 1                                                 # one agent
until curl -sf http://127.0.0.1:8150/health; do sleep 2; done      # ready: {"status":"ok"}
```

- **State of this script** - the form above ran on 2026-12-25 with 32 requests and was ready after 69 s. The measured script had the same flags and the same environment; it used absolute paths, wrote a process number to a file, and got the helper library from its caller
- **Download address** - it is made from the release tag and the file name and was not tested. The checksum is the one GitHub publishes for this file
- **Key** - the start without a terminal needs the two `--dangerously-` flags and `publisher.json`. They accept only this key and this publisher
- **Network** - at the start Flare reads `publisher.json` from huggingface.co and refuses a withdrawn key
- **Proof** - log lines `concurrency 32`, `0.0 GiB host` and `4893312 KV tokens`; `/v1/models` with `max_model_len` 1048576; `/metrics` with `flare_host_kv_pages` 0, `flare_preemptions_total` 0 and a rising `flare_speculative_drafts_total`; during a run `flare_active_requests` equal to the agent count and `flare_pending_requests` 0

### Measured

2026-12-25, PRO 6000, 1,048,576 context, temperature 1.0, top_p 1.0, min_p 0.005. E10-H39 to E10-H43. No request failed and every reply has its full length.

One agent:

| Server | Output tokens | Rounds | Mean tok/s | Range | Host load |
|---|---:|---:|---:|---:|---:|
| 1 request, built-in and three other prompts | 512 | 20 | 194.6 | 180.9 to 232.9 | 34 to 41 |
| 1 request, built-in prompt | 128 | 3 | 179.3 | 174.6 to 182.9 | 34 to 41 |
| 32 requests, built-in and three other prompts | 512 | 19 | 182.2 | 149.0 to 197.0 | 27 to 68 |

Ladder, server with 32 requests, built-in prompt, three rounds, host load 27 to 32:

| Agents | Total tok/s, mean | Range of the rounds | Per agent tok/s | Passes |
|---:|---:|---:|---:|---|
| 1 | 187.9 | 178.8 to 197.0 | 187.9 | one agent |
| 2 | 301.5 | 266.2 to 322.3 | 152.4 | yes |
| 4 | 540.6 | 528.7 to 549.4 | 136.6 | yes |
| 8 | 837.1 | 831.7 to 841.1 | 107.2 | yes |
| 16 | 1,210.4 | 1,199.1 to 1,232.6 | 77.7 | yes |
| 32 | 1,877.9 | 1,832.9 to 1,901.6 | 60.3 | no, below 70 |

- **Peak** - 1,877.9 tok/s total at 32 agents; half-rate point 8 agents

All rounds of the server with 32 requests around the limit, built-in prompt and three other prompts, host load 27 to 68. The counts 22, 24 and 26 have the built-in prompt only:

| Agents | Rounds | Total tok/s | Per agent tok/s | Rounds at 70 or more per agent | Passes |
|---:|---:|---:|---:|---:|---|
| 12 | 8 | 984.2 (952.6 to 1,034.0) | 84.5 (82.0 to 87.4) | 8 of 8 | yes |
| 16 | 19 | 1,211.7 (1,121.0 to 1,283.0) | 78.1 (73.1 to 82.1) | 19 of 19 | yes |
| 17 | 8 | 1,209.1 (1,184.1 to 1,243.1) | 73.7 (72.1 to 75.2) | 8 of 8 | yes |
| 18 | 18 | 1,218.1 (936.6 to 1,303.9) | 70.1 (56.6 to 74.1) | 11 of 18 | yes, in the mean |
| 19 | 16 | 1,287.8 (1,226.1 to 1,359.6) | 69.8 (66.5 to 73.0) | 8 of 16 | no, below 70 |
| 20 | 18 | 1,344.3 (1,269.1 to 1,433.2) | 69.3 (65.0 to 73.6) | 8 of 18 | no, below 70 |
| 22 | 2 | 1,440.8 (1,427.8 to 1,453.8) | 67.2 (67.0 to 67.5) | 0 of 2 | no, below 70 |
| 24 | 2 | 1,460.6 (1,378.5 to 1,542.7) | 65.6 (65.6 to 65.7) | 0 of 2 | no, below 70 |
| 26 | 2 | 1,618.2 (1,603.9 to 1,632.6) | 63.5 (62.8 to 64.2) | 0 of 2 | no, below 70 |

- **16 or 18 agents** - 18 agents have the highest total at a passing count, 0.5 % more than 16. The ranges of 16, 17 and 18 agents overlap, so no order between them is proven. With 18 agents the built-in prompt misses with 66.9 tok/s per agent. Use 16 agents: every single request had at least 70.0 tok/s
- **First round with 18 agents** - it had 936.6 tok/s total and a late first token. It is in the mean. Without the first two rounds the mean is 1,236.6 total and 71.0 per agent
- **Quality** - 60 of 60 questions correct with 16 at the same time, all answers complete
- **Coding task** - 5/5 checks in 3 of 3 runs at the same time, 163.9 to 169.3 tok/s ([Coding work](#coding-work))
- **Near-1M prompt** - answered `7391`, first token after 98.1 s, the shortest time of all setups ([Prompt near 1M tokens](#prompt-near-1m-tokens))
- **Memory** - 96,578 MiB with 1 request and 96,594 MiB with 32, after loading and in every run: Flare takes the free memory of the card for its KV pool. The model takes 63.3 GiB. The pool holds 4,893,312 tokens with 32 requests, 4.67 full contexts, and 5,087,232 tokens with 1 request. No expert and no KV is in host memory
- **Drafting** - up to 7 drafts for each step; 249,638 of 439,252 offered drafts were accepted
- **Slots** - 32 active requests at 32 agents; no request waited in 1,762 samples, and none was preempted
- **Card** - up to 306.5 W and 89.4 C
- **Start time** - 32 to 37 s in three starts, and 69 s in a fourth at host load 101 to 117, with the check of the weights
- **Published, not measured here** - 300 W Max-Q: 196.4 / 559.8 / 1,198.0 / 1,464.1 tok/s at 1 / 4 / 16 / 32 agents

### Traps

- **Temperature is fixed at 1.0** - with top_p 1.0 and min_p 0.005. A request with temperature 0 gets an answer made at 1.0, without a notice. The counter `flare_sampling_parameter_clamped_total` in `/metrics` shows such requests. The quality and near-1M scripts sent 0, so their answers were also made at 1.0. The near-1M result file says temperature 0; this is the value that was sent
- **Not every agent can fill its context** - 16 agents can use about 305,000 tokens each at the same time, by calculation
- **Card must be empty** - Flare takes all free memory, so no second server fits beside it
- **Model name** - `NemoChonk-Nano-95B-A7B-Preview`; `mistral-5-nano` is the name on the other servers
- **No context flag** - the package fixes 1,048,576 tokens for each request
- **Local package** - `--revision`, `--filename` and `--cache-dir` are refused with a local path

## Tested, no gain

A setting counts as a gain when its mean is above the control mean by more than the distance between the lowest and highest control round. All runs at 1,048,576 context. The verdicts of E01 to E08 are of 2026-12-24, when the half rate was also a limit for several agents.

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Basalt, PRO 5000: 4, 8 or 16 slots in place of 32 | At 2 agents 276.3 / 240.4 / 272.6 tok/s total against 236.9 of the control; 8 agents miss the half rate with every slot count, but have at least 70 tok/s each in the mean with 8 and 16 slots | E02-H10 | Refuted (null) |
| Basalt, PRO 5000: drafting off | 134.7 tok/s total at 2 agents and 154.8 at 1, below every control round | E02-H11 | Refuted |
| Basalt, PRO 5000: `--spec` 2, 3 or 8 in place of 4 | 227.2 / 239.1 / 258.8 tok/s total at 2 agents against 236.9 | E02-H11 | Refuted |
| Basalt, PRO 5000: `--pool-workers 4`, `--reproducible`, `BASALT_EXP_DRAFT_COST=1`, `--draft-vocab none` | 267.6 / 246.2 / 230.5 / 260.8 tok/s total at 2 agents against 236.9 | E02-H12 | Refuted (null) |
| Basalt, PRO 6000: 8 slots in place of 32 | 811.2 against 639.3 tok/s total at 8 agents, +26.9 %, inside the control range of 334.6 to 792.4; 8 agents miss the half rate with both | E06-H26 | Refuted (null) |
| Basalt, PRO 6000: `--draft-vocab none` with 4 slots | 264.8 against 318.9 tok/s total at 2 agents; slower at 1, 2 and 3 agents | E06-H27 | Refuted |
| Eke Hive, PRO 6000: `HIVE_ML5_MTP_BATCH_ROWS=32` | 540.8 against 523.0 tok/s total at 5 agents, +3.4 %, inside the control range | E03-H14 | Refuted (null) |
| Eke Hive, PRO 6000: forced drafting, every draft checked, 2 drafts per agent | Wrong answers with several agents: 50 and 45 of 60 against 60 of 60. In the repeats also slower, 532.1 against 560.5 tok/s total at 4 agents | E03-H15, E07-H30 | Refuted, not usable |
| Eke Hive, PRO 6000: 5 agents with `batch_rows` 32 | 126.3 tok/s per agent against the half rate of 130.8 | E07-H29 | Refuted |
| Eke Hive, PRO 6000: `HIVE_MTP_FIXED_K=3`, one agent | 217.2 against 216.8 tok/s | E03-H16 | Refuted (null) |
| NInfer-all, PRO 6000: 7 slots with separate caches | No count above 1 passes against 105.9 tok/s | E04-H17 | Refuted |
| NInfer-all, PRO 6000: 3 or 4 slots with MTP 2 | 3 agents miss the half rate; 2 agents are slower than with 2 slots | E04-H19 | Refuted |
| NInfer-all, PRO 6000: `--lookup-ngram 8` with 2 slots | 308.7 against 310.1 tok/s total at 2 agents | E04-H20 | Refuted (null) |
| vLLM, PRO 6000: 8 slots in place of 32 | 550.8 and 533.1 against 569.3 tok/s total at 8 agents | E05-H21 | Refuted (null) |
| vLLM, PRO 6000: 2 drafts in place of 3, with 12 slots | 545.1 tok/s total at 8 agents, 71.4 per agent; 9, 10 and 12 agents miss 70 tok/s | E05-H22 | Refuted (null) |
| vLLM, PRO 6000: drafter output layer in FP8 | 577.1 against 545.0 tok/s total at 8 agents, +5.9 %, inside the control range and not in alternation | E05-H23 | Refuted (null) |
| Basalt with 16 slots in place of vLLM with 12 slots, 12 agents, PRO 6000 | 990.7 against 848.1 tok/s total at the same host load, +142.6, below the control spread of 152.0. At 10 agents the gain is proven, 894.0 against 738.8 (E08-H34). Basalt has the higher mean total; at 12 agents the order is not proven | E08-H35 | Refuted (null) |
| vLLM, PRO 6000: 16 slots for 13 or 14 agents | 62.7 and 66.5 tok/s per agent over two passes against 70 | E07-H32 | Refuted |
| vLLM, PRO 6000: `b12x` kernel in place of `flashinfer_cutlass`, 16 slots, 12 agents | 791.3 against 709.8 tok/s total, +81.5, below the control spread of 319.5; the control ran at higher host load. Both miss 70 tok/s per agent, 69.2 and 62.0 | E11-H45 | Refuted (null) |
| Basalt, PRO 6000: 13 agents in place of 12, 16 slots | 906.1 against 876.1 tok/s total, but 69.86 tok/s per agent against 70. The distance of 0.14 is smaller than the standard error of 1.33, so no order is proven | E11-H44 | Refuted (null) |

The FP8 drafter output layer is part of the recorded vLLM setting, because every passing count above 8 was measured with it. Its own gain is not proven.

## Under test

None

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| Basalt `--kv-pool 1M` and `--kv-pool 256k` | Refused at the start: `mistral5: --kv-pool N\|full: the pool holds one conversation of the context and the slots' state; no floor` | E02-H13 |
| The other 14 engines of the [engine list](../shared/inference-engines.md) with the verdict TEST that support this model: Strata, Perence, siphon-engine, Seppia, chonk.cpp, llama.cpp, ik_llama.cpp, Project Maya, ExLlamaV3 with TabbyAPI, lunatic-local, kaiLLM, tqLLM, RAD and Phylotic | Not measured. The Star Colonel decided on 2026-12-25 that for this model only the top engines need a measurement: Basalt, Flare, vLLM, NInfer-all and Eke Hive | none |
| Smaller quantized builds | Search finished on 2026-12-24, no candidate; see [Smaller quantized builds](#smaller-quantized-builds) | none |
| Speed ladders of vLLM, Eke Hive and NInfer-all at temperature 1.0 | Not measured; Flare against these engines is a comparison of 1.0 with 0 | none |
| Cause of the lower Basalt speed at temperature 1.0 | The temperature and the host load both changed | none |
| Flare on an unchanged start, without `flare-va-guard.so` | Stops on this WSL2 driver with `host CUDA address collision` | E10-H39 |
| Basalt with 16 slots against vLLM with 12 slots at the same high host load | The host load changed between the blocks of E08; only blocks 3 and 4 had the same load, 26 to 35. The runs of 2026-12-25 at high host load were not in alternation | none |
| Quality of vLLM with `flashinfer_cutlass` and 12 questions at the same time | Measured with 8 at the same time; with `b12x` 12 at the same time gave 60 of 60 | none |
| Several agents with long contexts at the same time | The speed runs used prompts of about 110 to 503 tokens | none |
| Agent task on Flare, NInfer-all with 2 slots, vLLM or Eke Hive | Only the setup for one coding agent was tested | none |
| Any engine on an idle host | Other projects used the processor in all runs | none |

### Smaller quantized builds

No smaller build found on Hugging Face on 2026-12-24 both loads in the measured Basalt 0.11.0 or vLLM nightly and has a possible gain in speed or number of agents. Nothing was downloaded or started. One repository could not be read. The search covered builds for these two engines, the winners of the two profiles on that day.

Basalt 0.11.0 accepts only MXFP4 experts for this model. The measured vLLM accepts only MXFP4 experts, with the other layers in MXFP8 or BF16. The control for a smaller build is the build with the original bits in the same engine: the Basalt pack with 59.21 GB or the official checkpoint with 63.29 GB. The column Engine names the measured engine, Basalt or vLLM, whose control applies; the reason names another engine or a fork that the build needs. KL is the divergence from the source model, published by each author on different texts. A lower value is better.

| Build | Revision | Size | Engine | Reason why it was not measured |
|---|---|---:|---|---|
| `abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`, 3.16 bits | `8b51a202a555` | 44.35 GB | Basalt | EXL3 experts; needs the author's fork of Basalt. Published mean KL 0.0275 |
| `abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`, 3.02 bits | `8b51a202a555` | 42.99 GB | Basalt | EXL3 experts; needs the author's fork of Basalt. KL of this file not found |
| `abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`, 2.18 bits | `8b51a202a555` | 32.60 GB | Basalt | EXL3 experts; needs the author's fork of Basalt. Published mean KL 0.0932 |
| `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` | `1be4fe548bc7` | 57.19 GB | vLLM | Dense layers in NVFP4; its patch is for Mistral's vLLM fork and must be ported. No quality number published. Published on DGX Spark: 53.9 to 63.5 tok/s against about 27.5 for the official checkpoint |
| `Minachist/NemoChonk-Nano-95B-A7B-Preview-W3A16-EfficientQAT` | `7fda1eb4462d` | 47.19 GB | vLLM | INT3 experts; needs a patched vLLM fork. Published mean KL 0.0127 |
| `nivvis/NemoChonk-Nano-Preview-REAP-77B-A7B` | `3df338341663` | 53.19 GB | vLLM | Expected to load, but 104 of 512 experts per layer are removed. Published KL 0.2610. It reads almost the same weights per token, so no speed gain is expected |
| `nivvis/NemoChonk-Nano-Preview-REAP-73B-A7B` | `ccbacb464bdb` | 50.86 GB | vLLM | As above, with 128 of 512 experts per layer removed. Published KL 0.3141. The repository `nivvis/NemoChonk-Nano-Preview-REAP-73B-A7B-Heretic` (`c3460d5c068d`, 50.86 GB) is an uncensored variant of this build |
| `xfalcox/NemoChonk-Nano-95B-A7B-Preview-Ampere-Mixed` | `babdcadce0ce` | 57.07 GB | vLLM | Needs a patched vLLM fork for A100-class cards |
| `Beling86/NemoChonk-Nano-95B-A7B-MXFP4-W8A8` | `d00d55410105` | 57.17 GB | vLLM | Needs a patched vLLM fork for A100-class cards. No vision part. Published KL 0.0032 |
| `JoaoZaokk/NemoChonk-Nano-95B-A7B-NVFP4-SIGReg` | `fe485fb622e4` | 54.61 GB | vLLM | Dense layers in NVFP4 or FP8; only a PyTorch reference loader exists. Published KL 0.0218 |
| `Paultimate/Mistral-5-Nano-Coder-Bastet-Cal-446` | `0e6eed177be9` | 38.32 GB | Basalt | Needs the Bastet fork of Basalt. Experts are removed. Published perplexity 13 % higher on general text |
| `Paultimate/Mistral-5-Nano-Coder-Bastet-Cal4Tier-512` | `b225f661f1bd` | 45.53 GB | Basalt | Needs the Bastet fork of Basalt. Published KL 0.082 on general text |
| `FlopSterStudios/RadiSalt-MMAScout`, IQ2_XS file | `21ccded4f9d5` | 40.79 GB | Basalt | IQ2_XS experts; made for the RadiSalt engine |
| `ouroborosofficial/nemochonk-nano-95b`, three files | `72983d3b56b9` | 45.15 to 45.72 GB | Basalt | EXL3 or Q3_K and Q2_K experts; needs nemochonk-engine |
| `DarkKitsune/NemoChonk-Nano-95B-A7B-Heterosis-UD-Q3_K_XL-Basalt-Uncensored` | `af4dc75d7368` | 56.79 GB | Basalt | Q3_K experts; made from an uncensored model; tested by its author on Basalt-Ada. Its card says that it also loads in Basalt, but the source code of Basalt 0.11.0 refuses these experts |
| `jdmsadfS/Mistral-5-Nano-95B-A7B-Preview-MXFP4-Basalt` | `80e7f77cfce2` | 57.96 GB | Basalt | Same MXFP4 experts; smaller only because it is text only. Needs a fork of Basalt |
| `ncls-p/NemoChonk-Nano-95B-A7B-Preview-Q8_0-BF16-MXFP4-Basalt` | `e34b39d36cef` | 55.89 GB | Basalt | Same MXFP4 experts; smaller only because the vision part is a separate file of 3.11 GiB |

- **Largest possible gain** - the NVFP4-Spark build. It needs new engine code and was not measured
- **Not smaller** - `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-NVFP4`, the vLLM candidate of the design, has 65.62 GB, and the measured vLLM refuses its configuration

## Sources

- [`docs/experiments/mistral-5-nano-experiments.md`](../../experiments/mistral-5-nano-experiments.md) - E01-H1 to E11-H47
- `reports/results/mistral-5-nano/` - the five `*-proof.txt` files, with the log lines that prove experts on the card, context, slots and drafting for each engine, and the five tool-call requests `coding-toolcalls-*-request.json`. The per-run files are in git at commit `b4b7389`; read one with `git show b4b7389:reports/results/mistral-5-nano/<file>`. Prefixes of the per-run files: `decide-` repeats of vLLM and Eke Hive, `final-` comparison of Basalt and vLLM, `coding-` tool calls, agent task and near-1M prompts on servers with several slots, `flare-` Flare, `flare-vs-basalt-` Basalt rounds at temperature 1.0, `many-basalt-` third measurement of Basalt with 16 slots, `vllm-b12x-` kernels of vLLM, `claude-session` Claude Code session
- `docs/superpowers/specs/2026-12-24-mistral-5-nano-design.md` - targets, profile rules and the published speeds
- [Inference engines (shared)](../shared/inference-engines.md) - published speeds and flags of each engine
