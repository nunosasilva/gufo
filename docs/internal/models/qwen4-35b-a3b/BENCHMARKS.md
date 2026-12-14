# Qwen4 35B-A3B benchmarks

As of December 7, 2026 (Gufo columns; llama.cpp as of December 4).

`gufo bench -p 2048 -n 128 -r 2` (release build, PR #1712 on `9dd5a068`) against
`llama-bench -fa 1` at llama.cpp `59b71652`, ROCm 10.1, Strix Halo 128 GB.

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3638 | 1282 | 60.3 | 42.5 |
| 8,192 | 3510 | 1119 | 57.8 | 40.0 |
| 32,768 | 3302 | 752 | 57.5 | 35.4 |

An AR decode step reads about 3.14 GB of weights, 189 GB/s at 60.3 tok/s.

MTP over the same bench text (`-p 2048 -n 128 -r 3`): the model file's own
Q5_K MTP block (re-encoded as Q8_0 at upload) 82.1 tok/s with 56 of 100
drafts accepted; the separate Q8_0 sidecar 75.9 tok/s, 47 of 93.

On December 7, 2026, PR #1712 against main `9dd5a068` (two alternating
pairs): tg128 59.16 → 60.34 (depth 0), 56.63 → 57.76 (8,192), 56.40 → 57.48
(32,768); pp2048 3615 → 3638, flat at depth. Flash-Next Q4: identical greedy
output (AR and MTP), tg 31.99 → 32.04, pp2048 1954 → 1954, MTP 69.9 → 70.1.

On December 6, 2026 (release build of this round against main 616aafff9 on
the same host): AR tg128 59.05 → 60.01 (depth 0), 56.53 → 57.39 (8,192),
56.25 → 57.15 (32,768); pp2048 3617 → 3633. The built-in MTP block on the
bench text: 82.9 → 86.7 tok/s (56 of 100 → 60 of 103 drafts accepted; the
Q6_K experts change the text). Served greedy MTP over the 11 prompts of
`docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json`
(256 tokens, one session): geometric mean 93.7 → 94.5 tok/s.

## UD-Q8_K_XL

As of December 6, 2026: `gufo bench -p 2048 -n 128 -d 0,8192,32768 -r 2`
(release build) against `llama-bench -fa 1` at llama.cpp `59b71652` on the
same file. MTP uses the model file's own head (`--mtp-model` set to the
first shard).

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg | Gufo MTP tg |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2806 | 1135 | 34.7 | 27.4 | 42.7 |
| 8,192 | 2816 | 1013 | 34.0 | 26.4 | 120.1 |
| 32,768 | 2689 | 705 | 33.9 | 24.3 | 125.9 |

`main` at `b06368af` on the same file: pp 1543 / 1554 / 1514, tg 29.6 /
29.1 / 29.1; it cannot load the BF16 MTP block. With MTP the prompt runs
the draft block too (pp 2508 / 2494 / 2385). An AR step reads about 4.3 GB
of weights; the BF16 projections are 2.4 GB of it.

Qwen4 Q4 and Flash-Next Q4 (`-p 2048 -n 128 -r 2`, two alternating runs,
main `b06368af` against this change): identical greedy output hashes for Q4
AR, Q4 MTP and Flash-Next; Q4 pp 3582/3584 → 3577/3569, tg 58.0/59.2 →
59.2/59.2; Flash-Next pp 1529 (stalled arm)/1909 → 1917/1908, tg 31.9/31.9
→ 31.9/31.9.

## Updated MTP head and DFlash2 GGUF

As of December 7, 2026: release build of the change that installs the
DFlash2 GGUF from `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (`66d7eb47`) and
Unsloth revision `400b9113` (Qwen's December 7 MTP update; shard 1 of each
quant and the separate MTP files changed). UD-Q4_K_XL, the harness of the
next section (21 prompts of 384 tokens at 1-8 users, then one user at
depth, then four users at 32K; `--sessions 8 --context 73728`, greedy,
thinking off). Servers alternated old built-in MTP (`85a51187`), new
built-in MTP, new separate `mtp-Qwen4-35B-A3B-Q8_0.gguf`, DFlash2, then the
reverse; the two rounds of each mode agree within 1.5 %. All 31 outputs are
the same text in all four modes.

| Users | MTP, old head | MTP, new built-in | MTP, new Q8_0 file | DFlash2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 103.4 | 124.6 | 124.0 | 134.6 |
| 2 | 135.5 | 156.8 | 156.0 | 171.3 |
| 4 | 167.1 | 188.9 | 187.3 | 206.8 |
| 8 | 203.5 | 219.6 | 217.5 | 241.9 |

Tokens per step at one user: old MTP 2.70, new built-in 4.04, new file
4.12, DFlash2 4.46.

| Depth (prompt tokens) | Question | MTP, old | MTP, new built-in | MTP, new file | DFlash2 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7,957 | code | 101.5 | 134.1 | 133.1 | 141.0 |
| 7,952 | summary | 99.3 | 120.0 | 122.9 | 114.6 |
| 30,133 | code | 103.7 | 135.5 | 139.0 | 144.3 |
| 30,128 | summary | 102.6 | 122.7 | 121.3 | 107.9 |
| 56,033 | code | 103.3 | 146.0 | 143.1 | 149.2 |
| 56,028 | summary | 100.8 | 123.0 | 122.1 | 104.6 |

Four users at 32K, aggregate: old MTP 145.7, new built-in 159.7, new file
160.1, DFlash2 154.9. The new head gains 8-21 % over the old at 1-8 users
and 21-41 % at depth; DFlash2 stays
ahead on short prompts (+8-10 %) and code at depth (+2-7 %), and the new MTP
now leads summaries at depth (+5-18 %) and four users at 32K (+3 %). The
GGUF drafter is byte-identical to what the removed startup quantization
produced from RadixArk's checkpoint, so DFlash2 matches the previous
section's numbers (C1 134.6 both).

## DFlash2 against MTP: users and depth

As of December 7, 2026: release build of the DFlash2 branch, UD-Q4_K_XL,
RadixArk's checkpoint loaded with `--dflash-model` (quantized at startup),
MTP from the built-in head; `--sessions 8 --context 73728`, HTTP, greedy
(temperature 0, presence penalty 0), thinking off. Servers alternated MTP,
DFlash2, DFlash2, MTP; the two rounds of a mode agree within 1.5 %. Every
output is the same text in both modes, every round and every user count.

21 prompts (two each of code, JSON, repetitive output, math and SQL, and
the 27B speculative corpus), 384 tokens, sent by 1-8 clients; aggregate
tokens/s over wall time:

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 98.7 | 129.1 | +31 % |
| 2 | 130.7 | 163.3 | +25 % |
| 4 | 158.5 | 191.9 | +21 % |
| 8 | 184.9 | 219.9 | +19 % |

Context depth (the repository's documentation as the prompt, a question
after it, 256 tokens; decode tokens/s):

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 100.1 | 144.3 | +44 % |
| 7,952 | Summary | 97.8 | 134.2 | +37 % |
| 30,133 | Python script | 97.9 | 140.8 | +44 % |
| 30,128 | Summary | 96.0 | 105.5 | +10 % |
| 56,033 | Python script | 101.5 | 144.3 | +42 % |
| 56,028 | Summary | 93.0 | 102.7 | +10 % |

Four users at 30K tokens (four questions, one document): 141.2 against 155.8
tokens/s aggregate (+10 %).

UD-Q8_K_XL, same runs (branch merged with the UD-Q8_K_XL support):

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 59.0 | 77.0 | +31 % |
| 2 | 79.7 | 91.8 | +15 % |
| 4 | 89.5 | 101.8 | +14 % |
| 8 | 99.4 | 114.1 | +15 % |

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 60.9 | 90.8 | +49 % |
| 7,952 | Summary | 58.4 | 68.5 | +17 % |
| 30,133 | Python script | 59.6 | 88.0 | +48 % |
| 30,128 | Summary | 60.4 | 70.4 | +17 % |
| 56,033 | Python script | 62.8 | 89.7 | +43 % |
| 56,028 | Summary | 58.0 | 61.1 | +5 % |

Four users at 30K tokens: 84.3 against 88.9 tokens/s aggregate (+5 %).

## Text LoRA overhead (December 7, 2026)

UD-Q4_K_XL on gfx1151 in the balanced power profile, engine API, each adapter
at scale 1e-20 against no selection on fresh sessions: a 2,048-token prefill
followed by 32 greedy tokens in AR and with the built-in MTP head. Seven
alternating pairs, the first dropped; IDs and MTP acceptance (25/25) matched
in every pair. Median paired changes (adapted targets run without decode
graphs):

| Adapter | Sites | Prefill | AR decode | MTP decode |
| --- | --- | ---: | ---: | ---: |
| UnderTides, rank 3 | 80 dense | +2.8% | +2.4% | +0.7% |
| nchapman, rank 1 | 44 dense, 22 routed | +5.9% | +2.5% | +0.8% |
| SC117 P3, rank 2 | 52 dense, 26 routed | +7.8% | +2.7% | +1.2% |
| rockerBOO trial-217, rank 50 | 80 dense | +18.6% | +13.1% | +5.3% |

Routed stacks cost mostly in prefill, where each one updates eight rows per
token. At scale 1, measured for SC117 and trial-217 only, prefill and AR
decode stayed within 0.2 points. MTP decode rose to +1.8% for SC117 (25/25
drafts accepted) and +14.9% for trial-217, whose 24/24 against stock's 25/25
costs one more verification cycle.

## Q8_0 K/V cache

As of December 12, 2026, `feat/qwen4exp-q8-kv` measured on the tree whose parent
is `f8c18ac5` (the branch has since been rebased onto `720002c8`, which changes
an NPU encoder pool and a CI test script, no path a cell below exercises), this
host (Ryzen AI MAX+ 392, gfx1151, 64 GB), platform profile `performance`,
UD-Q4_K_XL, `gufo bench -p 2048 -n 64 -d 0,200000 -r 2`, medians of two runs
with the spread the tool reports.

| Depth | pp2048 f16 | pp2048 q8_0 | tg64 f16 | tg64 q8_0 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3,596 ± 6 | 3,509 ± 4 (−2.4%) | 61.1 ± 0.8 | 60.0 ± 1.2 (−1.8%) |
| 200,000 | 2,884 ± 3 | 2,672 ± 11 (−7.4%) | 56.6 ± 0.0 | 54.9 ± 0.0 (−3.0%) |

Decode costs a little too, and the sign is reproducible rather than noise: in
the four sessions this branch was measured in, the 200,000-token cell read
−2.1%, −1.4%, −2.2% and −3.0%, and the shallow one −1.7%, −0.3%, −1.6% and
−1.8% — q8_0 slower every time, by less than the prefill cost. That is the
same per-key-tile staging described below, kept small because the indexer's
extent bounds how many tiles a decode step reads; a deeper context reads more
of them, which is why the loss grows from 1–2% to 2–3%. `-r 2` gives only the
range of two samples, so the four-session figures are the ones to quote. In
the prefill column the sign reproduces too, but across sessions the
200,000-token q8_0 cell read 2,663 to 2,733, so quote its magnitude as −5 to
−8% rather than exactly −7.4%. Two things cost this, and their sizes differ
with depth. At a wide batch the f16 run keeps the fused `AttentionF16Gemm`
(projection, norm and RoPE in one WMMA launch) and q8_0 takes `Dense +
PrepareAttention`, because that epilogue cannot quantize in place: a roughly
constant per-token cost, which is what the shallow cell shows. At depth a
second, per-key-tile cost adds to it: staging a quantized tile is an 8-byte
load plus its scale, one conversion to half per value and one packed half2
multiply per pair, where f16 copies one 16-byte `uint4`; a deep prefill walks
every key of the context for every query tile. That is why the penalty grows
with context, and why decode's loss stays small until the context is deep: the
indexer caps how many tiles a decode step reads, and a deeper context reads
more of them (the f16 column barely moves from 61.1 to 56.6 over 200,000
tokens). **The storage is a memory trade that costs prefill and a little
decode, not a speedup.** No Q8_0 kernel instantiation spills: `check-kernel-resources.py
--report` gives 0 B of scratch for all five families, the same as their f16
twins; `AttentionKernel<4>`'s quantized twin needed `kBatch` 8 -> 4 to stay
clean, which the concurrency table below (the only one that reaches that
instantiation) was measured on.

Concurrent serving, `gufo serve --sessions 8 --context 200704`, greedy, 64
tokens per request, 2,010-token prompts so each request runs a fresh prefill,
all sessions warmed first:

| Users | f16 per user | f16 aggregate | q8_0 per user | q8_0 aggregate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 59.5 | 59.5 | 59.0 | 59.0 |
| 2 | 45.3 | 90.7 | 44.3 | 88.7 |
| 4 | 34.4 | 137.5 | 34.2 | 136.7 |
| 8 | 24.3 | 194.1 | 23.9 | 191.4 |

Measured on the same head (parent `f8c18ac5`), so the eight-user row is the cell
that exercises `AttentionKernel<4>`'s quantized twin after the `kBatch` change. Decode
throughput is within 2.2%, all in f16's favour (0.6% to 2.2%), which matches
the single-session result above. The spread is
larger than the differences: the same f16 two-user cell read 86.4 in the previous
run of this script and 90.7 here, a 5% swing with no code change on that path, so
no cell here separates the two storages and the 200,000-token single-session
column above is the one to read.

**One sharing loss to know about**: the shared cache only lends a peer's mapped
pages to a component whose row divides a 2 MiB page (`kPageBytes % row_bytes ==
0`), which 1,024 does and 544 does not, so a q8_0 K/V component never adopts
another session's pages and its captures copy instead of sharing. The
alternative is byte-granular adoption inside the shared runtime; padding the
row cannot fix it, because a power-of-two page has only power-of-two divisors.

State, from the same row widths the engine allocates: a full 200,704-token
session's K/V is **3.828 GiB** as f16 and **2.034 GiB** as q8_0 (10 layers ×
2 planes × 480 B saved per token). The basis for the session count is those
rows alone: 22.25 GiB are left beside the 33.75 GiB of resident weights (the
`size` column of `gufo bench`) on a 56 GiB device, which is 5.8 rows-only
sessions as f16 and 10.9 as q8_0 — so the engine's eight-session concurrency cap
binds for q8_0, while five fit as f16 once each session's pools, convolutional
state and private buffers are counted. Eight against five is the honest pair for
`--sessions`. The checkpoints follow: a captured
516-token prefix is 88,207,536 B as f16 and 83,253,936 B as q8_0, the
difference being exactly `516 × 10 × 2 × 480`.

## Grouped routed down projection (December 13, 2026)

The down projection of a decode pass was request-bound rather than
bandwidth-bound: at 8 concurrent sessions it cost 16.1 ms of a 78.8 ms pass for
0.65 GB of the pass's 9.41 GB, because a touched expert's block fits the 32 MiB
MALL and every slot re-issued the load and re-decoded it. One wave now decodes
one weight row once and applies it to every adjacent rank of that expert
(`mul_mat_vec_moe_down_grouped`, chosen for `Q5_K`/`Q6_K` by
`mul_mat_vec_moe_dispatch`'s by-expert down view).

UD-Q4_K_XL, `--sessions 8 --context 200704 --kv-dtype q8_0 --speculative
dflash2`, greedy, 384 tokens, prefix cache hit in every timed request, one
server per cell at `platform_profile=performance`, one session, the shipped build
measured before and between the two arms, so the paired deltas are what to
read:

| pair | before | after | delta |
| --- | ---: | ---: | ---: |
| 1 | 325.7 | 344.4 | +5.7 % |
| 2 | 323.7 | 346.4 | +7.0 % |

Identical `decode_steps` (864), identical 3.556 tokens/step and identical output
text in all four cells. One user and four users are unchanged (−1.3 % to
+5.2 %, inside the spread): the reuse the grouping exploits is 1.6 slots per
touched expert at one user and 8.75 at eight.

Under `rocprofv3 --kernel-trace` the down projection's total time drops 27.3 %
for Q6_K (1,116.5 → 811.9 ms over 3,480 → 3,192 launches) and 27.0 % for Q5_K
(641.6 → 468.7 ms over 2,320 → 2,128), i.e. 20.7 % and 20.4 % per launch
(320.8 → 254.3 µs, 276.5 → 220.2 µs) with fewer launches doing the same work —
477.5 ms of the 852 ms the whole profiled run loses. Greedy output is byte-identical (13 requests × 384 tokens,
token for token), the operator test compares the grouped launch against the
per-slot ones with `memcmp` at 2–640 ranks, and a mutation that feeds the first
rank's activation to every rank of a group diverges within 27 tokens. The kernel is
reachable only for this model: the by-expert down view accepts an expert width of
512 or 640 (`mul_mat_vec_moe_dispatch`), and `Q5_K`/`Q6_K` blocks are 256 wide,
so Flash-Next's 640-wide down projections can never be either format — the
launcher asserts it anyway. Qwen4's 40 trunk layers mix 24 `Q6_K` and the rest
`Q5_K` down weights, and every one of them is covered by the goldens above.

## Drafter choice at concurrency (December 13, 2026)

AR (no drafter), the model's own MTP head and DFlash2 on one harness, one build
and one session — `--sessions 8 --context 200704 --kv-dtype q8_0`, greedy, 384
tokens, every timed request a prefix-cache hit (`prompt_n=0`), two passes per
mode with the 8-user DFlash2 cell anchored at the start, middle and end of the
sweep (+1.6 % drift). The 384 generated tokens are byte-identical in all three
modes at every concurrency, so this is schedule, not output.

| users | AR | MTP | vs AR | DFlash2 | vs AR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60.7 | 132.1 | +118 % | 131.7 | +117 % |
| 2 | 96.2 | 167.9 | +75 % | 202.4 | +111 % |
| 4 | 157.1 | 237.7 | +51 % | 262.2 | +67 % |
| 8 | **217.9** | **317.4** | **+46 %** | **298.1** | **+37 %** |

Aggregate wall tokens/s; the c=8 cells repeat to 1.2 % (MTP) and 0.1 %
(DFlash2), and the c=8 comparison uses each mode's third-or-later cell.

Two results the older three-harness tables could not show. **Speculation does
not stop paying at concurrency on this engine**: eight saturated slots are still
1.46x (MTP) and 1.37x (DFlash2) AR, and there is no crossover between one and
eight. **At eight slots MTP is ahead of DFlash2** — 317.4 against 298.1, +6.5 %,
outside both cells' spreads — while DFlash2 leads at two and four users by 21 %
(202.4 against 167.9) and 10 % (262.2 against 237.7) and the two are level at one
(131.7 against 132.1). A single default still serves the common one-to-four-user
regime, so DFlash2 stays the shipped default; the 8-slot ordering is worth
knowing rather than acting on, and it is not large: under `rocprofv3` the same
two cells read 312.7 and 307.1 tok/s, a 1.8 % gap, because tracing moves the
DFlash2 cell by +3.0 % and the MTP one not at all. The cause of the ranking is
therefore not established here — earlier attempts to explain a wall-time gap at
this scale from kernel time have been wrong twice on this branch.

A deep prefix favours speculation slightly more, not less: with a 56,274-token
cached prefix and 8 users, AR gives 190.1 and DFlash2 276.4 tok/s (+45 % against
+37 % shallow); depth costs AR 13 % and DFlash2 7 % (the latter inside DFlash2's
6.3 % deep spread), and DFlash2's tokens per step are flat with depth
(3.648 → 3.62). Those cells run with `--cache-ram-bytes` at 12 GiB rather than
2 GiB, because eight 56 k captures do not fit the smaller budget, and their
prefix is 226,820 characters taken from `docs/internal/` rather than the
harness's fixed question.

**A measurement caveat worth carrying forward:** the first cell of a fresh
server process reads higher than the same cell run after the shorter
concurrencies — DFlash2 312.6/312.1/317.6 as a first cell against 298.0/298.2 as a
fourth or later, MTP 323.2 against 315.5, AR 221.2 against 217.4. Always compare
like-for-like positions in the pass, or the ordering looks like a mode
difference. The 8-user DFlash2 cells are the fifth of their pass (they share a
server with the three anchors), not the fourth.

## Real-world depth, AR vs MTP vs DFlash2 (December 13, 2026)

A coding agent's system prompt plus a few source files is ~32 K tokens before
the user types anything, so this sweep uses this repository's own sources as the
prefix — 63,998, 127,997 and 180,000 tokens from `batch.cpp`,
`executor_layers.cpp`, `executor_passes.cpp`, `dflash2*.hpp`, `mmvq.hip.cpp`,
`vecdotq.hpp` and two internal docs, measured with `/tokenize` — followed by two
questions whose answers are in those files ("which kernel reads a touched
expert's weights once per wave…", "how does the engine choose between the vector
and the matrix path for routed experts…"). Greedy, 256 tokens, `--sessions 8
--context 200704 --kv-dtype q8_0`, every timed request a cache hit
(`prompt_n=0`, `cached_tokens = prompt_tokens`, TTFT 31–331 ms against 21–62 s
cold). Answers are identical in all three modes for every question and depth.

| depth | c | AR | MTP | DFlash2 |
| --- | --: | ---: | ---: | ---: |
| 64 k | 1 | 57.0 | **101.8** | 82.5 |
| 64 k | 4 | 139.1 | **204.0** | 169.4 |
| 64 k | 8 | 186.9 | **248.1** | 206.4 |
| 128 k | 1 | 55.8 | **115.5** | 90.6 |
| 128 k | 4 | 128.8 | **194.4** | 144.2 |
| 128 k | 8 | 177.1 | **194.6** † | 152.7 † |
| 180 k | 1 | 52.3 | **105.4** | 80.2 |
| 180 k | 4 | 101.1 | **177.8** | 155.7 |

Aggregate wall tokens/s. **MTP leads DFlash2 at every depth and concurrency
measured**, by 14–35 %, and DFlash2 leads AR by 10–54 %. The shallow sweep's
DFlash2 advantage at one to four users does not survive prose answers: on these
questions DFlash2 yields 2.5–2.7 tokens per step against MTP's 3.1–3.5, and the
gap is already there at 64 k, so the content matters at least as much as the
depth. That matches the shipped table's summary rows, where MTP leads on
summaries at depth.

† **The 128 k, 8-user cells are 6 + 2, by configuration.** This box's GTT is
deliberately overcommitted, so the server admits six full-context residents:
`sessions_share_state` reports `full_context_sessions=6` with
`shared_state_bytes` 11.68 GB, a 128 k request is charged 1.578 GiB, the pool
holds 6.89, two requests wait 5.8–7.7 s in `state_wait` and the cohort then runs
as `{6:7, 2:1}` (MTP) or `{6:6, 3:2}` (DFlash2) — a clock/wall ratio of 2.00
against 1.04–1.07 at 64 k. That is the production behaviour, not a measurement
fault, and it is why eight users at 128 k report the four-user aggregate.

The capacity figure behind it, for the day the GTT grows: the pool needs
8 × 1.578 = 12.63 GiB, and at `--context 200704` the box has 16.2–17.7 GiB of
admission headroom against the 20.83 GiB required, i.e. **+3.1 to 4.6 GiB
short**. `--cache-ram-bytes` does not move it (12 GiB and 4 GiB give a
byte-identical admission line — the checkpoint cache is host pages created after
the claim). With `--context 131072`, where all eight do fit, the same cells gain
**+30.9 % for MTP** (184.5/183.5 → 235.2/246.4 aggregate, interleaved) and
+14.1 % for DFlash2, per-user rates *fall* (46.3 → 32.0) and the waiters' TTFT
drops from 6.5–7.6 s to 0.39–0.49 s. That is what the missing 3–5 GiB buys.

Cold prefill, from zero, mode-independent: 21.25 s / **3,016 tok/s** at 64 k,
43.68 s / 2,932 at 128 k, 62.46 s / 2,884 at 180 k — 4 % slower across 2.8x the
depth. Tokens per step are flat with depth for both drafters.

## Prefill and the drafter (December 13, 2026)

Prefill runs the draft block over the prompt for MTP, and nothing at all for
DFlash2, so the drafter choice is not free on the prompt side. UD-Q4_K_XL,
`--kv-dtype q8_0` (the served configuration), greedy, medians of two runs
(spread ≤1.3 %), `gufo bench -p <n> -n 128 -d <depth> -r 2`, pp in tokens/s:

| cell (q8_0 K/V) | AR | MTP | DFlash2 |
| --- | ---: | ---: | ---: |
| pp2048, depth 0 | 3,509 | 3,346 (−4.7 %) | 3,496 (−0.4 %) |
| pp8192, depth 0 | 3,477 | 3,301 (−5.1 %) | 3,492 (+0.4 %) |
| pp2048, depth 32 k | 3,078 | 2,910 (−5.5 %) | 3,044 (−1.1 %) |
| pp8192, depth 32 k | 3,216 | 3,036 (−5.6 %) | 3,204 (−0.4 %) |
| tg128, depth 0 | 60.5 | 65.6 | 77.6 |
| tg128, depth 32 k | 57.3 | 262.6 | 247.2 |

**MTP costs prefill 4.7–5.6 %** and the penalty is flat in depth at this
storage. **DFlash2 costs nothing measurable** (−1.1 to +0.4 %, no consistent
sign): it encodes nothing during the prompt pass and starts its first draft
round after the last layer.

The same cells at the f16 default (the earlier measurement) are 3,583 / 3,634 /
3,227 / 3,402 for AR, i.e. q8_0 costs **2.1–2.5 % at 2 k, 3.3–4.3 % at 8 k and
4.6–5.6 % at 32 k** — the low end of the −5 to −8 % the K/V section above
records at 200 k. There MTP paid 4.3–8.0 % and the cost grew with depth; at
q8_0 it does not.

The shallow `tg128` cells are not comparable across storage: MTP reads 65.6 at
q8_0 against 91.2 at f16, but a `-n 512` probe gives −11.5 % / −8.0 %, so the
128-token figure is an acceptance artefact rather than a decode penalty, and the
depth cells (where drafters *gain* on q8_0, MTP +5 % and DFlash2 +25 %) are the
ones to read.

Under the tracer a `-p 8192` pass is 2,690.9 ms of GPU time in AR at f16, +114.8
ms for MTP (+4.3 % GPU, +5.1 % wall) and +5.7 ms for DFlash2. MTP's share is the
draft block over the prompt: `mul_mat_q8_decode_batch` ×8 (+40.4 ms), one extra
full-width causal-attention launch (+17.9 ms), `HcMixEpilogue` (+11.6 ms),
norms, quantization and the down projection (+15.4 ms over three kernels, the
remaining ~4 ms the embedding blend), and ~22 ms more trunk MoE at unchanged
launch counts. Before a process's first prefill MTP also pays a one-time GPU
cost of about 120 ms (`copyBuffer` ×59,259 plus `SketchQ4KKernel`, ~0.5 s of
wall time) that `gufo bench` does not attribute to the prompt. At q8_0 the same
draft block accounts for ~94 ms of the +126 ms the untraced cells show (−5.1 %).

Prefill through the server, one distinct fresh prompt per request so nothing is
a cache hit (`cached_tokens = 0` on all 180 requests), q8_0 K/V, aggregate = Σ
prompt tokens ÷ the slowest first token:

| prompt | mode | 1 | 2 | 4 | 8 sessions |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 | AR | 3,365 | 3,142 | 3,031 | 2,933 |
| 2,048 | MTP | 3,174 | 3,042 | 2,921 | 2,850 |
| 8,192 | AR | 3,210 | 3,144 | 3,111 | 3,113 |
| 8,192 | MTP / DFlash2 | 3,097 / 3,246 | 3,046 / 3,098 | 2,993 / 3,035 | 2,970 / 3,040 |

**Prefill does not batch across sessions.** `NextPrefill` returns a single
request index and one `TextRunner::Prefill` runs per step, so eight simultaneous
2,048-token prompts are served serially and their first tokens arrive as a
staircase, 606 → 1,311 → … → 5,666 ms. Concurrency therefore costs **3.0 / 4.1 /
6.3 %** of aggregate prefill at 8 k prompts (AR / MTP / DFlash2) and 12.8 / 10.2 %
at 2 k, where the prompts are too short to amortise the per-chunk overhead.

Serving also comes out **behind `gufo bench` at 8,192 tokens** (3,210 against
3,477 q8_0), and the reason is not pass geometry: `gufo bench` sends one
8,192-row pass where the served path sends two 4,096-row ones, but a wider pass
is not faster — its own prefill work clock is flat (+1.1 to +3.3 % warm, and
`gufo bench`'s 4,096-row cell reads the same as its 8,192-row one, 3,216/3,179
against 3,176/3,165). What the narrow pass buys is **yield rounds for the
decoders beside it**, which is where the served wall time goes: at a 200 ms
cadence a 4,096-row pass gets eight groups and lends them, while the same
prompt in one 8,192-row pass can only yield eight times over twice the work
(+52–63 % decoder gap, −38–43 % decode during the pass). The 54-token tail
chunk is real but small (614 tok/s, 88 ms ≈ 3.5 % of the cell).

The historical figures reproduce: 3,583 tok/s at `-p 2048` depth 0 against the
3,596 documented f16 row (−0.4 %), with −0.6 % session drift across the sweep.

## Prefill yield cadence (December 14, 2026)

A prompt that prefills beside decoders is split by layers, with one decode round
between groups, so a decoder waits one group rather than one 4,096-row pass. A
pass of more than 512 tokens gets `ceil(measured pass time /
kTargetDecoderWait)` groups, capped by `kMaxPrefillLayerGroups` (eight, in
`src/families/qwen/qwen4exp_engine/runner.cpp`) and by one group per 512 tokens;
a pass of at most 512 tokens — a cached continuation, or a prompt's tail — is
sized by the depth it attends over against `kShortPassDecoderWait` (250 ms).
The target is **200 ms**, from 250 ms, which takes a 4,096-row pass from five
or six groups to seven and a 2,048-token prompt from three groups to four.

Measured with `tools/bench/prefill_decode_mix.py`: one server per run (q8_0 K/V,
MTP, 8 sessions), a cold prompt fired 96 tokens into a greedy decode stream,
three binaries (250, 200 and 167 ms), two passes each in opposite order with
250 ms measured first and last, medians below with the spread across the two
passes. The tool fails any cell it cannot attribute: every decode stream must be
a cache hit and every prefill a miss, every stream must token-match a no-prefill
reference cohort of the same size before `lost_ms` is subtracted, and the group
count must match the policy's own arithmetic over the calibration pass. That
last check tells a calibrated server from an uncalibrated one only where the
two disagree: at 200 ms a full pass predicts 7 groups against the fallback's 8,
so it is evidence for the 8 k and 32 k cells, while a 2,048-token cell is 4
either way and is not. Prefill wall is prompt tokens over the client's own
request clock; `work` is the server's prefill clock, which excludes the yielded
time.

| target | groups at 8 k | prefill wall 8 k, 1 / 4 decoders | decode during, 1 / 4 | longest decoder wait, 1 / 4 |
| ---: | ---: | ---: | ---: | ---: |
| **250 ms (before)** | 5.5 | 2,578 / 2,432 | 18.6 / 55.0 | 325 / 338 ms |
| **200 ms (now)** | 7 | **2,505 / 2,328** | **21.1 / 67.2** | **273 / 294 ms** |
| 167 ms | 8 | 2,387 / 2,185 | 24.2 / 78.4 | 250 / 279 ms |

Per cell for 200 ms, with the 250 ms value it is compared against:

| cold prompt | dec | prefill wall (spread) | vs 250 ms | work | decode during | vs 250 ms | longest wait | before |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 2,321 (2,252–2,390) | −1.5 % | 3,043 | 23.8 | +15 % | 247 ms | 287 ms |
| 2,048 | 4 | 2,207 (2,138–2,277) | −0.1 % | 3,178 | 78.4 | −9 % | 223 ms | 297 ms |
| 8,192 | 1 | 2,505 (2,458–2,551) | −2.9 % | 3,033 | 21.1 | +14 % | 273 ms | 325 ms |
| 8,192 | 4 | 2,328 (2,307–2,350) | −4.3 % | 3,076 | 67.2 | +22 % | 294 ms | 338 ms |
| 32,768 | 1 | 2,501 (2,493–2,509) | −2.7 % | 2,925 | 19.3 | +17 % | 301 ms | 341 ms |
| 32,768 | 4 | 2,304 (2,297–2,312) | −3.7 % | 2,917 | 57.5 | +19 % | 331 ms | 372 ms |
| 131,072 | 4 | 2,159 | −4.5 % | 2,700 | 52.0 | +27 % | 374 ms | 437 ms |

The 250 ms column it is read against, same hour: 2,356 (2,213–2,500) / 2,208 /
2,578 / 2,432 (2,377–2,487) / 2,570 / 2,392 / 2,260 tok/s, decoding 20.7 /
86.2 / 18.6 / 55.0 / 16.5 / 48.3 / 40.9 tok/s and waiting 287 / 297 / 325 /
338 / 341 / 372 / 437 ms. The 131,072-token cell is one run per binary, not
two.

What the table says:

* **The yield lends time; it does not steal work.** From 250 to 200 ms the
  server's own prefill clock moves at most 0.6 % in six of the seven cells, and
  +0.2 % at 128 K; the loss is entirely the decode rounds the pass runs between
  groups, which is what it is being paid for. Across the whole ladder (250 to
  100 ms) that clock moves at most 2.1 %.
* **A 2,048-token prompt is the cell that bounds the rung.** It is about 650 ms
  of work in four groups of 512 tokens, so one more round costs 1.5 % of its
  wall and returns 15 % of decode; at four decoders that cell's decode change
  has no stable sign (−9 % here, +9 % from 250 to 167 ms in the earlier sweep),
  so it is not evidence either way. The return grows with prompt size because
  the yields repeat: 14–22 % at 8 k–32 k and 27 % at 128 K for 3–4.5 %.
* **The price, stated rather than buried: total progress falls in every cell.**
  Prompt tokens plus every decoder's tokens per second of wall falls 0.4 %
  (2,048/4) to 3.7 % (8,192/4), 3.2 % at 32,768/4 and 3.9 % at 128 K (2,301 →
  2,211). `lost_ms` per decoder is unchanged (327–345 ms per 1,000 prompt
  tokens at both rungs): the rounds arrive more often, so the same wait is
  spread over more tokens. This divides the box's time differently at
  slightly worse than the serial exchange rate; it does not reclaim idle time.
* **167 ms is where it stops.** That rung takes a 4,096-row pass to the
  eight-group cap and costs 10.2 % of the served prompt in the 8,192/4-decoder
  cell and 15.0 % in the 2,048/1-decoder one (−10.7 % at 167 ms in the earlier
  sweep), against 0.1–4.5 % for 200 ms. Tighter rungs measured earlier cost
  more: 140 ms −7.1/−10.3 % at 8 k, 125 ms −9.4/−14.3 %, 100 ms
  −15.7/−20.6 %.
* **Admission does not move.** Eight resident decoders and a ninth prompt:
  the prompt queues 17.8–18.3 s at all three rungs and then prefills unsplit
  at 3,040–3,045 tok/s. The queue is `--sessions`; no cadence change shortens
  it.

A cached continuation is unaffected: a pass of at most 512 tokens takes the
`kShortPassDecoderWait` branch, and that wait stays at 250 ms because it spends
the continuation's own time to first token for decoder progress and no cell here
measured it.

To revert, set `kTargetDecoderWait` back to 250 ms and delete
`kShortPassDecoderWait`, whose branch then reads the one constant;
`sched_policy_test` follows.
