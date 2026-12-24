# Qwen4 35B-A3B benchmarks

Gufo columns as of December 18, 2026; llama.cpp as of December 4.

Gufo rows come from `gufo serve` over HTTP (`tools/bench/bench-model.py`,
release build `f87cc9d2`, ROCm 10.1, Strix Halo 128 GB): pp2048 + tg128 on a
cached prefix of the given depth, greedy, thinking off. Depth 0 is no longer
measured; the grid starts at 4,096 tokens. The llama.cpp column is
`llama-bench -fa 1` at `59b71652` and was not re-run.

<!-- bench:single-ar-q4 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,282 | TODO | TODO | 42.5 | TODO |
| 4,096 | 3,401.90 | TODO | TODO | 59.04 | TODO | TODO |
| 8,192 | 3,325.61 | 1,119 | +197.2% | 58.99 | 40.0 | +47.5% |
| 12,288 | 3,328.36 | TODO | TODO | 58.82 | TODO | TODO |
| 16,384 | 3,278.98 | TODO | TODO | 58.94 | TODO | TODO |
| 32,768 | 3,261.47 | 752 | +333.7% | 58.76 | 35.4 | +66.0% |
| 65,536 | 3,067.56 | TODO | TODO | 58.31 | TODO | TODO |
| 131,072 | 2,856.27 | TODO | TODO | 57.40 | TODO | TODO |
| 262,144 | 2,567.56 | TODO | TODO | 56.14 | TODO | TODO |
| 524,288 | 2,080.76 | TODO | TODO | 53.60 | TODO | TODO |
| 1,000,000 | 1,404.45 | TODO | TODO | 49.51 | TODO | TODO |
<!-- /bench -->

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

## Decode with a screened head, December 22, 2026

`main` `e355a35d8` against the [screened head, read-ahead and draft
changes](EXPERIMENTS.md), release builds, gfx1151, one user, `gufo serve` at
its default settings. Greedy decode tok/s is the geometric mean of seven
requests, with the same text in both builds:

| File | Drafter | main | Change set | Change |
| --- | --- | ---: | ---: | ---: |
| UD-Q4_K_XL | None | 60.12 | 64.26 | +6.9% |
| UD-Q4_K_XL | MTP | 141.89 | 145.82 | +2.8% |
| UD-Q4_K_XL | DFlash2 | 134.84 | 141.05 | +4.6% |
| UD-Q8_K_XL | None | 45.94 | 49.31 | +7.3% |
| UD-Q8_K_XL | MTP | 109.41 | 109.96 | +0.5% |

Default sampling without a seed, UD-Q4_K_XL with MTP (ten kinds of request ×
14, `29f0ddc4c` against the revision before the DFlash2 width change): 128.25 →
144.43 tok/s pooled, +11.7% averaged over the kinds. With DFlash2 (× 12,
`e355a35d8` against the change set): 134.11 → 140.98, +5.9%.

`gufo bench -p 2048 -n 96 -r 2 --speculative off`, means of two alternating
runs:

| File | Depth | main pp2048 | pp2048 | main tg96 | tg96 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 0 | 3,686 | 3,678 | 60.60 | 64.67 | +6.7% |
| UD-Q4_K_XL | 8,192 | 3,500 | 3,499 | 58.61 | 62.73 | +7.0% |
| UD-Q4_K_XL | 32,768 | 3,327 | 3,332 | 58.27 | 62.33 | +7.0% |
| UD-Q8_K_XL | 0 | 3,454 | 3,447 | 46.28 | 49.64 | +7.3% |
| UD-Q8_K_XL | 8,192 | 3,409 | 3,404 | 45.09 | 48.59 | +7.8% |
| UD-Q8_K_XL | 32,768 | 3,236 | 3,237 | 44.91 | 48.31 | +7.6% |

GPU memory after a long prompt: UD-Q4_K_XL with MTP 39.53 → 39.56 GiB,
UD-Q8_K_XL 53.29 → 53.28.

## Decode at depth with the two-bit head sketch, December 23, 2026

`main` `e355a35d8` against the [head sketch and sampled copies](EXPERIMENTS.md)
on top of the changes above, UD-Q4_K_XL, measured like [Flash-Next's
table](../qwen3.8-flash-next/BENCHMARKS.md#decode-at-depth-with-the-two-bit-head-sketch-december-23-2026).
Every greedy text is the same in both builds.

| Prompt tokens | AR, main | AR | DFlash2, main | DFlash2 | MTP, main | MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,528 | 57.76 | 64.40 (+11.5%) | 93.36 | 99.74 (+6.8%) | 103.40 | 106.27 (+2.8%) |
| 35,578 | 58.47 | 64.95 (+11.1%) | 110.40 | 119.83 (+8.5%) | 111.79 | 119.22 (+6.6%) |
| 111,059 | 57.58 | 63.88 (+10.9%) | 105.32 | 114.39 (+8.6%) | 103.46 | 109.62 (+6.0%) |
| 297,251 | 55.48 | 61.28 (+10.5%) | 88.09 | 99.15 (+12.6%) | | |

`gufo bench -p 64 -n 128 --speculative off` at depths 0, 2,048, 4,096 and 8,192:
67.54, 65.56, 65.54 and 65.30 tok/s with UD-Q4_K_XL; 51.27, 50.32, 50.31 and
50.18 with UD-Q8_K_XL.

Four users share a queue of 72 requests (total tok/s). DFlash2, average of two
alternating rounds: 205.7 → 211.0 at the default sampling (+2.6%) and 215.7 → 220.6
greedy (+2.3%). MTP, one round with `--context 65536`: 177.1 → 191.4 (+8.1%) and
201.7 → 203.3 (+0.8%).

UD-Q8_K_XL, one user, `gufo serve` at its default settings, against `main`.
Greedy is the geometric mean of the requests of at least 100 tokens (10, same
text in both builds); default sampling covers ten kinds of request, eight times
each, pooled, with the average change over kinds.

| Drafter | Greedy, main | Greedy | Default sampling, main | Default sampling |
| --- | ---: | ---: | ---: | ---: |
| DFlash2 | 99.95 | 103.92 (+4.0%) | 99.34 | 108.93 (+9.5% ± 1.3) |
| MTP | 102.51 | 105.35 (+2.8%) | 99.82 | 112.52 (+11.9% ± 1.3) |

## Batched decode series, December 13, 2026

UD-Q4_K_XL with the built-in MTP head and the Q8_0 MTP file (`--sessions 8 --context 262144`), gfx1151 at
the 120 W limit, main `3a21d3c3` against main with this series (the batched-decode PRs through the WMMA
head). Greedy, 512 tokens per user over 3K-token prompts, legs main, series, series, main, main, series;
aggregate decode tok/s, median and range of the legs that held at least 117 W (main's third leg drew
116.5 W and 114.9 W on its rerun, so main has two):

| Users | main | series | Change (median) | Change (range) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 136.6 (131.2–141.9) | 146.9 (145.7–148.5) | +7.6 % | +2.7 to +13.2 % |
| 4 | 120.5 (120.4–120.7) | 129.9 (129.7–132.0) | +7.8 % | +7.5 to +9.6 % |
| 8 | 137.8 (136.8–138.7) | 152.1 (152.0–153.4) | +10.4 % | +9.6 to +12.1 % |

A 43K-token prompt prefills at 2,908 tok/s on main and 2,912 with the series. The series runs at a lower
shader clock under the same power (2,339–2,362 against 2,445–2,467 MHz at 118 W). One-rep legs of a single
PR move within about ±3 % of each other. Flash-Next UD-Q4_K_XL with the shared Q8_0 MTP head at 2 sessions
× 40960, greedy, three legs each: one user 50.0 → 55.5 tok/s, two users 55.2 → 57.7 (+4.6 %); identical
output.

## UD-Q8_K_XL

Gufo AR rows as of December 18, 2026, measured the same way as UD-Q4_K_XL
above, except depths 65,536–1,000,000, measured December 20 with the build of
[#2250](https://github.com/gufo-org/gufo/pull/2250) (`6d0a01ad`, deep prompt-row
selection); llama.cpp is `llama-bench -fa 1` at `59b71652` on the same file. The
MTP table below is from December 6 (`gufo bench`, the model file's own head).

<!-- bench:single-ar-q8 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,135 | TODO | TODO | 27.4 | TODO |
| 4,096 | 3,009.96 | TODO | TODO | 45.11 | TODO | TODO |
| 8,192 | 3,042.78 | 1,013 | +200.4% | 45.25 | 26.4 | +71.4% |
| 12,288 | 2,994.55 | TODO | TODO | 45.06 | TODO | TODO |
| 16,384 | 3,039.78 | TODO | TODO | 45.26 | TODO | TODO |
| 32,768 | 3,054.24 | 705 | +333.2% | 44.96 | 24.3 | +85.0% |
| 65,536 | 2,801.76 | TODO | TODO | 44.96 | TODO | TODO |
| 131,072 | 2,678.24 | TODO | TODO | 44.48 | TODO | TODO |
| 262,144 | 2,392.55 | TODO | TODO | 43.12 | TODO | TODO |
| 524,288 | 2,193.05 | TODO | TODO | 42.13 | TODO | TODO |
| 1,000,000 | 1,729.15 | TODO | TODO | 39.63 | TODO | TODO |
<!-- /bench -->

Gufo with the built-in MTP head:

<!-- bench:single-drafter-mtp-q8 -->
| Depth (tokens) | Decode (tok/s) |
| ---: | ---: |
| 0 | 42.7 |
| 8,192 | 120.1 |
| 32,768 | 125.9 |
<!-- /bench -->

`main` at `b06368af` on the same file: pp 1543 / 1554 / 1514, tg 29.6 /
29.1 / 29.1; it cannot load the BF16 MTP block. With MTP the prompt runs
the draft block too (pp 2508 / 2494 / 2385). An AR step reads about 4.3 GB
of weights; the BF16 projections are 2.4 GB of it.

Qwen4 Q4 and Flash-Next Q4 (`-p 2048 -n 128 -r 2`, two alternating runs,
main `b06368af` against this change): identical greedy output hashes for Q4
AR, Q4 MTP and Flash-Next; Q4 pp 3582/3584 → 3577/3569, tg 58.0/59.2 →
59.2/59.2; Flash-Next pp 1529 (stalled arm)/1909 → 1917/1908, tg 31.9/31.9
→ 31.9/31.9.

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory, with the same Gufo build and workload
as the Strix Halo rows above (`f87cc9d2`, December 18, 2026). llama.cpp was
not run on this platform; its cells and the gain cells read `TODO`.

### UD-Q4_K_XL, single user, autoregressive

<!-- bench:single-ar-q4@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,475.42 | TODO | TODO | 55.39 | TODO | TODO |
| 8,192 | 3,432.42 | TODO | TODO | 57.38 | TODO | TODO |
| 12,288 | 3,413.99 | TODO | TODO | 59.21 | TODO | TODO |
| 16,384 | 3,368.27 | TODO | TODO | 57.14 | TODO | TODO |
| 32,768 | 3,340.84 | TODO | TODO | 58.84 | TODO | TODO |
| 65,536 | 3,115.59 | TODO | TODO | 56.24 | TODO | TODO |
| 131,072 | 2,936.10 | TODO | TODO | 57.83 | TODO | TODO |
| 262,144 | 2,616.49 | TODO | TODO | 55.81 | TODO | TODO |
| 524,288 | 2,090.83 | TODO | TODO | 53.85 | TODO | TODO |
| 1,000,000 | 1,473.24 | TODO | TODO | 50.01 | TODO | TODO |
<!-- /bench -->

### UD-Q8_K_XL, single user, autoregressive

<!-- bench:single-ar-q8@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2,722.26 | TODO | TODO | 46.54 | TODO | TODO |
| 8,192 | 2,773.00 | TODO | TODO | 46.49 | TODO | TODO |
| 12,288 | 2,798.30 | TODO | TODO | 46.31 | TODO | TODO |
| 16,384 | 2,792.81 | TODO | TODO | 46.71 | TODO | TODO |
| 32,768 | 2,831.51 | TODO | TODO | 46.52 | TODO | TODO |
| 65,536 | 2,555.92 | TODO | TODO | 46.07 | TODO | TODO |
| 131,072 | 2,651.76 | TODO | TODO | 45.70 | TODO | TODO |
| 262,144 | 2,440.80 | TODO | TODO | 44.86 | TODO | TODO |
| 524,288 | 1,992.15 | TODO | TODO | 43.47 | TODO | TODO |
| 1,000,000 | 1,441.87 | TODO | TODO | 40.85 | TODO | TODO |
<!-- /bench -->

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

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 128 greedy tokens with top-5 logprobs. rockerBOO trial-217 ran at scale 1. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 8 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| trial-217, rank 50 | 602.76 → 542.62 (-9.97%) | 674.29 → 610.87 (-9.41%) | -0.08% / -0.08% |

With two simultaneous streams, one stock and one trial-217 at scale 1, the client measured 35.96 → 34.51 ms/token for stock and 34.95 → 33.47 for trial-217. Each stream generated 96 tokens on a two-session server. The interval from the first to the last text chunk divided by 95 includes waiting for the other selection. All 8 measured requests recorded 0 ms of desktop GPU time.

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change, both with the revised F16 storage cutoff, served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. trial-217 ran at scale 1. All 160 trial-217 tensors now fit F16, so all 80 rank-50 dense pairs take the tile. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. In the refreshed run the maximum desktop GPU time per request was 0 ms (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| trial-217, rank 50 | 604.19 → 557.02 (−7.80%) | 678.51 → 626.43 (−7.68%) | −0.05% / +0.08% |

With trial-217 at scale 1, all six pairs returned the same greedy tokens and text, with different logprobs. See [quality](QUALITY.md#tiled-text-lora-prefill-december-12-2026).

## Indexed text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds of the dense and indexed tile builds served the same two prompts as the dense tile above. Each leg started a fresh one-session server with 16,384 tokens of context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. The table gives mean times and mean paired changes for two pairs per adapter in opposite order. The 16 measured requests recorded at most 3.28 ms of desktop GPU time each.

| Adapter at scale 1 | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| Synthetic, rank 16 | 596.78 → 554.50 (−7.09%) | 668.24 → 616.09 (−7.80%) | +0.01% / +0.06% |
| SC117 P3, rank 2 | 563.94 → 562.39 (−0.28%) | 634.39 → 636.72 (+0.37%) | −0.12% / +0.02% |

SC117 P3 has 26 expert down stacks and 52 dense targets. All four adapted replies matched byte for byte in the choices field, including logprobs. Trial-217 has no routed stacks. The synthetic adapter targets only SC117's 26 expert stacks, with F16 factors and alpha 16. In file order, draw FP32 standard normals from NumPy `default_rng(64)`, scale A by `1/sqrt(512)` and B by `0.02/sqrt(16)`, then round to F16. All four synthetic pairs matched in greedy text and tokens and differed in logprobs. See [quality](QUALITY.md#indexed-text-lora-prefill-december-12-2026).

At the 512 → 2,048 expert down projection (256 experts), `low_rank_bench --indexed` on those trees measured mean hot times in ms for 16,384 slots of 1.981 → 1.986 at rank 4, 2.352 → 2.031 at rank 5, 3.580 → 1.925 at rank 16 and 20.700 → 2.263 at rank 64. Two pairs in opposite order used random expert IDs, F16 factors, FP32 input and output and a padded slot map built before timing. The model uses F16 input and output.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 518.6 | 582.1 | 17.49 / 17.92 |
| OS-Software Uncensored Heretic, rank 200 at 40 dense sites | 540.2 (+4.2%) | 603.1 (+3.6%) | +0.73 / +0.88 |
| OS-Software Heretic v2 Japanese fix, ranks 200–265, rank-2 routed down, `output.weight` removed | 560.1 (+8.0%) | 629.4 (+8.1%) | +0.80 / +0.97 |

Both files are F32. Under the [factor storage rule](../../../cli/text.md), 386 values in 65 Heretic tensors and 484 values in 65 Japanese fix tensors round to zero. All 80 and 98 tensors respectively are stored as F16, using 69,632,000 and 117,596,160 bytes. All 40 and 35 dense pairs take the tile. The Japanese fix’s 14 routed pairs keep the original kernel at rank 2.

## Attention and GDN input adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders. Each had one session, context 16,384 and four adapters registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was off, with zero reused tokens and snapshot capture enabled.

The three prompt-length columns give AR prefill time at the indicated prompt lengths, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens. The rank-1, 32 and 96 files are synthetic F16 pairs on every new input site with alpha equal to rank. Zero B forces the adapted routes at rank 1, so it includes the low-rank launches and eager decode. The two nonzero synthetic files and the stripped adapter can change the continuation and the acceptance rate.

On Qwen4 the runs used built-in MTP and the gufo-org Q4_K_M DFlash2 drafter. The stripped file omits 80 shared-expert gate and up pairs from `Andrew-Cocchi/Elia-Qwen4-35B-A3B-GGUF`'s Decision LoRA. The remaining 140 pairs cover 60 inputs and 80 outputs. The 30 fused `attn_qkv_gate` pairs are rank 192 and the rest are rank 96. The synthetic rank-96 file uses rank 96 even for the fused pairs.

### Qwen4 35B-A3B UD-Q4_K_XL

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 211.9 | 605.8 | 1175.4 | 17.28 | 9.77 | 82/96 (85.4%) | 6.97 | 100/104 (96.2%) |
| Zero B, rank 1 | 222.4 (+4.9%) | 666.2 (+10.0%) | 1293.6 (+10.1%) | 17.92 (+0.64) | 9.97 (+0.20) | 82/96 (85.4%) | 7.10 (+0.14) | 100/102 (98.0%) |
| Rank 32 | 217.9 (+2.8%) | 680.8 (+12.4%) | 1317.9 (+12.1%) | 18.06 (+0.78) | 10.29 (+0.52) | 80/98 (81.6%) | 6.92 (−0.05) | 102/104 (98.1%) |
| Rank 96 | 221.0 (+4.3%) | 689.3 (+13.8%) | 1337.6 (+13.8%) | 18.40 (+1.12) | 10.71 (+0.94) | 78/94 (83.0%) | 6.98 (+0.02) | 104/114 (91.2%) |
| Elia Decision stripped | 234.1 (+10.5%) | 727.2 (+20.1%) | 1419.5 (+20.8%) | 19.49 (+2.21) | 10.70 (+0.93) | 82/94 (87.2%) | 6.96 (−0.01) | 106/108 (98.1%) |

### Qwen4 35B-A3B UD-Q8_K_XL

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 327.6 | 731.4 | 1380.8 | 25.79 | 14.41 | 80/94 (85.1%) | 9.16 | 102/104 (98.1%) |
| Zero B, rank 1 | 427.8 (+30.6%) | 777.8 (+6.4%) | 1447.6 (+4.8%) | 26.07 (+0.28) | 14.54 (+0.13) | 80/94 (85.1%) | 9.36 (+0.20) | 102/104 (98.1%) |
| Rank 32 | 422.3 (+28.9%) | 792.1 (+8.3%) | 1470.2 (+6.5%) | 26.22 (+0.43) | 14.90 (+0.50) | 80/102 (78.4%) | 9.36 (+0.20) | 102/102 (100.0%) |
| Rank 96 | 427.9 (+30.6%) | 801.7 (+9.6%) | 1489.1 (+7.8%) | 26.53 (+0.74) | 14.92 (+0.52) | 80/96 (83.3%) | 9.24 (+0.08) | 104/106 (98.1%) |
| Elia Decision stripped | 432.6 (+32.0%) | 840.9 (+15.0%) | 1575.5 (+14.1%) | 27.77 (+1.98) | 15.81 (+1.41) | 78/88 (88.6%) | 9.91 (+0.76) | 102/104 (98.1%) |

On Q4, stripped Elia added 20.8% at 4,096 tokens and 2.21 ms/token in AR. DFlash2 accepted 106 of 108 proposals, with paired time changes of −0.05 and +0.03 ms/token. On Q8, the largest prefill cost was at 512 tokens, where zero B already added 30.6% and Elia added 32.0%. At 4,096 tokens these fell to 4.8% and 14.1%. Two legs on a single continuation give little information about acceptance on other prompts.

On both bases stock and zero B returned byte-identical choices including top-5 logprobs at every length. At 512 tokens AR, MTP and DFlash2 also agreed byte for byte for each selection. On Q8 all three nonzero files changed the top-5 logprobs while preserving the greedy tokens on that prompt.

## Shared-expert gate and up adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders, with the AR prompt lengths reversed as well. Each had one session, context 16,384 and every file of the table registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was disabled with `cache_prompt: false` and snapshot capture stayed enabled; every response reported zero reused tokens.

The three prompt-length columns give AR prefill time, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens over both legs. A stripped file is the original without its shared-expert gate and up pairs; its other tensors and alpha are byte-identical to the original. The stripped Elia file is the one measured for the [input sites](#attention-and-gdn-input-adapters-december-12-2026). The stripped AntiSlop file is new here. A layer with a gate or up update runs its shared projections, updates and SwiGLU separately in decode and verification. These figures are paired adapter costs on one prompt; they do not qualify stock speed or speculative acceptance for output-only adapters.

The runs used built-in MTP and the gufo-org Q4_K_M DFlash2 drafter on UD-Q4_K_XL. `Andrew-Cocchi/Elia-Qwen4-35B-A3B-GGUF`'s Decision LoRA has 220 F16 pairs; the whole file adds 80 rank-96 shared gate and up pairs on all 40 layers to the 140 of the stripped one. `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA` (v2 file) has 84 rank-32 F32 pairs with alpha 64 on 28 layers; the stripped file keeps only its 28 shared down pairs.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 208.5 | 588.1 | 1152.0 | 17.30 | 9.76 | 82/96 (85.4%) | 6.98 | 100/104 (96.2%) |
| Elia Decision stripped | 230.6 (+10.6%) | 711.1 (+20.9%) | 1388.2 (+20.5%) | 19.39 (+2.09) | 10.69 (+0.93) | 82/94 (87.2%) | 6.95 (−0.04) | 106/108 (98.1%) |
| Elia Decision whole | 231.8 (+11.2%) | 729.6 (+24.1%) | 1432.8 (+24.4%) | 20.25 (+2.95) | 10.92 (+1.16) | 82/92 (89.1%) | 7.15 (+0.16) | 106/108 (98.1%) |
| AntiSlop stripped | 206.4 (−1.0%) | 590.6 (+0.4%) | 1158.8 (+0.6%) | 17.49 (+0.19) | 9.81 (+0.05) | 82/96 (85.4%) | 7.02 (+0.04) | 100/102 (98.0%) |
| AntiSlop whole | 208.4 (−0.1%) | 598.3 (+1.7%) | 1180.9 (+2.5%) | 17.93 (+0.62) | 9.74 (−0.02) | 82/90 (91.1%) | 7.09 (+0.11) | 100/102 (98.0%) |

Paired in each leg, whole minus stripped Elia was +3.3% and +3.1% of prefill at 4,096 tokens, +0.84 and +0.87 ms/token in AR, +0.23 in MTP in both legs and +0.23 and +0.17 in DFlash2. For AntiSlop it was +2.1% and +1.7%, +0.38 and +0.49, −0.10 and −0.03, and +0.05 and +0.09. Each selection returned the same choices, top-5 logprobs included, in both legs and all three modes. AntiSlop kept stock's greedy tokens on this prompt and changed the top-5 logprobs.

## Q8_0 K/V cache

Re-measured on `5b58d311` at `109959fc` (pre-`f03b85cd`; rebased as
`77e90ca9`) with ROCm 10.2 on December 16, 2026 (not re-measured on
`f03b85cd` or `4a1ba975`) on this host
(Ryzen AI MAX+ 392, gfx1151, 64 GB), platform profile `performance`,
UD-Q4_K_XL, three `gufo bench -p 2048 -n 64 -r 2 --kv-dtype f16|q8_0` runs
per storage — one `-d 0,200000`, one `-d 0`, one `-d 200000` — so each cell is
four repetitions;
means and standard deviations over those four runs. One first f16
`-d 0,200000` invocation was discarded and retaken after its first prefill ran
before the GPU clocks settled (1,635 tok/s against 3,290–3,362 in the other
three runs); the three logged invocations per storage are the table below.

| Depth | pp2048 f16 | pp2048 q8_0 | tg64 f16 | tg64 q8_0 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3,361 ± 18 | 3,244 ± 64 (−3.5%) | 62.0 ± 0.4 | 60.7 ± 1.0 (−2.1%) |
| 200,000 | 2,709 ± 16 | 2,545 ± 9 (−6.0%) | 56.9 ± 0.7 | 56.1 ± 0.5 (−1.5%) |

This session reads −3.5% at depth 0 and −6.0% at 200,000; the later
three-storage session (`## Q6_0 K/V cache`, at `cfd8c6df`, pre-`f03b85cd`,
rebased as `80642141`) reads −4.4% and −6.1% for q8_0. The depth-0 q8_0 cost therefore varies 3.5–4.4% across
same-base sessions, while the 200,000-token figure agrees within 0.1 pp.

The f16 and q8_0 prefill columns are both 4–8% lower than the `adb90a36`
re-measure (December 15, 2026, ROCm 10.1, pre-`5b58d311`, not tabulated here:
pp2048 f16/q8_0 3,596/3,522 tok/s at depth 0 and 2,844/2,652 at 200,000,
tg64 61.3/60.5 and 54.9/55.9), while decode is 0.3–3.6% higher; the
paired q8_0/f16 differences are the storage cost. The shallow q8_0 decode mean
is 2.1% lower (`60.7` against `62.0`), with f16's four runs 61.6–62.4 tok/s and
q8_0's 59.6–61.6: the best q8_0 run meets the worst f16 one, so the shallow
loss is about 2% and the spread almost spans it. At 200,000 tokens the four
q8_0 runs read 55.4, 56.0, 56.4 and 56.5 tok/s against f16's 55.9, 57.2, 57.3
and 57.3, so those ranges overlap and the deep decode difference is not
separated either (the mean is 1.5% lower here, and it was 1.7% higher on
`adb90a36`; the initial December 12 run on the pre-`adb90a36` branch read
54.9 against 56.6 tok/s, −3.0%, and neither re-measure reproduces that deep
decode loss). The
mechanism is still the same per-key-tile staging described below: a deeper
context reads more tiles, though the indexer's extent bounds how many a decode
step reads, so any loss stays small beside the prefill cost. In the prefill
column the sign is separated at both depths: shallow q8_0 runs read 3,185–3,300
tok/s against f16's 3,337–3,378 (mean −3.5%), and the 200,000-token q8_0 runs
read 2,533–2,555 against f16's 2,686–2,720 (mean −6.0%), so quote the deep
magnitude as −6 to −7%. Two things cost this, and their sizes differ with
depth. At a wide batch the f16 run keeps the fused `AttentionF16Gemm`
(projection, norm and RoPE in one WMMA launch) and q8_0 takes `Dense + PrepareAttention`, because that epilogue cannot quantize in place: a roughly
constant per-token cost, which the shallow cell's lower q8_0 mean is consistent
with. At depth a second, per-key-tile cost adds to it: staging a quantized tile
is an 8-byte load plus its scale, one conversion to half per value and one
packed half2 multiply per pair, where f16 copies one 16-byte `uint4`; a deep
prefill walks every key of the context for every query tile. That is why the
penalty grows with context, and why decode's loss stays small until the context
is deep: the indexer caps how many tiles a decode step reads, and a deeper
context reads more of them (the f16 column moves from 62.0 to 56.9 over 200,000
tokens). **The storage is a memory trade that costs prefill and can cost a
little decode, not a speedup.** No Q8_0 kernel instantiation spills: `check-kernel-resources.py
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

Measured before the rebase onto `adb90a36` (head with parent `f8c18ac5`) and
not retaken on `adb90a36`, `5b58d311` (including this re-measure), `f03b85cd`
or `4a1ba975`, so the
eight-user row is the cell that exercises
`AttentionKernel<4>`'s quantized twin after the `kBatch` change. Decode
throughput is within 2.2%, all in f16's favour (0.6% to 2.2%), which matches
the single-session means above. The spread is larger than the differences: the
same f16 two-user cell read 86.4 in the initial pre-`adb90a36` run of this
script and 90.7 here, a 5% swing with no code change on that path, so no cell here separates
the two storages and the 200,000-token single-session column above is the one
to read.

**One sharing loss to know about**: the shared cache only adopts a peer's
mapped page for a component whose row divides a 2 MiB page (`kPageBytes %
row_bytes == 0`), which 1,024 does and 544 does not. A q8_0 K/V capture still
shares every chunk whose rows lie within one mapped page (a 139,264 B chunk of
256 rows); chunks crossing a page boundary copy. On restore, though, a q8_0
component never adopts those shared pages and copies every shared chunk back
into the session's own pages. The alternative is byte-granular adoption inside
the shared runtime; padding the row cannot fix it, because a power-of-two page
has only power-of-two divisors.

State, from the same row widths the engine allocates: a full 200,704-token
session's K/V is **3.828 GiB** as f16 and **2.034 GiB** as q8_0 (10 layers ×
2 planes × 480 B saved per token). Per token the trunk's rows are 20.0 KiB as
f16 and 10.6 KiB as q8_0, the indexer's pooled keys add 0.6 KiB, and the
built-in predictor's one attention block adds 2.1 KiB (f16 in both storages):
22.7 KiB of state per token as f16 and 13.3 KiB as q8_0 with the predictor
resident, 20.6 and 11.3 KiB without it. The basis for the session count is those
rows alone: 22.25 GiB are left beside the 33.75 GiB of resident weights (the
`size` column of `gufo bench`) on a 56 GiB device, which is 5.8 rows-only
sessions as f16 and 10.9 as q8_0 — so the engine's eight-session concurrency cap
binds for q8_0, while five fit as f16 once each session's pools, convolutional
state and private buffers are counted. Eight against five is the honest pair for
`--sessions`. The checkpoints follow: a captured
516-token prefix is 88,207,536 B as f16 and 83,253,936 B as q8_0, the
difference being exactly `516 × 10 × 2 × 480`.

## Q6_0 K/V cache

`--kv-dtype q6_0` stores the same ten full-attention layers' K/V rows in 416 B
per 512-value row instead of 544 B as q8_0 or 1,024 B as f16 (32-value blocks,
one fp16 scale per block; `src/families/qwen/qwen4exp_engine/kv_layout.hpp`).
From the same row widths the engine allocates, a full 200,704-token session's
K/V is **1.555 GiB** as q6_0 against 2.034 GiB as q8_0 and 3.828 GiB as f16,
and at the 1,048,576-token context (4× YaRN scaling beyond the 262,144-token
native context) it is 8.125 GiB against 10.625 GiB and 20.0 GiB.

| Context | f16 K/V | q8_0 K/V | q6_0 K/V |
| ---: | ---: | ---: | ---: |
| 200,704 | 3.828 GiB | 2.034 GiB | 1.555 GiB |
| 1,048,576 | 20.0 GiB | 10.625 GiB | 8.125 GiB |

Per token the trunk's rows are 8.125 KiB as q6_0 against 10.625 KiB as q8_0
and 20.0 KiB as f16; the indexer's pooled keys and the predictor's one
attention block add the same 2.7 KiB as in the q8_0 paragraph, for **10.8 KiB**
of state per token against 13.3 KiB as q8_0 and 22.7 KiB as f16. Like q8_0, a
416 B row does not divide a 2 MiB cache page: a capture shares chunks that
fit within one mapped page, but a restore copies them instead of adopting the
page. The engine's load accounting matches the rows: a 200,704-token
session reserves 2,146 MiB as q6_0 against 2,666 MiB as q8_0, the 520 MiB
difference being the 490 MiB row saving plus page rounding (a 4,096-token
q6_0 session reserves 70 MiB).

Re-measured on `5b58d311` at `cfd8c6df` (pre-`f03b85cd`; rebased as
`80642141`) with ROCm 10.2 on December 16, 2026 (not re-measured on
`f03b85cd` or `4a1ba975`) on this host (Ryzen AI MAX+ 392, gfx1151, 64 GB), platform profile
`performance`, UD-Q4_K_XL, the same protocol as the q8_0 table: three
`gufo bench -p 2048 -n 64 -r 2 --kv-dtype f16|q8_0|q6_0` runs per storage —
one `-d 0,200000`, one `-d 0`, one `-d 200000` — so each cell is four runs; means and standard
deviations over those four runs. One first f16 `-d 0,200000` invocation was
discarded and retaken after its first prefill ran before the GPU clocks settled
(1,347 tok/s against 3,354 in its second rep); the three logged invocations per
storage are the table below.

| Depth | pp2048 f16 | pp2048 q8_0 | pp2048 q6_0 | tg64 f16 | tg64 q8_0 | tg64 q6_0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,353 ± 40 | 3,204 ± 120 (−4.4%) | 3,186 ± 108 (−5.0%) | 61.6 ± 1.0 | 60.7 ± 1.1 (−1.5%) | 60.8 ± 1.1 (−1.2%) |
| 200,000 | 2,674 ± 37 | 2,512 ± 15 (−6.1%) | 2,495 ± 12 (−6.7%) | 57.0 ± 0.6 | 56.0 ± 0.6 (−1.6%) | 56.2 ± 0.6 (−1.3%) |

Percentages are against the same session's f16 mean. Against q8_0 directly,
q6_0's prefill is 0.56% lower at depth 0 and 0.66% lower at 200,000, and its
decode is 0.27% and 0.37% higher; the four-run ranges overlap in every cell.
The earlier q8_0-only session reads −3.5% at depth 0 and −6.0% at 200,000; with
this session's −4.4%/−5.0% (q8_0/q6_0) at depth 0 and −6.1%/−6.7% at 200,000,
the quantized prefill cost across both same-base sessions spans 3.5–6.7%.
So **q6_0 matches q8_0 in speed on this model**: its 23.5% smaller rows buy no
measurable speedup, because decode is bounded by the resident weights and the
indexer's tile cap rather than K/V bandwidth, and prefill takes the same split
`Dense + PrepareAttention` route as q8_0. Against f16 both quantized storages
cost 3.5–6.7% prefill and 1–2% decode. Q6_0 is a capacity option only: 19% less
state per token (10.8 against 13.3 KiB, 1.555 against 2.034 GiB of K/V at
200,704), at 1.27× q8_0's mean KL (QUALITY.md).

## Prefill yield cadence (December 14, 2026; re-measured December 16, 2026)

A prompt that prefills beside decoders is split by layers, with one decode round
between groups, so a decoder waits one group rather than one 4,096-row pass. A
pass of more than 512 tokens gets `ceil(measured pass time /
kTargetDecoderWait)` groups, capped by `kMaxPrefillLayerGroups` (eight, in
`src/families/qwen/qwen4exp_engine/runner.cpp`) and by one group per 512 tokens;
a pass of at most 512 tokens — a cached continuation, or a prompt's tail — is
sized by the depth it attends over against `kShortPassDecoderWait` (250 ms).
The target is **200 ms**, from 250 ms, which takes a 4,096-row pass from five
or six groups to seven and a 2,048-token prompt from three groups to four.

The cadence code is `kTargetDecoderWait` (200 ms) and `kShortPassDecoderWait`
(250 ms) in `src/runtime/sched/policy.hpp`, `Policy::LayerGroups` in
`src/runtime/sched/policy.cpp` and `kMaxPrefillLayerGroups` in
`src/families/qwen/qwen4exp_engine/runner.cpp`; the rest of the policy,
including upstream's shared-pass token rule, is upstream's and unchanged by
this branch.
The 250 vs 200 ms comparison was re-measured on `5b58d311` with ROCm 10.2 on
December 16, 2026; the 167 ms rung and the earlier ladder below are the
December 14 sweep on the pre-rebase 8-slot branch, not retaken on `adb90a36`,
`5b58d311`, `f03b85cd` or `4a1ba975`.

These Qwen4 cadence measurements were taken with `--kv-dtype q8_0`; the
combined `feat/q8-q6-kv` branch provides that storage on Qwen4 as well as
Inkling, and the scheduler policy is shared.

### Re-measured on 5b58d311 (December 16, 2026, ROCm 10.2)

Two binaries built from `109959fc` (pre-`f03b85cd`; rebased as `77e90ca9`)
differ only in `kTargetDecoderWait`
(250 vs 200 ms; `kShortPassDecoderWait` stays 250 ms). Measured with
`tools/bench/prefill_decode_mix.py`: one server per run (q8_0 K/V, MTP, 8
sessions, `--think off`, `--max-pending-per-client 8`,
`--cache-ram-bytes 2147483648`), a cold prompt fired 96 tokens into a greedy
decode stream, two passes in opposite order with 250 ms measured first and last,
and two depth-cell passes in opposing order for 131,072/4 decoders; medians
below with the spread across the two passes. Every cell passed the tool's
checks: decode streams cache hits, prefills misses, streams token-identical to
a no-prefill reference cohort, and group counts equal to the policy's
arithmetic over the calibration pass (3/4 groups at 2,048 tokens, 6/7 at
8,192–131,072, where 200 ms's predicted 7 differs from the uncalibrated fallback
of 8; at 2,048 tokens 250 ms predicts 3 against that fallback of 4 while
200 ms's 4 equals it, so the 200 ms 2,048-token cells are degenerate). The box
drifted during the hour (solo reference drift −4.5 to −26.5 %
across the four sweep runs, the first run's opening reference cold), so the
2,048-token cells are the noisiest and the signs matter more than the exact
percentages.

| cold prompt | dec | groups 250 → 200 | prefill wall 250 (spread) | prefill wall 200 (spread) | vs 250 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 3 → 4 | 2,023 (2,005–2,042) | 1,956 (1,833–2,078) | −3.4 % |
| 8,192 | 1 | 6 → 7 | 2,470 (2,435–2,505) | 2,453 (2,411–2,494) | −0.7 % |
| 32,768 | 1 | 6 → 7 | 2,450 (2,450–2,451) | 2,410 (2,406–2,413) | −1.7 % |
| 2,048 | 4 | 3 → 4 | 2,093 (1,992–2,194) | 2,032 (1,928–2,135) | −2.9 % |
| 8,192 | 4 | 6 → 7 | 2,398 (2,384–2,413) | 2,339 (2,276–2,402) | −2.5 % |
| 32,768 | 4 | 6 → 7 | 2,333 (2,318–2,349) | 2,292 (2,280–2,305) | −1.8 % |
| 131,072 | 4 | 6 → 7 | 2,243 (2,240–2,245) | 2,216 (2,212–2,220) | −1.2 % |

| cold prompt | dec | work 250 → 200 | decode during 250 (spread) | decode during 200 (spread) | vs 250 | longest wait 250 → 200 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 2,429 → 2,531 (+4.2 %, noisy) | 19.8 (18.9–20.6) | 24.5 (20.6–28.4) | +24 % | 380 → 261 ms |
| 8,192 | 1 | 2,875 → 2,866 (−0.3 %) | 17.2 (16.9–17.4) | 17.7 (16.8–18.6) | +2.8 % | 308 → 288 ms |
| 32,768 | 1 | 2,762 → 2,764 (+0.1 %) | 14.9 (14.7–15.1) | 16.9 (16.7–17.0) | +13 % | 339 → 303 ms |
| 2,048 | 4 | 2,738 → 2,812 (+2.7 %, noisy) | 69.7 (62.3–77.1) | 91.3 (86.6–95.9) | +31 % | 343 → 241 ms |
| 8,192 | 4 | 2,899 → 2,865 (−1.2 %) | 50.9 (49.5–52.4) | 55.1 (50.5–59.7) | +8.2 % | 327 → 298 ms |
| 32,768 | 4 | 2,759 → 2,765 (+0.2 %) | 51.3 (49.9–52.6) | 56.5 (54.6–58.4) | +10 % | 364 → 318 ms |
| 131,072 | 4 | 2,608 → 2,613 (+0.2 %) | 42.5 (41.6–43.4) | 47.1 (46.1–48.1) | +11 % | 389 → 349 ms |

What the re-measure says:

* **The served prompt pays 0.7–3.4 % and gets 3–13 % more decode in the long
  cells, with wait down 6.5–31 %.** Every cell moves the same way: wall falls
  0.7–3.4 %, decode delivered during the pass rises (+2.8 to +13 % at 1 and 4
  decoders over 8 k–128 k; the 2,048-token cells read +24 % and +31 %, wider
  spreads), and the longest decoder wait falls 6.5–31 %. The decode gain is
  smaller than the original sweep's 14–27 % on the pre-rebase branch; on this
  base and hour the one extra yield round per 4,096-row pass (12 → 14 at 8 k,
  42 → 50 at 32 k, 162 → 194 at 128 k) moves the decoders less.
* **The yield lends time; it does not steal work.** The server's own prefill
  clock moves at most 1.2 % in the five 8 k–128 k cells (−1.2 to +0.2 %); the
  two 2,048-token cells are noisy and read 2.7–4.2 % higher at 200 ms over
  14–24 % spreads. `lost_ms` per decoder stays in the same 316–386 ms per
  1,000 prompt tokens band at both rungs in the long cells (2,048: 274–414).
* **Total progress falls in every cell**: prompt tokens plus every decoder's
  tokens per second of wall falls 0.7 % (8,192/1) to 3.1 % (2,048/1), and
  1.0–2.3 % in the other long cells (128 k: 2,285 → 2,263). This divides the
  box's time differently at slightly worse than the serial exchange rate; it
  does not reclaim idle time.

### Original sweep (pre-rebase 8-slot branch, December 14, 2026)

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

## Deep prompt-row selection, December 20, 2026

`gufo bench -m UD-Q8_K_XL -p 2048 -n 32 -d <depth> -r 1` (tg8 at 128K and
256K), release builds of main `c36468e50` and the candidate, mixer (Strix Halo
128 GB), one model process, candidate then main in the same session. Greedy
output hashes are identical to main at 256K, 512K and 1M (128K was compared
at different generation lengths).

| Depth | main pp2048 | deep selection pp2048 | Change | main tg32 | deep tg32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 2,975 | 2,994 | +0.6% | 43.43 | 43.39 |
| 256K | 2,700 | 2,749 | +1.8% | n/a | n/a |
| 512K | 2,210 | 2,496 | +12.9% | 41.60 | 41.12 |
| 1M (1,044,480) | 1,557 | 2,061 | +32.4% | 38.94 | 38.81 |

Decode is unchanged by this path (it only runs for prompt passes wider than
eight rows). Single runs; the 512K and 1M gains are well above the run-to-run
spread seen on main (128K 2,975–3,100).

