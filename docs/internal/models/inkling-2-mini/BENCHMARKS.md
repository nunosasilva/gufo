# Inkling 2 Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 10.1 unless noted. Unsloth
`UD-Q4_K_XL` (revision `8078d149`); the retired DSpark tables used its Q8_0
DSpark drafter. HTTP, greedy,
thinking off (Inkling may still think briefly). Gufo `1d61903a` (November 26,
2026); llama.cpp `4c92c5bfb` ROCm (November 24, 2026). Positive gain favors
Gufo. **TODO** means unmeasured.
[Quality and measurement details](QUALITY.md#benchmark-method)

The Gufo single-user AR, multi-user AR and memory rows were re-measured
December 18, 2026 on `04e41f8a` (Nix build; the host exposes no ACPI
platform profile, and the CPU governor and EPP were `performance`). Against
the November 26 rows they replace, AR prefill is 5.6–24.8% faster (least at
131,072 tokens), single-user AR decode is 3.8–5.0% faster, multi-user AR is
within -0.6% to +4.7%, and peak memory is 12–13% higher (see the memory
note). The December 18 rows ran with GCC 16.2, ROCm 10.1 and Linux 7.3.7; the
November 26 Gufo rows and the llama.cpp rows ran with GCC 15.3, ROCm 10.1 and
Linux 7.3.3. These changes and the AR gains over llama.cpp therefore include
the compiler and Linux change as well as Gufo's code. The DSpark and loading
rows keep their November 26 measurement on `1d61903a`: Gufo removed the DSpark
drafter on December 2, 2026 (`f7bd605e`; DFlash2 is the only drafter), and the
loading row launches it. All llama.cpp measurements are unchanged. On December 19, 2026, `f87cc9d2` (`tools/bench/bench-model.py`, same
toolchain) re-measured single-user AR from 4,096 to 524,288 tokens and
measured single-user DFlash2 for the first time. The AR rows up to 131,072
tokens are within -0.6% to +0.5% of the December 18 rows; 262,144 and
524,288 tokens are new. Depth 0 is no longer measured and keeps its December
18 row. The 1,000,000-token rows stay `TODO`: the server keeps at most
749,568 cached prefix tokens, so the prefix never reaches that depth. The
multi-user DFlash2 table is not measured yet. A Gorgon Halo host's results are
in [their own section](#gorgon-halo-gfx1151-radeon-8065s).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2864.53 | 346.56 | +726.6% | 49.62 | 21.95 | +126.1% |
| 4,096 | 2704.49 | 275.54 | +881.5% | 48.09 | 21.11 | +127.8% |
| 8,192 | 2610.96 | 236.43 | +1004.3% | 46.62 | 20.26 | +130.1% |
| 12,288 | 2521.90 | 207.41 | +1115.9% | 45.35 | 19.61 | +131.3% |
| 16,384 | 2448.02 | 185.51 | +1219.6% | 44.02 | 18.76 | +134.6% |
| 32,768 | 2183.38 | 129.53 | +1585.6% | 39.78 | 15.88 | +150.5% |
| 65,536 | 1770.78 | 78.20 | +2164.4% | 33.36 | 12.11 | +175.5% |
| 131,072 | 1257.08 | 42.46 | +2860.6% | 25.24 | 7.74 | +226.1% |
| 262,144 | 810.41 | TODO | TODO | 16.99 | TODO | TODO |
| 524,288 | 488.79 | TODO | TODO | 10.31 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

DFlash2 is the drafter `gufo model install` fetches
(`Inkling-2-Mini-DFlash2-Q4_K_M.gguf`). Measured December 19, 2026 on
`f87cc9d2`, from 4,096 to 524,288 tokens. Decode is 1.40–2.50x the AR rows at
the same depth (more at depth), and prefill is 1.2–4.7% slower than AR.
bench.json names no llama.cpp DFlash2 setup for Inkling, so its column is AR.

<!-- bench:single-drafter -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | 21.95 | TODO | TODO | 21.95 | TODO |
| 4,096 | 2665.61 | 70.03 | 21.11 | +231.7% | 75.66 | 21.11 | +258.4% |
| 8,192 | 2573.72 | 71.38 | 20.26 | +252.3% | 65.49 | 20.26 | +223.2% |
| 12,288 | 2482.11 | 77.22 | 19.61 | +293.8% | 76.74 | 19.61 | +291.3% |
| 16,384 | 2385.67 | 68.91 | 18.76 | +267.3% | 64.91 | 18.76 | +246.0% |
| 32,768 | 2111.61 | 64.66 | 15.88 | +307.2% | 60.82 | 15.88 | +283.0% |
| 65,536 | 1705.25 | 60.11 | 12.11 | +396.4% | 59.76 | 12.11 | +393.5% |
| 131,072 | 1230.43 | 55.05 | 7.74 | +611.2% | 51.92 | 7.74 | +570.8% |
| 262,144 | 800.75 | 36.78 | TODO | TODO | 38.13 | TODO | TODO |
| 524,288 | 481.67 | 22.30 | TODO | TODO | 25.78 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter.svg)

## Multiple users, DFlash2

Same pp2048 mixed/repetitive prompts as single-user d0, tg128; not measured
yet.

<!-- bench:multi-drafter -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

## Single user, DSpark (retired)

Retired: Gufo removed the DSpark drafter for Inkling on December 2, 2026
(#1573), so these November 26 rows are history, outside the comparison.
Shared pp, separate mixed/repetitive tg and gains. pp is the highest measured
rate per engine and depth across both text types. With thinking off Inkling
still thinks first, so the 128 timed tokens are its thought and the repetitive
task does not reach the copy. Output equals AR at every depth (reasoning
included). llama.cpp cannot load the DSpark drafter: N/A.

<!-- bench:single-dspark -->
_Retired: Gufo removed the DSpark drafter for Inkling 2 Mini on 2026-12-02 (#1573); DFlash2 is its only drafter. Kept as history, outside the comparison._

| Depth (tokens) | Workload | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | mixed | 2,297.69 | N/A | N/A | 59.35 | N/A | N/A |
| 0 | repetitive | 2,298.49 | N/A | N/A | 63.63 | N/A | N/A |
| 4,096 | mixed | 2,144.82 | N/A | N/A | 57.55 | N/A | N/A |
| 4,096 | repetitive | 2,158.32 | N/A | N/A | 56.05 | N/A | N/A |
| 8,192 | mixed | 2,092.95 | N/A | N/A | 59.46 | N/A | N/A |
| 8,192 | repetitive | 2,101.51 | N/A | N/A | 59.03 | N/A | N/A |
| 12,288 | mixed | 2,039.25 | N/A | N/A | 63.26 | N/A | N/A |
| 12,288 | repetitive | 2,045.97 | N/A | N/A | 57.14 | N/A | N/A |
| 16,384 | mixed | 1,985.45 | N/A | N/A | 52.87 | N/A | N/A |
| 16,384 | repetitive | 1,975.67 | N/A | N/A | 57.94 | N/A | N/A |
| 32,768 | mixed | 1,812.56 | N/A | N/A | 54.10 | N/A | N/A |
| 32,768 | repetitive | 1,747.51 | N/A | N/A | 50.10 | N/A | N/A |
| 65,536 | mixed | 1,541.95 | N/A | N/A | 44.71 | N/A | N/A |
| 65,536 | repetitive | 1,478.01 | N/A | N/A | 40.98 | N/A | N/A |
| 131,072 | mixed | 1,181.88 | N/A | N/A | 35.96 | N/A | N/A |
| 131,072 | repetitive | 1,128.95 | N/A | N/A | 31.51 | N/A | N/A |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-dspark.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 49.73 | 22.89 | +117.3% |
| 2 | 85.78 | 34.78 | +146.6% |
| 4 | 119.30 | 51.70 | +130.8% |
| 6 | 133.49 | 62.26 | +114.4% |
| 8 | 191.27 | 68.33 | +179.9% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark (retired)

Retired with the single-user DSpark table. Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding. Output
equals the isolated AR reference at every concurrency. llama.cpp: N/A, as
above.

<!-- bench:multi-dspark -->
_Retired: Gufo removed the DSpark drafter for Inkling 2 Mini on 2026-12-02 (#1573); DFlash2 is its only drafter. Kept as history, outside the comparison._

| Concurrent requests | Workload | Decoding mode | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | mixed | ar | 47.43 | TODO | TODO |
| 1 | mixed | dspark | 57.80 | N/A | N/A |
| 1 | repetitive | ar | 47.45 | TODO | TODO |
| 1 | repetitive | dspark | 63.13 | N/A | N/A |
| 2 | mixed | dspark | 103.04 | N/A | N/A |
| 2 | repetitive | dspark | 100.40 | N/A | N/A |
| 4 | mixed | dspark | 144.92 | N/A | N/A |
| 4 | repetitive | dspark | 154.28 | N/A | N/A |
| 6 | mixed | dspark | 157.05 | N/A | N/A |
| 6 | repetitive | dspark | 167.81 | N/A | N/A |
| 8 | mixed | dspark | 196.54 | N/A | N/A |
| 8 | repetitive | dspark | 194.71 | N/A | N/A |
<!-- /bench -->

![Multiple users, DSpark](artifacts/charts/multi-dspark.svg)

## DFlash2

November 30, 2026, Gufo `b4742544` (AR, DSpark and DFlash2 from the same
build), HTTP streaming chat prompts: eight short prompts (code, prose,
Italian, JSON, C++, math, rewrite, reasoning) of up to 400 tokens, or four
after 8,000 / 32,000 tokens of source code (300 tokens), or the eight in
concurrent waves of 4 or 8 with `--sessions 8` (300 tokens). tok/s is the
geometric mean of the requests' decode rates (first to last streamed token);
"total" is a wave's completion tokens over its decode span. Drafter:
`Inkling-2-Mini-DFlash2-Q4_K_M.gguf` (incoai's recipe). Greedy and seeded
sampled outputs are byte-identical to AR in every row.

| Workload | AR | DSpark | DFlash2 | DFlash2 vs DSpark |
| --- | ---: | ---: | ---: | ---: |
| One user, greedy | 52.3 | 78.7 | 93.7 | +19% |
| One user, default sampling (two runs) | 52.2 / 52.2 | 69.7 / 69.4 | 87.7 / 83.8 | +21 to +26% |
| One user, seeded sampling | 52.2 | 73.2 | 87.6 | +20% |
| One user, greedy, 8,000-token context | 46.9 | 71.4 | 84.9 | +19% |
| One user, greedy, 32,000-token context | 38.3 | 60.4 | 70.8 | +17% |
| 4 users, greedy, total (two waves) | 94.1 / 93.5 | 103.1 / 128.1 | 126.8 / 152.4 | +19 to +23% |
| 8 users, greedy, total | 124.2 | 147.3 | 174.6 | +19% |
| 8 users, default sampling, total | 121.5 | 141.3 | 160.4 | +14% |

Unseeded sampled runs of the same build differ by up to 5% (different text
each run). A proposal costs about 2.3 ms for one user, and verification is
about 92% of a cycle. At 30,000 tokens of context the eight global-attention
visits add about 5 ms per verification step (K/V read at about 215 GB/s) and
the window visits 0.7–2.4 ms (latency-bound). Rejected variants
are in [experiments](EXPERIMENTS.md#dflash2).

Long context, 8 users (November 30, 2026, later build): one request first
stores the shared context (32,000 or 64,000 tokens of source code), then the
eight prompts run as one wave with `--sessions 8` (300 tokens, greedy).
"Before" is `988bc603`, where a verification step of several sessions read
each session's K/V once per row on the eight global-attention visits;
`attn_decode_segs` now reads it once per session, as one session's
verification already did. Outputs equal AR's in every cell.

| Context | AR | DSpark (before) | DSpark | DFlash2 (before) | DFlash2 | DFlash2 vs DSpark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 tokens, total | 55.0 | 63.9 | 77.4 | 69.8 | 101.7 | +31% |
| 64,000 tokens, total | 34.9 | 35.6 | 44.4 | 37.9 | 52.2 | +18% |

At 64,000 tokens one run of the wave measured 7.3 tok/s: six requests missed
the cache (`no_compatible_boundary`) and each prefilled the whole context.
The request that prefilled the shared prefix could not store its checkpoint
(`capture_refused reason=byte_capacity`: eight sessions' live state fills the
34 GB RAM cache budget) after the older checkpoints were evicted. AR's run
refused captures too; this is the cache layer's, not the drafter's.

Short prompts with 8 users (three interleaved rounds, `--sessions 8`, 300
tokens): DSpark 139.2 on the merge base `97b2f728`, 140.0 at `988bc603`, 138.7
now (DSpark keeps the base's 16-row batched policy); DFlash2 162.3 at
`988bc603`, 160.8 now. Some runs of every build settle at about two thirds of
the drafts from the first requests on (one wave ~144 tok/s).

Single user at 131,072 tokens of context (`tools/bench/model-bench.py`,
256 tokens, mean of three; raw-copy two): DSpark 39.8 mixed / 35.0
repetitive, DFlash2 50.4 / 43.6 (+27% / +25%). Inkling spends the
`repetition` task's 256 tokens reasoning whether it may repeat the text (even
with `--think off`), so that row measures prose, not a copy. The `raw-copy`
workload (a text completion ending in "The passage above, repeated word for
word:") copies from its first token:

| raw-copy (tok/s) | DSpark | DFlash2 before | DFlash2 |
| ---: | ---: | ---: | ---: |
| 0 | 261.8 | 231.9 | 232.0 |
| 8,192 | 246.0 | 201.3 | 252.7 |
| 65,536 | 161.9 | 157.1 | 191.5 |
| 131,072 | 109.1 | N/A | 113.9 |

Prompt lookup copies once 12 generated tokens match the source; until then
the drafter proposes. The source of such a copy lies about 2,050 tokens back,
beyond DFlash2's window but within DSpark's global layer, so DFlash2 kept
about one token a cycle for 11–16 cycles where DSpark kept 1–5 for 6. With a
DFlash2 drafter a source farther back than its window now needs 6 matching
tokens (copied before drafting); nearer sources keep the 12-token rule.
Every output is unchanged, and so are the chat and code rows (code questions
62.4 / 86.5 / 72.8 against 62.4 / 85.0 / 70.2, 8K chat 84.5 against 83.7,
short chat 94.5 against 94.6).

Several users copying (raw-copy as above, each user a distinct passage after
a shared prefix, every user's context stored before the timed wave, total
tok/s): batched steps proposed copies only for sampled requests, so greedy
users drafted every copied token. Greedy users now copy first as a lone
request would (the 12-token match, or a source beyond DFlash2's window after
6), with up to every row the step has left:

| Users, context | DSpark before | DSpark | DFlash2 before | DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| 8, 0 | 161.2 | 170.5 | 144.0 | 242.6 |
| 8, 8,192 | 147.5 | 181.4 | 131.7 | 243.7 |
| 4, 65,536 | 52.1 | 140.1 | 55.6 | 181.6 |

(Eight users at 64K missed the cache: eight 66K contexts exceed the RAM cache
beside the live state.) Outputs are unchanged, and so is chat with 8 users
(short prompts 161.6 / 161.7 against 163.8 and one wave at 143.9 that drafted
a quarter less from its first requests, as some waves of every build do;
32K 100.5 against 101.7 for DFlash2, 76.6 against 77.4 for DSpark).

Repeated tokens: a 67,584-token raw completion from a coding-agent trace
ends in 584 spaces of a pytest progress line, and every mode continues with
256 tokens of eight spaces (greedy, 65,537 tokens cached). The newest
longest match of a repeated token is one token back, and copies stopped at
the end of the history: DFlash2 copied one token a cycle while the run
lasted (the drafter waits during a copy run), 116 cycles at 65.6 / 65.2
tok/s against DSpark's reported 166. A copy now continues past the history
from its own proposals (the repetition's period), sampled copies still
within the prompt: 12 cycles, 222.6 / 234.2 tok/s, the same output. Code
questions (62.5 / 86.5 / 72.8), 8K chat (84.6), short chat (94.6) and
raw-copy (231.7 / 252.8 / 191.7) are unchanged, with identical outputs.

On ~10,000-token questions about a pasted `engine.cpp` (greedy, 300 tokens)
DFlash2 is 5 to 12% behind DSpark: 62.4 / 86.2 / 70.6 against 66.2 / 96.5 /
79.9 tok/s. Both keep the same drafts per cycle there; DFlash2 verifies more
rows and its proposal costs more. Neither a narrower width, shorter prompt
lookup matches nor a longer drafter window recovers it (see
[experiments](EXPERIMENTS.md#dflash2)).

Prefill with the drafter attached, against AR from the same build (November
30, 2026, a later build than the table): fresh prompts of about 600, 2,200,
9,300 and 40,500 tokens, `max_tokens` 1, the server's `prompt_per_second`,
median of three.

| Prompt | AR | DFlash2 | vs AR (two pairs) | Before |
| --- | ---: | ---: | ---: | ---: |
| ~600 tokens | 1,614 | 1,602 | −0.7 / −0.9% | −1.5% |
| ~2,200 tokens | 2,310 | 2,267 | −1.9 / −0.2% | −2.4% |
| ~9,300 tokens | 2,244 | 2,214 | −1.3 / −1.4% | −1.3% |
| ~40,500 tokens | 2,021 | 2,015 | −0.3 / −0.6% | −1.4% |

"vs AR" gives two adjacent AR/DFlash2 pairs, the one in the tok/s columns
first; "Before" is the same comparison at `0a344103`. Runs a few minutes apart
differ by up to 2% (later runs in a sequence run slower in both modes). What
remains is the drafter's context injection: per 2,048 injected rows about
7.5 ms (`fc` and the five layers' K and V at about 31 TFLOPS, the rate of the
target's own dense prefill GEMMs) and 0.8 ms for the output norm of those
rows.

## Text adapters

As of December 11, 2026: Gufo `8f03acbf` against main `09ab80f1`, release
builds, HTTP, greedy, `--sessions 4 --context 8192 --cache-ram-bytes
2147483648`. Five prompts, three alternating rounds of three requests each,
every request with a fresh prompt prefix; medians. Stock requests were sent with both adapters
registered (`--lora-init-without-apply`). Adapters as in
[QUALITY.md](QUALITY.md#text-adapters): Pi is a rank-48 `attn_output`
adapter, the synthetic one has rank-8 `token_embd` and `ffn_down_exps` factors.

| Mode | Phase | Main | Stock | Pi | Synthetic |
| --- | --- | ---: | ---: | ---: | ---: |
| AR | Prefill, 2,028 tokens (ms) | 833.6 | 807.6 | 896.0 | 949.3 |
| AR | Prefill, 32 tokens (ms) | 103.4 | 104.5 | 106.7 | 106.8 |
| AR | Decode (ms/token) | 21.33 | 21.19 | 23.61 | 21.87 |
| DFlash2 | Decode, code (ms/token) | 9.39 | 9.74 | 11.91 | 9.87 |
| DFlash2 | Decode, counting (ms/token) | 9.95 | 9.97 | 11.76 | 12.05 |

Stock output was byte-identical to main in all 90 paired requests (both modes). Adapted
requests decode without HIP graphs. Pi's rank-48 attention update costs 11%
per AR token and the rank-8 synthetic adapter 3%. The
stock DFlash2 drafter accepts fewer tokens from an adapted target: 673 of 779
against 727 of 748 on the code prompt with Pi.

## Loading time

C1, capacity 262,144, DSpark. Cold model files (`POSIX_FADV_DONTNEED`) to HTTP
readiness. llama.cpp: N/A (it cannot load the drafter).

<!-- bench:loading -->
| Inkling 2 Mini UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 3.88 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, capacity 133,121, AR, no projector. llama-server preallocates its KV
cache, so its footprint does not grow with the prefix. The peak is the
device-global HIP counter, so it includes what was in use before the server
started: 3.97 GiB for the December 18 Gufo rows against 2.38 GiB for the
November 26 Gufo and llama.cpp rows. Without it, Gufo's peaks grow by 2.2 GiB
(pp2048 + tg128) and 2.1 GiB (16K prefix) over the November 26 rows, and
1.59 GiB of the narrower gain over llama.cpp is that idle difference. Most of
the growth comes from the longer prefill passes of `223dd019` (December 3,
2026): with up to 6,144 tokens a pass instead of 4,096, the window rings grow
by about 0.34 GiB and the pass scratch, with its new F16 block copies, by
about 1.24 GiB. These are estimates from the allocation sizes, not
measurements; the remaining 0.6 GiB is not attributed.

<!-- bench:memory -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 32.36 | 36.97 | +14.2% |
| 16K prefix, pp4096 + tg128 | 34.01 | 37.49 | +10.2% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory. They repeat the single-user AR,
multi-user AR and memory workloads above with the same Gufo build
(`04e41f8a`, December 18, 2026), Performance power profile, HTTP, greedy,
thinking off. DSpark and loading are not measured: `04e41f8a` no longer has
the DSpark drafter, and the loading row launches it. llama.cpp was not run
on this platform, and no run is planned until its pinned reference build is
updated. Its cells and the gain cells read `TODO` because a reference result
can only be recorded from a run on this platform. The Strix Halo llama.cpp
numbers do not apply to this host.

Against the December 18 Strix Halo rows, single-user AR decode is 3.0–3.6%
faster at every depth and multi-user AR is 1.3–2.9% faster. AR prefill is
within 2.2% up to 65,536 tokens and 6.9% faster at 131,072 tokens, so the
prefill gain over the November 26 rows reproduces on a second host. Peak
memory is 12% lower, but this host's counter read 0.00 GiB before the server
started against 3.97 GiB on the Strix Halo host; without that, the peaks
agree within 0.1 GiB.

The single-user AR rows from 4,096 tokens and the single-user DFlash2 rows
were measured on December 19, 2026 on `f87cc9d2`, as on the Strix Halo host.
AR rows up to 131,072 tokens are within -0.6% to +2.7% of the December 18
rows. Against the December 19 Strix Halo rows, AR decode is 3.0–3.8% faster
and AR prefill 1.7–8.2% faster (most from 131,072 tokens up); DFlash2 decode
is 0.1–7.4% faster and DFlash2 prefill
within -0.2% to +9.4%.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2911.07 | TODO | TODO | 51.15 | TODO | TODO |
| 4,096 | 2751.74 | TODO | TODO | 49.55 | TODO | TODO |
| 8,192 | 2654.62 | TODO | TODO | 48.09 | TODO | TODO |
| 12,288 | 2582.72 | TODO | TODO | 46.75 | TODO | TODO |
| 16,384 | 2504.32 | TODO | TODO | 45.37 | TODO | TODO |
| 32,768 | 2239.47 | TODO | TODO | 41.02 | TODO | TODO |
| 65,536 | 1810.36 | TODO | TODO | 34.46 | TODO | TODO |
| 131,072 | 1335.31 | TODO | TODO | 26.12 | TODO | TODO |
| 262,144 | 876.84 | TODO | TODO | 17.60 | TODO | TODO |
| 524,288 | 517.96 | TODO | TODO | 10.70 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 2725.36 | 73.41 | TODO | TODO | 77.01 | TODO | TODO |
| 8,192 | 2606.69 | 72.63 | TODO | TODO | 67.74 | TODO | TODO |
| 12,288 | 2525.70 | 78.14 | TODO | TODO | 78.32 | TODO | TODO |
| 16,384 | 2411.58 | 69.86 | TODO | TODO | 66.04 | TODO | TODO |
| 32,768 | 2186.75 | 66.82 | TODO | TODO | 65.31 | TODO | TODO |
| 65,536 | 1814.09 | 61.50 | TODO | TODO | 61.38 | TODO | TODO |
| 131,072 | 1341.81 | 56.50 | TODO | TODO | 52.90 | TODO | TODO |
| 262,144 | 875.33 | 37.63 | TODO | TODO | 39.01 | TODO | TODO |
| 524,288 | 526.83 | 22.85 | TODO | TODO | 25.81 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 51.18 | TODO | TODO |
| 2 | 87.33 | TODO | TODO |
| 4 | 121.36 | TODO | TODO |
| 6 | 136.30 | TODO | TODO |
| 8 | 193.74 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 28.34 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 29.98 | TODO | TODO |
<!-- /bench -->

## DSpark after a cache restore

Greedy, 400 tokens, WikiText-2 prose plus "Summarize the text above in five
bullet points", `--context 32768`; the second and third requests restore the
whole prompt from the RAM cache. Decode tok/s, Gufo `82645e0a` (checkpoints
hold the drafter's context) against `94ef8903` (a restore dropped it).

| Inkling Q4 DSpark<br>Prompt (tokens) | Fresh (tok/s) | Restored, before (tok/s) | Restored (tok/s) |
| ---: | ---: | ---: | ---: |
| 3,875 | 76.0 | 52.7 / 53.5 | 78.1 / 76.8 |
| 15,694 | 75.8 | 50.7 / 50.8 | 76.0 / 76.3 |
| 30,177 | 57.7 | 44.2 / 44.8 | 59.4 / 60.1 |

## Split text LoRA decode (December 12, 2026)

At the 3,072 → 2,304 attention output site, the rank-48 update fell from 20.72 to 6.20 µs hot and from 27.77 to 8.99 µs after a 64 MiB cache eviction. This measures a single site with synthetic F16 factors and one FP32 input row. Both launches are included. The standalone `low_rank_bench` compared the split decode change with its parent (`--decode`) on gfx1151 in the balanced power profile. The measurements predate slot-owned scratch and the revised F16 storage cutoff. Whole-model timings above predate this change.

## Tiled text LoRA prefill (December 12, 2026)

At the 3,072 → 2,304 attention output site, a 2,048-row update at rank 64 fell from 1,475 to 155 µs with F16 input and from 1,554 to 376 µs with FP32 input (hot). At rank 16 the times were 337 → 80 and 412 → 329 µs. This measures a single site with synthetic F16 factors. The standalone `low_rank_bench` compared the split and tiled prefill builds on gfx1151 in the balanced power profile. A second dense tile build stayed within 0.4% (median per rank) of these per-site times. Whole-model timings above predate this change.

## Indexed text LoRA prefill (December 12, 2026)

At the 1,152 → 2,304 expert down projection (128 experts), the mean hot time in ms for 16,384 slots was 2.417 → 2.412 at rank 4, 2.809 → 2.061 at rank 5, 3.972 → 2.063 at rank 16 and 20.898 → 2.305 at rank 64. Two pairs in opposite order compared the dense and indexed tile builds on gfx1151 in the balanced power profile. The standalone `low_rank_bench --indexed` uses random expert IDs, F16 factors, FP32 input and output and a padded slot map built before timing. Inkling prefill uses compact F16 input and F16 output. No whole-model timing was taken for this change.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 2,309 tokens (ms) | Prefill, 2,553 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 821.2 | 888.4 | 21.34 / 21.24 |
| electroglyph uncensored (PEFT F32, rank 100, 24 attention outputs) | 832.6 (+1.4%) | 902.1 (+1.5%) | +0.56 / +0.74 |
| Synthetic rank 512 at token embedding and the first two routed down stacks | 1005.2 (+22.4%) | 1106.3 (+24.5%) | +1.18 / +1.35 |

The uncensored adapter was converted from PEFT to GGUF. Under the [storage cutoff](../../../cli/text.md), 20 values in 14 tensors round to zero. All 48 tensors are stored as F16 and all 24 pairs take the tile. Resident factors take 25,804,800 bytes.

## Q8_0 K/V cache (December 2026)

Q8_0 K/V storage is the model's default since December 2026 and `--kv-dtype
f16` selects the fp16 rows measured here as the control
([quality](../inkling-2-mini/QUALITY.md#q8_0-kv-cache)). It stores the
persistent K/V rows in Q8_0 blocks. Measured December 5, 2026 on
AMD Ryzen AI MAX+ 392 w/ Radeon 8060S (`gfx1151`), 64 GB unified LPDDR5X at
8533 MT/s (61 GiB visible to the system, 56 GB GTT), platform power profile
`performance` (the same runs on `balanced` are about 10% slower); measured DRAM
ceiling 240.55 GB/s read and 220.96 GB/s write
(`tools/bench/gfx1151_peak.hip`)
— not the 128 GB variant the earlier rows in this file were recorded on. Main
`1f7792ba` and the change, both the `gpu-test` CMake preset (RelWithDebInfo,
`-DNDEBUG` engine libraries), `inkling2_bench`, UD-Q4_K_XL, one process per
run, greedy, 32 decode tokens after the prefill. The branch has since been
rebased forward seven times (`9594b1cc`, `42ab92b2`, `720002c8`, `adb90a36`,
`5b58d311`, `f03b85cd`, `4a1ba975`) and re-qualified by the bit-exact gates
after each (contract, chunk invariance, verification, drafter); the quality
gates were also re-run on `5b58d311` (ROCm 10.2, December 16, 2026),
`f03b85cd` (ROCm 10.2, December 23, 2026) and `4a1ba975` (ROCm 10.2, December
24, 2026), with f16 oracle dumps byte-identical to upstream's in both prefill
and `--single` modes. The table was re-measured on `5b58d311`
(ROCm 10.2, December 16, 2026, medians of two runs each,
`~/.cache/gufo-ids/210k.bin` as the token stream) and not re-measured on
`f03b85cd` or `4a1ba975`; the `adb90a36` fill (build `6b6a5266`, December 15,
2026, ROCm 10.1) and the `1f7792ba` fill are superseded. The token stream is not in the
repository (MoE routing makes absolute rates stream-dependent; both storages
are always measured on one stream).
The fp16 rows of the change run main's code path unchanged: every Q8_0/Q6_0
addition is a compile-time `template<KvDtype kKv>`/`if constexpr` dispatch,
`kF16` here, which the `5b58d311`, `f03b85cd` and `4a1ba975` oracle comparisons at 512
positions (prefill and `--single`, `7c1dd1e3…` / `a5f96f9b…`) and the
second-machine comparison below confirm by finding `--kv-dtype f16` dumps
byte-identical to the base's.
Logits hashes pin the token stream as much as the code, so they are not
quoted.

| Depth (tokens) | pp f16 | pp q8_0 | tg f16 (tok/s) | tg q8_0 (tok/s) | tg gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2,819 | 2,741 | 47.5 | 48.1 | +1.4% |
| 32,768 | 2,503 | 2,396 | 37.6 | 40.0 | +6.3% |
| 131,072 | 1,851 | 1,765 | 24.6 | 30.3 | +23.4% |
| 200,000 | 1,557 | 1,479 | 19.6 | 26.0 | +33.0% |

Medians of two runs per cell, alternating the dtype order between passes. The
2,048 prefill cell is measured hot, reading the second and third of three
2,048-token prefills per run (four hot samples per storage, spread 0.4% or
less), because the cold first pass right after model load reads lower (2-5% in
these runs, more when the clocks are caught mid-ramp); for the other depths
this machine's own spread was under 3.6% on prefill and under 3.5% on decode. Its clocks drift over the 40 minutes a sweep
takes, so differences under a few percent are not resolved.

A second gfx1151 machine (Ryzen AI Max+ 395, 128 GB, `balanced`, reported in
#1603) reproduced the memory side: 2.3 GiB less GPU memory at load, cached
prompts 46 to 47% smaller (125K prose 2.59 against 4.84 GB), prefill 2.2 to
3.7% lower (125K prose 1,846 against 1,917 tok/s), and plain decode 17.6%
faster at 63,000 tokens against 6.9% here at 65,536. That gap is the argument
below in miniature: the same bytes are a larger fraction of a machine with
more bandwidth headroom.

What transfers to other hardware: the decode gain is **bytes moved**, not
instructions. Halving the K/V rows cuts the attention's DRAM traffic in half,
so the speedup follows wherever decode is bandwidth-bound (here from about
100,000 tokens: 6.55 GB of K/V per token). A GPU with faster memory lowers the
absolute milliseconds but keeps the ratio while the same bytes per token rule,
and a machine with less RAM than this 64 GB one gains more than the speed
(17 KiB per token instead of 32 KiB decides what fits at all; below, fp16 fits
only four of six full-context sessions). A discrete GPU with fast dedicated
VRAM flips the trade: its bandwidth makes the decode gain smaller in proportion
while the state still has to fit beside the weights, so there the capacity claim
matters more than the bandwidth one.

Decode is what the storage buys: at 200,000 tokens the eight global-attention
visits read 6.55 GB of fp16 K/V per token and 3.48 GB quantized, and the
measured token time falls from 51.1 to 38.4 ms. Prefill pays for it at every
depth: 2.8 to 5.1% slower with Q8_0 (medians -2.8% at 2,048, -4.3% at 32,768,
-4.6% at 131,072, -5.1% at 200,000), the dequantize in the tile load.

Memory the engine claims (`Engine::session_bytes`, what the runner multiplies
by `--sessions`), one session:

| Context | f16 per session | q8_0 per session | Saved |
| ---: | ---: | ---: | ---: |
| 200,704 | 7.223 GiB | 3.867 GiB | 3.36 GiB |
| 1,048,576 (native) | 33.098 GiB | 17.585 GiB | 15.51 GiB |

(`inkling2_kv_dtype_test --model GGUF --ids IDS --bytes-only --n <context - 104>
--decode 40` prints these; re-checked unchanged on `5b58d311`, `f03b85cd` and `4a1ba975`. The ring grew
with #1589's 6,144-token ubatch, so rows recorded before that base are 0.3 GiB
smaller.)

Server startup, `--context 200704 --sessions 6 --cache-ram-bytes off` on this
64 GB machine (56 GB GTT): fp16 logs `event=sessions_share_state sessions=6
context=200704 full_context_sessions=4
shared_state_bytes=23948593200` (only four sessions fit at full context, so
long prompts contend); q8_0 needs no sharing
(`state_outstanding_mib=18482`, 18.0 GiB). A RAM-cache checkpoint at
`inkling2_cache_test`'s 12,888-token restore point is 580.9 MiB as fp16 and
310.7 MiB as q8_0: the checkpoint holds most of the K/V.

At the model's native 1,048,576-token context one session declares 33.1 GiB of
fp16 rows (17.6 GiB as q8_0), and the runner refuses the fp16 load: its
admission cannot fit that beside the 16.4 GiB of weights on a 64 GB machine
with a 56 GB GTT and a 4 GiB host reserve. Q8_0 leaves 15.5 GiB of the
per-session state out of the ledger.

### With the DFlash2 drafter

`inkling2_bench --draft Inkling-2-Mini-DFlash2-Q4_K_M.gguf` on the `1f7792ba`
build (not re-measured on `adb90a36`, `5b58d311`, `f03b85cd` or `4a1ba975`), `--kv-dtype` on both
sides, depth 3 proposals, docs text. "identical" means the drafted output
equals plain decoding's tokens on the shared prefix.

| Depth | dtype | AR (tok/s) | DFlash2 (tok/s) | accepted | tokens/cycle | identical |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | f16 | 47.72 | 52.15 | 33/90 (36.7%) | 2.10 | 64/64 |
| 2,048 | q8_0 | 48.56 | 55.22 | 35/87 (40.2%) | 2.21 | 65/65 |
| 32,768 | f16 | 38.28 | 34.19 | 28/105 (26.7%) | 1.80 | 64/64 |
| 32,768 | q8_0 | 39.59 | 35.97 | 28/105 (26.7%) | 1.80 | 64/64 |

The target's storage does not change acceptance on this text (the drafter's
own context rows stay fp16), and the two storages draft different text, so a
drafted cell's rate partly measures what got drafted: read these rows as parity
within a couple of percent. The second machine's 13-prompt geometric mean was
88.65 against 89.88 tok/s with DFlash2 (-1.4%) and 51.63 against 51.75 plain
(-0.2%), with the same text from both runs in 29 of 29 requests when the
drafter was toggled. DFlash2 is slower than AR here because the acceptance is
low on documentation prose; the previous DSpark rows were measured on chat
prompts.

## Q6_0 K/V cache (December 2026)

`--kv-dtype q6_0` is an opt-in storage (`q8_0` stays the default): 32-value
blocks with one fp16 scale per block (`d = amax / 31`, clamped to 2,112) and
6-bit signed codes clamped to ±31, packed as 64 B fp16 scales, 512 B low
nibbles and 256 B high 2-bit fields = 832 B per row against 1,088 B for Q8_0
and 2,048 B for f16. The eight full-attention visits x two planes hold 13,312 B
per token (13 KiB against 17 KiB q8_0 and 32 KiB f16); `kv_layout.hpp` is the
layout.

The fidelity gate is recorded in
[quality](../inkling-2-mini/QUALITY.md#q6_0-kv-cache): measured on `5b58d311`
with ROCm `/opt/rocm/core-10.2` (December 16, 2026), pre-`f03b85cd` code commit
`a8459860` (rebased as `f7cd248d`),
`inkling2_kv_dtype_test --decode 64 --kv-dtype q6_0` reads 96.14% top-1
(1,969/2,048), mean KL 1.245e-2 (max 4.929e-2), greedy 5/64 split at step 3 at
2,048 positions and 95.70% top-1 (490/512), mean KL 1.077e-2 (max 3.598e-2),
greedy 34/64 split at step 33 at 512. The `f03b85cd` and `4a1ba975` re-runs
reproduce the table and state bytes.

Memory the engine claims (`Engine::session_bytes`), one session:

| Context | f16 per session | q8_0 per session | q6_0 per session |
| ---: | ---: | ---: | ---: |
| 200,704 | 7.223 GiB | 3.867 GiB | 2.949 GiB |
| 1,048,576 (native) | 33.098 GiB | 17.585 GiB | 13.449 GiB |

(`inkling2_kv_dtype_test --model GGUF --ids IDS --bytes-only --n <context - 104>
--decode 40 --kv-dtype q6_0`: 3,166,223,336 B at 200,704, 40.8% of f16 and
76.3% of q8_0; 14,440,512,488 B at 1,048,576, 40.6% of f16.)

Timing, measured on `5b58d311` with the Q6_0 branch at `dddf0988`
(pre-`f03b85cd`; rebased as `1f436ee5`; not re-measured on `f03b85cd` or
`4a1ba975`) (December 16, 2026, ROCm `/opt/rocm/core-10.2`,
gfx1151, 64 GB, UD-Q4_K_XL, `platform_profile=performance` before and after
every run, ids `210k.bin`):
`inkling2_bench --model GGUF --ids 210k.bin --ctx 200704 --ctxs
2048,32768,131072,200000 --decode 32 --kv-dtype <storage>`. Two timed passes per
storage with the storage order reversed between passes, after one discarded
warm-up sweep; 2,048 prefill measured hot (second and third of three 2,048
prefills per run, four samples per storage, spread 0.26-0.53%); the other cells
are medians of two full-sweep runs. Each storage's logits hashes are identical
between passes and with the warm-up, and the f16/q8_0 hashes match the earlier
session. This fresh session measured f16 and q8_0 alongside q6_0: 0.1-1.3%
below the table above on prefill and within 0.3 tok/s on decode.

| Depth (tokens) | pp f16 | pp q8_0 | pp q6_0 | tg f16 (tok/s) | tg q8_0 (tok/s) | tg q6_0 (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2,795 | 2,730 | 2,728 | 47.5 | 48.1 | 47.6 |
| 32,768 | 2,500 | 2,373 | 2,315 | 37.4 | 40.0 | 40.0 |
| 131,072 | 1,835 | 1,747 | 1,689 | 24.4 | 30.3 | 31.8 |
| 200,000 | 1,538 | 1,463 | 1,409 | 19.3 | 26.1 | 27.8 |

The f16 twins spread up to 5.5% on prefill and 4.1% on decode at 32,768 late in
the sweep; q8_0 and q6_0 twins stayed within 1.2%, so differences under a few
percent are not resolved.

`q6_0` against `q8_0` / `f16`, prefill / decode:

| Depth | pp q6_0 vs f16 | pp q6_0 vs q8_0 | tg q6_0 vs f16 | tg q6_0 vs q8_0 |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | -2.4% | -0.1% | +0.2% | -1.1% |
| 32,768 | -7.4% | -2.4% | +6.9% | +0.1% |
| 131,072 | -8.0% | -3.3% | +30.7% | +5.2% |
| 200,000 | -8.4% | -3.7% | +44.2% | +6.3% |

Unlike Qwen4's Q6_0 work (where `q6_0` is a speed wash), `q6_0` gains real
deep-decode speed over `q8_0` on Inkling: +5.2% at
131,072 and +6.3% at 200,000 tokens, a wash at 32,768 (+0.1%) and -1.1% at
2,048, consistent with K/V-bandwidth-bound deep
decode and the 23.5% smaller row (832 against 1,088 B). It pays 2.4-3.7% prefill
against `q8_0` at depth (32,768-200,000; equal at 2,048) and stays 7.4-8.4%
behind f16 prefill from 32,768 on. `q6_0` is a capacity option with a modest
deep-decode bonus, not a replacement for `q8_0` overall.
