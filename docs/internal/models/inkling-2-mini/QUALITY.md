# Inkling 2 Mini quality

Strix Halo (gfx1151, ROCm 10.1 unless noted), Unsloth `UD-Q4_K_XL` revision
`8078d149`, Gufo `94ef8903` and later (November 24, 2026) unless noted.

## Logits against llama.cpp

Teacher forcing over the first 9,300 WikiText-2 test tokens against llama.cpp
`94f3af3d0` on the CPU backend, same GGUF (llama.cpp's `inkling2_loop`
layout). KL over the reference's top 64 plus a tail bucket; lower is better.

| Engine | mean KL | max KL | top-1 |
| --- | --- | --- | --- |
| Gufo prefill path | 1.593e-3 | 0.179 | 97.96% |
| Gufo decode path (one token per call) | 1.609e-3 | | 98.11% |
| llama.cpp HIP backend, same file | 1.832e-3 | | 97.87% |

| Positions | Gufo prefill | Gufo decode | llama.cpp HIP |
| --- | --- | --- | --- |
| 0–1,023 | 1.134e-3 | 1.049e-3 | 1.469e-3 |
| 1,024–4,095 | 1.526e-3 | 1.585e-3 | 1.602e-3 |
| 4,096–8,191 | 1.676e-3 | 1.635e-3 | 2.001e-3 |
| 8,192–9,299 | 1.893e-3 | 2.095e-3 | 2.181e-3 |

The chunk-invariant prefill (below) changed the prefill path from 1.554e-3
(max 0.254, top-1 98.02%); the ranges move both ways, so it reads as rounding
noise. The router and loop-controller decode copies are exact BF16; the
imported extension's F16 copies scored the same within noise.

```sh
inkling2_oracle --model GGUF --text wiki.test.raw --n 9300 --tokenize-only --ids-out ids.bin
llama_dump GGUF ids.bin ref.bin 16 512            # tests/oracle/llama_dump.cpp, CPU, ~20 min
inkling2_oracle --model GGUF --ids ids.bin --ref ref.bin --n 9300 --out ours.bin [--single]
python3 src/models/inkling2/tests/oracle/compare_dumps.py ref.bin ours.bin 1024 4096 8192
```

### Text adapters

On December 12, 2026, the updated [factor storage rule](../../../cli/text.md) put all 98 AtomicChat Uncensored tensors in F16, with two values rounding to zero in two tensors. On the rank-512 build, `inkling2_dflash2_lora_test` accepted 22 of 30 greedy and 18 of 27 sampled drafts with AtomicChat, and 8 of 26 greedy and 10 of 27 sampled drafts with the converted rank-100 electroglyph adapter. The 49-site generated test reached 7.61e-8 maximum absolute error. Earlier results below used the previous cutoff.

On December 12, 2026, the indexed tile build before the revised F16 storage cutoff passed `inkling2_text_lora_test` with rank 16 at the first routed down projection and the first attention output. Across 49 sites, the small-row oracle measured at most 7.613e-8 absolute error for FP32 outputs and combines; F16 pair rows passed their separate rounding bound. The 520-token prefill matched across 511/512 splits, and a checkpoint at token 300 of 600 matched a prefill stopped there. With AtomicChat Uncensored (rank 1), `inkling2_dflash2_lora_test` accepted 21 of 35 greedy and 19 of 27 sampled drafts on the adapted target.

On December 12, 2026, the dense tile build before the revised F16 storage cutoff passed `inkling2_text_lora_test`. The fixture's `blk.0.attn_output` is now rank 16, so it splits in decode and takes the F16 tile in prefill. The maximum absolute error was 7.873e-8 across 49 sites at ranks 1, 2, 3 and 16 (small-row oracle). The 520-token prefill was identical across 511/512 splits, and split decode overwrote all 16 rank entries of the slot's scratch. With AtomicChat Uncensored (rank 1), `inkling2_dflash2_lora_test` passed with 21 of 35 greedy and 19 of 27 sampled drafts accepted on the adapted target.

On December 12, 2026, the split decode build before the revised F16 storage cutoff passed `inkling2_text_lora_test` with a maximum absolute error of 7.7645e-8 across 49 generated sites at ranks 1, 2, 3 and 8. The only rank-8 site, `blk.0.attn_output`, replaced all eight NaNs in the slot’s scratch with finite values during single-token decode. With AtomicChat Uncensored, `inkling2_dflash2_lora_test` passed with 21 of 35 greedy and 19 of 27 sampled drafts accepted on the adapted target.

As of December 11, 2026: the same comparison with a GGUF LoRA applied on both
sides (llama.cpp `1579b025`, CPU backend; Gufo `712900ff`) over 512 tokens of
English documentation prose. "Pi" is a GGUF holding only the `attn_output`
factor tensors (rank 48) and the metadata of AtomicChat's published
`Inkling-2-Mini-Pi-LoRA-F16.gguf`; Gufo rejects that file's `attn_q`, `attn_k`
and `attn_v` factors. The synthetic adapters are seeded rank-8 Gaussian
factors for `token_embd` and every block's `ffn_down_exps`; the strong ones
have four times the update.

| Adapter | Gufo prefill | Gufo decode path | Gufo prefill against stock llama.cpp |
| --- | --- | --- | --- |
| none | 2.633e-3 | 2.914e-3 | |
| Pi `attn_output` | 2.752e-3 | 2.897e-3 | 1.560e-2 |
| synthetic | 2.064e-3 | 1.858e-3 | 4.025e-3 |
| synthetic, strong | 3.304e-3 | 3.368e-3 | 1.804e-2 |
| synthetic, strong, second seed | 2.807e-3 | | 1.655e-2 |

Mean KL; top-1 agreement stays between 98.05% and 99.02%. Against the adapted
reference, Gufo's error stays near the stock 2.6e-3 to 2.9e-3, while the
update moves the logits about 2 to 6 times as far. Over 128-token ranges the
stock error alone varies from 6.9e-4 to 4.2e-3; the strong adapter's higher
mean comes from its last range (6.1e-3, one position at 0.146), and its
second seed does not repeat it. `inkling2_text_lora_test` checks each update
kernel against an FP64 reference of the factors (maximum absolute error
7.90e-8).

```sh
llama_dump GGUF ids.bin ref.bin 16 512 - 0 ADAPTER.gguf
inkling2_oracle --model GGUF --ids ids.bin --ref ref.bin --n 512 --out ours.bin --lora ADAPTER.gguf [--single]
```

## Tokenizer and template

The whole WikiText-2 test set tokenizes to the same 312,991 ids as
`llama-tokenize`. `inkling2_text_test` passes 8,354 tokenizer goldens (HF
tokenizer) and chat-template goldens (`transformers`). The GGUF's template is
byte-identical to the official `chat_template.jinja`.

## Exactness guarantees

Each holds bit for bit and is checked by a test:

| Guarantee | Check |
| --- | --- |
| A prompt split into any chunks, or a restored prefix plus a tail, equals one prefill | `inkling2_cache_test`: 22 chunkings of 1,853 tokens and 26 of 5,000 (1- to 1,025-token tails, splits at 2,047 to 3,000, thirds, 37-token chunks) and restores, logits and 4 decode steps; `inkling2_oracle` dumps of 9,300 tokens equal for 2,048-, 3,000-, 4,096- and 8,192-token passes |
| A restore continues as the uninterrupted session, also into a used slot | `inkling2_cache_test`, 48 tokens after 8,792 |
| Layered prefill, with decodes or prefills in its yields, equals an unsplit run | `inkling2_cache_test`, `inkling2_spec_test` (7 sessions decoding in an 8th's yields) |
| Batched decode of 2–8 sessions equals each session alone | `inkling2_spec_test`, `inkling2_bench --verify` |
| Verification rows (2–64) equal one-token decodes; greedy and seeded sampled drafted output equals AR | `inkling2_spec_test --draft`, `inkling2_bench --spec`; HTTP hashes |
| The drafter's proposals after a restore equal those of a session that prefilled | `inkling2_cache_test --draft` |

Chunk invariance needs two kernel rules on gfx1151. First, prefill attention's
16-key softmax steps start at absolute multiples of 16. Second,
`v_wmma_f32_16x16x16_f16` is not exact for zero products: the A entries that
meet a zero B entry change the result (37% of outputs in a standalone test),
while a whole zero column leaves C exact. So each row's own causal step and
its window's first step are summed on the VALU with masked V zeroed. A
one-token prompt chunk takes the prompt path; decoding uses `Engine::Decode`.

## Q8_0 K/V cache

Q8_0 is the model's default storage since December 2026; `--kv-dtype f16`
selects the fp16 cache it shipped with until then. It stores the persistent K/V
rows as Q8_0 blocks: 32 values per fp16 scale, 1,088 B per row instead of
2,048 B (`kv_layout.hpp`). December 5, 2026, `1f7792ba` plus the change,
UD-Q4_K_XL, on
AMD Ryzen AI MAX+ 392 w/ Radeon 8060S (`gfx1151`), 64 GB unified LPDDR5X at
8533 MT/s (56 GB GTT); measured DRAM ceiling 240.55 GB/s read and 220.96
GB/s write (`tools/bench/gfx1151_peak.hip`)
(the earlier rows in this file were recorded on the 128 GB variant).

The combined `feat/q8-q6-kv` branch is now rebased onto `4a1ba975` (ROCm
10.2, December 24, 2026; earlier qualifications were `f03b85cd` on December 23
and `5b58d311` on December 16, 2026); the gates in this section were re-run
there (contract, chunk invariance, verification, drafter, kv_dtype), and the
f16 oracle dumps at 512 positions are byte-identical to an upstream
`f03b85cd`/`4a1ba975` build in both prefill and `--single` modes
(`7c1dd1e3…` / `a5f96f9b…`). The December 5, `1f7792ba` quality tables below
were not re-run on `adb90a36`, `5b58d311`, `f03b85cd` or `4a1ba975`; the
current-base
`inkling2_kv_dtype_test` runs on `ids.bin` read 488/512 (95.31%) top-1 at 512
positions (KL mean 5.506e-3, max 1.110e-2; greedy 12/64) and 1,988/2,048
(97.07%) at 2,048 positions (KL mean 4.746e-3, max 1.546e-2; greedy 64/64).
The greedy split point moves with the base.

Every guarantee in the table above holds **bit for bit in either storage**:
`inkling2_cache_test --kv-dtype q8_0` passes the 22 chunkings, both restores,
the layered prefills and the six in-pass checkpoints with `max |dlogit|
0.000e+00`, and `inkling2_bench --spec 2,3,4,5 --kv-dtype q8_0` reports
`mismatched 0` (verification rows equal one-token decodes, greedy and sampled;
re-run on `5b58d311` and `f03b85cd` at 64 and 4,096 tokens).
Quantization happens on write and every reader dequantizes into the fp16
registers the fp16 path loads, so no attention, softmax or reduction order
changes; only the stored values are rounded. `inkling2_kv_contract_test` proves
that on the kernels: both decode paths (the 4-value V load, and the half-wave K
load the prefill staging calls with the same arguments) produce bit-identical
outputs and split bookkeeping to the fp16 kernel run on the cache the Q8_0 rows
dequantize to, over ring wraps, split boundaries and 1-4 row batches. Changing
either scale index by one (`lane >> 3`, `chunk >> 2`) makes it fail, which is how
its sensitivity was checked by hand.

The storage itself is checked by `inkling2_kv_dtype_test`: it reads the rows
back and requires every 32-value block whose values are not all zero to
quantize its largest value to +-127 (`d = amax/127`), which no wrong scale,
group or stride offset satisfies. 8,192 blocks checked, 8,192 saturated, 0
all-zero, over the first 16 rows of all 8 global visits (both planes); the
first three rows a decode writes pass the same check, so the decode writer's
packing is covered too. (A scale stored at a neighbouring block of the same head stays within the
invariant *and* within a few percent of the right value — a head's block scales
are close — so only the reader contract above can catch that class.)

What the rounding costs on the December 5, `1f7792ba` build, same prompt
(512-token WikiText-2 test text), fp16 run against Q8_0 run:

| Measure | Value |
| --- | --- |
| Prompt positions (256) with the same top-1 token | 253 (98.83%) |
| KL over the fp16 run's top-64 plus a tail bucket, 8 positions | mean 3.065e-3, max 1.248e-2 |
| Largest logit difference within the top 64 | 0.963 |
| Greedy decode steps (32) with the same token | 32 |

For scale: Gufo's fp16 path is 1.593e-3 mean KL from the llama.cpp teacher
(below), so the K/V rounding adds a distance of the same order as the engine
difference itself.

The same comparison over a 2,048-token prefix of the same text, 64 greedy
steps on `1f7792ba`:

| Measure | 256 positions | 2,048 positions |
| --- | --- | --- |
| Positions with the same top-1 token | 98.83% | 97.51% |
| KL over the fp16 run's top-64 plus a tail bucket | 3.065e-3 | 3.207e-3 |
| Greedy steps with the same token | 32/32 | 40/64 (equal up to step 39, then one divergence) |

So the rounding is a real, measurable change, not a free win: near two
thousand tokens greedy output splits once, and there is no reason to expect
bit-equal text from the two storages.

### Second machine (Ryzen AI Max+ 395, 128 GB)

An independent run on a second gfx1151 box (platform profile `balanced`,
reported in #1603) compared four `inkling2_oracle` dumps with
`compare_dumps.py`: WikiText-2 prose (9,300 tokens) and C++ (4,096 tokens),
each through the prefill and the one-token path. With `--kv-dtype f16` the PR's
dumps are **byte-identical** to the merge base's at all four; against a
llama.cpp CPU reference, Q8_0 differs as follows (mean KL over the reference's
top-64 plus a tail bucket, top-1 agreement):

| Dump | base f16 | Q8_0 |
| --- | --- | --- |
| prose 9,300, prefill | 1.539e-3, 98.39% | 1.795e-3, 98.15% |
| prose 9,300, decode | 1.544e-3, 98.35% | 1.813e-3, 98.22% |
| code 4,096, prefill | 4.368e-3, 98.51% | 5.114e-3, 98.27% |
| code 4,096, decode | 4.192e-3, 98.51% | 4.791e-3, 98.41% |

KL is 14 to 17% higher than fp16's, i.e. 2.3 times the spread that machine's
fp16 oracle gate tolerates on prose (1.1e-4). That gate measures whether the
*same* storage still reproduces itself: run it at `--kv-dtype f16`, which is the
oracle's default, and qualify Q8_0 separately. Depth-resolved against the base
(teacher-forced, KL at the base's top-64), prose stays flat to 125,000 tokens
(1.42e-3 at 0-2,048; 1.82e-3 and 2.29e-3 at 63,000-125,000) while code grows to
about 1.7 times its first-2K value past 10,000 (4.00e-3 to 6.86e-3); top-1
stays 97.96 to 98.83% in every range. So the cost is content-dependent, not
depth-dependent.

### DFlash2 and the functional suites

On `5b58d311`, `f03b85cd` and `4a1ba975` (ROCm 10.2, December 16, 23 and 24,
2026), `inkling2_spec_test --draft Inkling-2-Mini-DFlash2-Q4_K_M.gguf` passes with
`--kv-dtype q8_0` exactly as with fp16: 49 and 71 verification rows
(2 and 64 rows per step) with 0 mismatches, a 48-row batched decode and a
31-step/198-row batched verify with 0 mismatches, 50 of 50 drafted tokens equal
to plain decoding, 40 of 63 proposals accepted in both (63.5%), and 3
sessions' proposals equal to their lone proposals.

`inkling2_cache_test --draft ... --kv-dtype q8_0` passes every guarantee,
including "drafter context restored: 7 proposals identical"; the drafter's own
context rows stay fp16, about 120 MiB a session.

Functional suites (`tests/functional/run.py`, server
`serve llm --context 40000 --sessions 2 --cache-ram-bytes 2000000000
--speculative dflash2 --dflash-model ...`, suites `discovery`, `conversation`,
`cache`, `cache-edits`, `cache-depth`, `cache-bridge`, `state-edges`,
`prefill-scheduling`, `long-context` plus the `cache` suite's own disk,
cancellation and persistence cases): run at `f81a286a` with the fp16 baseline
recorded first, replayed with fp16 to prove it replays, then with
`--kv-dtype q8_0`. 17 of 18 suites have the same status in both; all cache,
disk, cancellation, `cache-bridge` (RAM-cache pressure and eviction) and
`cache-depth` cases pass with q8_0, so the checkpoints and restores behave as
they do with fp16. A 256-row cache chunk is 278,528 B as Q8_0 against a 2 MiB
page, so 16 of 128 chunk offsets straddle a page and are copied instead of
shared (fp16's 524,288 B tiles the page exactly); the sharing itself stays
correct, it just applies to 87.5% of the chunks instead of all of them. The one difference there was
`long-context`: its resumed case asserts a JSON reply inside a 32-token
budget, and with q8_0 the model's reasoning ran to the budget
(`finish=length`, empty text) where fp16 stopped at 187 tokens; the nearby
cached case needed 333 tokens against 155.

`#1589` then rewrote the prefill path this change shares, so the two suites it
touches were re-run at `1f7792ba` with
`--thinking-off-reasons --sampling-preset provider`:
`prefill-scheduling` and `long-context` pass with q8_0, and the fp16 replay
qualifies against its recorded baseline (both suites, timing comparison
included). `long-context` no longer differs: its resumed case answers inside
the 32-token budget with q8_0 too.

### Pi agent replay

`tests/functional/pi_agent.py` (Pi 0.87.0 from npm, Node v22.23.2) against
`serve llm --context 40000 --sessions 2 --cache-ram-bytes 2000000000
--speculative dflash2` at `f81a286a`, cases `simple`, `tools` and `edit`, five
passes each, thinking off:

| Storage | Cases passed | Wall | Tool calls | HTTP requests | Prompt tokens reused |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8_0 | 15/15 | 81.1 s | 38 | 52 | 94,980 of 99,992 (95.0%) |
| f16 | 14/15 | 85.2 s | 46 | 61 | — |

With q8_0 every task passed and no tool result was an error; the harness also
requires every follow-up request to hit the cache (`cached_tokens > 0`,
`prefill_tokens < prompt`), which holds for all 52. 37 of the 52 requests
continued the live frontier and 13 restored a RAM checkpoint. The DFlash2
drafter stayed useful in the real loop (76% of its proposals accepted on the
`simple` case, 48/63 and 55/78 on others), unlike the documentation-text
benchmark above. The f16 failure was `14-edit`, a Pi loop that made 16 tool
calls and ended on a request whose SSE carried no `usage` event; it is a
harness/model-loop artifact, not a cache result, and it did not reproduce with
q8_0.

Bottom line: the storage is qualified mechanically (bit-exact where the engine
promises exactness, self-consistent restores, all cache suites), and its
quality cost is a few 1e-3 nats of KL that surfaces as longer reasoning and a
greedy split around 2,000 tokens of history. That is the trade against 47%
less state and 23-33% faster decode at 131,000-200,000 tokens, which is why `q8_0` is the
default and `--kv-dtype f16` the opt-out.

## Q6_0 K/V cache

`--kv-dtype q6_0` is an opt-in storage; `q8_0` stays the default. It stores the
persistent K/V rows of the eight full-attention layer visits as Q6_0 blocks:
32 values per fp16 scale, `d = amax / 31` clamped to 2,112, and 6-bit signed
two's-complement codes clamped to ±31. A row is
`[64 B fp16 scales][512 B low nibbles][256 B high 2-bit]` = 832 B against
1,088 B for Q8_0 and 2,048 B for f16: 40.6% of f16 and 76.5% of Q8_0
(`kv_layout.hpp`). The writer divides by the stored f16-rounded scale and every
reader dequantizes with one f16 rounding of `q * d`; a block whose amax is zero
or not finite stores scale 0 and zero codes, a block mixing NaN with finite
values keeps the finite scale and stores 0 for the non-finite lane (as Inkling's
Q8_0 writer does), and an underflowing scale becomes the zero block. 31 x 2,112
= 65,472 stays inside f16, so the clamped saturation block decodes without
overflow.

Measured on `5b58d311` with ROCm `/opt/rocm/core-10.2` (December 16, 2026),
pre-`f03b85cd` code commit `a8459860` (rebased as `f7cd248d`: the Q6_0
storage with the mixed-NaN rule fixed and the row-format contract phase),
model UD-Q4_K_XL,
`inkling2_kv_dtype_test --model GGUF --ids ids.bin --decode 64 --kv-dtype q6_0`
and the Q8_0 reference (re-run at 2,048 in the same session; the 512 row is the
`3a237427` run, the Q8_0 path unchanged). The `f03b85cd` and `4a1ba975` re-runs
(ROCm 10.2, December 23 and 24, 2026) reproduce every cell of the table, the
200,704- and 1,048,576-token state bytes, `inkling2_cache_test --draft` for
`q6_0` and `q8_0`, `inkling2_spec_test --draft` for both, the contract test
for both storages and the f16 oracle hashes above:

| n | Storage | Top-1 agreement | KL mean | KL max | Greedy |
| ---: | --- | ---: | ---: | ---: | --- |
| 2,048 | `q8_0` | 1,988/2,048 = 97.07% | 4.746e-3 | 1.546e-2 | 64/64 |
| 2,048 | `q6_0` | 1,969/2,048 = 96.14% | 1.245e-2 | 4.929e-2 | 5/64 (split at step 3) |
| 512 | `q8_0` | 488/512 = 95.31% | 5.506e-3 | 1.110e-2 | 12/64 (split at step 9) |
| 512 | `q6_0` | 490/512 = 95.70% | 1.077e-2 | 3.598e-2 | 34/64 (split at step 33) |

`q6_0`'s mean KL is 2.62 times `q8_0`'s at 2,048 positions and 1.96 times at
512; its top-1 is 0.93 pp lower at 2,048 and 0.39 pp higher at 512 (argmax
noise at that sample size). The greedy split point is reported, not gated. All
runs checked 8,192 prompt blocks and 3 x 512 decode blocks: every non-zero
block saturated at the code top, 0 all-zero.

On an earlier Q4_0 experiment (dropped in December 2026, not part of this
branch, so `q4_0` is refused here), the Q4 mix (`q8_0` K + `q4_0` V: 1,088 +
576 = 1,664 B per token visit, the same 40.6% footprint as Q6_0's two 832 B
rows) is far worse: at 2,048 positions it reads 93.51% top-1 with mean KL
4.709e-2 (max 3.209e-1, greedy 7/64), and `q4_0` alone (1,152 B = 28.1% of
f16) 93.31% / 5.425e-2. Q6_0 is 3.8 to 4.4 times lower KL and 2.6 to 2.8 pp
higher top-1 there.

State bytes (`inkling2_kv_dtype_test --bytes-only`):

| Context | f16 | `q8_0` | `q6_0` |
| ---: | ---: | ---: | ---: |
| 200,704 | 7.223 GiB | 3.867 GiB | **2.949 GiB** (3,166,223,336 B) |
| 1,048,576 (native) | 33.098 GiB | 17.585 GiB | **13.449 GiB** (14,440,512,488 B) |

The 200,704 figure is 40.8% of f16 and 76.3% of q8_0; at 1,048,576 it is 40.6%
of f16 and has the same 1,664 B row-pair width as the dropped q8_0/q4_0
experiment (which reported 13.48 GiB at capacity 1,048,640, whose page
rounding differs).
Per token the eight visits x
two planes x 832 B = 13,312 B (13 KiB against 17 KiB q8_0 and 32 KiB f16); the
measured state adds the window rings, fixed state and 2 MiB page rounding (the
unrounded row arithmetic at 200,704 is 2.937 GiB; the page-rounded state is
2.949 GiB).

`inkling2_cache_test --draft ... --kv-dtype q6_0` passes the 22 chunkings, both
restores, the drafter context restore, layered prefills and six in-pass
checkpoints with `worst compared max |dlogit| 0.000e+00`;
`inkling2_spec_test --draft ... --kv-dtype q6_0` passes verification, draft and
propose batch checks with 0 mismatches. `inkling2_kv_contract_test` runs both
Q8_0 and Q6_0 through readers, mutations, writers and the row-format phase
(non-finite blocks, saturation including the 515.5/2,112 scale clamps,
subnormal/underflow and requantise fixed point), on `5b58d311`, `f03b85cd`
and `4a1ba975`. Timing on `dddf0988` (pre-`f03b85cd`; rebased as `1f436ee5`;
not re-measured on `f03b85cd` or `4a1ba975`)
([benchmarks](BENCHMARKS.md#q6_0-kv-cache-december-2026)): against `q8_0` at
32,768-200,000 tokens of depth, `q6_0` costs 2.4-3.7% prefill, gains 5.2% and
6.3% decode at 131,072 and 200,000 (a wash at 32,768, -1.1% at 2,048) and stays
7.4-8.4% behind f16 prefill at depth. It is a capacity option with a modest
deep-decode bonus, not a replacement for `q8_0` overall.

## Functional suites

`tests/functional/run.py --sampling-preset provider --thinking-off-reasons`,
with DSpark, vision and a 32,768-token context: all 23 suites in
`functional/devlab.json` pass (`cache-bridge` with `--cache-ram-bytes
2147483648`). Responses are identical with and without DSpark, and across the
round's builds (85 of 85 matched requests).

Model behaviour, not Gufo: the template has no thinking-off switch, so
`enable_thinking: false` selects level 0, where the model still writes a 29- to
345-token thought (as with llama.cpp). Suites outside the Devlab list that
assert no reasoning, or exact text with thinking off, fail on that. Pi's edit
task loops on `bash` in about 1 of 12 sampled runs, as often as the
distributions predict (llama.cpp's match within 0.5 nats).

## Benchmark method

[Benchmarks](BENCHMARKS.md) come from `tools/bench/model-bench.py` with
[`artifacts/bench.json`](artifacts/bench.json): HTTP on both sides, greedy,
seed 1, thinking off. For Gufo that means `--think off`, where the model may
still think briefly; llama.cpp gets `--reasoning off`.

| | Gufo | llama.cpp |
| --- | --- | --- |
| Build | `result/bin/gufo` (`nix build`) at `1d61903a` (`.gufo-wrapped` SHA-256 `49f10edb…`), November 26, 2026 | `4c92c5bfb` (master with #32694, #32704, #32799, #32833), ROCm 10.1 build, SHA-256 `be1e917f…`, November 24, 2026 |
| Server | `serve llm --think off --max-pending-per-client 8`, DSpark `--speculative dspark --dspark-model` | `-ngl 999 -fa on --cache-reuse 0 --cache-ram 0 --jinja --reasoning off` |

Model files: `Inkling-2-Mini-UD-Q4_K_XL.gguf` (SHA-256 `e6427665…`) and
`dspark-Inkling-2-Mini-Q8_0.gguf` (`3da00cf7…`), revision `8078d149`. Platform
profile `performance`. Completion hashes cover the streamed reasoning, because
Inkling spends the timed tokens thinking. Greedy DSpark output equals AR at all
eight depths and five concurrencies.

The pinned `.#llama-cpp-reference` (b11069) predates Inkling. No llama.cpp
build loads the DSpark drafter (`joint_proj.weight` is 5,120 × 768 in the
file, 2,816 × 768 in llama.cpp's DSpark loader; the Inkling drafter's support,
llama.cpp #32218, is not merged). Its DSpark and loading cells are N/A
(declared `unsupported` in [`benchmarks.json`](benchmarks.json)).

```sh
FILES="--gguf Inkling-2-Mini-UD-Q4_K_XL.gguf --dspark dspark-Inkling-2-Mini-Q8_0.gguf"
python3 tools/bench/model-bench.py --model inkling-2-mini --gufo result/bin/gufo $FILES \
  run --target gufo --fresh --drop-caches "<POSIX_FADV_DONTNEED on both files>"
python3 tools/bench/model-bench.py --model inkling-2-mini $FILES run --target reference \
  --reference-binary llama.cpp/build-rocm/bin/llama-server --table single-ar,multi-ar,memory --fresh
python3 tools/bench/model-bench.py --model inkling-2-mini render
```
