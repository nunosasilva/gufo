# Qwen4 35B-A3B quality

## Screened output head and draft lengths, December 22, 2026

The checks of [Flash-Next](../qwen3.8-flash-next/QUALITY.md#screened-output-head-and-draft-lengths-december-22-2026)
hold for UD-Q4_K_XL (no drafter, MTP, DFlash2) and UD-Q8_K_XL (no drafter,
MTP) against `main` `e355a35d8`: without a drafter all 29 texts and log
probabilities match, with one every greedy, schema and tool-call text does.
Seeded and greedy requests on UD-Q4_K_XL give the same text alone and beside
three others with MTP and DFlash2.

## Int8 WMMA output head, December 13, 2026

On gfx1151 with UD-Q4_K_XL, the WMMA Q6_K head against the dp4a head on the same build (logit dumps of a
1,532-token prompt: the last 64 prefill rows and 137 matched-token decode steps of one row): 21 % of the
logit floats differ, by at most 8.6e-6 in prefill and 1.1e-5 in decode (largest logit 33.8). Against the
llama.cpp base, KL and NLL do not move at five digits: 16K window mean KL 0.013753 and same top 95.32 % with
either head, 2K windows 0.014387 and 96.12 %, NLL over 23,200 positions 0.994198 with either (paired KL
+0.00000 ± 0.00000, top-1 +0.00 pp). Every width gives an input its one-input logits bit for bit, so AR
equals verification; greedy and seeded identity against the dp4a head is not expected.

## Text LoRA above rank 64, December 12, 2026

On the rank-512 build (UD-Q4_K_XL, gfx1151), `qwen4_35b_a3b_text_lora_test` passed with OS-Software Heretic and the Japanese fix after removing its output projection. The site oracle compares against the original file with separate bounds for arithmetic, F32 factors rounded to F16 and tile rounding. The Japanese fix’s 14 rank-2 expert stacks reached 0.175 / 0.964 / 0.0610 of tolerance for F32 / F16 / weighted results. Generated routed updates reached 0.0152 / 0.940 / 0.0662. SC117 P3 stayed at 0.123 / 0.995 / 0.064. The test’s dense oracle requires a complete F32 site set and nonzero `adapter.lora.alpha`. A separate probe covered every dense pair of both OS-Software adapters with both inputs and regimes, 20 rows per pair. All 40 and 35 dense pairs respectively take the tile in prefill at scale 1. The worst matrix ratios were 0.0531 and 0.0317.

## Indexed text LoRA prefill, December 12, 2026

On Qwen4-35B-A3B UD-Q4_K_XL (gfx1151), `qwen4_35b_a3b_text_lora_test` passed with a rank-5 routed stack at the first trunk layer of both generated fixtures. The 40 routed layers reached 0.224 / 0.987 / 0.066 of tolerance on FP32 / F16 / weighted results. The F16 matrix route adds the dense tile's `TileSlack` to the FP64 bound for eligible stacks. SC117 P3 (rank 2) stayed at 0.123 / 0.995 / 0.064. The 1,023-, 1,024- and 1,025-token prefills gave identical results across splits and the checkpoint was exact.

A scratch `Session` probe compared full-vocabulary logits after fresh prefills of prefixes of 256 to 511 tokens of the same history as the dense tile below. The synthetic adapter has rank-16 F16 factors on the 26 expert down stacks SC117 P3 targets, alpha 16, and no dense terms. The probe ran on the dense tile build and an earlier indexed tile build. All six indexed tile kernels matched the timed indexed build byte for byte.

| Against dense tile at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Indexed tile, scale 1 | 3.45e-3 | 4.02e-4 | 4.96e-2 | 0.0634 | 253/256 | 62/256 | 3.19 |
| dense tile, scale 1.000001 | 2.74e-3 | 3.56e-4 | 2.42e-2 | 0.0537 | 254/256 | 66/256 | 2.97 |
| Stock | 6.56e-3 | 8.58e-4 | 6.87e-2 | 0.147 | 252/256 | 32/256 | 4.31 |

The tile changed one more top token than the scale control and about doubled p99 KL. Both mean KL and p99 were below the difference from stock. This comparison covers one synthetic adapter on one history.

## Tiled text LoRA prefill, December 12, 2026

The tile ran on gfx1151 with the revised F16 storage cutoff. On UD-Q4_K_XL with DFlash2, `qwen4_35b_a3b_text_lora_test` passed with trial-217. All 160 tensors are F16 and all 80 dense pairs take the tile in prefill at scale 1. In matrix work the site oracle compares against the original GGUF values, allowing for factor storage, float32 arithmetic and tile rounding. Trial-217 reached 0.0126 and 0.0145 of the F32 and F16 input tolerances. The generated fixtures, now including rank 16, reached 0.0392 and 0.0678. Prefill of 1,023, 1,024 and 1,025 rows was split-invariant and the in-pass checkpoint exact.

A scratch probe used the `Session` API to prefill each prefix of 256 to 511 tokens of the history below in a fresh session with one `Sync`. All 256 full-vocabulary rows therefore came from matrix work. The baseline uses split decode with the original prefill kernel, at the same storage precision. Each build reproduced its logits exactly.

| Against split decode at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tiled prefill, scale 1 | 0.00108 | 0.000184 | 0.00941 | 0.0211 | 255/256 | 104/256 | 1.95 |
| split decode, scale 1.000001 | 0.000877 | 0.000103 | 0.00799 | 0.022 | 255/256 | 101/256 | 1.88 |
| Stock (no adapter) | 0.0243 | 0.00419 | 0.286 | 0.322 | 247/256 | 10/256 | 5.39 |

On this history, the tile’s mean KL was about 23% above the scale control and the p99 was about 18% higher. Its maximum was slightly lower. Both agreed with the reference’s top token at 255 of 256 positions. Removing the adapter changed mean KL by about 23 times as much as the tile. This is one history on one adapter.

## Split text LoRA decode, December 12, 2026

The split kernels ran on gfx1151 before the revised F16 storage cutoff. With UD-Q4_K_XL and DFlash2, `qwen4_35b_a3b_text_lora_test` passed with both trial-217 and SC117 P3. Trial-217 passed the rank-50 dense oracle and constrained-greedy and seeded two-lane DFlash2 checks. Generated adapters covered 12-row verification, rollback, cancellation and nonfinite lanes. The 80 trial-217 sites used up to 0.0813 and 0.0699 of the FP32 and F16 input tolerances. SC117's routed F16 check remained at 0.9953 of tolerance.

## GGUF text LoRA with F16 factors, December 12, 2026

The [factor storage rule](../../../cli/text.md) stores all 160 rockerBOO trial-217 tensors (rank 50, F32) as F16. In 19 tensors, 25 values round to zero. Resident factors take 34,816,000 bytes, down from 69,632,000 bytes with FP32 storage. The dense oracle compares against the original GGUF values and reaches 0.0191 / 0.0191 of tolerance. Removing its factor storage allowance raises the ratios to 16.48 / 16.49. SC117 P3 (F16) is stored bit for bit, and its routed oracle reads 0.1233 / 0.9953 / 0.0640 as before.

Matched tokens, UD-Q4_K_XL with trial-217 at scale 1 against the FP32-factor parent. One fixed history: `docs/models/qwen3.8-flash-next.md` at `d3765fac` (SHA-256 `86a3becd…5cae6`), the first 512 tokens of its tokenization, of which the first 256 are prefilled with `Session::Sync` and the next 255 fed one at a time with `Session::Evaluate` (the 512th is only predicted); the full-vocabulary logits after each prefix of 256 to 511 tokens (256 rows) are compared in float64 between an AR session of each build. The probe that does this is a few lines on `Model::RegisterLora`, `Session::InstallLora`, `Sync`, `Evaluate` and `Logits` and is not in the tree; `gpu_probe` cannot load an adapter. Each build reproduced its own logits bit for bit. The control is the FP32-factor build at scale 1.000001. One history on one adapter; it bounds nothing beyond it.

| Against FP32 factors at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F16 storage, scale 1 | 0.0022 | 0.000197 | 0.0233 | 0.0648 | 252/256 | 82/256 | 2.6 |
| FP32 factors, scale 1.000001 | 0.00253 | 0.000243 | 0.0285 | 0.0653 | 252/256 | 78/256 | 2.98 |
| Stock (no adapter) | 0.0254 | 0.00353 | 0.245 | 0.294 | 242/256 | 8/256 | 5.4 |

On this history, storage changed four top tokens, as did the scale control. The mean, median, p99 and maximum KL were all lower than the control’s.

**Qwen4 OS-Software Heretic, rank 200.** The same 256 matched positions on UD-Q4_K_XL, with only the reader limit and original kernel’s shared rank capacity raised to 512 in both scratch builds. The old rule kept 65 of 80 tensors in FP32, including at least one factor of every pair. The new rule stores all 80 in F16. This isolates storage from the later split decode and tiled prefill changes.

| Against the old rule at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Relative cutoff, scale 1 | 0.000998 | 0.000166 | 0.0094 | 0.025 | 253/256 | 117/256 | 2.4 |
| Old rule, scale 1.000001 | 0.00108 | 0.000164 | 0.00921 | 0.0505 | 252/256 | 125/256 | 2.06 |
| Stock (no adapter) | 0.0118 | 0.00242 | 0.101 | 0.238 | 248/256 | 17/256 | 4.45 |

Mean KL was slightly below the scale control. The p99 was slightly higher, and the maximum about half the control’s. Stock differed from the old rule by about 12 times as much in mean KL. These results cover one history.

## GGUF text LoRA, December 10, 2026

On gfx1151 at upstream base `e771d31e`, which includes #1863 (`ab947200`), every prefill piece, however short, keeps the BF16 residual and, with Q8_0 experts, the paired expert route. The routed oracle's three-row prefill took the WMMA route on all 40 generated and all 26 SC117 routed layers of both files. On UD-Q8_K_XL that moved it from the tiled Q8_0 route (`AddIndexed`, F32 rows) to the paired Q8_0 route (`AddIndexedFp16`, F16 rows, one rounding per term); the worst F16 error over all routes was unchanged. Omitting the indexed update after the fused gate/up and down launch still failed layer 0 on both files.

| Quant | Generated worst error / tolerance (F32, F16, weighted) | SC117 worst error / tolerance (F32, F16, weighted) | MTP accepted/drafted | DFlash2 accepted/drafted (stock, generated adapter) |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 0.2274, 0.9884, 0.0681 | 0.1233, 0.9953, 0.0640 | 14/19 | 18/27, 20/21 |
| UD-Q8_K_XL | 0.2291, 0.9869, 0.0662 | 0.1225, 0.9949, 0.0748 | 14/22 | 19/29, 17/22 |

Upstream's `qwen4_35b_a3b_split_prefill_test` passed on both files: all 10 splits of the 11-token prompt and all 27 of the 28-token prompt left bit-identical final logits. The interleaving check now syncs lone sessions in one pass and the lanes in two pieces of at most eight rows, so stock and both adapters are also split-invariant there. An adapted greedy DFlash2 session whose calibration expects every draft to fail fell back to AR after all 64 proposals and left the stock long-run rate unchanged (#1836).

## GGUF text LoRA, December 9, 2026

On gfx1151 at upstream base `df5cd935`, the FP64 routed oracle exercised one ready decode row on all 40 adapted trunk layers with generated factors and all 26 routed layers with the SC117 P3 adapter, on both UD-Q4_K_XL and UD-Q8_K_XL. Omitting the indexed update after the fused gate/up and down launch failed layer 0 on both files. The Q4 file used native Q5_K/Q6_K down weights. The Q8 file used the paired Q8_0 gate/up kernel in wide prefill (in every prefill since #1863) and the chunked expert path in packed decode.

| Quant | Generated worst error / tolerance (F32, F16, weighted) | SC117 worst error / tolerance (F32, F16, weighted) | MTP accepted/drafted | DFlash2 accepted/drafted (stock, generated adapter) |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 0.2274, 0.9884, 0.0681 | 0.1233, 0.9953, 0.0640 | 14/20 | 18/28, 18/23 |
| UD-Q8_K_XL | 0.2291, 0.9869, 0.0662 | 0.1225, 0.9949, 0.0748 | 13/20 | 18/28, 18/21 |

With the gufo-org Qwen4 DFlash2 Q4_K_M GGUF at revision `66d7eb47`, two SC117 lanes reproduced 40 constrained greedy AR tokens and 40 seeded sampled tokens from a lone speculative lane. Stock replay agreed with a fresh session after each batch. At that base, the 11- and 28-token stock split probes changed final logits on both quants whenever either piece had eight rows or fewer; #1863 removed that sensitivity.

## GGUF text LoRA, December 7, 2026

Build `qwen4_35b_a3b_text_lora_test`. CTest runs it as
`qwen4_35b_a3b.text_lora` when `QWEN4_35B_A3B_MODEL` and
`QWEN4_35B_A3B_MTP_MODEL` (the first shard, for the built-in head) are set
(optionally `QWEN4_35B_A3B_TEXT_LORA`). Manually, pass
`MODEL MODEL DFLASH2 FIXTURE_DIR [ADAPTER]`, with the gufo-org Qwen4-35B-A3B-DFlash2 GGUF as DFLASH2, or `-` to skip that pass. The two generated adapters cover the 80 dense sites (ranks
1, 3 and 7) and the 40 routed expert stacks (ranks 1 and 2). On gfx1151 with
UD-Q4_K_XL and the built-in MTP head:

- The FP64 site oracle's worst error over the 80 dense sites was 0.162 (F32
  input) and 0.197 (F16 input) of tolerance, and 0.076 and 0.072 for the
  rockerBOO trial-217 F32 adapter (rank 50). The GDN control in grouped
  value-head order exceeded tolerance by 54,408 times.
- Every layer's routed down projection, through the decode route (3 rows), the
  WMMA route on 16-row tiles (40 decode rows), the prefill WMMA route on
  128-row tiles (40 rows) and the packed route (13 rows; the vector path on
  every layer, for Q4_K and Q5_K experts alike), with the real router's
  experts and unequal weights: routing and the down input were unchanged, each
  unweighted (token, slot) row moved by its expert's FP64 update (worst 0.218
  of tolerance for F32 rows, 0.989 for F16 rows, where each term rounds once),
  and the epilogue weighted the moved rows (worst 0.072). The same check on
  the SC117 P3 (26 routed layers) and nchapman (22) F16 adapters stayed within
  0.995. Disabling the narrow update or the packed-vector update, or passing
  the router weights to the WMMA update, fails it.
- Adapted greedy AR and MTP (14/20 drafts accepted) emitted the same 24
  tokens; the 2+7+4 packed verification (3,228,160 logits) and a 12-row wide
  verification matched scalar decoding byte for byte. Prompt splits at
  1,023/1,024/1,025 tokens, the in-pass checkpoint, snapshot identity, the
  peer inside a prompt yield, the stock graph warm-up and the forced
  failures behaved as on Flash-Next.
- Stock and two single-adapter selections interleaved on one executor
  matched lone sessions; a packed pass ran only the lanes matching its first
  selection and left the others unchanged. An explicitly zero-scaled
  selection kept stock's tokens and prompt logits.
- MTP batches of three lanes (the healthy batch committed 2, 2 and 2
  tokens) with the middle lane nonfinite: the others matched the healthy
  batch and then 16 tokens step by step. A cancelled MTP lane leaves before
  the draft heads run, so its neighbours' drafts may differ that cycle; all
  17 tokens of their text and their final logits matched.
- Against the float32 reference with the adapter merged into F32 copies of
  every adapted projection (each routed expert with its own factors), at
  scale 4: SC117 P3 changed 3 of 17 argmax tokens, with cosine 0.973 and
  relative error 0.236 for the prefill row (worst position cosine 0.743);
  without the routed stacks in the merge the prefill row fell to cosine
  0.577. rockerBOO trial-217: cosine 0.973, relative error 0.234 for the
  prefill row (worst position 0.923); without the mixer or shared-down
  family, worst cosine 0.056 or 0.774. At scale 1 both adapters stay near the
  device-versus-reference noise at early positions.

With no adapter selected, with or without the SC117 file registered, AR and
MTP requests matched main `9594b1cc` in IDs, logit bytes, the ordered kernel
dispatches (16,721 and 5,564 in a warmed 341-token prompt with 24 tokens), the
HIP synchronizations and waits and the executing thread's HIP calls. The
load-time decode overlap calibration is timed, so a process loaded under other
host load can choose the other layout and dispatch differently.

UD-Q8_K_XL, whose 80 dense sites are BF16 projections uploaded as F16, passed
the same test twice, once with the SC117 P3 file and once with trial-217 as the
optional adapter. The generated adapters drive the test: their routed oracle
took the Q8_0 experts' tiled decode-batch route and the packed chunked fallback
(worst 0.229 of tolerance for F32 rows, 0.990 for F16 rows), and adapted MTP
accepted 13 of 20 drafts. The optional adapter adds its own FP64 site checks:
SC117's 26 routed layers stayed within tolerance (worst 0.123 for F32 rows,
0.995 for F16 rows), and trial-217's 80 dense sites reached 0.076 (F32 input)
and 0.072 (F16 input). In separate runs, trial-217 at scale zero kept all 17
logit rows of stock, and against the float32 reference at scale 4 the prefill
row had cosine 0.932 and relative error 0.362 for trial-217 and 0.939 and 0.388
for SC117; without the mixer, shared-down or routed family the cosine fell to
0.454, 0.863 or 0.324. Before #1863, stock prompt logits on this file
depended on how prefill was split when a piece had eight rows or fewer, so the
interleaving check then gave lone sessions the lanes' split.

As of December 6, 2026.

Logits of a 1029-token prose and code prompt and a 7493-token document.
A 190-token tool prompt with thinking off is the outlier: against the F32
reference, mean KL is 0.246 for Gufo and 0.342 for llama.cpp, and at its last
position Gufo prefers `I` (−0.62) over `<tool_call>` (−0.96) where the
reference gives `<tool_call>` −0.25. Open.

| Comparison | Rows | Mean KL | Top-1 agreement |
| --- | ---: | ---: | ---: |
| Gufo vs F32 CPU reference (`qwen38_flash_next_reference_probe`) | 256 | 0.0251 | 94.9% |
| llama.cpp vs F32 CPU reference | 256 | 0.0410 | 93.8% |
| Gufo vs llama.cpp `59b71652` | 1029 | 0.0190 | 97.2% |
| Gufo vs llama.cpp, 7493 tokens (sparse indexer active) | 480 | 0.022 | 88.5% |

Against llama.cpp, KL rises only from about 0.01 to 0.03 with depth. MTP greedy
output is byte-identical to AR.

Keeping the Q6_K routed down experts as stored (instead of re-rounding them to
Q8_0 at load) is neutral on next-token NLL: `qwen4_35b_a3b_gpu_probe --nll`
over 22,284 positions of mixed prose and C++ (2,048-token passes), base
616aafff9 1.827213 against 1.827457; paired difference +0.00024, 95% interval
[−0.0017, +0.0022] with 64-token blocks, lower at 50.2% of positions.

Against llama.cpp 1.1.1 on the CPU (`llama-perplexity --kl-divergence-base`,
ten 2,048-token windows of the same text, 10,230 scored rows), scored with
`qwen4_35b_a3b_gpu_probe --kld-base`:

| Compared with llama.cpp CPU | Mean KL | Median KL | 99th pct KL | Same top |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp ROCm, same revision | 0.0164 | 0.0060 | 0.137 | 94.35% |
| Gufo 616aafff9 (Q6_K re-rounded to Q8_0) | 0.0162 | 0.0055 | 0.138 | 94.84% |
| Gufo with Q6_K experts as stored | 0.0164 | 0.0055 | 0.135 | 94.77% |

Two correct implementations of this model differ by about 0.016 KL:
llama.cpp's own GPU and CPU paths do. Keeping Q6_K as stored moves mean KL by
+0.00025 (95% interval [+0.00003, +0.00048], 64-token blocks), about 1.5% of
that gap, while median and 99th-percentile KL fall slightly and NLL is
unchanged (−0.00002 ± 0.0014).

The fused mixer's geometry guards change no arithmetic: greedy `output_sha256`
is identical at depth 0 and 8,192 for both checkpoints before and after, and
`qwen4exp.hc_mix_ops`, `decode_graph` and `wide_verification` pass unchanged.

Stacking the draft block's query, key and value rows leaves every weight byte
unchanged (the same host re-encoding each tensor took alone), so logits do not
move: greedy `output_sha256` is identical at depth 0 for both checkpoints, and
the draft acceptance counts match (72 cycles, 100 drafted, 56 accepted on the
ud-Q4_K_XL text).

## UD-Q8_K_XL

As of December 5, 2026: logits of a 1,699-token prose and code prompt against
llama.cpp `59b71652` on the same file (both in 512-token passes): mean KL
0.0147, top-1 agreement 94.9% (1612/1699). Gufo's 2048-token passes give
the same bytes. Before the F16 projection routes (hipBLASLt BF16 prefill)
it was 0.0162. MTP greedy output is byte-identical to AR at depths 0, 8,192
and 32,768.

On the `tools` suite's independent-schemas prompt without "No explanation."
(190 tokens, thinking off), the F32 reference on this file starts with `The`,
not `<tool_call>`, and Gufo follows it into prose. The case now uses the
suite's own prompt, which every local profile calls.

`cache-depth`'s branch prompt (`Reply with only RED.` after a rewritten
reply, 18,850 tokens) is close on this file too: cold, Gufo gives `RED`
−0.59 and `The` −1.12, llama.cpp −0.27 and −1.96. Over twelve such prompts
(9k-19k tokens) both Gufo and `main` differ from llama.cpp by about 0.7-0.9
nats on the top two tokens, and llama.cpp itself picks `The` once. Warm
after three turns, Gufo moved to `The` −0.59 and `RED` −1.06. Prefill is
chunk-invariant (pass sizes 2048, 700, 512 and 333 give identical logits),
but matched-token decode differs from prefill by mean KL 0.10 on Q8 and
0.12 on Q4, so a history whose replies were decoded drifts from its cold
replay on every qwen4exp quant. With `No explanation.` added, the case keeps
`RED` by 3.2 nats warm and cold.

## Q8_0 K/V cache

`--kv-dtype q8_0` stores the ten full-attention layers' persistent K/V rows as
Q8_0 (`[16 fp16 scales][512 int8]` per 512-value row, 544 B instead of 1,024 B;
`src/families/qwen/qwen4exp_engine/kv_layout.hpp`). The default stays f16: the
storage is a memory trade with a prefill cost and little decode change, not a
speedup, because the block-selection indexer caps what decode reads (see
BENCHMARKS).

Historical divergence against the same build storing f16 rows (measured before
the `adb90a36` rebase and not retaken since),
`qwen4_35b_a3b_gpu_probe --dump --batch 1 --kv-dtype f16|q8_0` over an
892-token prompt of this repository's own documentation, batch 1 so both
storage runs take the same projection route (that is what isolates
the K/V storage: at a wide batch the fused `AttentionF16Gemm` writes the rows
for f16 and Q8_0 takes `Dense + PrepareAttention` instead, which is a second
change):

| Measure | Value |
| --- | --- |
| Next-token agreement, 892 positions | **849 (95.18%)** |
| KL(f16 ‖ q8_0), full 248,320-token vocabulary | mean **1.777e-2**, median 6.66e-3, p95 5.02e-2, max 1.07 |
| KL by third of the prompt | 5.42e-3 / 1.18e-2 / 3.62e-2 |
| max \|Δlogit\| | mean 1.36, max 5.85 |

**The f16 storage is unchanged, and that is measured rather than argued.** The
current base is `4a1ba975`; its 24 commits since `f03b85cd` (258 since
`5b58d311`) include #2426, the one commit in that range touching
`src/families/qwen/qwen4exp_engine`, `src/models/qwen4_35b_a3b`,
`src/models/qwen38_flash_next`, `tests/families/qwen/qwen4exp` and the kernel
baseline (33 of the 258 touch those paths), so the pair was taken again on the
new base at the combined branch's code commit (`c4037a9d`). Both trees were built by the same
compiler and flags (ROCm 10.2, clang 24): `origin/main` at `4a1ba975` has no
`--kv-dtype` option (f16 is its only storage), while the branch passes
`--kv-dtype f16` explicitly. The probe dump over the 1,158-token prompt fixture
(`~/.cache/gufo-perf/q1/prompt-1158.md`; full 248,320-token vocabulary) is
byte-identical at both batch 512 and batch 1:

```
origin/main 4a1ba975  b512 sha256 98443a718f0b5f2fe4d187de3a7fedbd1d4bbaf6f45fc00683f85532ea176d9b
branch c4037a9d       b512 sha256 98443a718f0b5f2fe4d187de3a7fedbd1d4bbaf6f45fc00683f85532ea176d9b
origin/main 4a1ba975  b1   sha256 98bd56dc6516020e9d39e05983b15c598cf6ce700953929ecb8e6b3c8603e299
branch c4037a9d       b1   sha256 98bd56dc6516020e9d39e05983b15c598cf6ce700953929ecb8e6b3c8603e299
```

On `adb90a36`, greedy server responses at one and eight concurrent requests
also matched byte for byte, token logprobs included, while the batched decode
path was active (`plan=batched-w8/w7/w5/w4/w3/w2`); the two response JSON files
share sha256 `d2476dde…`; not retaken on `5b58d311`, `f03b85cd` or `4a1ba975`. On the previous base the
same probe dump also matched (1,522 tokens, sha256 `915588a9…` against parent
`f8c18ac5`), and on `adb90a36` the 1,158-token dump was `98443a71…` with the
Q8_0 probe agreeing on 1,123 of 1,158 next tokens (96.98%) at mean
full-vocabulary KL 8.623e-3, so the Q8_0 additions leave the default storage's
output alone on every base tested. One prompt at one context, teacher-forced,
is what these figures are, not a guarantee about every output. The 892-token
divergence table above and the checkpoint and YaRN runs below predate the
rebase onto `adb90a36` and were not retaken on `adb90a36`, `5b58d311`,
`f03b85cd` or `4a1ba975`. On `5b58d311` the Q8_0 probe over the same 1,158-token prompt
agrees on 1,119 of 1,158 next tokens (96.63%) at mean full-vocabulary KL
9.859e-3 (median 1.714e-3, p95 3.908e-2, max 1.063; max |Δlogit| 6.500). On
`f03b85cd` at `ee92f759` the batch-1 probe agrees on 1,118/1,158 (96.55%) at
mean KL 8.6454e-3 (median 1.4041e-3, p95 3.1862e-2, max 0.5649; max |Δlogit|
7.8498) and the batch-512 probe reads 96.98% / 8.623e-3. On `4a1ba975` at
`c4037a9d` every f16 dump is byte-identical to those hashes, the batch-1 probe
reproduces 1,118/1,158 (96.55%) at mean KL 8.6454e-3 for Q8_0 and
1,118/1,158 at 1.1002e-2 for Q6_0, and the batch-512 Q8_0/Q6_0 dumps match
the `f03b85cd` hashes (96.98% / 8.623e-3 and 96.55% / 1.1002e-2).

The claim to quote is therefore *this branch's diff leaves the f16 dump alone*,
which stays true however far `main` moves. Re-take the pair only if a commit
between the branch's parent and the merge target touches
`src/families/qwen/qwen4exp_engine`, `src/models/qwen4_35b_a3b`,
`src/models/qwen38_flash_next`, `tests/families/qwen/qwen4exp` or
`tools/ci/kernel-resources.json`. The pair must be re-taken on every rebase
against whatever `origin/main` names at that time: any commit between the
branch's parent and the merge target that touches those paths is the trigger.

**A checkpoint round trip on the quantized storage**: a q8_0 session with
`--cache-disk` captures a 280-token prefix; a restarted session on the same
directory restores 80,685,312 B from disk and returns the same 107 tokens as
the capturing session, and the same 107 as a third session with a private empty
directory. Pointed at a directory an f16 session wrote, the q8_0 session reuses
nothing (`reuse=none`) and still answers correctly — the identity keeps the
namespaces apart, and the shared runtime's durable-description check remains
the backstop. In that run the two storages open identically ("It looks like
you've pasted the same sentence many times over…") and then part: f16 continued
to the 256-token limit where q8_0 stopped at 107. That is a single free-running
pair, not a rate — the 95.18% above is per-position agreement with the answer
teacher-forced — but it is what a per-position disagreement near 5% can do once
an answer diverges.

A second run crosses the model's native window: a 379,947-token prompt with
`--context 409600 --yarn-factor 1.5625`, so dynamic YaRN steps the factor up
during the prefill and every stored K row is re-encoded in place. Both
storages complete with finite logits and no device error, and per pass the
Q8_0 run agrees on 176 of 186 next tokens (94.62%) at mean KL 1.24e-2, median
5.19e-3. Those 186 samples are spread over 380,000 tokens and read no worse
than the 892-position figure in the table above, which is what a re-encode that
does not compound with depth looks like.

The growth with depth is the accumulation of quantized K/V in the residual,
not a fixed per-token cost. For scale: Inkling 2 Mini's Q8_0 K/V measures
97.22% and KL 6.06e-3 over 2,048 positions, and the 27B Qwen's 1.8e-3 (prose)
to 5.1e-3 (code); this model's rows are wider (2 KV heads of 256 with GQA 8,
64 of the 256 dimensions rotated) and it stores V unnormalized, both of which
make a 32-value block's scale outlier-driven. A per-plane split (K f16 with V
q8_0) would show whether the value plane carries the cost; it is not part of
this change.

**Unmeasured**: whether ggml's own Q8_0 K/V costs the same on this model.
llama.cpp supports `qwen4exp` (the comparisons in BENCHMARKS.md were measured
with it on the 128 GB machine), but it is not installed on this host, so the
check is written down rather than run. On a host that has it -- against the
same llama.cpp revision, and with `--kl-divergence` on the first command if
that revision does not write the base file on its own:

```sh
llama-perplexity -m MODEL.gguf -f CORPUS -ctk f16  -ctv f16  --kl-divergence-base f16.logits
llama-perplexity -m MODEL.gguf -f CORPUS -ctk q8_0 -ctv q8_0 --kl-divergence --kl-divergence-base f16.logits
```

A same-top-p and mean KLD near the table above mean the cost is the model's,
not this engine's; a much smaller one would point at the row format and make the
per-plane split the next step.

The row format is pinned independently of any model: `tests/families/qwen/
qwen4exp/kv_storage_test.cpp` decodes the Q8_0 rows on the host from
`kv_layout.hpp`'s own description and requires `Attention` and
`WmmaCausalAttention` to agree with the f16 kernels over that shadow cache
**bit for bit** (24 and 16 query heads, dense and block-sparse, dense and
masked), checks every non-zero block against full scale and half a step of its
scale, and checks that a decode-requantize keeps every code, moves each scale
by at most one f16 ulp, and is byte-identical on a second requantize.

## Q6_0 K/V cache

`--kv-dtype q6_0` stores the ten full-attention layers' persistent K/V rows as
Q6_0: 32-value blocks, one fp16 scale per block with `d = amax / 31`, 6-bit
signed two's-complement codes clamped to ±31, and the row layout `[16 fp16
scales][256 B low nibbles][128 B high 2-bit]` = 416 B against 1,024 B f16 and
544 B q8_0 (`src/families/qwen/qwen4exp_engine/kv_layout.hpp`). It runs at
speed parity with q8_0 (prefill within −0.7%, decode within +0.4%, ranges
overlapping; see BENCHMARKS) while cutting per-token state by 19% (10.8 against
13.3 KiB) and K/V rows by 24%; the cost is 1.27× q8_0's mean KL.

The gate is `qwen4_35b_a3b_gpu_probe --dump --batch 1 --logit-rows 512
--kv-dtype f16|q8_0|q6_0` over the 1,158-token fixture (`~/.cache/gufo-perf/q1/prompt-1158.md`), measured on
`f03b85cd` with ROCm 10.2 (clang 24) at the commit measured (`ee92f759`) and
re-run unchanged on `4a1ba975` at `c4037a9d` (same table, hashes and batch-512
figures; QUALITY's Q8_0 section above lists the hashes). Batch 1 makes
all three storages take the same projection route, so the table is the
isolated K/V-storage measurement (the Q8_0 section above explains why a wide
batch is not):

| Measure | q8_0 vs f16 (batch 1) | q6_0 vs f16 (batch 1) |
| --- | ---: | ---: |
| Next-token agreement, 1,158 positions | 1,118/1,158 (96.55%) | 1,118/1,158 (96.55%) |
| KL mean, full 248,320-token vocabulary | 8.6454e-3 | 1.1002e-2 |
| KL median | 1.4041e-3 | 1.8636e-3 |
| KL p95 | 3.1862e-2 | 4.6769e-2 |
| KL max | 0.5649 | 0.3739 |
| KL mean by third | 8.286e-3 / 1.004e-2 / 7.609e-3 | 1.064e-2 / 1.349e-2 / 8.873e-3 |
| max \|Δlogit\| mean / max | 1.4417 / 7.8498 | 1.6009 / 6.7013 |

Against q8_0 directly, q6_0 agrees on 1,117/1,158 next tokens (96.46%) at mean
KL 1.1508e-2. q6_0's mean KL is 1.27× q8_0's, for a row that is 40.6 % of
f16's bytes and 76.5 % of q8_0's (the same footprint as an 8-bit/4-bit plane
mix). A wide-batch (batch 512) probe on the same fixture reads 96.98% /
8.623e-3 for q8_0 and 96.55% / 1.100e-2 for q6_0, but there the fused-vs-split
projection route is a second change (as the Q8_0 section explains).

The row format and guards are pinned for both quantized storages by
`tests/families/qwen/qwen4exp/kv_storage_test.cpp`: readers agree with the host
shadow cache bit for bit, writers and re-rotation stay within half a block
step, and unknown storage selectors and misaligned Q6_0 rows are refused.
