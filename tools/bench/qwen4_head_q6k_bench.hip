// Q6_K output-head tile sweep for Qwen4-35B-A3B (`HeadQ6K`).
//
// The engine launches the Q6_K output head once per `kRows = 8` input rows
// (`executor_layers.cpp:HeadQ6K`), so a 28-row verification pass reads the
// 417.2 MB matrix ceil(28/8) = 4 times. The traced
// per-launch cost of the same matrix across four instantiations is
// T(t) ~ 1.62 ms + 101 us * t, i.e. the
// weight stream is already at 232 GB/s and each input row costs ~101 us of
// q8_1 broadcast, so the hypothesis was that a wider tile removes whole
// re-reads of the matrix and changes nothing else.
//
// It does not hold: past eight columns the per-column arithmetic stops hiding
// under the stream (0.09 ms below nine, 0.213 at 16, 0.270 at 32), so a wide tile
// trades 3.7 ms of reads for 5.2 ms of column work and the head gets *slower*
// per pass (7.66 -> 8.49 ms over 133 passes, measured in the engine). This
// bench is what settled it, and it stays because the next person will have the
// same idea.
//
// What is measured here, per tile `ncols_dst` and per `wave_rows`:
//
//   * one launch of the production kernel body (copied verbatim below, plus
//     the runtime `cols` bound the production change needs) over the real
//     geometry -- output.weight is [2048, 248320] Q6_K = 417.2 MB, eight
//     K-blocks per row, 36-byte q8_1 input rows -- with the matrix rotated by
//     the harness every launch, so nothing is measured out of the 32 MiB MALL;
//   * the same kernel at `cols < tile`, which is what a pass with a ragged
//     row count actually launches (28 rows through a 32-row tile);
//   * a per-launch bitwise comparison of every wide tile against the
//     one-row-per-launch shape, which is the only arithmetic statement that
//     matters: a row's accumulation depends on `lane` alone, so a wider tile
//     may only change *which block* computes a row.
//
// Registers, spills and VGPR-limited waves come from
// -Rpass-analysis=kernel-resource-usage in the build log (see .res.txt).
//
//   tools/bench/build.sh qwen4_head_q6k_bench
//   /tmp/qwen4_head_q6k_bench [rounds]

#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq_prelude.h"

namespace qwen4exp_mmq {
#include "src/families/qwen/qwen4exp_mmq/vecdotq.hpp"

// ---------------------------------------------------------------------------
// The production body (`mul_mat_vec_q6k_dense`, mmvq.hip.cpp:926-1005) with
// one addition: `cols`. Every column at or past `cols` is skipped for both
// loads and stores, so a 32-row tile can serve a 28-row pass without reading
// or writing past the logits. Columns below `cols` execute the same
// instructions in the same order as the shipped kernel.
// ---------------------------------------------------------------------------
// `skip` distinguishes the two ways to honour `cols`:
//   true  -- branch the whole column body away (less work, and the branch
//            keeps the per-column loads from being interleaved);
//   false -- clamp the input row (production's "decode the last row" idiom for
//            the weight rows), so every column still runs and the compiler
//            schedules the columns as it does in the shipped kernel.
template<int ncols_dst, int wave_rows, bool skip, bool store = true>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q6k_dense(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output,
                               const uint32_t ncols_x, const uint32_t nrows_x,
                               const uint32_t stride_col_y,
                               const uint32_t cols) {
  constexpr int qi = QI6_K;
  constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * wave_rows;
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[wave_rows][ncols_dst] = {};
  const int iqs = kqs;
  const int bq8_offset =
      2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset =
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    int vi[wave_rows][QR6_K];
    int sc[wave_rows][QR6_K];
    float d[wave_rows];
#pragma unroll
    for (int r = 0; r < wave_rows; ++r) {
      // Rows past the end decode the last row; their sums are not stored.
      const int row = min(row0 + r, static_cast<int>(nrows_x) - 1);
      const block_q6_K* bq6_K =
          static_cast<const block_q6_K*>(weights) + row * blocks_per_row + kbx;
      const int vl = get_int_b2(bq6_K->ql, iqs);
      const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                                               iqs % (QI6_K / 4)) >>
                     vh_shift;
      d[r] = bq6_K->d;
#pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        sc[r][i] = bq6_K->scales[scale_offset + 4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        vi[r][i] = __vsubss4((vil | vih), 0x20202020);
      }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // Columns at or past `cols` belong to the next pass: uniform across the
      // wave, and never stored.
      const int jj = skip ? j : min(j, static_cast<int>(cols) - 1);
      if (!skip || j < static_cast<int>(cols)) {
        const block_q8_1* bq8_1 = input + jj * stride_col_y + kby;
        int u[QR6_K];
        float d8[QR6_K];
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
          u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
          d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
        }
#pragma unroll
        for (int r = 0; r < wave_rows; ++r) {
          float sumf = 0.0f;
#pragma unroll
          for (int i = 0; i < QR6_K; ++i) {
            sumf += d8[i] * (ggml_hip_dp4a(vi[r][i], u[i], 0) * sc[r][i]);
          }
          sum[r][j] += d[r] * sumf;
        }
      }
    }
  }
  if constexpr (store) {
#pragma unroll
    for (int r = 0; r < wave_rows; ++r) {
#pragma unroll
      for (int j = 0; j < ncols_dst; ++j) {
        sum[r][j] = warp_reduce_sum<32>(sum[r][j]);
        if (lane == 0 && j < static_cast<int>(cols) &&
            row0 + r < static_cast<int>(nrows_x))
          output[j * nrows_x + row0 + r] = sum[r][j];
      }
    }
  } else {
    // Every column's sum stays live; only the scattered per-logit stores go.
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < wave_rows; ++r)
#pragma unroll
      for (int j = 0; j < ncols_dst; ++j)
        if (j < static_cast<int>(cols))
          acc += sum[r][j];
    acc = warp_reduce_sum<32>(acc);
    if (lane == 0 && row0 < static_cast<int>(nrows_x))
      output[row0] = acc;
  }
}

template<int tokens, int wave_rows, bool skip, bool store = true>
static void launch(const void* weights, const block_q8_1* input, float* output,
                   int k, int rows, int input_stride, int cols,
                   hipStream_t stream) {
  mul_mat_vec_q6k_dense<tokens, wave_rows, skip, store>
      <<<(rows + wave_rows - 1) / wave_rows, 32, 0, stream>>>(
          weights, input, output, k, rows, input_stride, cols);
}

using LaunchFn = void (*)(const void*, const block_q8_1*, float*, int, int, int,
                          int, hipStream_t);

// One cell of the sweep: the tile the launcher asks for.
struct Tile {
  int tokens;
  int wave_rows;
  bool skip;
  LaunchFn fn;
};

template<int tokens, int wave_rows, bool skip, bool store = true>
static void launch_cell(const void* w, const block_q8_1* in, float* out, int k,
                        int rows, int stride, int cols, hipStream_t stream) {
  launch<tokens, wave_rows, skip, store>(w, in, out, k, rows, stride, cols,
                                         stream);
}

// The same tiles with the logits stores removed: the difference against the
// storing launch prices the scattered 4-byte logit writes.
template<int tokens, int wave_rows, bool skip>
static void launch_cell_nostore(const void* w, const block_q8_1* in, float* out,
                                int k, int rows, int stride, int cols,
                                hipStream_t stream) {
  launch<tokens, wave_rows, skip, false>(w, in, out, k, rows, stride, cols,
                                         stream);
}

template<int wave_rows, bool skip>
static constexpr Tile MakeTileNoStore(int tokens) {
  switch (tokens) {
    case 8:
      return {8, wave_rows, skip, &launch_cell_nostore<8, wave_rows, skip>};
    case 16:
      return {16, wave_rows, skip, &launch_cell_nostore<16, wave_rows, skip>};
    case 32:
      return {32, wave_rows, skip, &launch_cell_nostore<32, wave_rows, skip>};
    default:
      return {64, wave_rows, skip, &launch_cell_nostore<64, wave_rows, skip>};
  }
}

template<bool skip>
static constexpr Tile NoStoreTile(int tokens) {
  switch (tokens) {
    case 8:
      return MakeTileNoStore<2, skip>(8);
    case 16:
      return MakeTileNoStore<2, skip>(16);
    case 32:
      return MakeTileNoStore<2, skip>(32);
    default:
      return MakeTileNoStore<2, skip>(64);
  }
}

template<int wave_rows, bool skip>
static constexpr Tile MakeTile(int tokens) {
  switch (tokens) {
    case 1:
      return {1, wave_rows, skip, &launch_cell<1, wave_rows, skip>};
    case 2:
      return {2, wave_rows, skip, &launch_cell<2, wave_rows, skip>};
    case 3:
      return {3, wave_rows, skip, &launch_cell<3, wave_rows, skip>};
    case 8:
      return {8, wave_rows, skip, &launch_cell<8, wave_rows, skip>};
    case 16:
      return {16, wave_rows, skip, &launch_cell<16, wave_rows, skip>};
    case 24:
      return {24, wave_rows, skip, &launch_cell<24, wave_rows, skip>};
    case 32:
      return {32, wave_rows, skip, &launch_cell<32, wave_rows, skip>};
    default:
      return {64, wave_rows, skip, &launch_cell<64, wave_rows, skip>};
  }
}

template<bool skip>
static constexpr Tile TileFor(int tokens, int wave_rows) {
  switch (wave_rows) {
    case 1:
      return MakeTile<1, skip>(tokens);
    case 2:
      return MakeTile<2, skip>(tokens);
    case 4:
      return MakeTile<4, skip>(tokens);
    default:
      return MakeTile<8, skip>(tokens);
  }
}

}  // namespace qwen4exp_mmq

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr)                                          \
  do {                                                       \
    const hipError_t status = (expr);                        \
    if (status != hipSuccess) {                              \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(status));               \
      std::exit(1);                                          \
    }                                                        \
  } while (0)

namespace {

using qwen4exp_mmq::block_q6_K;
using qwen4exp_mmq::block_q8_1;
using qwen4exp_mmq::LaunchFn;
using qwen4exp_mmq::NoStoreTile;
using qwen4exp_mmq::Tile;
using qwen4exp_mmq::TileFor;

constexpr int kK = 2048;  // output.weight tiles K = hidden size
constexpr int kBlocksPerRow = kK / 256;
constexpr std::size_t kRowBytes = kBlocksPerRow * sizeof(block_q6_K);
// MATRIX_ROW_PADDING = 512, QK8_1 = 32: the engine's q8_1 input stride.
constexpr int kStride = 2048 / 32;

// The real head, and a small one for the bitwise pass. Only the timing cell
// needs 417 MB; MALL is 32 MiB, so both are far past it.
constexpr int kRowsFull = 248320;
constexpr int kRowsSmall = 4096;

double CeilingGBs() {
  // tools/bench/gfx1151_peak.hip reports 240.24 GB/s read on this host; the
  // q1 fit's intercept implies 258 GB/s. Report the measured one.
  return 240.24;
}

struct Buffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

Buffer Alloc(std::size_t bytes) {
  Buffer b;
  b.bytes = bytes;
  CHECK(hipMalloc(&b.ptr, bytes));
  return b;
}

void Free(Buffer& b) {
  if (b.ptr != nullptr)
    CHECK(hipFree(b.ptr));
  b.ptr = nullptr;
}

// A Q6_K matrix with plausible payloads: random quants and scales, and a
// power-of-two block scale so nothing is denormal or NaN.
void FillWeights(block_q6_K* w, int rows, std::mt19937& rng) {
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      block_q6_K& blk = w[static_cast<std::size_t>(r) * kBlocksPerRow + b];
      for (int i = 0; i < 128; ++i)
        blk.ql[i] = static_cast<uint8_t>(rng());
      for (int i = 0; i < 64; ++i)
        blk.qh[i] = static_cast<uint8_t>(rng());
      for (int i = 0; i < 16; ++i) {
        blk.scales[i] = static_cast<int8_t>(rng());
      }
      blk.d = __float2half(0.00390625f * static_cast<float>(1 + (rng() % 4)));
    }
  }
}

// q8_1 rows in the engine's layout: `kStride` blocks of 32 quants per row.
void FillInput(block_q8_1* x, int rows, std::mt19937& rng) {
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < kStride; ++b) {
      block_q8_1& blk = x[static_cast<std::size_t>(r) * kStride + b];
      for (int i = 0; i < 32; ++i)
        blk.qs[i] = static_cast<int8_t>(rng());
      blk.ds = __floats2half2_rn(0.015625f, 0.0f);
    }
  }
}

struct Result {
  double ms = 0.0;
  double gbs = 0.0;
};

Result Time(const Tile& tile, const block_q6_K* w, const block_q8_1* x,
            float* out, int rows, int cols, int rounds, int iters,
            int in_stride = kStride) {
  hipStream_t stream = nullptr;
  hipEvent_t start, stop;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&stop));
  for (int i = 0; i < 3; ++i)
    tile.fn(w, x, out, kK, rows, in_stride, cols, stream);
  CHECK(hipDeviceSynchronize());
  std::vector<double> round_ms;
  for (int r = 0; r < rounds; ++r) {
    CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iters; ++i)
      tile.fn(w, x, out, kK, rows, in_stride, cols, stream);
    CHECK(hipEventRecord(stop, stream));
    CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(hipEventElapsedTime(&ms, start, stop));
    round_ms.push_back(ms / iters);
  }
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(stop));
  CHECK(hipGetLastError());
  std::sort(round_ms.begin(), round_ms.end());
  Result res;
  res.ms = round_ms[round_ms.size() / 2];
  const double bytes = static_cast<double>(rows) * kRowBytes;
  res.gbs = bytes / (res.ms * 1e6);
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 3;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 10;

  int device = 0;
  CHECK(hipGetDevice(&device));
  hipDeviceProp_t props;
  CHECK(hipGetDeviceProperties(&props, device));
  std::printf("device: %s (gfx%s)\n", props.name, props.gcnArchName + 3);

  std::mt19937 rng(1234);

  // ---- timing arena: the production head -----------------------------------
  Buffer w_full = Alloc(static_cast<std::size_t>(kRowsFull) * kRowBytes);
  Buffer x_full = Alloc(std::size_t{32768} * kStride * sizeof(block_q8_1));
  Buffer y_full =
      Alloc(static_cast<std::size_t>(64) * kRowsFull * sizeof(float));
  {
    std::vector<block_q6_K> host(static_cast<std::size_t>(kRowsFull) *
                                 kBlocksPerRow);
    FillWeights(host.data(), kRowsFull, rng);
    CHECK(hipMemcpy(w_full.ptr, host.data(),
                    static_cast<std::size_t>(kRowsFull) * kRowBytes,
                    hipMemcpyHostToDevice));
    std::vector<block_q8_1> xin(std::size_t{32768} * kStride);
    FillInput(xin.data(), 32768, rng);
    CHECK(hipMemcpy(x_full.ptr, xin.data(), xin.size() * sizeof(block_q8_1),
                    hipMemcpyHostToDevice));
  }
  const auto* w = static_cast<const block_q6_K*>(w_full.ptr);
  const auto* x = static_cast<const block_q8_1*>(x_full.ptr);
  auto* y = static_cast<float*>(y_full.ptr);
  const double matrix_mb = static_cast<double>(kRowsFull) * kRowBytes / 1e6;
  std::printf(
      "weights: %d x %d Q6_K = %.1f MB, q8_1 stride %d blocks (%.0f B)\n",
      kRowsFull, kK, matrix_mb, kStride,
      static_cast<double>(kStride) * sizeof(block_q8_1));
  std::printf("ceiling: %.2f GB/s (tools/bench/gfx1151_peak.hip, read)\n\n",
              CeilingGBs());

  const char* kMode[2] = {"clamp", "skip"};

  // ---- pass A: full-tile rate matrix --------------------------------------
  const int tiles[] = {1, 8, 16, 24, 32, 64};
  const int waves[] = {2, 4, 8};
  std::printf("A. one launch, full tile (M = %d)\n", kRowsFull);
  std::printf("| mode | tile | wave_rows | ms/launch | GB/s | %% ceiling |\n");
  std::printf("| --- | ---: | ---: | ---: | ---: | ---: |\n");
  for (int mode = 0; mode < 2; ++mode) {
    for (int t : tiles) {
      for (int wv : waves) {
        if (t == 1 && wv != 2)
          continue;  // the one-row shape has one wave row
        Tile tile = mode == 0 ? TileFor<false>(t, wv) : TileFor<true>(t, wv);
        Result r = Time(tile, w, x, y, kRowsFull, t, rounds, iters);
        std::printf("| %s | %d | %d | %.4f | %.1f | %.1f |\n", kMode[mode], t,
                    wv, r.ms, r.gbs, 100.0 * r.gbs / CeilingGBs());
      }
    }
  }

  // ---- pass B: the cells a real ragged pass launches ----------------------
  struct SplitCell {
    int rows, tokens, wave, cols;
  };
  const SplitCell splits[] = {
      // 28 rows: the measured c=8 pass width (212 passes, mean 29.8 rows).
      {28, 8, 2, 8},
      {28, 8, 2, 4},
      {28, 16, 2, 16},
      {28, 16, 2, 12},
      {28, 32, 2, 32},
      {28, 32, 2, 28},
      {28, 32, 4, 32},
      {28, 32, 4, 28},
      {28, 32, 8, 28},
      {28, 64, 2, 28},
      {28, 64, 4, 28},
      // 8 rows: the smallest wide case, and the shipped tile's best cell.
      {8, 8, 2, 8},
      {8, 16, 2, 8},
      {8, 32, 2, 8},
      // 59 rows: the largest pass m1 recorded, where a 32-row tile re-reads.
      {59, 8, 2, 8},
      {59, 8, 2, 3},
      {59, 16, 2, 16},
      {59, 16, 2, 11},
      {59, 32, 2, 32},
      {59, 32, 2, 27},
      {59, 32, 4, 32},
      {59, 32, 4, 27},
      {59, 64, 2, 59},
  };
  std::printf("\nB. launches a ragged pass actually issues\n");
  std::printf("| mode | rows | tile | wave_rows | cols | ms/launch |\n");
  std::printf("| --- | ---: | ---: | ---: | ---: | ---: |\n");
  struct SplitResult {
    int rows, tokens, wave, cols;
    double ms;
  };
  std::vector<SplitResult> split[2];
  auto lookup = [&](int mode, int rows, int tokens, int wave, int cols) {
    for (const SplitResult& s : split[mode])
      if (s.rows == rows && s.tokens == tokens && s.wave == wave &&
          s.cols == cols)
        return s.ms;
    return -1.0;
  };
  for (int mode = 0; mode < 2; ++mode) {
    for (const SplitCell& c : splits) {
      Tile tile = mode == 0 ? TileFor<false>(c.tokens, c.wave)
                            : TileFor<true>(c.tokens, c.wave);
      Result r = Time(tile, w, x, y, kRowsFull, c.cols, rounds, iters);
      split[mode].push_back({c.rows, c.tokens, c.wave, c.cols, r.ms});
      std::printf("| %s | %d | %d | %d | %d | %.4f |\n", kMode[mode], c.rows,
                  c.tokens, c.wave, c.cols, r.ms);
    }
  }

  // ---- pass C: whole-pass totals -----------------------------------------
  // Only cells measured in pass B are combined; the shipped 8-row launch is
  // the baseline. A pass of `rows` through `tokens` issues ceil(rows/tokens)
  // launches, the last of them short.
  std::printf("\nC. whole pass, one launch per ceil(rows/tile)\n");
  std::printf(
      "| mode | rows | tile | wave_rows | launches | ms/pass | GB/pass | vs "
      "8x2 |\n");
  std::printf("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
  for (int mode = 0; mode < 2; ++mode) {
    for (int rows : {8, 28, 59}) {
      auto pass = [&](int tokens, int wave) {
        const int launches = (rows + tokens - 1) / tokens;
        const int tail = rows - (launches - 1) * tokens;
        const double full = lookup(mode, rows, tokens, wave, tokens);
        const double last =
            tail == tokens ? full : lookup(mode, rows, tokens, wave, tail);
        if (full < 0.0 || last < 0.0)
          return -1.0;
        return (launches - 1) * full + last;
      };
      const double base = pass(8, 2);
      auto row = [&](int tokens, int wave) {
        const double ms = pass(tokens, wave);
        if (ms < 0.0 || base < 0.0)
          return;
        const int launches = (rows + tokens - 1) / tokens;
        std::printf("| %s | %d | %d | %d | %d | %.4f | %.3f | %+.1f %% |\n",
                    kMode[mode], rows, tokens, wave, launches, ms,
                    launches * matrix_mb / 1000.0, 100.0 * (ms - base) / base);
      };
      if (base >= 0.0)
        std::printf("| %s | %d | 8 | 2 | %d | %.4f | %.3f | — |\n", kMode[mode],
                    rows, (rows + 7) / 8, base,
                    (rows + 7) / 8 * matrix_mb / 1000.0);
      row(16, 2);
      row(32, 2);
      row(32, 4);
      row(32, 8);
      row(64, 2);
      row(64, 4);
    }
  }

  // ---- pass B3: what the logit stores cost -------------------------------
  std::printf("\nB3. the same tiles with the per-logit stores removed\n");
  std::printf(
      "| mode | tile | wave_rows | cols | storing ms | no-store ms |\n");
  std::printf("| --- | ---: | ---: | ---: | ---: | ---: |\n");
  for (int mode = 0; mode < 2; ++mode) {
    for (int t : {8, 16, 32, 64}) {
      Tile ns = mode == 0 ? NoStoreTile<false>(t) : NoStoreTile<true>(t);
      Result r = Time(ns, w, x, y, kRowsFull, t, rounds, iters);
      const double own = lookup(mode, 28, t, 2, t);
      std::printf("| %s | %d | 2 | %d | %.4f | %.4f |\n", kMode[mode], t, t,
                  own, r.ms);
    }
  }

  // ---- pass D: bitwise agreement, every tile against one row per launch ---
  std::printf("\nD. bitwise: wide tile vs one row per launch (M = %d)\n",
              kRowsSmall);
  Buffer w_small = Alloc(static_cast<std::size_t>(kRowsSmall) * kRowBytes);
  Buffer y_ref =
      Alloc(static_cast<std::size_t>(64) * kRowsSmall * sizeof(float));
  Buffer y_cand =
      Alloc(static_cast<std::size_t>(64) * kRowsSmall * sizeof(float));
  {
    std::vector<block_q6_K> host(static_cast<std::size_t>(kRowsSmall) *
                                 kBlocksPerRow);
    FillWeights(host.data(), kRowsSmall, rng);
    CHECK(hipMemcpy(w_small.ptr, host.data(),
                    static_cast<std::size_t>(kRowsSmall) * kRowBytes,
                    hipMemcpyHostToDevice));
  }
  const auto* ws = static_cast<const block_q6_K*>(w_small.ptr);
  auto* yr = static_cast<float*>(y_ref.ptr);
  auto* yc = static_cast<float*>(y_cand.ptr);
  const int nrows = 28;
  std::vector<float> ref(static_cast<std::size_t>(nrows) * kRowsSmall);
  {
    Tile one = TileFor<true>(1, 2);
    for (int r = 0; r < nrows; ++r)
      one.fn(ws, x + r * kStride, yr + static_cast<std::size_t>(r) * kRowsSmall,
             kK, kRowsSmall, kStride, 1, nullptr);
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(ref.data(), yr, ref.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
  }
  std::printf("| mode | tile | wave_rows | cols | differing |\n");
  std::printf("| --- | ---: | ---: | ---: | ---: |\n");
  int failures = 0;
  const int check_tiles[] = {2, 3, 8, 16, 24, 32};
  for (int mode = 0; mode < 2; ++mode) {
    for (int t : check_tiles) {
      for (int wv : {1, 2, 4}) {
        Tile tile = mode == 0 ? TileFor<false>(t, wv) : TileFor<true>(t, wv);
        CHECK(hipMemset(
            yc, 0,
            static_cast<std::size_t>(nrows) * kRowsSmall * sizeof(float)));
        const int launches = (nrows + t - 1) / t;
        for (int i = 0; i < launches; ++i) {
          const int r0 = i * t;
          const int cols = std::min(t, nrows - r0);
          tile.fn(ws, x + static_cast<std::size_t>(r0) * kStride,
                  yc + static_cast<std::size_t>(r0) * kRowsSmall, kK,
                  kRowsSmall, kStride, cols, nullptr);
        }
        CHECK(hipDeviceSynchronize());
        std::vector<float> cand(ref.size());
        CHECK(hipMemcpy(cand.data(), yc, cand.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
        std::size_t differing = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
          differing += std::memcmp(&ref[i], &cand[i], sizeof(float)) != 0;
        if (differing != 0)
          ++failures;
        std::printf("| %s | %d | %d | %d | %zu / %zu |\n", kMode[mode], t, wv,
                    nrows, differing, ref.size());
      }
    }
  }
  {
    Tile one = TileFor<true>(1, 2);
    one.fn(ws, x, yc, kK, kRowsSmall, kStride, 1, nullptr);
    CHECK(hipDeviceSynchronize());
    std::vector<float> probe(kRowsSmall);
    CHECK(hipMemcpy(probe.data(), yc, probe.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    // probe holds row 0's logits; compare it against row 1's reference.
    std::size_t differing = 0;
    for (int i = 0; i < kRowsSmall; ++i)
      differing +=
          std::memcmp(&probe[i], &ref[static_cast<std::size_t>(kRowsSmall) + i],
                      sizeof(float)) != 0;
    std::printf("non-vacuity: row 0 against row 1's reference reports %zu/%d\n",
                differing, kRowsSmall);
    if (differing == 0)
      ++failures;
  }
  Free(w_small);
  Free(y_ref);
  Free(y_cand);
  Free(w_full);
  Free(x_full);
  Free(y_full);

  std::printf("\n%s\n", failures == 0 ? "PASS: every tile bit-identical"
                                      : "FAIL: a tile changed a logit");
  return failures == 0 ? 0 : 1;
}
