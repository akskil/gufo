#include "src/families/qwen/qwen4exp_engine/rocm/loop_kernels.hpp"

#include <cstddef>

// Looped-core adapter kernels (loop_kernels.hpp). Sums run in float in a
// fixed order per output element: thread i of a block takes elements
// i, i + kLoopThreads, ... and the partial sums are added in thread order.

namespace gufo::models::qwen4exp::rocm {

namespace {

constexpr int kLoopThreads = 256;
constexpr int kDownRows = 4;   ///< rows per LoopDown block
constexpr int kDownRanks = 8;  ///< ranks per LoopDown block

struct DownArgs {
  LoopDownInput in[2];
  std::uint32_t count;
  const float* a;
  std::uint32_t k;  ///< columns of `a`: the inputs' columns together
  std::uint32_t rank;
  float* low;
  std::uint32_t rows;
};

/// Sum of one value per thread, added in thread order (deterministic);
/// every thread receives it.
__device__ float OrderedBlockSum(float v, float* shared) {
  __syncthreads();
  shared[threadIdx.x] = v;
  __syncthreads();
  for (int width = kLoopThreads / 2; width > 0; width >>= 1) {
    if (static_cast<int>(threadIdx.x) < width)
      shared[threadIdx.x] += shared[threadIdx.x + width];
    __syncthreads();
  }
  return shared[0];
}

__global__ void LoopStreamRmsKernel(const float* x, std::uint32_t ld,
                                    std::uint32_t width, float eps,
                                    std::uint32_t streams, float* inv,
                                    float* rms) {
  __shared__ float shared[kLoopThreads];
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t s = blockIdx.x;
  const float* row = x + static_cast<std::size_t>(t) * ld +
                     static_cast<std::size_t>(s) * width;
  float sum = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < width; i += kLoopThreads)
    sum += row[i] * row[i];
  const float total = OrderedBlockSum(sum, shared);
  if (threadIdx.x == 0) {
    const float ms = total / static_cast<float>(width);
    const float root = sqrtf(ms + eps);
    inv[static_cast<std::size_t>(t) * streams + s] = 1.0f / root;
    if (rms != nullptr)
      rms[static_cast<std::size_t>(t) * streams + s] = root;
  }
}

__global__ void LoopDownKernel(DownArgs p) {
  __shared__ float partial[kLoopThreads * kDownRows * kDownRanks];
  const std::uint32_t r0 = blockIdx.x * kDownRanks;
  const std::uint32_t t0 = blockIdx.y * kDownRows;
  float acc[kDownRows][kDownRanks] = {};
  std::uint32_t offset = 0;
  for (std::uint32_t seg = 0; seg < p.count; ++seg) {
    const LoopDownInput in = p.in[seg];
    const std::uint32_t width = in.cols / in.streams;
    for (std::uint32_t j = threadIdx.x; j < in.cols; j += kLoopThreads) {
      float xv[kDownRows];
#pragma unroll
      for (int tr = 0; tr < kDownRows; ++tr) {
        const std::uint32_t t = t0 + tr;
        float v = 0.0f;
        if (t < p.rows) {
          v = in.x[static_cast<std::size_t>(t) * in.ld + j];
          if (in.inv != nullptr)
            v = (v *
                 in.inv[static_cast<std::size_t>(t) * in.streams + j / width]) *
                in.weight[j];
        }
        xv[tr] = v;
      }
#pragma unroll
      for (int rk = 0; rk < kDownRanks; ++rk) {
        const std::uint32_t r = r0 + rk;
        const float av =
            r < p.rank ? p.a[static_cast<std::size_t>(r) * p.k + offset + j]
                       : 0.0f;
#pragma unroll
        for (int tr = 0; tr < kDownRows; ++tr)
          acc[tr][rk] += av * xv[tr];
      }
    }
    offset += in.cols;
  }
  constexpr int kOut = kDownRows * kDownRanks;
#pragma unroll
  for (int tr = 0; tr < kDownRows; ++tr)
#pragma unroll
    for (int rk = 0; rk < kDownRanks; ++rk)
      partial[threadIdx.x * kOut + tr * kDownRanks + rk] = acc[tr][rk];
  __syncthreads();
  if (threadIdx.x < kOut) {
    const int tr = static_cast<int>(threadIdx.x) / kDownRanks;
    const int rk = static_cast<int>(threadIdx.x) % kDownRanks;
    const std::uint32_t t = t0 + tr;
    const std::uint32_t r = r0 + rk;
    float sum = 0.0f;
    for (int i = 0; i < kLoopThreads; ++i)
      sum += partial[i * kOut + threadIdx.x];
    if (t < p.rows && r < p.rank)
      p.low[static_cast<std::size_t>(t) * p.rank + r] = sum;
  }
}

/// sum_r b[o][r] low[r], in rank order.
__device__ __forceinline__ float RankDot(const float* b_row, const float* low,
                                         std::uint32_t rank) {
  float sum = 0.0f;
  for (std::uint32_t r = 0; r < rank; ++r)
    sum += b_row[r] * low[r];
  return sum;
}

__global__ void LoopUpAddKernel(const float* b, const float* low,
                                std::uint32_t rank, float* y, std::uint32_t ldy,
                                std::uint32_t out) {
  const std::uint32_t o = blockIdx.x * kLoopThreads + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (o >= out)
    return;
  float* dst = y + static_cast<std::size_t>(t) * ldy + o;
  *dst = *dst + RankDot(b + static_cast<std::size_t>(o) * rank,
                        low + static_cast<std::size_t>(t) * rank, rank);
}

__global__ void LoopEntryCombineKernel(const float* anchor, const float* m_prev,
                                       const float* inv_m, const float* rms_a,
                                       const float* norm_s, const float* b,
                                       const float* low, std::uint32_t rank,
                                       const float* gs, const float* gm,
                                       float* out, std::uint32_t ld,
                                       std::uint32_t n, std::uint32_t streams) {
  const std::uint32_t i = blockIdx.x * kLoopThreads + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (i >= n)
    return;
  const std::uint32_t s = i / (n / streams);
  const std::size_t at = static_cast<std::size_t>(t) * ld + i;
  const std::size_t st = static_cast<std::size_t>(t) * streams + s;
  const float ns = (m_prev[at] * inv_m[st]) * norm_s[i];
  const float s_hat = ns * rms_a[st];
  const float delta = RankDot(b + static_cast<std::size_t>(i) * rank,
                              low + static_cast<std::size_t>(t) * rank, rank);
  const float a = anchor[at];
  out[at] = (a + gs[i] * (s_hat - a)) + gm[i] * delta;
}

__global__ void LoopMixerCombineKernel(float* x, std::uint32_t ld,
                                       const float* b, const float* low,
                                       std::uint32_t rank, const float* g,
                                       const float* dk, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * kLoopThreads + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (i >= n)
    return;
  const std::size_t at = static_cast<std::size_t>(t) * ld + i;
  const float delta = RankDot(b + static_cast<std::size_t>(i) * rank,
                              low + static_cast<std::size_t>(t) * rank, rank);
  const float v = x[at];
  x[at] = (v + dk[i] * v) + g[i] * delta;
}

constexpr int kComboOut = kLoopThreads;  ///< outputs per block, one a thread
constexpr int kComboRows = 8;             ///< rows per block
constexpr int kComboRanks = 32;           ///< ranks per shared-memory slice

/// delta[t] = sum_r b[i][r] low[row0 + t][r] for output i (this thread's) and
/// up to kComboRows rows, r ascending with RankDot's arithmetic, so each
/// value equals RankDot's bit for bit. `b` passes through shared memory in
/// coalesced kComboRanks-wide slices and is read once per row tile, not once
/// per row with a rank-wide stride between neighbouring threads.
__device__ void TiledRankDots(const float* b, const float* low,
                              std::uint32_t rank, std::uint32_t n,
                              std::uint32_t i0, std::uint32_t row0,
                              std::uint32_t rows, float (&delta)[kComboRows]) {
  __shared__ float bs[kComboOut][kComboRanks + 1];
  __shared__ float ls[kComboRows][kComboRanks];
  const std::uint32_t tile_rows =
      rows - row0 < kComboRows ? rows - row0 : kComboRows;
#pragma unroll
  for (int t = 0; t < kComboRows; ++t)
    delta[t] = 0.0f;
  for (std::uint32_t r0 = 0; r0 < rank; r0 += kComboRanks) {
    const std::uint32_t span =
        rank - r0 < kComboRanks ? rank - r0 : kComboRanks;
    __syncthreads();
    for (std::uint32_t e = threadIdx.x; e < kComboOut * kComboRanks;
         e += kLoopThreads) {
      const std::uint32_t o = e / kComboRanks;
      const std::uint32_t c = e % kComboRanks;
      bs[o][c] = i0 + o < n && c < span
                     ? b[static_cast<std::size_t>(i0 + o) * rank + r0 + c]
                     : 0.0f;
    }
    for (std::uint32_t e = threadIdx.x; e < kComboRows * kComboRanks;
         e += kLoopThreads) {
      const std::uint32_t t = e / kComboRanks;
      const std::uint32_t c = e % kComboRanks;
      ls[t][c] = t < tile_rows && c < span
                     ? low[static_cast<std::size_t>(row0 + t) * rank + r0 + c]
                     : 0.0f;
    }
    __syncthreads();
    for (std::uint32_t c = 0; c < span; ++c) {
      const float bv = bs[threadIdx.x][c];
#pragma unroll
      for (int t = 0; t < kComboRows; ++t)
        delta[t] += bv * ls[t][c];
    }
  }
}

__global__ void LoopEntryCombineTiledKernel(
    const float* anchor, const float* m_prev, const float* inv_m,
    const float* rms_a, const float* norm_s, const float* b, const float* low,
    std::uint32_t rank, const float* gs, const float* gm, float* out,
    std::uint32_t ld, std::uint32_t rows, std::uint32_t n,
    std::uint32_t streams) {
  const std::uint32_t i0 = blockIdx.x * kComboOut;
  const std::uint32_t row0 = blockIdx.y * kComboRows;
  float delta[kComboRows];
  TiledRankDots(b, low, rank, n, i0, row0, rows, delta);
  const std::uint32_t i = i0 + threadIdx.x;
  if (i >= n)
    return;
  const std::uint32_t s = i / (n / streams);
#pragma unroll
  for (int k = 0; k < kComboRows; ++k) {
    const std::uint32_t t = row0 + k;
    if (t >= rows)
      break;
    const std::size_t at = static_cast<std::size_t>(t) * ld + i;
    const std::size_t st = static_cast<std::size_t>(t) * streams + s;
    const float ns = (m_prev[at] * inv_m[st]) * norm_s[i];
    const float s_hat = ns * rms_a[st];
    const float a = anchor[at];
    out[at] = (a + gs[i] * (s_hat - a)) + gm[i] * delta[k];
  }
}

__global__ void LoopMixerCombineTiledKernel(float* x, std::uint32_t ld,
                                            const float* b, const float* low,
                                            std::uint32_t rank, const float* g,
                                            const float* dk, std::uint32_t rows,
                                            std::uint32_t n) {
  const std::uint32_t i0 = blockIdx.x * kComboOut;
  const std::uint32_t row0 = blockIdx.y * kComboRows;
  float delta[kComboRows];
  TiledRankDots(b, low, rank, n, i0, row0, rows, delta);
  const std::uint32_t i = i0 + threadIdx.x;
  if (i >= n)
    return;
#pragma unroll
  for (int k = 0; k < kComboRows; ++k) {
    const std::uint32_t t = row0 + k;
    if (t >= rows)
      break;
    const std::size_t at = static_cast<std::size_t>(t) * ld + i;
    const float v = x[at];
    x[at] = (v + dk[i] * v) + g[i] * delta[k];
  }
}

std::uint32_t Tiles(std::uint32_t count, std::uint32_t tile) {
  return (count + tile - 1) / tile;
}

}  // namespace

void LoopStreamRms(const float* x, std::uint32_t ld, std::uint32_t rows,
                   std::uint32_t n, std::uint32_t streams, float eps,
                   float* inv, float* rms, hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopStreamRmsKernel, dim3(streams, rows),
                     dim3(kLoopThreads), 0, stream, x, ld, n / streams, eps,
                     streams, inv, rms);
}

void LoopDown(const LoopDownInput* inputs, std::uint32_t count, const float* a,
              std::uint32_t rank, float* low, std::uint32_t rows,
              hipStream_t stream) {
  if (rows == 0 || rank == 0 || count == 0)
    return;
  DownArgs p{};
  p.count = count < 2 ? count : 2;
  p.k = 0;
  for (std::uint32_t i = 0; i < p.count; ++i) {
    p.in[i] = inputs[i];
    if (p.in[i].streams == 0)
      p.in[i].streams = 1;
    p.k += inputs[i].cols;
  }
  p.a = a;
  p.rank = rank;
  p.low = low;
  p.rows = rows;
  hipLaunchKernelGGL(LoopDownKernel,
                     dim3(Tiles(rank, kDownRanks), Tiles(rows, kDownRows)),
                     dim3(kLoopThreads), 0, stream, p);
}

void LoopUpAdd(const float* b, const float* low, std::uint32_t rank, float* y,
               std::uint32_t ldy, std::uint32_t out, std::uint32_t rows,
               hipStream_t stream) {
  if (rows == 0 || out == 0)
    return;
  hipLaunchKernelGGL(LoopUpAddKernel, dim3(Tiles(out, kLoopThreads), rows),
                     dim3(kLoopThreads), 0, stream, b, low, rank, y, ldy, out);
}

void LoopEntryCombine(const float* anchor, const float* m_prev,
                      const float* inv_m, const float* rms_a,
                      const float* norm_s, const float* b, const float* low,
                      std::uint32_t rank, const float* gs, const float* gm,
                      float* out, std::uint32_t ld, std::uint32_t rows,
                      std::uint32_t n, std::uint32_t streams,
                      hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopEntryCombineTiledKernel,
                     dim3(Tiles(n, kComboOut), Tiles(rows, kComboRows)),
                     dim3(kLoopThreads), 0, stream, anchor, m_prev, inv_m,
                     rms_a, norm_s, b, low, rank, gs, gm, out, ld, rows, n,
                     streams);
}

void LoopEntryCombineRows(const float* anchor, const float* m_prev,
                          const float* inv_m, const float* rms_a,
                          const float* norm_s, const float* b, const float* low,
                          std::uint32_t rank, const float* gs, const float* gm,
                          float* out, std::uint32_t ld, std::uint32_t rows,
                          std::uint32_t n, std::uint32_t streams,
                          hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopEntryCombineKernel, dim3(Tiles(n, kLoopThreads), rows),
                     dim3(kLoopThreads), 0, stream, anchor, m_prev, inv_m,
                     rms_a, norm_s, b, low, rank, gs, gm, out, ld, n, streams);
}

void LoopMixerCombine(float* x, std::uint32_t ld, const float* b,
                      const float* low, std::uint32_t rank, const float* g,
                      const float* dk, std::uint32_t rows, std::uint32_t n,
                      hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopMixerCombineTiledKernel,
                     dim3(Tiles(n, kComboOut), Tiles(rows, kComboRows)),
                     dim3(kLoopThreads), 0, stream, x, ld, b, low, rank, g, dk,
                     rows, n);
}

void LoopMixerCombineRows(float* x, std::uint32_t ld, const float* b,
                          const float* low, std::uint32_t rank, const float* g,
                          const float* dk, std::uint32_t rows, std::uint32_t n,
                          hipStream_t stream) {
  if (rows == 0)
    return;
  hipLaunchKernelGGL(LoopMixerCombineKernel, dim3(Tiles(n, kLoopThreads), rows),
                     dim3(kLoopThreads), 0, stream, x, ld, b, low, rank, g, dk,
                     n);
}

}  // namespace gufo::models::qwen4exp::rocm
