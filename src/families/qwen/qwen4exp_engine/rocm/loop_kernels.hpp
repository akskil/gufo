#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_KERNELS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

// FP32 kernels of a looped-core adapter on rows of a wide residual of
// `streams` streams (n = streams * width floats per row): per-stream RMS,
// low-rank projections over optionally grouped-RMS-normalized inputs, the
// rank-r delta add y += B (A x), and the workspace-entry and cross-pass-mixer
// combines. Formulas and operation order follow the scalar operators in
// src/runtime/loop (gated_workspace.cpp, low_rank_delta.cpp; the
// delta_rms_match variant is not implemented here). Every output element of
// a row is computed the same way whatever the row count, so a prompt gives
// the same values at any chunk width.
namespace gufo::models::qwen4exp::rocm {

/// inv[t][s] = 1 / sqrt(mean(x_s^2) + eps) and, when `rms` is set,
/// rms[t][s] = sqrt(mean(x_s^2) + eps) over the `streams` equal groups of
/// each of `rows` rows of `n` floats, `ld` apart.
void LoopStreamRms(const float* x, std::uint32_t ld, std::uint32_t rows,
                   std::uint32_t n, std::uint32_t streams, float eps,
                   float* inv, float* rms, hipStream_t stream);

/// One input of LoopDown: `rows` rows of `cols` floats, `ld` apart. With
/// `inv` ([rows][streams], LoopStreamRms) and `weight` ([cols]), value j of
/// row t enters as (x[t][j] * inv[t][j / (cols / streams)]) * weight[j], the
/// grouped RMSNorm of the loop operators.
struct LoopDownInput {
  const float* x{nullptr};
  std::uint32_t ld{0};
  std::uint32_t cols{0};
  const float* inv{nullptr};
  const float* weight{nullptr};
  std::uint32_t streams{1};
};

/// low[t][r] = sum_j a[r][j] in[t][j] for r < rank, where the inputs'
/// columns are concatenated in order and `a` is row-major
/// [rank][sum of cols]. `count` is 1 or 2.
void LoopDown(const LoopDownInput* inputs, std::uint32_t count, const float* a,
              std::uint32_t rank, float* low, std::uint32_t rows,
              hipStream_t stream);

/// y[t][o] += sum_r b[o][r] low[t][r] for o < out (`b` row-major
/// [out][rank], `low` [rows][rank], y rows `ldy` apart).
void LoopUpAdd(const float* b, const float* low, std::uint32_t rank, float* y,
               std::uint32_t ldy, std::uint32_t out, std::uint32_t rows,
               hipStream_t stream);

/// Workspace entry, `rows` rows of n = streams * width floats (all rows `ld`
/// apart): out = (anchor + gs (s_hat - anchor)) + gm delta with
/// s_hat = ((m_prev * inv_m) * norm_s) * rms_a per stream and
/// delta = b low (`b` [n][rank], `low` [rows][rank] = entry_a [ns ; na]).
void LoopEntryCombine(const float* anchor, const float* m_prev,
                      const float* inv_m, const float* rms_a,
                      const float* norm_s, const float* b, const float* low,
                      std::uint32_t rank, const float* gs, const float* gm,
                      float* out, std::uint32_t ld, std::uint32_t rows,
                      std::uint32_t n, std::uint32_t streams,
                      hipStream_t stream);

/// Cross-pass mixer in place: x = (x + dk x) + g delta with delta = b low
/// (`b` [n][rank], `low` [rows][rank] = mix_a norm(m_prev)).
void LoopMixerCombine(float* x, std::uint32_t ld, const float* b,
                      const float* low, std::uint32_t rank, const float* g,
                      const float* dk, std::uint32_t rows, std::uint32_t n,
                      hipStream_t stream);

/// The two combines above computed one element per thread, each thread
/// reading its row of `b` for every row (the first form). The launchers
/// above stage `b` through shared memory and must equal these bit for bit;
/// loop_ops_test holds them to it.
void LoopEntryCombineRows(const float* anchor, const float* m_prev,
                          const float* inv_m, const float* rms_a,
                          const float* norm_s, const float* b, const float* low,
                          std::uint32_t rank, const float* gs, const float* gm,
                          float* out, std::uint32_t ld, std::uint32_t rows,
                          std::uint32_t n, std::uint32_t streams,
                          hipStream_t stream);
void LoopMixerCombineRows(float* x, std::uint32_t ld, const float* b,
                          const float* low, std::uint32_t rank, const float* g,
                          const float* dk, std::uint32_t rows, std::uint32_t n,
                          hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_KERNELS_HPP_
