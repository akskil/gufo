#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_REFERENCE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_REFERENCE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/loop_adapter.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen4exp {

/// Single-token, float32, scalar reference of the qwen4exp graph.
/// It exists to pin the semantics of every operator the GPU runtime must
/// reproduce: hyper-connection mixing, PLE injection, Gated DeltaNet, gated
/// GQA with QSA block selection, softmax top-k MoE with the shared expert,
/// and the MTP draft block. Speed is irrelevant here.
class ReferenceModel {
public:
  /// Float32 formulas versus an independent emulation of decode storage:
  /// Q8 activation blocks, F16 KV/pooled keys and F16 uploaded router weights.
  enum class Storage { kFloat32, kDecode };
  /// `loop` (optional, must outlive the model) runs the looped core with its
  /// own state per extra pass; nullptr is the stock graph. The adapter's
  /// operators and LoRA deltas stay FP32 under Storage::kDecode.
  ReferenceModel(const ModelWeights& weights, NgramTable* ngram,
                 std::uint32_t max_context, Storage storage = Storage::kFloat32,
                 const LoopAdapter* loop = nullptr);

  /// Runs one token at the next position; `logits` (vocab floats) receives
  /// the output distribution when non-empty. `hc_out` (hc_dim floats) receives
  /// the final wide residual, the MTP block's hidden input. With a loop
  /// adapter the walk follows loop::LoopVisits(); `hc_out` is the coda's
  /// output.
  [[nodiscard]] bool Step(std::int32_t token, std::span<float> logits,
                          std::span<float> hc_out = {},
                          std::string* error_msg = nullptr);

  /// Independent scalar predictor. An empty hidden input uses the previous
  /// predictor residual; otherwise use the supplied pre-head trunk stream.
  /// The shifted token always uses the text embedding table, including
  /// image-pad IDs. Visual information is carried by hidden and mRoPE.
  /// `stage_inputs` optionally supplies observed fusion/attention outputs as
  /// inputs to the following stages, isolating arithmetic from accumulated
  /// quantization drift. Attention caches remain independently computed.
  [[nodiscard]] bool MtpStep(const MtpWeights& mtp, std::int32_t token,
                             std::span<const float> hidden,
                             std::span<float> logits, MtpTrace* trace = nullptr,
                             const qwen::vision::RopeLayout* rope = nullptr,
                             std::string* error_msg = nullptr,
                             const MtpTrace* stage_inputs = nullptr);

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  /// Clears every state slot (all passes) and the MTP state.
  void Reset();

  /// Whether the following tokens lie inside a thinking span; LoopCD-Hidden
  /// only changes those. Default true.
  void SetLoopThinking(bool thinking) noexcept { loop_thinking_ = thinking; }
  /// The walk's slot mapping (stock when no adapter is loaded).
  [[nodiscard]] const loop::LoopShape& Shape() const noexcept { return shape_; }
  /// A copy of state slot `slot`, for tests: conv history then recurrent
  /// state of a linear-attention slot, keys then values of an attention slot.
  [[nodiscard]] std::vector<float> SlotState(std::uint32_t slot) const;

private:
  void MatVec(const TensorRef& weight, std::uint64_t expert,
              std::span<const float> x, std::span<float> out,
              bool narrow_weights = false);
  struct LinearState {
    std::vector<float> conv;   ///< [kernel-1][channels], oldest first
    std::vector<float> state;  ///< [v_heads][head_dim(v)][head_dim(k)]
  };
  struct AttentionState {
    std::vector<float> k;        ///< [pos][kv_heads][head_dim], rotated
    std::vector<float> v;        ///< [pos][kv_heads][head_dim]
    std::vector<float> index_k;  ///< [pos][indexer_dim], raw
    std::vector<float> block_k;  ///< [block][indexer_dim], pooled+norm+rope
    std::uint32_t blocks{0};
  };

  void HcMix(const HcMixer& m, std::span<const float> res,
             std::span<float> mixed, std::span<float> inject);
  void HcCombine(std::span<float> res, std::span<const float> block_out,
                 std::span<const float> inject);
  bool Ple(const LayerWeights& l, std::int32_t token, std::span<float> res,
           std::string* error_msg);
  /// `lora` (nullable) adds an adapter visit's deltas to the projections.
  void LinearAttention(const LayerWeights& l, LinearState& s,
                       std::span<const float> x, std::span<float> out,
                       const LoopLayerLoras* lora = nullptr);
  void Attention(const LayerWeights& l, AttentionState& s,
                 std::span<const float> x, std::uint32_t pos,
                 std::span<float> out,
                 const qwen::vision::RopeLayout* rope = nullptr,
                 const LoopLayerLoras* lora = nullptr);
  void Moe(const LayerWeights& l, std::span<const float> x,
           std::span<float> out, const LoopLayerLoras* lora = nullptr);
  /// One trunk layer on state slot `slot`; false when PLE fails.
  bool Layer(std::uint32_t il, std::uint32_t slot, std::int32_t token,
             const LoopLayerLoras* lora, std::span<float> res,
             std::string* error_msg);

  const ModelWeights& w_;
  const Config& c_;
  YarnRope yarn_;  ///< From c_.rope_scaling.
  Storage storage_;
  NgramTable* ngram_;
  std::uint32_t max_context_;
  const LoopAdapter* loop_;
  loop::LoopShape shape_;
  std::vector<loop::LoopVisit> visits_;
  bool loop_thinking_{true};
  std::uint32_t position_{0};
  std::vector<LinearState> linear_;        ///< by slot
  std::vector<AttentionState> attention_;  ///< by slot
  AttentionState mtp_attention_;
  std::vector<float> mtp_hidden_;
  std::uint32_t mtp_position_{0};
  NgramHistory ngram_history_;
  std::vector<float> ple_conv_history_;  ///< [PleConvHistory()][hc_dim]
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_REFERENCE_HPP_
