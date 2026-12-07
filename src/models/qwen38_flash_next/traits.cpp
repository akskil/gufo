#include "src/models/qwen38_flash_next/traits.hpp"

#include <string_view>

namespace gufo::models::qwen38_flash_next {
namespace {

// gfx1151, pinned Flash-Next Q4 target/Q8 MTP, 2026-09-20. Milliseconds per
// cohort, including catch-up, recursive proposals and target verification.
// Rows are widths 1..8 (width 1 is headless MTP catch-up plus ordinary decode).
// Reproduce with qwen38_flash_next_gpu_probe --cost-audit 0. Allocation and C1
// graph capture are warmed outside the measurement; each row is the median
// of three complete cycles. Use --depth N to audit one depth. See benchmarks.
// C1/d0 was remeasured with invariant MTP cache projections for issue #300.
//
// The C1 sampled-prefix head, same weights, 2026-10-23: fixed token histories
// at depths 0/4096/32768, median of three warmed complete cycles on ROCm
// 7.2.3; matched ROCm 10.1 cycles agree within 2%. Full-head and concurrent
// costs remain separate: pricing the smaller head as a full projection
// unnecessarily shortens profitable draft chains. See the model's ROCM.md.
// Full target-row transfers also retain the original curve in the engine.
constexpr qwen4exp::MtpCostTable kMtpCosts{
    .cycle =
        {
            {
                // Context 0
                {38.5F, 47.3F, 56.1F, 65.7F, 74.1F, 82.2F, 89.7F, 96.8F},  // C1
                {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F,
                 145.8F},  // C2
                {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F,
                 234.3F},  // C4
                {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F,
                 325.8F},  // C6
                {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F,
                 411.1F},  // C8
            },
            {
                // Context 4096
                {39.7F, 49.3F, 59.8F, 69.7F, 79.1F, 89.1F, 98.6F, 108.8F},
                {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},
                {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},
                {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},
                {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},
            },
            {
                // Context 32768
                {42.5F, 51.9F, 61.5F, 71.1F, 82.5F, 92.5F, 103.6F, 112.6F},
                {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},
                {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},
                {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},
                {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F,
                 490.9F},
            },
        },
    .sampled_subset =
        {
            {34.4F, 42.3F, 47.1F, 53.1F, 59.3F, 64.5F, 72.0F, 78.9F},
            {35.1F, 42.9F, 48.7F, 54.8F, 60.8F, 66.5F, 74.3F, 81.5F},
            {35.2F, 42.9F, 48.9F, 55.1F, 60.9F, 66.5F, 74.4F, 81.5F},
        },
};

// With a looped-core adapter of 2 passes over a 16-layer core (the
// published Flash-Next adapter, core 16..32), gfx1151, 2026-12-07: the stock
// cycle above plus the looped target's extra cost, measured as target passes
// only (qwen38_flash_next_gpu_probe --cost-audit 1,4,8 --verify-cost, stock
// and --loop-adapter on the same build and prompts, depths 4096 and 32768,
// two rounds, each (depth, concurrency) delta fitted by a line in width).
// The draft block is not looped. Depth 0 uses the 4096 delta, C2 and C6
// interpolate by concurrency, depth 32768 above C1 adds C times the C1
// depth increase, and the sampled-prefix rows add the C1 delta. Generator:
// gufo-loop-adapter scripts/bench/looped_cost_table.py. Re-measured the same
// day after the tiled loop combine kernels (an extra verified row now costs
// about 1.35x stock, was up to 2.1x); version v2.
constexpr qwen4exp::MtpCostTable kLoopedT2MtpCosts{
    .cycle =
        {
            {
                // Context 0
                {53.6F, 64.2F, 74.8F, 86.1F, 96.3F, 106.2F, 115.4F, 124.3F},  // C1
                {63.5F, 79.9F, 97.2F, 116.5F, 137.9F, 153.0F, 170.5F, 183.3F},  // C2
                {79.6F, 107.7F, 140.8F, 168.6F, 204.2F, 230.8F, 265.9F, 291.7F},  // C4
                {89.7F, 134.3F, 178.2F, 221.8F, 266.3F, 317.2F, 365.1F, 405.5F},  // C6
                {99.2F, 154.1F, 211.2F, 271.1F, 331.8F, 389.9F, 454.4F, 513.1F},  // C8
            },
            {
                // Context 4096
                {54.8F, 66.2F, 78.5F, 90.1F, 101.3F, 113.1F, 124.3F, 136.3F},  // C1
                {66.5F, 84.6F, 103.7F, 123.1F, 145.5F, 162.7F, 179.9F, 194.7F},  // C2
                {84.3F, 114.8F, 150.8F, 179.6F, 215.3F, 245.2F, 280.8F, 312.8F},  // C4
                {96.4F, 145.0F, 194.5F, 239.4F, 288.2F, 341.9F, 391.5F, 437.8F},  // C6
                {108.4F, 166.5F, 233.5F, 294.0F, 363.1F, 421.5F, 492.4F, 558.0F},  // C8
            },
            {
                // Context 32768
                {58.0F, 68.9F, 80.1F, 91.3F, 104.3F, 115.9F, 128.5F, 139.1F},  // C1
                {73.0F, 89.5F, 106.2F, 125.1F, 148.5F, 165.8F, 184.4F, 199.2F},  // C2
                {96.9F, 124.5F, 157.8F, 186.3F, 225.8F, 257.1F, 293.0F, 319.9F},  // C4
                {115.1F, 159.0F, 204.6F, 251.1F, 301.5F, 357.5F, 405.6F, 444.4F},  // C6
                {133.1F, 185.6F, 245.1F, 309.4F, 385.5F, 449.8F, 515.8F, 584.9F},  // C8
            },
        },
    .sampled_subset =
        {
            {49.5F, 59.2F, 65.8F, 73.5F, 81.5F, 88.5F, 97.7F, 106.4F},
            {50.2F, 59.8F, 67.4F, 75.2F, 83.0F, 90.5F, 100.0F, 109.0F},
            {50.7F, 59.9F, 67.5F, 75.3F, 82.7F, 89.9F, 99.3F, 108.0F},
        },
};

class FlashNextTraits final : public qwen4exp::ModelTraits {
public:
  [[nodiscard]] const qwen4exp::Geometry& geometry() const noexcept override {
    return qwen4exp::kFlashNextGeometry;
  }
  [[nodiscard]] std::string_view display_name() const noexcept override {
    return "Qwen3.8-Flash-Next";
  }
  [[nodiscard]] std::string_view state_abi() const noexcept override {
    return "qwen38-flash-next-rocm-session-v1";
  }
  [[nodiscard]] qwen4exp::ContinuationTags continuation_tags()
      const noexcept override {
    return {.model_kind = "qwen38-flash-next",
            .chat_template = "qwen38-reasoning-compiled-v3"};
  }
  [[nodiscard]] tokenization::QwenChatDialect chat_dialect()
      const noexcept override {
    return tokenization::QwenChatDialect::kQwen38;
  }
  [[nodiscard]] const qwen4exp::MtpCostTable& mtp_costs()
      const noexcept override {
    return kMtpCosts;
  }
  [[nodiscard]] LoopedMtpCosts looped_mtp_costs(
      std::uint32_t passes, std::uint32_t core_layers) const noexcept override {
    if (passes == 2 && core_layers == 16)
      return {&kLoopedT2MtpCosts, "looped-t2-measured-v2"};
    return {};
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const FlashNextTraits traits;
  return traits;
}

}  // namespace gufo::models::qwen38_flash_next
