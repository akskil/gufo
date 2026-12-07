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
// gufo-loop-adapter scripts/bench/looped_cost_table.py.
constexpr qwen4exp::MtpCostTable kLoopedT2MtpCosts{
    .cycle =
        {
            {
                // Context 0
                {51.1F, 63.7F, 76.3F, 89.7F, 101.9F, 113.8F, 125.1F, 136.0F},  // C1
                {63.0F, 84.1F, 106.2F, 130.3F, 156.5F, 176.3F, 198.7F, 216.2F},  // C2
                {82.9F, 121.3F, 164.7F, 202.8F, 248.7F, 285.6F, 331.0F, 367.1F},  // C4
                {101.7F, 159.8F, 217.1F, 274.2F, 332.1F, 396.5F, 457.8F, 511.8F},  // C6
                {119.9F, 191.4F, 265.1F, 341.7F, 419.0F, 493.8F, 574.9F, 650.2F},  // C8
            },
            {
                // Context 4096
                {52.3F, 65.7F, 80.0F, 93.7F, 106.9F, 120.7F, 134.0F, 148.0F},  // C1
                {66.0F, 88.8F, 112.7F, 136.9F, 164.1F, 186.0F, 208.1F, 227.6F},  // C2
                {87.6F, 128.4F, 174.7F, 213.8F, 259.8F, 300.0F, 345.9F, 388.2F},  // C4
                {108.4F, 170.5F, 233.4F, 291.8F, 354.0F, 421.2F, 484.2F, 544.1F},  // C6
                {129.1F, 203.8F, 287.4F, 364.6F, 450.3F, 525.4F, 612.9F, 695.1F},  // C8
            },
            {
                // Context 32768
                {54.8F, 67.9F, 81.3F, 94.6F, 109.7F, 123.4F, 138.2F, 150.9F},  // C1
                {71.2F, 92.7F, 114.4F, 138.3F, 166.7F, 188.9F, 212.5F, 232.3F},  // C2
                {97.7F, 136.1F, 180.1F, 219.3F, 269.5F, 311.5F, 358.1F, 395.7F},  // C4
                {123.5F, 181.4F, 241.1F, 301.6F, 366.1F, 436.2F, 498.3F, 551.2F},  // C6
                {148.9F, 218.9F, 295.7F, 377.5F, 471.0F, 552.8F, 636.2F, 722.7F},  // C8
            },
        },
    .sampled_subset =
        {
            {47.0F, 58.7F, 67.3F, 77.1F, 87.1F, 96.1F, 107.4F, 118.1F},
            {47.7F, 59.3F, 68.9F, 78.8F, 88.6F, 98.1F, 109.7F, 120.7F},
            {47.5F, 58.9F, 68.7F, 78.6F, 88.1F, 97.4F, 109.0F, 119.8F},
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
      return {&kLoopedT2MtpCosts, "looped-t2-measured-v1"};
    return {};
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const FlashNextTraits traits;
  return traits;
}

}  // namespace gufo::models::qwen38_flash_next
