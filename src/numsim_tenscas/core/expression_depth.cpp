#include <numsim_tenscas/core/expression_depth.h>
#include <numsim_tenscas/core/tenscas_error.h>

#include <atomic>
#include <cstdint>
#include <limits>

namespace numsim::tenscas {

namespace {
// Relaxed: the limit guards no other data, and a node reads it once per
// operand.
std::atomic<std::size_t> g_max_expression_depth{default_max_expression_depth};
} // namespace

std::size_t max_expression_depth() noexcept {
  return g_max_expression_depth.load(std::memory_order_relaxed);
}

void set_max_expression_depth(std::size_t depth) {
  // A node stores its depth in 32 bits and computes depth + 1.
  constexpr std::size_t largest = std::numeric_limits<std::uint32_t>::max() - 1;
  if (depth == 0 || depth > largest)
    throw invalid_expression_error(
        "set_max_expression_depth: the depth must be in [1, 2^32 - 2]");
  g_max_expression_depth.store(depth, std::memory_order_relaxed);
}

std::string detail::depth_limit_message(std::size_t limit) {
  return "expression nesting too deep: more than " + std::to_string(limit) +
         " levels; raise the limit with numsim::tenscas::"
         "set_max_expression_depth(), with enough thread stack for it";
}

void detail::throw_depth_limit_error() {
  throw depth_limit_error(depth_limit_message(max_expression_depth()));
}

} // namespace numsim::tenscas
