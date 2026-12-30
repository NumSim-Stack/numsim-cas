#include <atomic>
#include <numsim_tenscas/core/assumptions.h>

namespace numsim::tenscas::detail {
namespace {
std::atomic<std::uint64_t> assumption_epoch{1};
} // namespace

std::uint64_t current_assumption_epoch() noexcept {
  return assumption_epoch.load(std::memory_order_acquire);
}

void advance_assumption_epoch() noexcept {
  assumption_epoch.fetch_add(1, std::memory_order_release);
}
} // namespace numsim::tenscas::detail
