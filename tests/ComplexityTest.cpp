// Growth of building and differentiating n-ary nodes (#611), measured in heap
// allocations rather than time so the result does not depend on the machine.
// Doubling n doubles the work of a linear algorithm and quadruples that of a
// quadratic one; each test allows a factor of 2.6.
#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>

#include <atomic>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};
} // namespace

// GCC inlines the replaced operator new into callers and then reports the
// matching std::free as a mismatch; malloc and free do pair up here.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

// Every unaligned form is replaced, so each allocation is counted and freed
// by the matching function (a sanitizer would otherwise own some of them).
namespace {
void *counted_allocation(std::size_t size) noexcept {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  return std::malloc(size ? size : 1);
}
void *counted_allocation_or_throw(std::size_t size) {
  if (void *p = counted_allocation(size))
    return p;
  throw std::bad_alloc{};
}
} // namespace

void *operator new(std::size_t size) {
  return counted_allocation_or_throw(size);
}
void *operator new[](std::size_t size) {
  return counted_allocation_or_throw(size);
}
void *operator new(std::size_t size, std::nothrow_t const &) noexcept {
  return counted_allocation(size);
}
void *operator new[](std::size_t size, std::nothrow_t const &) noexcept {
  return counted_allocation(size);
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
void operator delete(void *p, std::nothrow_t const &) noexcept { std::free(p); }
void operator delete[](void *p, std::nothrow_t const &) noexcept {
  std::free(p);
}

namespace numsim::cas {
namespace {
using holder = expression_holder<scalar_expression>;
constexpr double linear_growth{2.6};

std::vector<holder> symbols(std::size_t n) {
  std::vector<holder> v;
  for (std::size_t i = 0; i < n; ++i)
    v.push_back(make_expression<scalar>("c" + std::to_string(i)));
  return v;
}

template <typename Run> std::size_t allocations(Run run) {
  auto const before = g_allocations.load();
  run();
  return g_allocations.load() - before;
}

// Allocations of run(n) over those of run(n / 2), each on fresh symbols.
template <typename Run> double growth(std::size_t n, Run run) {
  auto const small = symbols(n / 2);
  auto const large = symbols(n);
  auto const a = allocations([&] { run(small); });
  auto const b = allocations([&] { run(large); });
  return static_cast<double>(b) / static_cast<double>(a);
}
} // namespace

TEST(Complexity, SumAppendIsLinear) {
  auto const ratio = growth(400, [](std::vector<holder> const &v) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      s += v[i];
    ASSERT_EQ(s.get<scalar_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, ProductAppendIsLinear) {
  auto const ratio = growth(400, [](std::vector<holder> const &v) {
    auto p = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      p *= v[i];
    ASSERT_EQ(p.get<scalar_mul>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

// One factor depends on the variable: the derivative is one product of n - 1
// factors, built once. Only diff is counted.
TEST(Complexity, DerivativeOfAProductIsLinear) {
  auto const cost = [](std::size_t n) {
    auto const v = symbols(n);
    holder p = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      p *= v[i];
    holder d;
    auto const count = allocations([&] { d = diff(p, v[0]); });
    EXPECT_EQ(d.get<scalar_mul>().size(), n - 1);
    return static_cast<double>(count);
  };
  EXPECT_LT(cost(400) / cost(200), linear_growth);
}
} // namespace numsim::cas

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
