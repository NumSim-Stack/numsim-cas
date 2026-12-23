// Cost of building and differentiating n-ary nodes (#611): appending n
// symbols to a sum or a product, and the derivative of a product of n symbols
// with respect to one of them. Prints the median time, its coefficient of
// variation and the heap allocations of one run.
//
//   nary_append [repeats] [n...]      default: 7 repeats, n = 10 100 1000
#include <numsim_cas/numsim_cas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};
// Keeps each result alive to the end of its run.
volatile bool g_sink{false};
} // namespace

void *operator new(std::size_t size) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void *p = std::malloc(size ? size : 1))
    return p;
  throw std::bad_alloc{};
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace numsim::cas;
using holder = expression_holder<scalar_expression>;

std::vector<holder> symbols(std::size_t n) {
  std::vector<holder> v;
  v.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    v.push_back(make_expression<scalar>("v" + std::to_string(i)));
  return v;
}

holder sum_append(std::vector<holder> const &v) {
  auto s = v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    s += v[i];
  return s;
}

holder product_append(std::vector<holder> const &v) {
  auto p = v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    p *= v[i];
  return p;
}

struct result {
  double median_ms;
  double cv;
  std::size_t allocations;
};

template <typename Run> result measure(int repeats, Run run) {
  std::vector<double> ms;
  std::size_t allocations{0};
  for (int r = 0; r < repeats; ++r) {
    auto const before = g_allocations.load();
    auto const t0 = std::chrono::steady_clock::now();
    run();
    auto const t1 = std::chrono::steady_clock::now();
    allocations = g_allocations.load() - before;
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::ranges::sort(ms);
  double mean{0}, var{0};
  for (auto t : ms)
    mean += t / ms.size();
  for (auto t : ms)
    var += (t - mean) * (t - mean) / ms.size();
  return {ms[ms.size() / 2], mean > 0 ? std::sqrt(var) / mean : 0.0,
          allocations};
}
} // namespace

int main(int argc, char **argv) {
  int const repeats = argc > 1 ? std::atoi(argv[1]) : 7;
  std::vector<std::size_t> sizes;
  for (int i = 2; i < argc; ++i)
    sizes.push_back(std::strtoul(argv[i], nullptr, 10));
  if (sizes.empty())
    sizes = {10, 100, 1000};
  std::printf("%-16s %6s %12s %7s %12s\n", "case", "n", "median_ms", "cv",
              "allocations");
  for (auto n : sizes) {
    auto const v = symbols(n);
    auto const product = product_append(v);
    auto const print = [n](char const *name, result r) {
      std::printf("%-16s %6zu %12.4f %7.3f %12zu\n", name, n, r.median_ms, r.cv,
                  r.allocations);
    };
    print("sum_append",
          measure(repeats, [&] { g_sink = sum_append(v).is_valid(); }));
    print("product_append",
          measure(repeats, [&] { g_sink = product_append(v).is_valid(); }));
    print("diff_product",
          measure(repeats, [&] { g_sink = diff(product, v[0]).is_valid(); }));
  }
}
