// Cost of number arithmetic on small values, where exact numbers stay on
// their int64 fast path: scalar_number +, *, /, == and hashing of small
// integers and rationals, the same on doubles, and building expressions with
// integer and double coefficients. Prints the median time, its coefficient of
// variation and the heap allocations of one run.
//
//   number_arith [repeats] [n]      default: 9 repeats, n = 200000
#include <numsim_tenscas/numsim_tenscas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};
volatile std::uint64_t g_sink{0};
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
using namespace numsim::tenscas;
using holder = expression_holder<scalar_expression>;

std::uint64_t int_add_mul(std::size_t n) {
  scalar_number acc{7};
  scalar_number sum{0};
  for (std::size_t i = 0; i < n; ++i) {
    scalar_number const k{static_cast<std::int64_t>(i % 1000)};
    auto const t = acc * scalar_number{3} + k;
    acc = t - acc * scalar_number{2} - k; // acc again: values stay small
    sum = sum + k;
  }
  hash_t h = 0;
  hash_combine(h, acc + sum);
  return h;
}

std::uint64_t rational_add_div(std::size_t n) {
  scalar_number acc{0};
  std::uint64_t equal = 0;
  for (std::size_t i = 0; i < n; ++i) {
    auto const k = static_cast<std::int64_t>(i % 97 + 1);
    auto const q = scalar_number{1} / scalar_number{k};
    acc = acc + q - scalar_number{1} / scalar_number{k + 1};
    equal += acc == q ? 1 : 0;
    if (i % 64 == 0)
      acc = scalar_number{0};
  }
  return equal;
}

std::uint64_t compare_and_hash(std::size_t n) {
  std::uint64_t less = 0;
  hash_t h = 0;
  for (std::size_t i = 0; i < n; ++i) {
    auto const a = scalar_number{static_cast<std::int64_t>(i % 1013)};
    auto const b = scalar_number{static_cast<double>(i % 1009)};
    less += a < b ? 1 : 0;
    less += a == b ? 1 : 0;
    hash_combine(h, a);
  }
  return less + h;
}

// A sum of integer multiples of a few symbols: every append folds numbers.
std::uint64_t integer_coefficient_sum(std::size_t n) {
  std::vector<holder> x;
  for (int i = 0; i < 8; ++i)
    x.push_back(make_expression<scalar>("x" + std::to_string(i)));
  auto s = make_scalar_constant(1) * x[0];
  for (std::size_t i = 0; i < n / 20; ++i)
    s += make_scalar_constant(static_cast<int>(i % 7) - 3) * x[i % 8] +
         make_scalar_constant(static_cast<int>(i % 5));
  return s.get().hash_value();
}

// Doubles: each result and each construction passes the NaN test.
std::uint64_t double_add_mul(std::size_t n) {
  scalar_number acc{1.5};
  scalar_number sum{0.0};
  for (std::size_t i = 0; i < n; ++i) {
    scalar_number const k{static_cast<double>(i % 1000) + 0.25};
    auto const t = acc * scalar_number{3.0} + k;
    acc = t - acc * scalar_number{2.0} - k; // acc again: values stay small
    sum = sum + k;
  }
  hash_t h = 0;
  hash_combine(h, acc + sum);
  return h;
}

// The same sum with double multiples: every append folds doubles.
std::uint64_t double_coefficient_sum(std::size_t n) {
  std::vector<holder> x;
  for (int i = 0; i < 8; ++i)
    x.push_back(make_expression<scalar>("x" + std::to_string(i)));
  auto s = make_scalar_constant(1.5) * x[0];
  for (std::size_t i = 0; i < n / 20; ++i)
    s += make_scalar_constant(static_cast<double>(i % 7) - 3.5) * x[i % 8] +
         make_scalar_constant(static_cast<double>(i % 5) + 0.5);
  return s.get().hash_value();
}

struct stats {
  double median_ms;
  double cv;
  std::size_t allocations;
};

template <class F> stats measure(F f, std::size_t n, int repeats) {
  std::vector<double> times;
  std::size_t allocations = 0;
  for (int r = 0; r < repeats; ++r) {
    auto const before = g_allocations.load();
    auto const t0 = std::chrono::steady_clock::now();
    g_sink = g_sink + f(n);
    auto const t1 = std::chrono::steady_clock::now();
    allocations = g_allocations.load() - before;
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::ranges::sort(times);
  double mean = 0;
  for (double t : times)
    mean += t;
  mean /= static_cast<double>(times.size());
  double var = 0;
  for (double t : times)
    var += (t - mean) * (t - mean);
  var /= static_cast<double>(times.size());
  return {times[times.size() / 2], std::sqrt(var) / mean, allocations};
}
} // namespace

int main(int argc, char **argv) {
  int const repeats = argc > 1 ? std::atoi(argv[1]) : 9;
  std::size_t const n =
      argc > 2 ? static_cast<std::size_t>(std::atoll(argv[2])) : 200000;
  struct entry {
    char const *name;
    std::uint64_t (*f)(std::size_t);
  };
  entry const cases[] = {{"int_add_mul", int_add_mul},
                         {"rational_add_div", rational_add_div},
                         {"compare_and_hash", compare_and_hash},
                         {"integer_coefficient_sum", integer_coefficient_sum},
                         {"double_add_mul", double_add_mul},
                         {"double_coefficient_sum", double_coefficient_sum}};
  std::printf("%-26s %10s %8s %12s\n", "case", "median_ms", "cv", "allocs");
  for (auto const &c : cases) {
    auto const s = measure(c.f, n, repeats);
    std::printf("%-26s %10.3f %8.3f %12zu\n", c.name, s.median_ms, s.cv,
                s.allocations);
  }
  return 0;
}
