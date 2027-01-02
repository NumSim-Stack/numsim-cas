// Cost of printing with the default structural order against the hash order,
// for flat sums and products, mixed scalar terms, tensor-to-scalar terms and a
// nested (Horner) polynomial.
// Prints the median time and coefficient of variation of one print in each
// order, and their ratio.
//
//   print_order [repeats] [--budget]   default: 21 repeats
//   --budget exits with 1 if a case is above its ratio budget (Release only).
#include <numsim_tenscas/numsim_tenscas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace numsim::tenscas;
using holder = expression_holder<scalar_expression>;

// Keeps each printed text alive to the end of its run.
volatile std::size_t g_sink{0};

std::vector<holder> symbols(std::size_t n, std::string const &name) {
  std::vector<holder> v;
  v.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    v.push_back(make_expression<scalar>(name + std::to_string(i)));
  return v;
}

holder sum(std::size_t n) {
  auto const x = symbols(n, "x");
  auto e = x[0];
  for (std::size_t i = 1; i < n; ++i)
    e += x[i];
  return e;
}

holder product(std::size_t n) {
  auto const x = symbols(n, "x");
  auto e = x[0];
  for (std::size_t i = 1; i < n; ++i)
    e *= x[i];
  return e;
}

holder mixed(std::size_t n) {
  auto const x = symbols(n + 1, "x");
  auto e = sin(x[1]) * x[0] + pow(x[1], 2);
  for (std::size_t i = 2; i <= n; ++i)
    e += sin(x[i]) * x[i - 1] + pow(x[i], 2);
  return e;
}

expression_holder<tensor_to_scalar_expression> t2s(std::size_t n) {
  auto const y = symbols(n, "y");
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const term = [&](std::size_t i) {
    return y[i] * trace(A) * det(A) +
           pow(norm(A), make_scalar_constant(static_cast<int>(i + 1)));
  };
  auto e = term(0);
  for (std::size_t i = 1; i < n; ++i)
    e += term(i);
  return e;
}

// a0 + x*(a1 + x*(a2 + ...)), n levels.
holder horner(std::size_t n) {
  auto const a = symbols(n + 1, "a");
  auto const x = make_expression<scalar>("x");
  auto e = a[n];
  for (std::size_t i = n; i-- > 0;)
    e = a[i] + x * e;
  return e;
}

struct timing {
  double median_us;
  double cv;
};

template <typename Fn> timing measure(std::size_t repeats, Fn const &fn) {
  using clock = std::chrono::steady_clock;
  auto const run = [&fn](std::size_t count) {
    auto const start = clock::now();
    for (std::size_t i = 0; i < count; ++i)
      g_sink = fn().size();
    return std::chrono::duration<double, std::micro>(clock::now() - start)
        .count();
  };
  // Each sample takes at least 5 ms.
  std::size_t count{1};
  while (run(count) < 5000.0)
    count *= 2;
  std::vector<double> samples;
  for (std::size_t i = 0; i < repeats; ++i)
    samples.push_back(run(count) / static_cast<double>(count));
  std::ranges::sort(samples);
  double mean{0}, var{0};
  for (auto const s : samples)
    mean += s / static_cast<double>(samples.size());
  for (auto const s : samples)
    var += (s - mean) * (s - mean) / static_cast<double>(samples.size());
  return {samples[samples.size() / 2], std::sqrt(var) / mean};
}

template <typename Expr>
bool report(std::size_t repeats, char const *name, std::size_t n, Expr const &e,
            double budget) {
  hash_term_order const hash;
  auto const structural = measure(repeats, [&e] { return to_string(e); });
  auto const hashed = measure(repeats, [&] { return to_string(e, hash); });
  double const ratio{structural.median_us / hashed.median_us};
  std::printf("%-8s %5zu %12.1f %5.1f%% %12.1f %5.1f%% %6.2f %6.1f\n", name, n,
              structural.median_us, 100 * structural.cv, hashed.median_us,
              100 * hashed.cv, ratio, budget);
  return ratio <= budget;
}
} // namespace

int main(int argc, char **argv) {
  std::size_t repeats{21};
  bool enforce{false};
  for (int i = 1; i < argc; ++i) {
    if (std::string_view{argv[i]} == "--budget")
      enforce = true;
    else
      repeats = std::max(1ul, std::strtoul(argv[i], nullptr, 10));
  }
  std::printf("%-8s %5s %12s %6s %12s %6s %6s %6s\n", "case", "n", "structural",
              "cv", "hash", "cv", "ratio", "budget");
  bool ok{true};
  for (std::size_t n : {300, 3000}) {
    ok &= report(repeats, "sum", n, sum(n), 8);
    ok &= report(repeats, "product", n, product(n), 8);
    ok &= report(repeats, "mixed", n, mixed(n), 14);
  }
  for (std::size_t n : {40, 400})
    ok &= report(repeats, "t2s", n, t2s(n), 9);
  for (std::size_t n : {25, 50, 100})
    ok &= report(repeats, "horner", n, horner(n), 8);
  return enforce && !ok ? 1 : 0;
}
