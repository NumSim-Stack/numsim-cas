// Cost of building and differentiating n-ary nodes: appending n bare, scaled
// or negated symbols or squared sines to a sum or a product, merging two sums
// of n terms, the derivative of a product of n symbols with respect to one of
// them, appending n traces to a tensor-to-scalar product, bare and next to a
// scalar factor, and appending n tensors, or vol and dev of each, to a sum.
// Prints the median time, its coefficient of variation and the heap
// allocations of one run.
//
//   nary_append [repeats] [n...]      default: 7 repeats, n = 10 100 1000
//   NARY_APPEND_CASE=<case> runs that case alone.
#include <numsim_cas/numsim_cas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <string_view>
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

std::vector<holder> symbols(std::size_t n, char const *name = "v") {
  std::vector<holder> v;
  v.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    v.push_back(make_expression<scalar>(name + std::to_string(i)));
  return v;
}

// The sum of the terms, built child by child without simplification.
holder sum_of(std::vector<holder> const &terms) {
  auto s = make_expression<scalar_add>();
  for (auto const &term : terms)
    s.get<scalar_add>().push_back(term);
  return s;
}

holder sum_append(std::vector<holder> const &v) {
  auto s = v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    s += v[i];
  return s;
}

holder sum_append_scaled(std::vector<holder> const &v, holder const &c) {
  auto s = c * v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    s += c * v[i];
  return s;
}

holder sum_append_negated(std::vector<holder> const &v) {
  auto s = -v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    s += -v[i];
  return s;
}

// Appending to a sum that is still held elsewhere copies it each time.
holder sum_copy_append_scaled(std::vector<holder> const &v, holder const &c) {
  auto s = c * v[0];
  for (std::size_t i = 1; i < v.size(); ++i) {
    auto const held{s};
    s = held + c * v[i];
  }
  return s;
}

holder product_append(std::vector<holder> const &v) {
  auto p = v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    p *= v[i];
  return p;
}

using t2s_holder = expression_holder<tensor_to_scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;

tensor_holder tensor_sum_append(std::vector<tensor_holder> const &v) {
  auto s = v[0];
  for (std::size_t i = 1; i < v.size(); ++i)
    s += v[i];
  return s;
}

// vol(T) and dev(T) of each tensor in turn: each pair joins to sym(T).
tensor_holder tensor_family_append(std::vector<tensor_holder> const &v) {
  auto s = vol(v[0]);
  s += dev(v[0]);
  for (std::size_t i = 1; i < v.size(); ++i) {
    s += vol(v[i]);
    s += dev(v[i]);
  }
  return s;
}

t2s_holder t2s_product_append(t2s_holder p, std::vector<t2s_holder> const &v) {
  for (auto const &f : v)
    p *= f;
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
  std::printf("%-22s %6s %12s %7s %12s\n", "case", "n", "median_ms", "cv",
              "allocations");
  for (auto n : sizes) {
    auto const v = symbols(n);
    auto const c = make_scalar_constant(2);
    auto const half = make_scalar_constant(0.5);
    auto const product = product_append(v);
    std::vector<holder> scaled;
    for (auto const &term : v)
      scaled.push_back(c * term);
    auto const bare_sum = sum_of(v);
    auto const unrelated_sum = sum_of(symbols(n, "w"));
    auto const scaled_sum = sum_of(scaled);
    // sin(v)^2: each is a term the Pythagorean rule of a sum looks at
    auto const squared_sines = [](std::vector<holder> const &symbols) {
      std::vector<holder> terms;
      for (auto const &x : symbols)
        terms.push_back(pow(sin(x), 2));
      return terms;
    };
    auto const squares = squared_sines(v);
    auto const squares_sum = sum_of(squares);
    auto const other_squares_sum = sum_of(squared_sines(symbols(n, "w")));
    std::vector<expression_holder<tensor_expression>> tensors;
    std::vector<t2s_holder> traces;
    for (std::size_t i = 0; i < n; ++i) {
      tensors.push_back(make_expression<tensor>("T" + std::to_string(i), 3, 2));
      traces.push_back(trace(tensors.back()));
    }
    char const *only = std::getenv("NARY_APPEND_CASE");
    auto const run = [&](char const *name, auto &&once) {
      if (only != nullptr && std::string_view{only} != name)
        return;
      auto const r = measure(repeats, once);
      std::printf("%-22s %6zu %12.4f %7.3f %12zu\n", name, n, r.median_ms, r.cv,
                  r.allocations);
    };
    run("sum_append", [&] { g_sink = sum_append(v).is_valid(); });
    run("sum_append_scaled",
        [&] { g_sink = sum_append_scaled(v, c).is_valid(); });
    run("sum_append_negated",
        [&] { g_sink = sum_append_negated(v).is_valid(); });
    run("sum_copy_append_scaled",
        [&] { g_sink = sum_copy_append_scaled(v, c).is_valid(); });
    // a number times one sum: the flat sum, built term by term
    run("scale_sum", [&] { g_sink = (c * bare_sum).is_valid(); });
    run("scale_sum_double", [&] { g_sink = (half * bare_sum).is_valid(); });
    run("merge_unrelated",
        [&] { g_sink = (bare_sum + unrelated_sum).is_valid(); });
    run("merge_scaled_like",
        [&] { g_sink = (bare_sum + scaled_sum).is_valid(); });
    run("sum_append_squares", [&] { g_sink = sum_append(squares).is_valid(); });
    run("merge_squares",
        [&] { g_sink = (squares_sum + other_squares_sum).is_valid(); });
    run("product_append", [&] { g_sink = product_append(v).is_valid(); });
    run("diff_product", [&] { g_sink = diff(product, v[0]).is_valid(); });
    run("t2s_product_append", [&] {
      g_sink = t2s_product_append(norm(tensors[0]), traces).is_valid();
    });
    run("tensor_sum_append",
        [&] { g_sink = tensor_sum_append(tensors).is_valid(); });
    run("tensor_family_append",
        [&] { g_sink = tensor_family_append(tensors).is_valid(); });
    run("t2s_product_scalar", [&] {
      g_sink = t2s_product_append(norm(tensors[0]) * v[0], traces).is_valid();
    });
  }
}
