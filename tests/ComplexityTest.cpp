// Growth of building and differentiating n-ary nodes (#611), measured in heap
// allocations rather than time so the result does not depend on the machine.
// Doubling n doubles the work of a linear algorithm and quadruples that of a
// quadratic one; each test allows a factor of 2.6. Not built against a
// Windows DLL, whose allocations do not reach the replaced operator new.
// A search that allocates nothing is measured in comparisons of expressions,
// over a wider step.
#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};
// When nonzero, the allocation with this number (counted from 1) fails.
std::atomic<std::size_t> g_fail_in{0};

bool fail_this_allocation() {
  auto n = g_fail_in.load(std::memory_order_relaxed);
  while (n != 0 && !g_fail_in.compare_exchange_weak(n, n - 1))
    ;
  return n == 1;
}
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
  if (fail_this_allocation())
    return nullptr;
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
// Four times the terms: 4 for a linear algorithm, about 5 with the lookups
// of an ordered map, 16 for a quadratic one.
constexpr double quadrupled_linear_growth{8.0};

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

// The comparisons of expressions in the run prepare(symbols) returns for n
// symbols over those for n / 4, each on fresh symbols; prepare builds the
// operands, which are not counted.
template <typename Prepare>
double comparison_growth(std::size_t n, Prepare prepare) {
  auto const count = [&prepare](std::size_t size) {
    auto const run = prepare(symbols(size));
    auto const before = detail::comparison_count();
    run();
    return static_cast<double>(detail::comparison_count() - before);
  };
  auto const small = count(n / 4);
  return count(n) / small;
}

// sin(v)^2 and cos(v)^2 in turn, each of a symbol of its own: terms the
// Pythagorean rule of a sum looks at, of which no two are a pair.
std::vector<holder> rule_terms(std::vector<holder> const &v) {
  std::vector<holder> terms;
  for (std::size_t i = 0; i < v.size(); ++i)
    terms.push_back(pow(i % 2 ? cos(v[i]) : sin(v[i]), 2));
  return terms;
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

// A number times one sum is the flat sum: each term once, for an exact
// number through the rescaled terms, for a double through the product of each
// term.
TEST(Complexity, ScaledSumIsLinear) {
  using traits = domain_traits<scalar_expression>;
  auto const ratio = growth(400, [](std::vector<holder> const &v) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      s += v[i];
    auto const exact = traits::make_constant(scalar_number{3}) * s;
    auto const inexact = traits::make_constant(scalar_number{0.5}) * exact;
    ASSERT_EQ(inexact.get<scalar_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

// A negated or scaled term is appended like a bare one: the sum is not
// copied, and neither is it searched term by term for its sign.
TEST(Complexity, SumAppendOfNegatedTermsIsLinear) {
  auto const ratio = growth(400, [](std::vector<holder> const &v) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      s += -v[i];
    ASSERT_EQ(s.get<scalar_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, SumAppendOfAlternatingSignsIsLinear) {
  auto const ratio = growth(400, [](std::vector<holder> const &v) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      s += i % 2 ? -(2 * v[i]) : v[i];
    ASSERT_EQ(s.get<scalar_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

// A sum finds the cos(v)^2 of a sin(v)^2 by its key. A search term by term
// allocates nothing, so these two count comparisons: four times the terms
// take about five times as many, and sixteen times with a search per term.
TEST(Complexity, SumAppendOfRuleTermsIsLinear) {
  auto const ratio = comparison_growth(4000, [](std::vector<holder> const &v) {
    auto const terms = rule_terms(v);
    return [terms] {
      auto s = terms[0];
      for (std::size_t i = 1; i < terms.size(); ++i)
        s += terms[i];
      ASSERT_EQ(s.get<scalar_add>().size(), terms.size());
    };
  });
  EXPECT_LT(ratio, quadrupled_linear_growth);
}

TEST(Complexity, SumMergeOfRuleTermsIsLinear) {
  auto const ratio = comparison_growth(4000, [](std::vector<holder> const &v) {
    auto const terms = rule_terms(v);
    holder a, b;
    for (std::size_t i = 0; i < terms.size(); ++i)
      (i % 2 ? a : b) += terms[i];
    return [a, b, n = terms.size()] {
      auto const sum = a + b;
      ASSERT_EQ(sum.get<scalar_add>().size(), n);
    };
  });
  EXPECT_LT(ratio, quadrupled_linear_growth);
}

// z = 0 folds every term of the sum: the substitution stays linear.
TEST(Complexity, SubstitutionOfZeroIntoASumIsLinear) {
  auto const zero = make_expression<scalar_constant>(0);
  auto const z = make_expression<scalar>("z");
  auto const ratio = growth(400, [&](std::vector<holder> const &v) {
    holder s;
    for (auto const &c : v)
      s += z * log(c);
    auto const r = substitute(s, z, zero);
    ASSERT_TRUE(is_same<scalar_zero>(r));
  });
  EXPECT_LT(ratio, linear_growth);
}

// Allocations of a tensor-to-scalar sum of n traces, each of a tensor of its
// own, over those of n / 2; x is a scalar symbol.
template <typename Run> double trace_sum_growth(std::size_t n, Run run) {
  using t2s = expression_holder<tensor_to_scalar_expression>;
  auto const traces = [](std::size_t size) {
    std::vector<t2s> v;
    for (std::size_t i = 0; i < size; ++i)
      v.push_back(
          trace(make_expression<tensor>("T" + std::to_string(i), 3, 2)));
    return v;
  };
  auto const x = make_expression<scalar>("x");
  auto const small = traces(n / 2);
  auto const large = traces(n);
  auto const a = allocations([&] { run(small, x); });
  auto const b = allocations([&] { run(large, x); });
  return static_cast<double>(b) / static_cast<double>(a);
}

// A term is appended to a tensor-to-scalar sum in place, also next to the
// wrapped scalar of the sum: the sum is not searched for it.
TEST(Complexity, TensorToScalarSumAppendIsLinear) {
  auto const ratio = trace_sum_growth(400, [](auto const &v, holder const &x) {
    auto s = v[0] + x;
    for (std::size_t i = 1; i < v.size(); ++i)
      s += v[i];
    ASSERT_EQ(s.template get<tensor_to_scalar_add>().size(), v.size() + 1);
  });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, TensorToScalarSumAppendOfAlternatingSignsIsLinear) {
  auto const ratio = trace_sum_growth(400, [](auto const &v, holder const &x) {
    auto s = v[0] + x;
    for (std::size_t i = 1; i < v.size(); ++i)
      s += i % 2 ? -(2 * v[i]) : v[i];
    ASSERT_EQ(s.template get<tensor_to_scalar_add>().size(), v.size() + 1);
  });
  EXPECT_LT(ratio, linear_growth);
}

// Allocations of a tensor sum built by run from n tensors, each a symbol of
// its own, over those for n / 2; x is a scalar symbol.
template <typename Run> double tensor_sum_growth(std::size_t n, Run run) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const tensors = [](std::size_t size) {
    std::vector<tensor_holder> v;
    for (std::size_t i = 0; i < size; ++i)
      v.push_back(make_expression<tensor>("T" + std::to_string(i),
                                          std::size_t{3}, std::size_t{2}));
    return v;
  };
  auto const x = make_expression<scalar>("x");
  auto const small = tensors(n / 2);
  auto const large = tensors(n);
  auto const a = allocations([&] { run(small, x); });
  auto const b = allocations([&] { run(large, x); });
  return static_cast<double>(b) / static_cast<double>(a);
}

// A term is appended to a tensor sum in place: the sum is not copied.
TEST(Complexity, TensorSumAppendIsLinear) {
  auto const ratio = tensor_sum_growth(400, [](auto const &v, holder const &) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      s += v[i];
    ASSERT_EQ(s.template get<tensor_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, TensorSumAppendOfScaledAndNegatedTermsIsLinear) {
  auto const ratio = tensor_sum_growth(400, [](auto const &v, holder const &x) {
    auto s = v[0];
    for (std::size_t i = 1; i < v.size(); ++i) {
      if (i % 3 == 0)
        s += x * v[i];
      else if (i % 3 == 1)
        s = std::move(s) - 2 * v[i];
      else
        s += -v[i];
    }
    ASSERT_EQ(s.template get<tensor_add>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

// vol, dev and X of each argument in turn: each family joins on its key
// alone, to 2*sym(X)+skew(X).
TEST(Complexity, FamilySumIsLinear) {
  auto const ratio = tensor_sum_growth(400, [](auto const &v, holder const &) {
    auto s = vol(v[0]);
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i > 0)
        s += vol(v[i]);
      s += dev(v[i]);
      s += v[i];
    }
    ASSERT_EQ(s.template get<tensor_add>().size(), 2 * v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

// Projector contractions, the terms the projector family of a sum looks at:
// each looks up the other members of its family by key, here none.
TEST(Complexity, TensorSumAppendOfRuleTermsIsLinear) {
  auto const ratio = tensor_sum_growth(400, [](auto const &v, holder const &) {
    auto s = dev(v[0]);
    for (std::size_t i = 1; i < v.size(); ++i)
      s += i % 2 ? vol(v[i]) : dev(v[i]);
    ASSERT_EQ(s.template get<tensor_add>().size(), v.size());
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

// Numbers past the range of a double fold into the one coefficient of the
// product as they come, as C computes them: no list of them is kept.
TEST(Complexity, ProductOfNumbersPastTheRangeIsLinear) {
  auto const ratio = growth(800, [](std::vector<holder> const &v) {
    auto p = v[0] * v[1];
    for (std::size_t i = 0; i < v.size(); ++i)
      p = p * make_scalar_constant(i % 3 ? 1e300 : -1e-300);
    auto const &mul =
        is_same<scalar_negative>(p) ? p.get<scalar_negative>().expr() : p;
    ASSERT_EQ(mul.get<scalar_mul>().size(), 2u) << p;
  });
  EXPECT_LT(ratio, linear_growth);
}

// A factor is appended to a tensor-to-scalar product in place, also next to
// the wrapped scalar of the product: the product is not searched for it.
TEST(Complexity, TensorToScalarProductAppendIsLinear) {
  auto const ratio = trace_sum_growth(400, [](auto const &v, holder const &) {
    auto p = v[0];
    for (std::size_t i = 1; i < v.size(); ++i)
      p *= v[i];
    ASSERT_EQ(p.template get<tensor_to_scalar_mul>().size(), v.size());
  });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, TensorToScalarProductAppendWithAScalarFactorIsLinear) {
  auto const ratio = trace_sum_growth(400, [](auto const &v, holder const &x) {
    auto p = v[0] * x;
    for (std::size_t i = 1; i < v.size(); ++i)
      p *= v[i];
    ASSERT_EQ(p.template get<tensor_to_scalar_mul>().size(), v.size() + 1);
  });
  EXPECT_LT(ratio, linear_growth);
}

// The same for a tensor-to-scalar product, whose numbers also come with its
// wrapped scalar.
TEST(Complexity, TensorToScalarProductOfNumbersPastTheRangeIsLinear) {
  auto const ratio = trace_sum_growth(800, [](auto const &v, holder const &x) {
    auto p = v[0] * v[1] * x;
    for (std::size_t i = 0; i < v.size(); ++i)
      p = (i % 2 ? make_scalar_constant(1e300)
                 : make_scalar_constant(-1e300) * x) *
          p;
    auto const &mul = is_same<tensor_to_scalar_negative>(p)
                          ? p.template get<tensor_to_scalar_negative>().expr()
                          : p;
    ASSERT_EQ(mul.template get<tensor_to_scalar_mul>().size(), 3u) << p;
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
  auto const small = cost(200);
  auto const large = cost(400);
  EXPECT_LT(large / small, linear_growth);
}

// Each rank-2 product asks whether its operands are a transpose pair; that
// reads their structure, so a chain of n factors with transposes costs
// allocations linear in n.
TEST(Complexity, TransposedMatrixChainIsLinear) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const cost = [](std::size_t n) {
    auto const [B, C] =
        make_tensor_variable(std::tuple{"B", std::size_t{3}, std::size_t{2}},
                             std::tuple{"C", std::size_t{3}, std::size_t{2}});
    std::vector<tensor_holder> const f{C, trans(B), B};
    tensor_holder p = f[0];
    auto const count = allocations([&] {
      for (std::size_t i = 1; i < n; ++i)
        p = p * f[i % f.size()];
    });
    EXPECT_EQ(p.get<tensor_mul>().size(), n);
    return static_cast<double>(count);
  };
  auto const small = cost(20);
  auto const large = cost(40);
  EXPECT_LT(large / small, linear_growth);
}

// X - trans(X) and trans(X)*X recognise the transpose pair by reading the
// structure of X once: allocations linear in the length of X.
TEST(Complexity, TransposePairsOfAChainAreLinear) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const chain = [](std::size_t n) {
    auto const [B, C] =
        make_tensor_variable(std::tuple{"B", std::size_t{3}, std::size_t{2}},
                             std::tuple{"C", std::size_t{3}, std::size_t{2}});
    std::vector<tensor_holder> const f{C, trans(B), B};
    tensor_holder p = f[0];
    for (std::size_t i = 1; i < n; ++i)
      p = p * f[i % f.size()];
    return p;
  };
  auto const cost = [&](std::size_t n, auto op) {
    auto const x = chain(n);
    auto const t = trans(x);
    return static_cast<double>(allocations([&] { op(x, t); }));
  };
  auto const difference = [](tensor_holder const &x, tensor_holder const &t) {
    EXPECT_TRUE(is_skew(x - t));
  };
  auto const gram = [](tensor_holder const &x, tensor_holder const &t) {
    EXPECT_TRUE(is_positive_semidefinite(t * x));
  };
  EXPECT_LT(cost(40, difference) / cost(20, difference), linear_growth);
  EXPECT_LT(cost(40, gram) / cost(20, gram), linear_growth);
}

// trans of a sum transposes each term once, and X - trans(X) pairs the terms
// of the two sums by lookup: allocations linear in the number of terms.
TEST(Complexity, TransposeOfASumIsLinear) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const cost = [](std::size_t n) {
    auto const [B] =
        make_tensor_variable(std::tuple{"B", std::size_t{3}, std::size_t{2}});
    tensor_holder x = make_expression<tensor>("T0", std::size_t{3}, 2);
    for (std::size_t i = 1; i < n; ++i)
      x = x + make_expression<tensor>("T" + std::to_string(i), std::size_t{3},
                                      std::size_t{2}) *
                  B;
    return static_cast<double>(allocations([&] {
      auto const t = trans(x);
      EXPECT_TRUE(is_skew(x - t));
    }));
  };
  EXPECT_LT(cost(40) / cost(20), linear_growth);
}

// The facts of a sum of n terms and their transposes pair each term with its
// transpose by key: comparisons grow linearly, up to the lookups.
TEST(Complexity, TransposePairsOfASumAreFoundByKey) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const ratio = comparison_growth(800, [](std::vector<holder> const &v) {
    auto const [B] =
        make_tensor_variable(std::tuple{"B", std::size_t{3}, std::size_t{2}});
    tensor_holder s = make_expression<tensor_zero>(std::size_t{3}, 2);
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto const x = make_expression<tensor>("U" + std::to_string(i),
                                             std::size_t{3}, std::size_t{2}) *
                     B;
      s = s + x + trans(x);
    }
    return [s] { EXPECT_TRUE(is_symmetric(s)); };
  });
  EXPECT_LT(ratio, quadrupled_linear_growth);
}

// Terms that differ only inside a nested sum, or deep below the top, have
// keys of their own: each still finds its transpose among few candidates.
TEST(Complexity, TransposePairsOfNestedSumsAreFoundByKey) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const ratio = comparison_growth(1000, [](std::vector<holder> const &v) {
    auto const A = make_expression<tensor>("A", std::size_t{3}, std::size_t{2});
    tensor_holder s = make_expression<tensor_zero>(std::size_t{3}, 2);
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto const U = make_expression<tensor>("U" + std::to_string(i),
                                             std::size_t{3}, std::size_t{2});
      s = s + inv(A + U) + inv(trans(A) + trans(U));
    }
    return [s] { EXPECT_TRUE(is_symmetric(s)); };
  });
  EXPECT_LT(ratio, quadrupled_linear_growth);
}

TEST(Complexity, TransposePairsOfDeepTermsAreFoundByKey) {
  using tensor_holder = expression_holder<tensor_expression>;
  auto const ratio = comparison_growth(1000, [](std::vector<holder> const &v) {
    auto const B = make_expression<tensor>("B", std::size_t{3}, std::size_t{2});
    tensor_holder s = make_expression<tensor_zero>(std::size_t{3}, 2);
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto const U = make_expression<tensor>("U" + std::to_string(i),
                                             std::size_t{3}, std::size_t{2});
      auto const x = B * inv(B * inv(B * U));
      s = s + x + trans(x);
    }
    return [s] { EXPECT_TRUE(is_symmetric(s)); };
  });
  EXPECT_LT(ratio, quadrupled_linear_growth);
}

// A chain in which each step uses the step before twice: about 2^n paths
// lead to the innermost operand, over a number of distinct nodes linear in n.
// A walk that visits a shared node once per call costs twice as much for
// twice the steps; one that visits it once per path costs 2^10 times as much.
namespace {
constexpr std::size_t shared_steps{20};

// z = sin(z) * cos(z) + v[i], from z = v[0].
holder shared_chain(std::vector<holder> const &v) {
  holder z = v.front();
  for (std::size_t i = 1; i < v.size(); ++i)
    z = sin(z) * cos(z) + v[i];
  return z;
}

using t2s_holder = expression_holder<tensor_to_scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;

// z = tanh(z) * asinh(z) + x trace(X), from z = x trace(X).
t2s_holder shared_t2s_chain(holder const &x, tensor_holder const &X,
                            std::size_t n) {
  auto const a = x * trace(X);
  auto z = a;
  for (std::size_t i = 1; i < n; ++i)
    z = tanh(z) * asinh(z) + a;
  return z;
}

// Z = norm(Z) Z + x X, from Z = x X: the second use of Z is in the
// tensor-to-scalar coefficient, so the walk changes domain in each step.
tensor_holder shared_tensor_chain(holder const &x, tensor_holder const &X,
                                  std::size_t n) {
  auto const A = x * X;
  auto Z = A;
  for (std::size_t i = 1; i < n; ++i)
    Z = norm(Z) * Z + A;
  return Z;
}

std::shared_ptr<tensor_data<double, 3, 2>> small_tensor() {
  auto data = std::make_shared<tensor_data<double, 3, 2>>();
  for (std::size_t i = 0; i < 9; ++i)
    data->raw_data()[i] = 0.01 * static_cast<double>(i + 1);
  return data;
}

// The cost of run(n) for shared_steps steps over that for half of them.
template <typename Cost> double shared_growth(Cost cost) {
  auto const small = cost(shared_steps / 2);
  return cost(shared_steps) / small;
}

// Allocations of run(x, X, chain) on a chain of n steps that build(x, X, n)
// returns; the chain is built before the count starts.
template <typename Build, typename Run>
double shared_growth(Build build, Run run) {
  return shared_growth([&](std::size_t n) {
    auto const x = make_expression<scalar>("x");
    auto const X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
    auto const chain = build(x, X, n);
    return static_cast<double>(allocations([&] { run(x, X, chain); }));
  });
}
} // namespace

TEST(Complexity, DerivativeOfSharedSubtreesIsLinear) {
  auto const ratio = shared_growth([](std::size_t n) {
    auto const x = make_expression<scalar>("x");
    auto const z = shared_chain(std::vector<holder>(n, x));
    return static_cast<double>(allocations([&] { auto d = diff(z, x); }));
  });
  EXPECT_LT(ratio, linear_growth);
}

// The evaluator allocates nothing per node, so its symbol lookups are
// counted: each step adds a symbol of its own, found in an ordered map.
TEST(Complexity, EvaluationOfSharedSubtreesIsLinear) {
  auto const ratio = shared_growth([](std::size_t n) {
    auto const v = symbols(n);
    auto const z = shared_chain(v);
    scalar_evaluator<double> ev;
    for (auto const &symbol : v)
      ev.set(symbol, 0.3);
    auto const before = detail::comparison_count();
    EXPECT_TRUE(std::isfinite(ev.apply(z)));
    return static_cast<double>(detail::comparison_count() - before);
  });
  // 2 log(20) / log(10) = 2.6 with the lookups.
  EXPECT_LT(ratio, 2 * linear_growth);
}

TEST(Complexity, SubstitutionInSharedSubtreesIsLinear) {
  auto const y = make_expression<scalar>("y");
  auto const ratio = shared_growth([&](std::size_t n) {
    auto const x = make_expression<scalar>("x");
    auto const z = shared_chain(std::vector<holder>(n, x));
    return static_cast<double>(
        allocations([&] { auto s = substitute(z, x, y); }));
  });
  EXPECT_LT(ratio, linear_growth);
}

// A replacement in a subtree found again counts again: z has 2^13 - 1
// occurrences of x after 12 steps.
TEST(Complexity, SubstitutionInSharedSubtreesCountsEveryOccurrence) {
  auto const x = make_expression<scalar>("x");
  auto const y = make_expression<scalar>("y");
  auto const result =
      substitute_counted(shared_chain(std::vector<holder>(13, x)), x, y);
  EXPECT_EQ(result.count, (std::size_t{1} << 13) - 1);
  EXPECT_EQ(result.expr, shared_chain(std::vector<holder>(13, y)));
}

// No value of one call is left for the next: a new value of x is read.
TEST(Complexity, EvaluatorReusedAfterSetReadsTheNewValue) {
  auto const x = make_expression<scalar>("x");
  auto const z = shared_chain(std::vector<holder>(13, x));
  scalar_evaluator<double> ev;
  for (double const value : {0.3, -1.1, 0.3, 2.5}) {
    ev.set(x, value);
    double reference = value;
    for (int i = 0; i < 12; ++i)
      reference = std::sin(reference) * std::cos(reference) + value;
    EXPECT_DOUBLE_EQ(ev.apply(z), reference);
  }
}

TEST(Complexity, TensorToScalarDerivativeOfSharedSubtreesIsLinear) {
  EXPECT_LT(shared_growth(shared_t2s_chain,
                          [](holder const &, tensor_holder const &X,
                             t2s_holder const &z) { auto d = diff(z, X); }),
            linear_growth);
  EXPECT_LT(shared_growth(shared_t2s_chain,
                          [](holder const &x, tensor_holder const &,
                             t2s_holder const &z) { auto d = diff(z, x); }),
            linear_growth);
}

TEST(Complexity, TensorToScalarEvaluationOfSharedSubtreesIsLinear) {
  auto const ratio = shared_growth(
      shared_t2s_chain,
      [](holder const &x, tensor_holder const &X, t2s_holder const &z) {
        tensor_to_scalar_evaluator<double> ev;
        ev.set(X, small_tensor());
        ev.set_scalar(x, 0.3);
        EXPECT_TRUE(std::isfinite(ev.apply(z)));
      });
  EXPECT_LT(ratio, linear_growth);
}

TEST(Complexity, TensorDerivativeOfSharedSubtreesIsLinear) {
  EXPECT_LT(shared_growth(shared_tensor_chain,
                          [](holder const &, tensor_holder const &X,
                             tensor_holder const &Z) { auto d = diff(Z, X); }),
            linear_growth);
  EXPECT_LT(shared_growth(shared_tensor_chain,
                          [](holder const &x, tensor_holder const &,
                             tensor_holder const &Z) { auto d = diff(Z, x); }),
            linear_growth);
}

TEST(Complexity, TensorEvaluationOfSharedSubtreesIsLinear) {
  auto const ratio = shared_growth(
      shared_tensor_chain,
      [](holder const &x, tensor_holder const &X, tensor_holder const &Z) {
        tensor_evaluator<double> ev;
        ev.set(X, small_tensor());
        ev.set_scalar(x, 0.3);
        EXPECT_TRUE(std::isfinite(ev.apply(Z)->raw_data()[0]));
      });
  EXPECT_LT(ratio, linear_growth);
}

// p *= f either completes or leaves p as it was, whichever allocation fails:
// sin(z) is appended to p's node in place, pow(x, 2) goes through the
// product form.
TEST(AllocationFailure, ProductAppendLeavesTheProductUnchanged) {
#if defined(_MSC_VER) && _ITERATOR_DEBUG_LEVEL != 0
  // MSVC's checked iterators allocate a container proxy inside the noexcept
  // default constructor of std::vector; a failed allocation there terminates
  // in the STL. The move test below runs there.
  GTEST_SKIP() << "MSVC debug std::vector() allocates in a noexcept frame";
#else
  auto [x, y, z] = make_scalar_variable("af_x", "af_y", "af_z");
  for (auto const &factor : {sin(z), pow(x, 2)}) {
    bool completed = false;
    std::size_t failures = 0;
    for (std::size_t k = 1; k < 10000 && !completed; ++k) {
      holder p = make_scalar_constant(3) * x * y;
      auto const before = p.get().hash_value();
      auto const *node = p.data().get();
      g_fail_in = k;
      try {
        p *= factor;
        g_fail_in = 0;
        completed = true;
        EXPECT_EQ(p, make_scalar_constant(3) * x * y * factor);
      } catch (std::bad_alloc const &) {
        g_fail_in = 0;
        ++failures;
        ASSERT_TRUE(p.is_valid()) << "allocation " << k;
        EXPECT_EQ(p.data().get(), node) << "allocation " << k;
        EXPECT_EQ(p.get().hash_value(), before) << "allocation " << k;
        EXPECT_EQ(p, make_scalar_constant(3) * x * y) << "allocation " << k;
      }
      g_fail_in = 0;
    }
    EXPECT_TRUE(completed);
    EXPECT_GT(failures, 0u);
  }
#endif
}

// Moves node `source` into a new node, failing each allocation in turn. A
// node that is an operand is copied, so the move allocates; a failure must
// reach the caller and leave `source` as it was.
template <typename Node, typename Holder>
void expect_move_from_operand_throws(Holder &source) {
  ASSERT_TRUE(source.get().seal().closed());
  auto const before = source.get().hash_value();
  bool completed = false;
  std::size_t failures = 0;
  for (std::size_t k = 1; k < 10000 && !completed; ++k) {
    g_fail_in = k;
    try {
      auto moved =
          make_expression<Node>(std::move(source.template get<Node>()));
      g_fail_in = 0;
      completed = true;
      EXPECT_EQ(moved.get().hash_value(), before);
    } catch (std::bad_alloc const &) {
      g_fail_in = 0;
      ++failures;
    }
    g_fail_in = 0;
    EXPECT_EQ(source.get().hash_value(), before) << "allocation " << k;
  }
  EXPECT_TRUE(completed);
  // The first allocation is the new node's; later ones are the copies.
  EXPECT_GT(failures, 1u);
}

TEST(AllocationFailure, MoveFromAnOperandThrowsInsteadOfTerminating) {
  auto [x, y, z] =
      make_scalar_variable("am_symbol_with_a_long_name", "am_y", "am_z");
  auto const name = std::string("am_named_expression_with_a_long_name");
  holder product = make_scalar_constant(3) * x * y;
  holder sum = product + z;
  holder const sine = sin(sum);
  holder named = make_expression<scalar_named_expression>(name, x + y);
  holder const named_sine = sin(named);
  expect_move_from_operand_throws<scalar_mul>(product);
  expect_move_from_operand_throws<scalar_add>(sum);
  expect_move_from_operand_throws<scalar_named_expression>(named);
  expect_move_from_operand_throws<scalar>(x);
  // The parents still read the members the moves copied.
  EXPECT_EQ(sine, sin(make_scalar_constant(3) * x * y + z));
  EXPECT_EQ(named_sine,
            sin(make_expression<scalar_named_expression>(name, x + y)));

  using tensor_holder = expression_holder<tensor_expression>;
  auto [A, B] =
      make_tensor_variable(std::tuple{"am_A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"am_B", std::size_t{3}, std::size_t{2}});
  auto make_product = [&] {
    tensor_holder p = make_expression<tensor_mul>(3, 2);
    p.get<tensor_mul>().push_back(A);
    p.get<tensor_mul>().push_back(B);
    return p;
  };
  auto make_sum = [](tensor_holder const &lhs, tensor_holder const &rhs) {
    tensor_holder s =
        make_expression<tensor_add>(lhs.get().dim(), lhs.get().rank());
    s.get<tensor_add>().push_back(lhs);
    s.get<tensor_add>().push_back(rhs);
    return s;
  };
  auto make_outer = [](tensor_holder const &lhs, tensor_holder const &rhs) {
    return make_expression<outer_product_wrapper>(lhs, sequence{1, 2}, rhs,
                                                  sequence{3, 4});
  };
  auto make_permuted = [&] {
    return make_expression<permute_indices_wrapper>(A, sequence{2, 1});
  };
  tensor_holder tensor_product = make_product();
  tensor_holder permuted = make_permuted();
  tensor_holder const tensor_sum = make_sum(tensor_product, permuted);
  tensor_holder outer = make_outer(A, B);
  tensor_holder const outer_sum = make_sum(outer, make_outer(B, A));
  expect_move_from_operand_throws<tensor_mul>(tensor_product);
  expect_move_from_operand_throws<permute_indices_wrapper>(permuted);
  expect_move_from_operand_throws<outer_product_wrapper>(outer);
  EXPECT_EQ(tensor_sum, make_sum(make_product(), make_permuted()));
  EXPECT_EQ(outer_sum, make_sum(make_outer(A, B), make_outer(B, A)));
}
} // namespace numsim::cas

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
