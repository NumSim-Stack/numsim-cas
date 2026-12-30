#ifndef FUZZYDIFFBASE_H
#define FUZZYDIFFBASE_H

// CRTP base class for fuzzy differentiation test machines.
// Provides: TestResult, VerifyResult, coverage tracking, OpEntry with weighted
// random selection, generate/generate_op dispatch, and shared utilities.

#include "cas_test_helpers.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

#include <gtest/gtest.h>
#include <tmech/tmech.h>

#include "FuzzyPortableRandom.h"

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor/visitors/tensor_printer.h>

namespace numsim::tenscas {
namespace fuzzy_detail {

// ===========================================================================
// Shared types
// ===========================================================================
enum class TestResult { Pass, Fail, Skip };

struct VerifyResult {
  bool passed;
  std::string diagnostic;
};

// ===========================================================================
// Constants
// ===========================================================================
static constexpr std::size_t FDIM = 3;
static constexpr std::size_t FMAX_RANK = 8;

// ===========================================================================
// Global operation coverage tracking (across all test instances)
// ===========================================================================
inline std::map<std::string, int> &global_op_counts() {
  static std::map<std::string, int> counts;
  return counts;
}

inline void record_op(std::string const &name) { global_op_counts()[name]++; }

// Skips are silent by construction: a capability-limit exception returns
// Skip, so an op that never produces an evaluable expression would look
// green. Counting them per op makes that visible in the coverage summary,
// keyed by the root operation.
inline std::map<std::string, int> &global_skip_counts() {
  static std::map<std::string, int> counts;
  return counts;
}

inline void record_skip(std::string const &name) {
  global_skip_counts()[name]++;
}

// Finite differences cannot validate a derivative across a kink: abs, sign,
// max, min, the comparisons and if_then_else all switch branch at a point.
// A straddling stencil is reported here rather than silently passing.
inline int &global_kink_skips() {
  static int count = 0;
  return count;
}

// Runs whose derivative was actually compared against finite differences.
inline int &global_verified() {
  static int count = 0;
  return count;
}

// A non-finite value makes a sample unverifiable: verification returns pass
// without ever comparing anything. Counted so an op cannot look healthy
// while every one of its samples evaluated to NaN or infinity.
inline int &global_unverified() {
  static int count = 0;
  return count;
}

inline void print_coverage_summary() {
  auto const &counts = global_op_counts();
  if (counts.empty())
    return;
  int total = 0;
  for (auto const &[name, count] : counts)
    total += count;
  std::cerr << "\n=== Fuzzy Test Operation Coverage ===\n";
  for (auto const &[name, count] : counts) {
    double pct = total > 0 ? 100.0 * count / total : 0;
    std::cerr << "  " << std::left << std::setw(22) << name << std::right
              << std::setw(5) << count << "  (" << std::fixed
              << std::setprecision(1) << pct << "%)\n";
  }
  std::cerr << "  " << std::left << std::setw(22) << "TOTAL" << std::right
            << std::setw(5) << total << "\n";

  auto const &skips = global_skip_counts();
  if (!skips.empty()) {
    int skip_total = 0;
    for (auto const &[name, count] : skips)
      skip_total += count;
    std::cerr << "\n=== Skips by last operation ===\n";
    for (auto const &[name, count] : skips)
      std::cerr << "  " << std::left << std::setw(22) << name << std::right
                << std::setw(5) << count << "\n";
    std::cerr << "  " << std::left << std::setw(22) << "TOTAL" << std::right
              << std::setw(5) << skip_total << "\n";
  }
  if (global_kink_skips() > 0)
    std::cerr << "\n  unverifiable across a kink: " << global_kink_skips()
              << "\n";
  if (global_unverified() > 0)
    std::cerr << "  unverifiable (non-finite values): " << global_unverified()
              << "\n";
}

// ===========================================================================
// String helpers
// ===========================================================================
inline std::string join(std::vector<std::string> const &v,
                        std::string const &sep) {
  std::string result;
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i > 0)
      result += sep;
    result += v[i];
  }
  return result;
}

// ===========================================================================
// Tensor helpers (used by tensor and t2s machines)
// ===========================================================================
template <std::size_t Dim, std::size_t Rank>
void fill_random(tmech::tensor<double, Dim, Rank> &t, std::mt19937 &rng) {
  approx_normal dist;
  auto *ptr = t.raw_data();
  std::size_t n = 1;
  for (std::size_t i = 0; i < Rank; ++i)
    n *= Dim;
  for (std::size_t i = 0; i < n; ++i)
    ptr[i] = dist(rng);
  if constexpr (Rank == 2) {
    // Diagonal boost for inv(rank-2) conditioning.
    for (std::size_t i = 0; i < Dim; ++i)
      ptr[i * Dim + i] += 5.0;
  } else if constexpr (Rank == 4) {
    // Diagonal boost for inv(rank-4) conditioning (#250 fuzz, #299
    // also re-uses this for M_min/M_mm). The rank-4 "diagonal" here is
    // the minor-identity contraction (δ_{ik}·δ_{jl}); we boost the
    // trace-like sub-diagonal at flat-index
    // i*Dim^3 + j*Dim^2 + i*Dim + j so a random rank-4 tensor has a
    // well-conditioned rank-4 inverse routed through tmech::invf
    // (general anisotropic).
    for (std::size_t i = 0; i < Dim; ++i)
      for (std::size_t j = 0; j < Dim; ++j) {
        std::size_t flat = i * Dim * Dim * Dim + j * Dim * Dim + i * Dim + j;
        ptr[flat] += 5.0;
      }
  }
}

template <std::size_t MaxR = 8, typename Fn>
decltype(auto) dispatch_rank(std::size_t rank, Fn &&fn) {
  if (rank == MaxR)
    return fn(std::integral_constant<std::size_t, MaxR>{});
  if constexpr (MaxR > 1)
    return dispatch_rank<MaxR - 1>(rank, std::forward<Fn>(fn));
  else
    throw std::runtime_error("dispatch_rank: rank out of range");
}

template <std::size_t Dim, std::size_t Rank>
auto const &fuzzy_as_tmech(tensor_data_base<double> const &data) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(data).data();
}

template <std::size_t... Is>
auto fuzzy_num_diff_impl(auto &&fn, auto &&val, std::index_sequence<Is...>) {
  return tmech::num_diff_central<tmech::sequence<(Is + 1)...>>(
      std::forward<decltype(fn)>(fn), std::forward<decltype(val)>(val));
}

template <std::size_t N> auto fuzzy_num_diff(auto &&fn, auto &&val) {
  return fuzzy_num_diff_impl(std::forward<decltype(fn)>(fn),
                             std::forward<decltype(val)>(val),
                             std::make_index_sequence<N>{});
}

// 4th-order central difference via Richardson extrapolation of tmech's
// 2-point num_diff_central: D4 = (4*D(h/2) - D(h)) / 3, O(h^4). Needed
// because 2-point O(h^2) can't validate high-degree derivatives to the
// per-element tolerance (#303, seed 10034). h = 1e-4 is the center of a
// verified-robust plateau: the full fuzz suite passes for h in [1e-5,
// 1e-3]. Interim until tmech gains a stencil-order parameter (tmech#27),
// after which this collapses to num_diff_central<seq, k>.
template <std::size_t... Is>
auto fuzzy_num_diff_impl_h(auto const &fn, auto const &val, double h,
                           std::index_sequence<Is...>) {
  return tmech::num_diff_central<tmech::sequence<(Is + 1)...>>(fn, val, h);
}
template <std::size_t N>
auto fuzzy_num_diff_ho(auto const &fn, auto const &val, double h = 1e-4) {
  auto d_h = fuzzy_num_diff_impl_h(fn, val, h, std::make_index_sequence<N>{});
  auto d_h2 =
      fuzzy_num_diff_impl_h(fn, val, h * 0.5, std::make_index_sequence<N>{});
  return tmech::eval((4.0 * d_h2 - d_h) * (1.0 / 3.0));
}

// The Richardson derivative together with the componentwise disagreement of
// the two underlying central differences. Rounding noise and truncation error
// both show up in that disagreement, so it measures how much the number can be
// trusted without assuming a noise model.
template <std::size_t N>
auto fuzzy_num_diff_ho_checked(auto const &fn, auto const &val,
                               double h = 1e-4) {
  auto d_h = fuzzy_num_diff_impl_h(fn, val, h, std::make_index_sequence<N>{});
  auto d_h2 =
      fuzzy_num_diff_impl_h(fn, val, h * 0.5, std::make_index_sequence<N>{});
  auto const value = tmech::eval((4.0 * d_h2 - d_h) * (1.0 / 3.0));
  auto const gap = tmech::eval(d_h - d_h2);
  return std::pair{value, gap};
}

inline std::string
tensor_expr_string(expression_holder<tensor_expression> const &e) {
  if (!e.is_valid())
    return "<invalid>";
  try {
    std::stringstream ss;
    tensor_printer<std::stringstream> p(ss);
    p.apply(e);
    return ss.str();
  } catch (std::exception const &ex) {
    return std::string("<print error: ") + ex.what() + ">";
  } catch (...) {
    return "<print error: unknown>";
  }
}

// ===========================================================================
// Component-wise tolerance comparison (shared by tensor + t2s verification)
// ===========================================================================
struct ArrayCompareResult {
  bool ok;
  double max_err;
  double max_abs;
};

inline ArrayCompareResult compare_arrays(double const *sym, double const *num,
                                         std::size_t n, double abs_tol,
                                         double rel_tol,
                                         double extra_noise = 0.0) {
  double max_err = 0;
  double max_abs = 0;
  for (std::size_t i = 0; i < n; ++i)
    max_abs = std::max(max_abs, std::max(std::abs(sym[i]), std::abs(num[i])));

  double noise_floor = max_abs * 1e-4;
  double effective_abs_tol = std::max(abs_tol, extra_noise);
  bool ok = true;
  for (std::size_t i = 0; i < n; ++i) {
    double err = std::abs(sym[i] - num[i]);
    double mag = std::max(std::abs(sym[i]), std::abs(num[i]));
    max_err = std::max(max_err, err);
    if (err > effective_abs_tol && err > rel_tol * std::max(mag, noise_floor))
      ok = false;
  }
  return {ok, max_err, max_abs};
}

// A component whose two central differences disagree by more than a tenth
// of the tolerance applied to it cannot be validated to that tolerance. The
// tolerance mirrors compare_arrays.
inline bool fd_inconsistent(double const *gap, double const *sym,
                            double const *num, std::size_t n, double rel_tol,
                            double extra_noise = 0.0) {
  double max_abs = 0;
  for (std::size_t i = 0; i < n; ++i)
    max_abs = std::max(max_abs, std::max(std::abs(sym[i]), std::abs(num[i])));
  double const abs_tol = std::max(5e-6, extra_noise);
  for (std::size_t i = 0; i < n; ++i) {
    double const mag = std::max(std::abs(sym[i]), std::abs(num[i]));
    double const tol =
        std::max(abs_tol, rel_tol * std::max(mag, 1e-4 * max_abs));
    if (std::abs(gap[i]) > 0.1 * tol)
      return true;
  }
  return false;
}

// Rounding noise of a difference quotient (about eps * |f| / h) that is not
// below the tolerance scale means the numerical derivative resolves nothing
// at that precision. Such a sample is reported unverifiable by the caller
// instead of being compared against a noise-widened tolerance.
inline bool noise_dominates(double noise, double const *sym, double const *num,
                            std::size_t n, double rel_tol) {
  double max_abs = 0;
  for (std::size_t i = 0; i < n; ++i)
    max_abs = std::max(max_abs, std::max(std::abs(sym[i]), std::abs(num[i])));
  return noise > std::max(5e-6, rel_tol * max_abs);
}

// ===========================================================================
// FuzzyDiffBase<Derived, ExprInfoType> — CRTP base for fuzzy expr machines
//
// Derived must provide:
//   - ExprInfoType generate_leaf();
//   - ExprInfoType negation_fallback(std::size_t depth);
//   - auto const& get_diff_vars() const;  (returns vector of var entries)
//   - bool can_diff_wrt(ExprInfoType const&, var_entry const&) const;
//   - auto get_var_expr(var_entry const&) const;  (returns expression to diff
//   against)
//   - std::string get_var_name(var_entry const&) const;
//   - VerifyResult verify(ExprInfoType const&, var_entry const&, auto const&
//   d);
//   - void report_failure(std::string const&, ExprInfoType const&,
//                          var_entry const*, auto const* deriv);
// ===========================================================================
template <typename Derived, typename ExprInfoT> class FuzzyDiffBase {
public:
  using ExprInfoType = ExprInfoT;

  struct OpEntry {
    std::string name;
    int weight;
    std::function<std::optional<ExprInfoType>(Derived &, std::size_t)> generate;
  };

  explicit FuzzyDiffBase(unsigned seed, std::size_t depth = 3)
      : m_rng(seed), m_seed(seed), m_depth(depth) {}

  TestResult run_one_test() {
    clear_op_trace();

    ExprInfoType info;
    try {
      info = generate(m_depth);
    } catch (tenscas_error const &e) {
      return handle_exception(e, "generation");
    } catch (std::exception const &e) {
      return handle_unexpected(e, "generation");
    }

    m_last_expression.clear();
    if constexpr (requires { to_string(info.expr); }) {
      if (m_forced_emitted) {
        try {
          m_last_expression = to_string(info.expr);
        } catch (...) {
        }
      }
    }

    auto const &vars = self().get_diff_vars();
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < vars.size(); ++i) {
      if (info.used_vars.count(self().get_var_name(vars[i])) &&
          self().can_diff_wrt(info, vars[i]))
        indices.push_back(i);
    }
    if (indices.empty())
      return TestResult::Pass;
    fuzzy_detail::portable_shuffle(indices.begin(), indices.end(), m_rng);
    auto const &diff_var = vars[indices[0]];

    decltype(self().do_diff(info, diff_var)) d_holder;
    try {
      d_holder = self().do_diff(info, diff_var);
    } catch (tenscas_error const &e) {
      return handle_exception(e, "differentiation");
    } catch (std::exception const &e) {
      return handle_unexpected(e, "differentiation");
    }
    if (!d_holder) {
      self().report_failure("diff returned invalid expression", info,
                            &diff_var);
      return TestResult::Fail;
    }

    int const unverified_before = global_unverified();
    int const kinks_before = global_kink_skips();
    try {
      auto vr = self().verify(info, diff_var, *d_holder);
      if (!vr.passed) {
        self().report_failure(vr.diagnostic, info, &diff_var, &(*d_holder));
        return TestResult::Fail;
      }
      if (global_unverified() == unverified_before &&
          global_kink_skips() == kinks_before)
        ++global_verified();
      return TestResult::Pass;
    } catch (tenscas_error const &e) {
      return handle_exception(e, "verification");
    } catch (std::exception const &e) {
      return handle_unexpected(e, "verification");
    }
  }

  // -----------------------------------------------------------------------
  // Tree generation
  // -----------------------------------------------------------------------
  ExprInfoType generate(std::size_t depth) {
    if (depth == 0)
      return self().generate_leaf();
    return generate_op(depth);
  }

  ExprInfoType generate_op(std::size_t depth) {
    // A forced root op lets a test exercise one generator directly; the
    // rest of the tree stays random.
    if (!m_forced_op.empty()) {
      auto name = m_forced_op;
      m_forced_op.clear();
      for (auto const &op : m_ops) {
        if (op.name != name)
          continue;
        auto result = op.generate(self(), depth);
        if (result) {
          m_forced_emitted = true;
          m_op_trace.push_back(op.name);
          record_op(op.name);
          return *result;
        }
        break;
      }
    }

    std::vector<int> weights;
    weights.reserve(m_ops.size());
    for (auto const &op : m_ops)
      weights.push_back(op.weight);
    int first_pick = weighted_pick(weights, m_rng);

    // Try the weighted pick first
    if (m_ops[first_pick].weight > 0) {
      auto result = m_ops[first_pick].generate(self(), depth);
      if (result) {
        m_op_trace.push_back(m_ops[first_pick].name);
        record_op(m_ops[first_pick].name);
        return *result;
      }
    }

    // Shuffled fallback: try remaining ops in random order
    std::vector<std::size_t> fallback;
    for (std::size_t i = 0; i < m_ops.size(); ++i) {
      if (static_cast<int>(i) != first_pick && m_ops[i].weight > 0)
        fallback.push_back(i);
    }
    fuzzy_detail::portable_shuffle(fallback.begin(), fallback.end(), m_rng);

    for (auto idx : fallback) {
      auto result = m_ops[idx].generate(self(), depth);
      if (result) {
        m_op_trace.push_back(m_ops[idx].name);
        record_op(m_ops[idx].name);
        return *result;
      }
    }

    // Ultimate fallback
    m_op_trace.push_back("negation_fallback");
    record_op("negation_fallback");
    return self().negation_fallback(depth);
  }

  // -----------------------------------------------------------------------
  // Op registration
  // -----------------------------------------------------------------------
  void add_op(
      std::string name, int weight,
      std::function<std::optional<ExprInfoType>(Derived &, std::size_t)> fn) {
    m_ops.push_back({std::move(name), weight, std::move(fn)});
  }

  // -----------------------------------------------------------------------
  // Utilities
  // -----------------------------------------------------------------------
  int pick_nonzero_scalar() {
    fuzzy_detail::uniform_int<int> dist(-3, 3);
    int v;
    do {
      v = dist(m_rng);
    } while (v == 0);
    return v;
  }

  static std::set<std::string> merge_vars(std::set<std::string> const &a,
                                          std::set<std::string> const &b) {
    std::set<std::string> result;
    result.insert(a.begin(), a.end());
    result.insert(b.begin(), b.end());
    return result;
  }

  // Capability-limit CAS errors skip (with the reason recorded); anything
  // else, including internal_error (a violated invariant), fails the test.
  TestResult handle_exception(tenscas_error const &e,
                              std::string const &phase) {
    if (dynamic_cast<not_implemented_error const *>(&e) ||
        dynamic_cast<evaluation_error const *>(&e) ||
        dynamic_cast<invalid_expression_error const *>(&e)) {
      m_skip_reason = phase + ": " + e.what();
      record_skip(m_op_trace.empty() ? "<leaf>" : m_op_trace.back());
      return TestResult::Skip;
    }
    return handle_unexpected(e, phase);
  }

  TestResult handle_unexpected(std::exception const &e,
                               std::string const &phase) {
    ADD_FAILURE() << "seed=" << m_seed << " depth=" << m_depth
                  << "\n  unexpected exception during " << phase << " ("
                  << typeid(e).name() << "): " << e.what();
    return TestResult::Fail;
  }

  // -----------------------------------------------------------------------
  // Accessors
  // -----------------------------------------------------------------------
  unsigned seed() const { return m_seed; }
  std::size_t depth() const { return m_depth; }
  std::mt19937 &rng() { return m_rng; }
  std::vector<std::string> const &op_trace() const { return m_op_trace; }
  std::string const &skip_reason() const { return m_skip_reason; }
  void clear_op_trace() { m_op_trace.clear(); }

  void force_root_op(std::string name) {
    m_forced_op = std::move(name);
    m_forced_root = m_forced_op;
    m_forced_emitted = false;
  }

  // A forced-root run is replayed by the test that forced it; no seed test
  // generates the same expression.
  std::optional<std::string> forced_reproduction_command() const {
    if (m_forced_root.empty())
      return std::nullopt;
    auto const *test = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string const filter =
        test ? std::string(test->test_suite_name()) + "." + test->name()
             : std::string("*");
    return "To reproduce: ./numsim_tenscas_fuzz_test --gtest_filter='" +
           filter + "' (forced root op '" + m_forced_root + "', seed " +
           std::to_string(m_seed) + ")";
  }

  // True when the forced op itself produced the root; false when its
  // generator declined and a random op stood in.
  bool forced_root_emitted() const { return m_forced_emitted; }

  // The expression of the last run, for checks on what was generated.
  std::string const &last_expression() const { return m_last_expression; }

  std::vector<std::string> op_names() const {
    std::vector<std::string> names;
    names.reserve(m_ops.size());
    for (auto const &op : m_ops)
      names.push_back(op.name);
    return names;
  }

protected:
  std::mt19937 m_rng;
  unsigned m_seed;
  std::size_t m_depth;
  std::vector<OpEntry> m_ops;
  std::vector<std::string> m_op_trace;
  std::string m_skip_reason;
  std::string m_forced_op;
  std::string m_forced_root;
  bool m_forced_emitted = false;
  std::string m_last_expression;

private:
  Derived &self() { return static_cast<Derived &>(*this); }
  Derived const &self() const { return static_cast<Derived const &>(*this); }
};

} // namespace fuzzy_detail
} // namespace numsim::tenscas

// ===========================================================================
// Macro to eliminate TEST_P boilerplate — all 8 test bodies are identical
// except for Machine type, seed offset, depth, and skip message.
// ===========================================================================
#define FUZZY_DIFF_TEST_P(TestClass, TestName, MachineType, SeedOffset, Depth, \
                          ...)                                                 \
  TEST_P(TestClass, TestName) {                                                \
    try {                                                                      \
      numsim::tenscas::fuzzy_detail::MachineType machine(                      \
          GetParam() + SeedOffset##u, Depth __VA_OPT__(, ) __VA_ARGS__);       \
      auto result = machine.run_one_test();                                    \
      if (result == numsim::tenscas::fuzzy_detail::TestResult::Skip) {         \
        GTEST_SKIP() << "seed " << GetParam() << ": "                          \
                     << machine.skip_reason();                                 \
      }                                                                        \
      EXPECT_EQ(                                                               \
          static_cast<int>(result),                                            \
          static_cast<int>(numsim::tenscas::fuzzy_detail::TestResult::Pass));  \
    } catch (std::exception const &e) {                                        \
      FAIL() << "Uncaught exception for seed " << GetParam() << ": "           \
             << e.what();                                                      \
    }                                                                          \
  }

#endif // FUZZYDIFFBASE_H
