#ifndef FUZZYSCALARDIFFTEST_H
#define FUZZYSCALARDIFFTEST_H

// FuzzyScalarMachine — seeded random scalar expression tree generator.
// Derives from FuzzyDiffBase via CRTP.

#include "FuzzyDiffBase.h"
#include <limits>

#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>

namespace numsim::tenscas {
namespace fuzzy_detail {

// ===========================================================================
// Scalar-specific types
// ===========================================================================
struct ScalarExprInfo {
  expression_holder<scalar_expression> expr;
  std::set<std::string> used_vars;
  // abs/sign/max/min/comparisons/if_then_else switch branch at a point, so a
  // finite-difference stencil straddling it validates nothing.
  bool has_kink = false;
};

struct ScalarVarEntry {
  std::string name;
  expression_holder<scalar_expression> expr;
};

// ===========================================================================
// FuzzyScalarMachine
// ===========================================================================
class FuzzyScalarMachine
    : public FuzzyDiffBase<FuzzyScalarMachine, ScalarExprInfo> {
  using Base = FuzzyDiffBase<FuzzyScalarMachine, ScalarExprInfo>;
  friend Base;

public:
  explicit FuzzyScalarMachine(unsigned seed, std::size_t depth = 3)
      : Base(seed, depth) {
    create_variable_pool();
    register_default_ops();
  }

  // --- CRTP hooks ---

  ScalarExprInfo generate_leaf() {
    fuzzy_detail::uniform_real coin(0.0, 1.0);
    if (coin(this->m_rng) < 0.7) {
      fuzzy_detail::uniform_int<std::size_t> dist(0, m_vars.size() - 1);
      auto idx = dist(this->m_rng);
      return {m_vars[idx].expr, {m_vars[idx].name}};
    }
    fuzzy_detail::uniform_real val_dist(0.5, 2.0);
    double v = val_dist(this->m_rng);
    return {make_expression<scalar_constant>(v), {}};
  }

  ScalarExprInfo negation_fallback(std::size_t depth) {
    auto sub = this->generate(depth - 1);
    return {-sub.expr, sub.used_vars, sub.has_kink};
  }

  std::vector<ScalarVarEntry> const &get_diff_vars() const { return m_vars; }

  static std::string get_var_name(ScalarVarEntry const &v) { return v.name; }

  static bool can_diff_wrt(ScalarExprInfo const &, ScalarVarEntry const &) {
    return true;
  }

  std::optional<expression_holder<scalar_expression>>
  do_diff(ScalarExprInfo const &info, ScalarVarEntry const &var) {
    auto d = diff(info.expr, var.expr);
    if (!d.is_valid())
      return std::nullopt;
    return d;
  }

  std::vector<ScalarVarEntry> const &vars() const { return m_vars; }

private:
  std::vector<ScalarVarEntry> m_vars;

  void create_variable_pool() {
    auto add_var = [&](std::string name) {
      auto expr = make_expression<scalar>(name);
      m_vars.push_back({std::move(name), expr});
    };
    add_var("x");
    add_var("y");
    add_var("z");
    add_var("w");
  }

  void register_default_ops() {
    this->add_op("addition", 20,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   return ScalarExprInfo{
                       lhs.expr + rhs.expr,
                       Base::merge_vars(lhs.used_vars, rhs.used_vars),
                       lhs.has_kink || rhs.has_kink};
                 });

    this->add_op("multiplication", 20,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   return ScalarExprInfo{
                       lhs.expr * rhs.expr,
                       Base::merge_vars(lhs.used_vars, rhs.used_vars),
                       lhs.has_kink || rhs.has_kink};
                 });

    this->add_op("negation", 8,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{-sub.expr, sub.used_vars,
                                         sub.has_kink};
                 });

    this->add_op("const_mul", 8,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   int sv = m.pick_nonzero_scalar();
                   auto sc = make_scalar_constant(sv);
                   return ScalarExprInfo{sc * sub.expr, sub.used_vars,
                                         sub.has_kink};
                 });

    this->add_op("pow", 10,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   fuzzy_detail::uniform_int<int> exp_dist(2, 3);
                   int exponent = exp_dist(m.rng());
                   auto expr = pow(sub.expr, make_scalar_constant(exponent));
                   return ScalarExprInfo{expr, sub.used_vars, sub.has_kink};
                 });

    this->add_op("sin", 10,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{sin(sub.expr), sub.used_vars,
                                         sub.has_kink};
                 });

    this->add_op("cos", 10,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{cos(sub.expr), sub.used_vars,
                                         sub.has_kink};
                 });

    this->add_op("exp", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{exp(sub.expr), sub.used_vars,
                                         sub.has_kink};
                 });

    this->add_op("division", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   return ScalarExprInfo{
                       lhs.expr / rhs.expr,
                       Base::merge_vars(lhs.used_vars, rhs.used_vars),
                       lhs.has_kink || rhs.has_kink};
                 });

    this->add_op("tan", 4,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{tan(sub.expr), sub.used_vars,
                                         sub.has_kink};
                 });

    register_math_ops();
    register_branching_ops();
  }

  // Arguments are shaped into each function's domain rather than left to
  // chance: a NaN result would evaluate to a skip and hide the op.
  void register_math_ops() {
    // atan, sinh, cosh, tanh and asinh are defined on all of R.
    auto unary = [this](std::string name, int weight, auto fn) {
      this->add_op(std::move(name), weight,
                   [fn](FuzzyScalarMachine &m,
                        std::size_t depth) -> std::optional<ScalarExprInfo> {
                     auto sub = m.generate(depth - 1);
                     return ScalarExprInfo{fn(sub.expr), sub.used_vars,
                                           sub.has_kink};
                   });
    };
    unary("atan", 4, [](auto const &e) { return atan(e); });
    unary("sinh", 4, [](auto const &e) { return sinh(e); });
    unary("cosh", 4, [](auto const &e) { return cosh(e); });
    unary("tanh", 4, [](auto const &e) { return tanh(e); });
    unary("asinh", 4, [](auto const &e) { return asinh(e); });

    // log/sqrt/log10 need a positive argument: u^2 + 1 >= 1.
    auto positive_arg = [](ScalarExprInfo const &sub) {
      return sub.expr * sub.expr + make_scalar_constant(1);
    };
    auto guarded_positive = [this, positive_arg](std::string name, int weight,
                                                 auto fn) {
      this->add_op(std::move(name), weight,
                   [fn, positive_arg](FuzzyScalarMachine &m, std::size_t depth)
                       -> std::optional<ScalarExprInfo> {
                     auto sub = m.generate(depth - 1);
                     return ScalarExprInfo{fn(positive_arg(sub)), sub.used_vars,
                                           sub.has_kink};
                   });
    };
    guarded_positive("log", 5, [](auto const &e) { return log(e); });
    guarded_positive("sqrt", 5, [](auto const &e) { return sqrt(e); });
    guarded_positive("log10", 3, [](auto const &e) { return log10(e); });

    // asin/acos/atanh need |u| < 1, and their derivatives blow up at the
    // ends, so the argument is squeezed into [-1/2, 1/2].
    auto bounded_arg = [](ScalarExprInfo const &sub) {
      return make_scalar_constant(scalar_number{rational_t{1, 2}}) *
             sin(sub.expr);
    };
    auto guarded_bounded = [this, bounded_arg](std::string name, int weight,
                                               auto fn) {
      this->add_op(std::move(name), weight,
                   [fn, bounded_arg](FuzzyScalarMachine &m, std::size_t depth)
                       -> std::optional<ScalarExprInfo> {
                     auto sub = m.generate(depth - 1);
                     return ScalarExprInfo{fn(bounded_arg(sub)), sub.used_vars,
                                           sub.has_kink};
                   });
    };
    guarded_bounded("asin", 4, [](auto const &e) { return asin(e); });
    guarded_bounded("acos", 4, [](auto const &e) { return acos(e); });
    guarded_bounded("atanh", 3, [](auto const &e) { return atanh(e); });

    // acosh needs u >= 1 and is singular exactly at 1, so u^2 + 2 keeps a
    // bounded derivative.
    this->add_op("acosh", 3,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   auto arg = sub.expr * sub.expr + make_scalar_constant(2);
                   return ScalarExprInfo{acosh(arg), sub.used_vars,
                                         sub.has_kink};
                 });
  }

  // Branch-selecting ops. Their derivative is correct away from the switch
  // point; verify() detects a stencil that straddles one and reports the
  // sample as unverifiable instead of passing it.
  void register_branching_ops() {
    this->add_op("abs", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{abs(sub.expr), sub.used_vars, true};
                 });

    this->add_op("sign", 3,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return ScalarExprInfo{sign(sub.expr), sub.used_vars, true};
                 });

    this->add_op("max", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   return ScalarExprInfo{
                       max(lhs.expr, rhs.expr),
                       Base::merge_vars(lhs.used_vars, rhs.used_vars), true};
                 });

    this->add_op("min", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   return ScalarExprInfo{
                       min(lhs.expr, rhs.expr),
                       Base::merge_vars(lhs.used_vars, rhs.used_vars), true};
                 });

    // Comparisons evaluate to 0/1 and differentiate to zero; multiplying by
    // a subexpression keeps the result varying so the derivative is not
    // trivially zero everywhere.
    this->add_op("comparison", 5,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate(depth - 1);
                   auto factor = m.generate(depth - 1);
                   fuzzy_detail::uniform_int<int> which(0, 5);
                   expression_holder<scalar_expression> cmp;
                   switch (which(m.rng())) {
                   case 0:
                     cmp = gt(lhs.expr, rhs.expr);
                     break;
                   case 1:
                     cmp = lt(lhs.expr, rhs.expr);
                     break;
                   case 2:
                     cmp = ge(lhs.expr, rhs.expr);
                     break;
                   case 3:
                     cmp = le(lhs.expr, rhs.expr);
                     break;
                   case 4:
                     cmp = eq(lhs.expr, rhs.expr);
                     break;
                   default:
                     cmp = ne(lhs.expr, rhs.expr);
                     break;
                   }
                   auto vars = Base::merge_vars(lhs.used_vars, rhs.used_vars);
                   return ScalarExprInfo{
                       cmp * factor.expr,
                       Base::merge_vars(vars, factor.used_vars), true};
                 });

    this->add_op("if_then_else", 6,
                 [](FuzzyScalarMachine &m,
                    std::size_t depth) -> std::optional<ScalarExprInfo> {
                   auto cond_lhs = m.generate(depth - 1);
                   auto cond_rhs = m.generate(depth - 1);
                   auto then_br = m.generate(depth - 1);
                   auto else_br = m.generate(depth - 1);
                   auto expr = if_then_else(gt(cond_lhs.expr, cond_rhs.expr),
                                            then_br.expr, else_br.expr);
                   auto vars =
                       Base::merge_vars(cond_lhs.used_vars, cond_rhs.used_vars);
                   vars = Base::merge_vars(vars, then_br.used_vars);
                   vars = Base::merge_vars(vars, else_br.used_vars);
                   return ScalarExprInfo{expr, vars, true};
                 });
  }

  // -----------------------------------------------------------------------
  // Verification
  // -----------------------------------------------------------------------
  VerifyResult verify(ScalarExprInfo const &info, ScalarVarEntry const &var,
                      expression_holder<scalar_expression> const &d) {
    std::mt19937 data_rng(this->m_seed + 0x9e3779b9u);
    fuzzy_detail::uniform_real val_dist(0.5, 2.0);

    scalar_evaluator<double> ev;
    struct VarData {
      std::string name;
      double value;
    };
    std::vector<VarData> var_data;

    for (auto const &v : m_vars) {
      double value = val_dist(data_rng);
      ev.set(v.expr, value);
      var_data.push_back({v.name, value});
    }

    double sym_val = ev.apply(d);
    if (!std::isfinite(sym_val)) {
      ++global_unverified();
      return {true, {}};
    }

    double diff_var_value = 0;
    for (auto const &vd : var_data) {
      if (vd.name == var.name) {
        diff_var_value = vd.value;
        break;
      }
    }

    constexpr double h = 1e-5;
    ev.set(var.expr, diff_var_value + h);
    double f_plus = ev.apply(info.expr);
    ev.set(var.expr, diff_var_value - h);
    double f_minus = ev.apply(info.expr);
    ev.set(var.expr, diff_var_value);
    double f_center = ev.apply(info.expr);

    if (!std::isfinite(f_plus) || !std::isfinite(f_minus)) {
      ++global_unverified();
      return {true, {}};
    }

    // A branch-selecting expression is only differentiable away from its
    // switch point. One-sided differences agree to O(h) on a smooth sample
    // and disagree by O(1) across a switch, so this rejects exactly the
    // samples a central difference cannot validate — and only for
    // expressions that contain such an op.
    if (info.has_kink && std::isfinite(f_center)) {
      double left = (f_center - f_minus) / h;
      double right = (f_plus - f_center) / h;
      double scale = std::max({std::abs(left), std::abs(right), 1e-3});
      if (std::abs(left - right) > 0.05 * scale) {
        ++global_kink_skips();
        return {true, {}};
      }
    }

    // Richardson extrapolation of the central difference (error O(h^4)):
    // a rapidly oscillating argument makes the plain O(h^2) truncation
    // error exceed the tolerance without the symbolic derivative being wrong.
    ev.set(var.expr, diff_var_value + 0.5 * h);
    double const f_plus_half = ev.apply(info.expr);
    ev.set(var.expr, diff_var_value - 0.5 * h);
    double const f_minus_half = ev.apply(info.expr);
    ev.set(var.expr, diff_var_value);
    double const d_h = (f_plus - f_minus) / (2.0 * h);
    double const d_half = (f_plus_half - f_minus_half) / h;
    double const num_val = (4.0 * d_half - d_h) / 3.0;

    if (!std::isfinite(num_val)) {
      ++global_unverified();
      return {true, {}};
    }

    // Skip stiff expressions where finite differences are unreliable
    // (e.g., near tan() singularities)
    double mag = std::max(std::abs(sym_val), std::abs(num_val));
    if (mag > 1e5) {
      ++global_unverified();
      return {true, {}};
    }

    constexpr double abs_tol = 1e-6;
    constexpr double rel_tol = 1e-4;

    // Rounding noise of the difference quotient is about eps * |f| / h.
    // When that alone exceeds what the comparison resolves, the sample
    // cannot validate the derivative (a term below the ulp of f vanishes),
    // so it is counted as unverifiable instead of compared.
    double const f_scale =
        std::max({std::abs(f_plus), std::abs(f_minus), std::abs(f_plus_half),
                  std::abs(f_minus_half)});
    double const rounding_noise =
        std::numeric_limits<double>::epsilon() * f_scale / (0.5 * h);
    if (rounding_noise > std::max(abs_tol, rel_tol * mag) ||
        std::abs(d_h - d_half) > 0.1 * std::max(abs_tol, rel_tol * mag)) {
      ++global_unverified();
      return {true, {}};
    }

    double err = std::abs(sym_val - num_val);

    if (err > abs_tol && err > rel_tol * mag) {
      std::ostringstream oss;
      oss << "symbolic vs numerical mismatch: sym=" << sym_val
          << " num=" << num_val << " err=" << err;
      return {false, oss.str()};
    }
    return {true, {}};
  }

  // -----------------------------------------------------------------------
  // Failure reporting
  // -----------------------------------------------------------------------
  void report_failure(std::string const &diagnostic, ScalarExprInfo const &info,
                      ScalarVarEntry const *var = nullptr,
                      expression_holder<scalar_expression> const * = nullptr) {
    std::ostringstream oss;
    oss << "seed=" << this->m_seed << " depth=" << this->m_depth;
    oss << "\n  " << diagnostic;
    if (info.expr.is_valid()) {
      try {
        oss << "\n  expr: " << to_string(info.expr);
      } catch (...) {
        oss << "\n  expr: <print error>";
      }
    }
    if (var)
      oss << "\n  var: " << var->name;
    if (!this->op_trace().empty())
      oss << "\n  ops: " << join(this->op_trace(), " -> ");
    oss << "\n  " << reproduction_command();
    ADD_FAILURE() << oss.str();
  }

  std::string reproduction_command() const {
    if (auto forced = this->forced_reproduction_command())
      return *forced;
    unsigned param =
        (this->m_depth == 4) ? this->m_seed - 20000u : this->m_seed;
    return "To reproduce: ./numsim_tenscas_fuzz_test "
           "--gtest_filter='FuzzyScalarSeeds/FuzzyScalarDiffTest.Depth" +
           std::to_string(this->m_depth) + "/" + std::to_string(param) + "'";
  }
};

} // namespace fuzzy_detail

namespace {

// ===========================================================================
// Value-parameterized test suite
// ===========================================================================
class FuzzyScalarDiffTest : public ::testing::TestWithParam<unsigned> {};

FUZZY_DIFF_TEST_P(FuzzyScalarDiffTest, Depth3, FuzzyScalarMachine, 0, 3)
FUZZY_DIFF_TEST_P(FuzzyScalarDiffTest, Depth4, FuzzyScalarMachine, 20000, 4)

INSTANTIATE_TEST_SUITE_P(FuzzyScalarSeeds, FuzzyScalarDiffTest,
                         ::testing::Range(1u, 101u));

} // namespace
} // namespace numsim::tenscas

#endif // FUZZYSCALARDIFFTEST_H
