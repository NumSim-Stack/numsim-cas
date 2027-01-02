#ifndef SCALAR_STD_H
#define SCALAR_STD_H

#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_abs.h>
#include <numsim_tenscas/scalar/scalar_acos.h>
#include <numsim_tenscas/scalar/scalar_acosh.h>
#include <numsim_tenscas/scalar/scalar_asin.h>
#include <numsim_tenscas/scalar/scalar_asinh.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/scalar/scalar_atan.h>
#include <numsim_tenscas/scalar/scalar_atanh.h>
#include <numsim_tenscas/scalar/scalar_binary_simplify_fwd.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/scalar/scalar_constant_recognition.h>
#include <numsim_tenscas/scalar/scalar_cos.h>
#include <numsim_tenscas/scalar/scalar_cosh.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_eq.h>
#include <numsim_tenscas/scalar/scalar_exp.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/scalar/scalar_ge.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_gt.h>
#include <numsim_tenscas/scalar/scalar_hypot1.h>
#include <numsim_tenscas/scalar/scalar_if_then_else.h>
#include <numsim_tenscas/scalar/scalar_io.h>
#include <numsim_tenscas/scalar/scalar_le.h>
#include <numsim_tenscas/scalar/scalar_log.h>
#include <numsim_tenscas/scalar/scalar_lt.h>
#include <numsim_tenscas/scalar/scalar_make_constant.h>
#include <numsim_tenscas/scalar/scalar_max.h>
#include <numsim_tenscas/scalar/scalar_min.h>
#include <numsim_tenscas/scalar/scalar_ne.h>
#include <numsim_tenscas/scalar/scalar_negative.h>
#include <numsim_tenscas/scalar/scalar_one.h>
#include <numsim_tenscas/scalar/scalar_power.h>
#include <numsim_tenscas/scalar/scalar_sign.h>
#include <numsim_tenscas/scalar/scalar_sin.h>
#include <numsim_tenscas/scalar/scalar_sinh.h>
#include <numsim_tenscas/scalar/scalar_sqrt.h>
#include <numsim_tenscas/scalar/scalar_tan.h>
#include <numsim_tenscas/scalar/scalar_tanh.h>
#include <numsim_tenscas/scalar/scalar_zero.h>
#include <numsim_tenscas/scalar/simplifier/scalar_function_rules.h>

namespace numsim::tenscas {

[[nodiscard]] std::string
to_string(expression_holder<scalar_expression> const &expr);

/// `expr` printed with the operands of sums and products in `order`.
[[nodiscard]] std::string
to_string(expression_holder<scalar_expression> const &expr,
          print_order const &order);

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto pow(L &&expr_lhs, R &&expr_rhs) {
  require_valid("pow", expr_lhs, expr_rhs);

  // pow(number, number) in its normal form. It runs before the identities so
  // that a double operand gives a double result and a NaN operand NaN.
  if (auto folded = fold_scalar_numeric_pow(expr_lhs, expr_rhs))
    return std::move(*folded);

  // pow(1, x) is 1 for the exact 1; pow(1.0, x) stays
  if (is_constant_one(expr_lhs))
    return get_scalar_one();

  // pow(x, 0) is the one of the exponent's kind: 1, or 1.0 for pow(x, 0.0)
  if (is_constant_zero(expr_rhs)) {
    auto const one = one_of_kind(*detail::try_extract_scalar_number(expr_rhs));
    return is_one(one) ? get_scalar_one()
                       : make_expression<scalar_constant>(one);
  }

  if (is_constant_one(expr_rhs))
    return std::forward<L>(expr_lhs);

  // #310 — positivity inferred lazily on query, not propagated here.
  return binary_scalar_pow_simplify(std::forward<L>(expr_lhs),
                                    std::forward<R>(expr_rhs));
}

template <scalar_expr_holder L, typename R>
requires detail::cas_number<R>
[[nodiscard]] auto pow(L &&expr_lhs, R expr_rhs) {
  return pow(std::forward<L>(expr_lhs),
             detail::tag_invoke(detail::make_constant_fn{},
                                std::type_identity<scalar_expression>{},
                                expr_rhs));
}

namespace scalar_rules {
// Fn(e): the first rule of Fn that fires, otherwise the node.
template <typename Fn, scalar_expr_holder E> auto make_function(E &&e) {
  require_valid(Fn::name.data(), e);
  if (auto r = fold<Fn>(e))
    return *r;
  return make_expression<detail::function_node<traits, Fn>>(std::forward<E>(e));
}
} // namespace scalar_rules

template <scalar_expr_holder E> [[nodiscard]] auto sin(E &&e) {
  return scalar_rules::make_function<detail::fn_sin>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto cos(E &&e) {
  return scalar_rules::make_function<detail::fn_cos>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto tan(E &&e) {
  return scalar_rules::make_function<detail::fn_tan>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto asin(E &&e) {
  return scalar_rules::make_function<detail::fn_asin>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto acos(E &&e) {
  return scalar_rules::make_function<detail::fn_acos>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto atan(E &&e) {
  return scalar_rules::make_function<detail::fn_atan>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto exp(E &&e) {
  return scalar_rules::make_function<detail::fn_exp>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto abs(E &&e) {
  return scalar_rules::make_function<detail::fn_abs>(std::forward<E>(e));
}

// sqrt(e) is pow(e,1/2): the power is simplified, and a power that stays is
// the sqrt node (docs/canonical-spellings.md). A double radicand takes the
// function rules, which fold it to the double root inside the domain.
template <scalar_expr_holder E> [[nodiscard]] auto sqrt(E &&e) {
  require_valid("sqrt", e);
  if (auto const v = detail::try_extract_scalar_number(e); v && !is_exact(*v))
    return scalar_rules::make_function<detail::fn_sqrt>(std::forward<E>(e));
  return pow(std::forward<E>(e), make_scalar_constant(scalar_number{1, 2}));
}

template <scalar_expr_holder E> [[nodiscard]] auto sign(E &&e) {
  return scalar_rules::make_function<detail::fn_sign>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto log(E &&e) {
  return scalar_rules::make_function<detail::fn_log>(std::forward<E>(e));
}

// ─── Comparison free functions (#136) ────────────────────────────────
//
// Each returns a Real *indicator* expression: 1.0 when the comparison
// holds, 0.0 otherwise. This lets `(eps > eps0) * sigma` work directly
// as the damage-activation idiom and gives if_then_else a single
// Real-typed condition.
//
// NB: `eq(a, b)` (CAS comparison node, value-based) is NOT the same as
// `a == b` (structural equality on expression_holder, used for hashing
// and sorting). They live in different namespaces of meaning.
//
// Construction-time simplifications applied in order:
//  1. structural identity → resolves immediately;
//  2. both sides extractable as scalar_number → numeric fold;
//  3. one side numeric + the other side's sign is known via
//     is_{positive,negative,nonnegative,nonpositive} → sign-based fold.
namespace detail {

// Strategy tags — values returned by the per-op sign hook.
enum class comp_reduce { fold_one, fold_zero, no_fold };

// Sign cone collected from the assumption tags on an expression.
// The four flags are not mutually exclusive: a known-zero expression
// has both `nonneg` and `nonpos`; a known-strict-positive has both
// `pos` and `nonneg`. Half-plane meanings:
//   * pos ⇒ value > 0
//   * neg ⇒ value < 0
//   * nonneg ⇒ value ≥ 0
//   * nonpos ⇒ value ≤ 0
struct sign_cone {
  bool pos;
  bool neg;
  bool nonneg;
  bool nonpos;
};

// Build a `sign_cone` with a single `infer_assumptions` call.
// `is_positive(e)` etc. each infer-then-query, so calling all four
// would re-enter the inferred-flag check four times. Here we do it
// once and read the resulting assumption set directly.
inline sign_cone make_sign_cone(expression_holder<scalar_expression> const &e) {
  infer_assumptions(e);
  auto const &a = e.data()->assumptions();
  return {a.contains(positive{}), a.contains(negative{}),
          a.contains(nonnegative{}), a.contains(nonpositive{})};
}

// `lt(a, b) = a < b` — the canonical sign-cone analysis. All other
// op sign hooks are expressed by mirroring this one (swap-arguments
// for gt/ge/le, equality for eq/ne) further down.
//
//   a ≥ 0 AND b ≤ 0  →  a ≥ 0 ≥ b  →  a < b impossible       → fold_0
//   a < 0 AND b ≥ 0  →  a < 0 ≤ b                            → fold_1
//   a ≤ 0 AND b > 0  →  a ≤ 0 < b                            → fold_1
inline comp_reduce lt_signs(sign_cone const &a, sign_cone const &b) {
  if (a.nonneg && b.nonpos)
    return comp_reduce::fold_zero;
  if ((a.neg && b.nonneg) || (a.nonpos && b.pos))
    return comp_reduce::fold_one;
  return comp_reduce::no_fold;
}

// eq(a, b) folds when the sign cones force the values to differ.
// One side strictly outside an inclusive interval containing the
// other is enough.
inline bool eq_signs_force_unequal(sign_cone const &a, sign_cone const &b) {
  return (a.pos && b.nonpos) || (a.nonneg && b.neg) || (a.nonpos && b.pos) ||
         (a.neg && b.nonneg);
}

inline comp_reduce flip_fold(comp_reduce r) {
  switch (r) {
  case comp_reduce::fold_one:
    return comp_reduce::fold_zero;
  case comp_reduce::fold_zero:
    return comp_reduce::fold_one;
  case comp_reduce::no_fold:
    return comp_reduce::no_fold;
  }
  return comp_reduce::no_fold;
}

// cmp(a, b) → 0 or 1, decided by the numbers, by identity or by the signs.
// Two numbers fold, ±inf too (inf > 2 is 1); a NaN number on either side
// gives NaN, as the evaluator does. The operands are guarded otherwise: an inf
// or NaN in them may break the facts, (exp(inf*x) > 0) is 0 for a negative x.
template <typename Op> struct comparison_fold {
  using holder = expression_holder<scalar_expression>;
  using facts = detail::needs<detail::fact_defined>;

  static std::optional<detail::rule_match<holder>>
  match(holder const &lhs, holder const &rhs, Op const &op) {
    auto const fold = [&](bool holds) {
      return detail::rule_match<holder>{
          {{{lhs, rhs}}}, holds ? get_scalar_one() : get_scalar_zero()};
    };
    auto na = try_extract_scalar_number(lhs);
    auto nb = try_extract_scalar_number(rhs);
    if ((na && detail::is_nan(*na)) || (nb && detail::is_nan(*nb)))
      return detail::rule_match<holder>{
          {}, make_scalar_constant(std::numeric_limits<double>::quiet_NaN())};
    if (na && nb) {
      return detail::rule_match<holder>{
          {}, op.from_numeric(*na, *nb) ? get_scalar_one() : get_scalar_zero()};
    }
    if (lhs == rhs)
      return fold(op.identity_holds);
    switch (op.from_signs(make_sign_cone(lhs), make_sign_cone(rhs))) {
    case comp_reduce::fold_one:
      return fold(true);
    case comp_reduce::fold_zero:
      return fold(false);
    case comp_reduce::no_fold:
      break;
    }
    return std::nullopt;
  }
};

// e as c*u for a real number c whose double is finite and not 0: a product's
// coefficient, -u, or the content of a sum, the numbers sign(c*u) =
// sign(c)*sign(u) takes out. inf*u has no sign at u = 0, where it is nan.
template <typename Traits, typename Holder>
std::optional<std::pair<scalar_number, Holder>>
scaled_operand(Holder const &e) {
  auto split = split_coefficient<Traits>(e);
  if (!split)
    split = numeric_operand<Traits>(e);
  if (!split)
    return std::nullopt;
  // c as the evaluator reads it: 10^400 is inf and 10^-400 is 0, so c*u
  // gives inf*0 or 0*inf somewhere and has no sign to take out.
  auto const value = std::visit(
      [](auto const &v) -> std::optional<double> {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, std::complex<double>>)
          return std::nullopt;
        else if constexpr (std::is_same_v<V, rational_t> ||
                           std::is_same_v<V, big_exact>)
          return v.to_double();
        else
          return static_cast<double>(v);
      },
      split->first.raw());
  if (!value || !std::isfinite(*value) || *value == 0)
    return std::nullopt;
  return split;
}

// Generic comparison constructor. Op carries:
//   * `node_type` — the node to construct on no-fold;
//   * `identity_holds` — what `cmp(x, x)` should fold to;
//   * `from_numeric(a, b)` → bool — numeric meaning;
//   * `from_signs(lhs_cone, rhs_cone)` → comp_reduce;
//   * `mirrored` — the op of the swapped or of the negated operands.
template <typename Op, scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] expression_holder<scalar_expression>
make_comparison(L &&lhs, R &&rhs, Op op) {
  require_valid("comparison", lhs, rhs);

  using holder = expression_holder<scalar_expression>;
  if (auto r = detail::apply_rule<comparison_fold<Op>,
                                  domain_traits<scalar_expression>>(
          holder{lhs}, holder{rhs}, op))
    return std::move(*r);

  // The zero goes to the right: cmp(0, e) = mirrored(e, 0). Then
  // cmp(c*u, 0) = cmp(u, 0) for a number c > 0, and mirrored(u, 0) for c < 0:
  // heaviside(-x), (0 >= x) and (x <= 0) are one form.
  auto const is_zero = [](holder const &e) {
    auto const v = try_extract_scalar_number(e);
    return v && *v == scalar_number{0};
  };
  if (is_zero(lhs))
    return make_comparison(holder{rhs}, holder{lhs}, typename Op::mirrored{});
  if (is_zero(rhs)) {
    if (auto split = scaled_operand<domain_traits<scalar_expression>>(lhs)) {
      if (numeric_less(split->first, scalar_number{0}))
        return make_comparison(std::move(split->second), holder{rhs},
                               typename Op::mirrored{});
      return make_comparison(std::move(split->second), holder{rhs}, op);
    }
  }

  return make_expression<typename Op::node_type>(std::forward<L>(lhs),
                                                 std::forward<R>(rhs));
}

// ─── Six op strategies, derived from `lt` and `eq` ──────────────────
// `gt(a,b) = lt(b,a)`. `le(a,b) = !lt(b,a)` (wait — actually
// `le(a,b) = a ≤ b = !(a > b) = !lt(b,a)`. So le inverts gt's truth).
// `ge(a,b) = !lt(a,b)`. `ne` inverts `eq`.

struct gt_op;
struct le_op;
struct ge_op;

struct lt_op {
  using node_type = scalar_lt;
  using mirrored = gt_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = false;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return numeric_less(a, b);
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return lt_signs(a, b);
  }
};

struct gt_op {
  using node_type = scalar_gt;
  using mirrored = lt_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = false;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return lt_op::from_numeric(b, a);
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return lt_signs(b, a);
  }
};

struct le_op {
  using node_type = scalar_le;
  using mirrored = ge_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = true;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return !gt_op::from_numeric(a, b);
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return flip_fold(lt_signs(b, a)); // !gt
  }
};

struct ge_op {
  using node_type = scalar_ge;
  using mirrored = le_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = true;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return !lt_op::from_numeric(a, b);
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return flip_fold(lt_signs(a, b)); // !lt
  }
};

struct eq_op {
  using node_type = scalar_eq;
  using mirrored = eq_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = true;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return a == b;
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return eq_signs_force_unequal(a, b) ? comp_reduce::fold_zero
                                        : comp_reduce::no_fold;
  }
};

struct ne_op {
  using node_type = scalar_ne;
  using mirrored = ne_op; // cmp(a, b) = mirrored(b, a)
  static constexpr bool identity_holds = false;
  static bool from_numeric(scalar_number const &a, scalar_number const &b) {
    return !eq_op::from_numeric(a, b);
  }
  static comp_reduce from_signs(sign_cone const &a, sign_cone const &b) {
    return eq_signs_force_unequal(a, b) ? comp_reduce::fold_one
                                        : comp_reduce::no_fold;
  }
};

} // namespace detail

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto lt(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::lt_op{});
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto gt(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::gt_op{});
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto le(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::le_op{});
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto ge(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::ge_op{});
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto eq(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::eq_op{});
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto ne(L &&lhs, R &&rhs) {
  return detail::make_comparison(std::forward<L>(lhs), std::forward<R>(rhs),
                                 detail::ne_op{});
}

// ─── Min / max (#137) ────────────────────────────────────────────────
// max(a, b) and min(a, b) with construction-time folds:
//   max(x, x) → x                       (idempotent on equal operands)
//   max(numeric, numeric) → numeric     (constant folding)
//   min(x, x) → x
//   min(numeric, numeric) → numeric
//   max(NaN, x), min(x, NaN) → NaN      (in either position)
// The constant-fold path reuses `try_extract_scalar_number` from the pow
// helper above — same pattern as pow's numeric folding. No deeper folds
// like max(0, max(x, 0)) → max(x, 0) yet; those go in a future
// simplifier pass.

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto max(L &&lhs, R &&rhs) {
  require_valid("max", lhs, rhs);
  // max(x, x) → x
  if (lhs == rhs)
    return std::forward<L>(lhs);
  // Constant folding
  auto lval = detail::try_extract_scalar_number(lhs);
  auto rval = detail::try_extract_scalar_number(rhs);
  // A NaN operand has no order: the result is NaN wherever it stands.
  if (lval && detail::is_nan(*lval))
    return std::forward<L>(lhs);
  if (rval && detail::is_nan(*rval))
    return std::forward<R>(rhs);
  if (lval && rval) {
    if (numeric_less(*lval, *rval))
      return std::forward<R>(rhs);
    return std::forward<L>(lhs);
  }
  // Canonical order: sort by hash so max(x, y) and max(y, x) build the
  // same node. Mathematically max is commutative; without this
  // canonicalisation the two would have different structural hashes
  // (verified during #137 review) and downstream rules like
  // "max(a, b) + max(b, a) → 2*max(a, b)" would never fire.
  if (lhs.get().hash_value() > rhs.get().hash_value())
    return make_expression<scalar_max>(std::forward<R>(rhs),
                                       std::forward<L>(lhs));
  return make_expression<scalar_max>(std::forward<L>(lhs),
                                     std::forward<R>(rhs));
}

template <scalar_expr_holder L, scalar_expr_holder R>
[[nodiscard]] auto min(L &&lhs, R &&rhs) {
  require_valid("min", lhs, rhs);
  // min(x, x) → x
  if (lhs == rhs)
    return std::forward<L>(lhs);
  // Constant folding
  auto lval = detail::try_extract_scalar_number(lhs);
  auto rval = detail::try_extract_scalar_number(rhs);
  // A NaN operand has no order: the result is NaN wherever it stands.
  if (lval && detail::is_nan(*lval))
    return std::forward<L>(lhs);
  if (rval && detail::is_nan(*rval))
    return std::forward<R>(rhs);
  if (lval && rval) {
    if (numeric_less(*lval, *rval))
      return std::forward<L>(lhs);
    return std::forward<R>(rhs);
  }
  // Canonical order — see max() above for rationale.
  if (lhs.get().hash_value() > rhs.get().hash_value())
    return make_expression<scalar_min>(std::forward<R>(rhs),
                                       std::forward<L>(lhs));
  return make_expression<scalar_min>(std::forward<L>(lhs),
                                     std::forward<R>(rhs));
}

template <scalar_expr_holder E> [[nodiscard]] auto log10(E &&e) {
  expression_holder<scalar_expression> ten =
      make_expression<scalar_constant>(scalar_number{10});
  expression_holder<scalar_expression> log_ten =
      make_expression<scalar_log>(std::move(ten));
  return log(std::forward<E>(e)) / std::move(log_ten);
}

template <scalar_expr_holder E> [[nodiscard]] auto sinh(E &&e) {
  return scalar_rules::make_function<detail::fn_sinh>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto cosh(E &&e) {
  return scalar_rules::make_function<detail::fn_cosh>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto tanh(E &&e) {
  return scalar_rules::make_function<detail::fn_tanh>(std::forward<E>(e));
}

// asinh, acosh and atanh are nodes: log(x + sqrt(x^2 + 1)) cancels for x < 0,
// log(x + sqrt(x^2 - 1)) loses digits near 1 and overflows above 1e154, and
// log((1 + x)/(1 - x))/2 loses digits near 0.
template <scalar_expr_holder E> [[nodiscard]] auto asinh(E &&e) {
  return scalar_rules::make_function<detail::fn_asinh>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto acosh(E &&e) {
  return scalar_rules::make_function<detail::fn_acosh>(std::forward<E>(e));
}

template <scalar_expr_holder E> [[nodiscard]] auto atanh(E &&e) {
  return scalar_rules::make_function<detail::fn_atanh>(std::forward<E>(e));
}

// sqrt(x^2 + 1) as a node evaluated by std::hypot(x, 1): x^2 overflows for
// |x| > sqrt(DBL_MAX).
template <scalar_expr_holder E> [[nodiscard]] auto hypot1(E &&e) {
  return scalar_rules::make_function<detail::fn_hypot1>(std::forward<E>(e));
}

// ─── if_then_else (#135) ─────────────────────────────────────────────
// Piecewise scalar selection: cond != 0 ? then : else. The condition
// is a scalar evaluating to 0.0 for false and any non-zero value
// (canonically 1.0) for true — matching the indicator-value
// convention of #136's comparison nodes.
//
// Construction-time simplifications:
//   if_then_else(scalar_zero, a, b) → b
//   if_then_else(scalar_one, a, b)  → a
//   if_then_else(scalar_constant{c}, a, b) → a if c != 0 else b
//   if_then_else(NaN, a, b) → NaN
//   if_then_else(cond, a, a) → a   (then and else identical)
template <scalar_expr_holder Cond, scalar_expr_holder Then,
          scalar_expr_holder Else>
[[nodiscard]] auto if_then_else(Cond &&cond, Then &&then_expr,
                                Else &&else_expr) {
  require_valid("if_then_else", cond, then_expr, else_expr);
  // Constant-condition folds
  if (is_same<scalar_zero>(cond))
    return std::forward<Else>(else_expr);
  if (is_same<scalar_one>(cond))
    return std::forward<Then>(then_expr);
  if (auto cval = detail::try_extract_scalar_number(cond)) {
    // A NaN condition picks no branch: the result is NaN.
    if (detail::is_nan(*cval))
      return expression_holder<scalar_expression>{std::forward<Cond>(cond)};
    return (*cval == scalar_number{0}) ? std::forward<Else>(else_expr)
                                       : std::forward<Then>(then_expr);
  }
  // Identical branches collapse regardless of cond
  if (then_expr == else_expr)
    return std::forward<Then>(then_expr);
  return make_expression<scalar_if_then_else>(std::forward<Cond>(cond),
                                              std::forward<Then>(then_expr),
                                              std::forward<Else>(else_expr));
}

// ─── Macauley bracket / ramp / Heaviside (#138) ──────────────────────
// Constitutive-modelling primitives, all composed from the existing
// (max/min/comparison/sqrt/pow) primitives — no dedicated AST nodes,
// mirroring the hyperbolic-functions approach from PR #123.

/**
 * @brief Macauley positive part: `<e>+ = max(e, 0)`.
 *
 * Standard in damage activation, ramp yield surfaces, contact pressure.
 * Returns 0 when e ≤ 0 and e otherwise. Differentiation goes through
 * the underlying `max()` and throws until `if_then_else` (#135) lands;
 * see `scalar_max`'s diff overload.
 *
 * Construction-time fold: `macauley_plus(-e) → macauley_minus(e)`
 * (factored through `scalar_negative` detection).
 */
template <scalar_expr_holder E> [[nodiscard]] auto macauley_plus(E &&e) {
  // <-x>+ = max(-x, 0) = -min(x, 0) = <x>-. Pull negations out so
  // chain rules see the simpler ramp pair.
  if (is_same<scalar_negative>(e))
    return -min(e.template get<scalar_negative>().expr(), get_scalar_zero());
  // Idempotence: <<x>+>+ = <x>+. The positive part is non-negative
  // by construction, so applying the bracket again is a no-op.
  //
  // Trigger is structural, not semantic: we detect "any max with 0
  // as one operand", which is a SUPERSET of true Macauley brackets
  // (since macauley_plus has no dedicated AST node). User-built
  // `max(some_nonneg_quantity, 0)` also matches and short-circuits.
  // The simplification is still mathematically correct in that
  // broader case — a max with 0 is always nonneg, and applying
  // `<·>+` to a nonneg value is the identity — but the trigger is
  // worth knowing about for anyone debugging fold behavior.
  if (is_same<scalar_max>(e)) {
    auto const &m = e.template get<scalar_max>();
    if (is_same<scalar_zero>(m.expr_lhs()) ||
        is_same<scalar_zero>(m.expr_rhs()))
      return std::forward<E>(e);
  }
  return max(std::forward<E>(e), get_scalar_zero());
}

/**
 * @brief Macauley negative part: `<e>- = -min(e, 0)`.
 *
 * Symmetric to `macauley_plus` in role, but with an important asymmetry
 * in idempotence (see below). Used for plastic dissipation rate,
 * negative-stress contributions, asymmetric damage.
 *
 * ## Idempotence asymmetry vs. `macauley_plus`
 *
 * `macauley_plus` folds `<<x>+>+ → <x>+` because the positive part is
 * nonnegative and `<·>+` applied to a nonnegative argument is the
 * identity. The negative part has *no* corresponding fold, because
 * applying `<·>-` twice gives identically zero, NOT `<x>-`:
 *
 *     <x>-  = max(0, -x)    ≥ 0 for all x
 *     <<x>->- = max(0, -<x>-) = max(0, nonpositive) = 0
 *
 * The evaluator handles this correctly (the inner `-min(x, 0)` ≥ 0,
 * so the outer `min(·, 0) = 0`, and `-0 = 0`); we just don't emit a
 * dedicated symbolic-form fold. Adding one would require either an
 * assumption-aware `min(nonneg, 0) → 0` rule at construction time, or
 * a dedicated `macauley_minus` AST node — both out of scope here.
 */
template <scalar_expr_holder E> [[nodiscard]] auto macauley_minus(E &&e) {
  // <-x>- = -min(-x, 0) = max(x, 0) = <x>+.
  if (is_same<scalar_negative>(e))
    return max(e.template get<scalar_negative>().expr(), get_scalar_zero());
  return -min(std::forward<E>(e), get_scalar_zero());
}

/**
 * @brief Heaviside step function: `0 if e < 0, 1 otherwise`.
 *
 * Implemented via `ge(e, 0)` — the comparison node from #136 returns
 * 1.0 if its first operand is ≥ its second, 0.0 otherwise. This gives
 * the standard right-continuous step (H(0) = 1).
 *
 * A number factor comes out of e as it does from sign(e):
 * `heaviside(2*x)` is `heaviside(x)`, and `heaviside(-x)` is `x <= 0`, the
 * form of `0 >= x`, which is 1 at x = 0, unlike `1 - heaviside(x)`.
 *
 * The issue body originally suggested implementing this via
 * `if_then_else` (#135). Using `ge` instead removes the #135
 * dependency and produces the same evaluation result; a future
 * simplifier rule could canonicalise both representations to the
 * same comparison-indicator form, but no such rule exists today.
 */
template <scalar_expr_holder E> [[nodiscard]] auto heaviside(E &&e) {
  return ge(std::forward<E>(e), get_scalar_zero());
}

/**
 * @brief Smoothed Macauley positive part: `(e + sqrt(e² + ε²)) / 2`.
 *
 * `C^∞` regularisation of `<e>+ = max(e, 0)`. As `ε → 0` it recovers
 * the non-smooth Macauley bracket; for nonzero `ε` the second-order
 * derivative exists everywhere (useful for Newton-style solvers that
 * choke on the kink at `e = 0`).
 *
 * Construction-time fold: when `eps` is literally `scalar_zero`, the
 * formula collapses to `(e + sqrt(e²)) / 2 = (e + |e|) / 2 = <e>+`,
 * but `sqrt(e²)` doesn't auto-fold to `abs(e)` and there's no
 * downstream rule to collapse `(e + abs(e)) / 2 → max(e, 0)`. Detect
 * the zero-eps case explicitly and delegate to `macauley_plus(e)`
 * so a user passing the limit value gets the non-smooth bracket
 * directly.
 */
template <scalar_expr_holder E, scalar_expr_holder Eps>
[[nodiscard]] auto smoothed_macauley(E const &e, Eps const &eps) {
  if (is_same<scalar_zero>(eps))
    return macauley_plus(e);
  expression_holder<scalar_expression> two =
      make_expression<scalar_constant>(scalar_number{2});
  return (e + sqrt(pow(e, 2) + pow(eps, 2))) / std::move(two);
}

} // namespace numsim::tenscas

#endif // SCALAR_STD_H
