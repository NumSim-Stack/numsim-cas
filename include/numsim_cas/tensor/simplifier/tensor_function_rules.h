#ifndef TENSOR_FUNCTION_RULES_H
#define TENSOR_FUNCTION_RULES_H

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/rule_facts.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>

// The tensor folds whose result is defined for a singular operand where the
// input is not: each needs an invertible operand.
namespace numsim::cas::tensor_rules {

using traits = domain_traits<tensor_expression>;
using holder = expression_holder<tensor_expression>;

// inv(inv(A)) → A.
using inv_of_inv =
    detail::inverse_pair_rule<traits, tensor_inv,
                              detail::needs<detail::fact_invertible>>;

// pow(pow(A,a),n) → pow(A,a*n) with a < 0 and n < 0.
struct compose_negative_powers {
  using facts = detail::needs<detail::fact_invertible>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t inner, std::int64_t outer) {
    if (inner < 0 && outer < 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// pow(A,a)*pow(A,b) → pow(A,a+b) with a negative exponent and a+b >= 0.
// A*pow(A,-1) → I is the case a+b = 0.
struct merge_negative_power {
  using facts = detail::needs<detail::fact_invertible>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t lhs, std::int64_t rhs) {
    if ((lhs < 0 || rhs < 0) && lhs + rhs >= 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// pow(A,a)*pow(A,-a) → I drops A, so A must be defined, as in the scalar
// rule. No base that reaches it is invertible but undefined today
// (pow(inv(A),-1) is built as inv(pow(A,-1))); it keeps the domains alike.
struct cancel_negative_power {
  using facts = detail::needs<detail::fact_defined>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t lhs, std::int64_t rhs) {
    if ((lhs < 0 || rhs < 0) && lhs + rhs == 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// P:A + Q:A for two projectors on one argument, each of Sym, Skew, Vol and
// Dev: Vol and Dev give Sym:A, Sym and Skew give A. Two negated terms give
// the negated result.
struct projector_pair {
  using facts = detail::needs<>;

  // Whether t is a projector contraction or the negation of one.
  static bool classify(holder const &t);

  // The terms t is a pair with; a sum finds them by key.
  static std::vector<holder> partners(holder const &t);

  static std::optional<detail::rule_match<holder>> match(holder const &a,
                                                         holder const &b);
};

// A projection that annihilates its operand's space (skew of a symmetric
// tensor, vol of a deviatoric one) and det of a provably singular or rank-1
// tensor give a constant and drop the operand: they ask may_drop.
using drops_operand = detail::drop_operand_rule<traits>;

// skew(inv(X)) -> 0 for a symmetric, defined X, invertible or not: X is in
// practice a positive-definite deformation tensor, singular only for wrong
// input. log(C) of a C not known positive definite stays. The match is X.
struct skew_of_symmetric_inverse {
  using facts = detail::needs<detail::fact_defined>;

  static std::optional<detail::rule_guard<holder>> match(holder const &e);
};

// Whether skew(e) may fold to 0 for an e of symmetric space.
inline bool skew_may_drop(holder const &e) {
  if (detail::holds_nonfinite(e))
    return false;
  if (detail::may_drop<traits>(e))
    return true;
  auto const m = skew_of_symmetric_inverse::match(e);
  return m && detail::facts_hold<skew_of_symmetric_inverse, traits>(*m);
}

} // namespace numsim::cas::tensor_rules

// A tensor sum as a factor: where an operand gives its sign and its scalar
// coefficient, a sum gives its sign and its numeric content.
namespace numsim::cas::tensor_detail::simplifier {

using sum_holder = expression_holder<tensor_expression>;

// The sum e as c*S: its sign and its numeric content c taken out. Nothing if
// c is 1 or e is no sum.
[[nodiscard]] std::optional<std::pair<scalar_number, sum_holder>>
sum_factor(sum_holder const &e);

// What sum_factor gave with a content, c other than -1, as the stored c*S or
// -(c*S): the argument of a function that takes a coefficient out.
[[nodiscard]] sum_holder scaled_sum(scalar_number const &c,
                                    sum_holder const &sum);

// c*t for the factor c a sum gave to t. Where t is one plain sum again, alone
// or times a number, the content goes back into it: a number times one sum
// keeps the flat sum.
[[nodiscard]] sum_holder with_factor(scalar_number const &c, sum_holder t);

// A product of the operands that is linear in each, as A*B, otimes or an
// inner product of A and B.
using bilinear_product =
    std::function<sum_holder(sum_holder const &, sum_holder const &)>;

// make(S,B) of a tensor sum S holding kept zeros, on either side: make(R,B)
// of the rest R plus the kept zeros in the shape of the product, as
// c*(r+0*e) is c*r+0*e; nothing for another S or a kept zero B.
[[nodiscard]] std::optional<sum_holder>
kept_zero_terms_out(sum_holder const &lhs, sum_holder const &rhs,
                    bilinear_product const &make);

// make(A,B) with the signs, scalars and tensor-to-scalar factors of A and B
// moved out, make(s*A,B*g) = s*(make(A,B)*g) and make(-A,B) = -make(A,B), so a
// product has one coefficient whatever the bracketing; nullopt if A and B
// have none, if the joined factor folds to zero, if it overflows from finite
// factors (unless moves_overflow) or if make(A,B) is the zero. A sum holding
// kept zeros is first multiplied out by kept_zero_terms_out.
[[nodiscard]] std::optional<sum_holder>
factor_out_scalars(sum_holder const &lhs, sum_holder const &rhs,
                   bilinear_product const &make, bool moves_overflow = false);

} // namespace numsim::cas::tensor_detail::simplifier

#endif // TENSOR_FUNCTION_RULES_H
