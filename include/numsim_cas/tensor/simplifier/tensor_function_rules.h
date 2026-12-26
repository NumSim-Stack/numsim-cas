#ifndef TENSOR_FUNCTION_RULES_H
#define TENSOR_FUNCTION_RULES_H

#include <cstdint>
#include <optional>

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

// pow(pow(A,a),n) → pow(A,a*n) with a < 0 and n < 0. As in the scalar
// rule, A must also be defined.
struct compose_negative_powers {
  using facts = detail::needs<detail::fact_invertible, detail::fact_defined>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t inner, std::int64_t outer) {
    if (inner < 0 && outer < 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// pow(A,a)*pow(A,b) → pow(A,a+b) with a negative exponent and a+b >= 0.
// A*pow(A,-1) → I is the case a+b = 0, which drops A, so A must also be
// defined.
struct merge_negative_power {
  using facts = detail::needs<detail::fact_invertible, detail::fact_defined>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t lhs, std::int64_t rhs) {
    if ((lhs < 0 || rhs < 0) && lhs + rhs >= 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

} // namespace numsim::cas::tensor_rules

#endif // TENSOR_FUNCTION_RULES_H
