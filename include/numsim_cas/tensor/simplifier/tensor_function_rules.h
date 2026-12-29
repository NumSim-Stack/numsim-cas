#ifndef TENSOR_FUNCTION_RULES_H
#define TENSOR_FUNCTION_RULES_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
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

// pow(A,a)*pow(A,-a) → I drops A, defined or not, unless A holds an inf or
// NaN number, as in the scalar rule.
struct cancel_negative_power {
  using facts = detail::needs<detail::fact_defined>;

  static std::optional<detail::rule_guard<holder>>
  match(holder const &base, std::int64_t lhs, std::int64_t rhs) {
    if ((lhs < 0 || rhs < 0) && lhs + rhs == 0)
      return detail::rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// The core T of a term T, c*T, -T or -(c*T), read without building a node.
holder const &unscaled(holder const &t);

// The projections of one argument X as a linear family: a term P:X for P of
// vol, dev, skew or sym, and X itself, in the basis vol, dev, skew. The order
// of the table is the order a tie between two spellings goes by: the
// orthogonal parts first, sym and X only where they save a term.
struct projector_family {
  using facts = detail::needs<>;

  struct member_row {
    std::string_view projection; // empty for X
    std::array<int, 3> row;
  };
  static constexpr std::array<member_row, 5> members{{{"vol", {1, 0, 0}},
                                                      {"dev", {0, 1, 0}},
                                                      {"skew", {0, 0, 1}},
                                                      {"sym", {1, 1, 0}},
                                                      {"", {1, 1, 1}}}};
  static constexpr auto rows = [] {
    std::array<std::array<int, 3>, members.size()> r{};
    for (std::size_t m = 0; m < members.size(); ++m)
      r[m] = members[m].row;
    return r;
  }();

  // The member that is X itself.
  static constexpr std::size_t by_key = [] {
    std::size_t m = 0;
    while (!members[m].projection.empty())
      ++m;
    return m;
  }();

  // A sum that held a member may hold this kind; see implied_child_kind.
  using marker = tensor_projector;

  // The member and the argument of a term c*P:X or its negation, read
  // without building a node; nothing for any other term, X included.
  static std::optional<std::pair<std::size_t, holder>> member(holder const &t);

  // X for a term c*X or its negation that may be the by-key member of a
  // family: a rank-2 tensor that is no member and no sum.
  static std::optional<holder> key_of(holder const &t);

  // Member m on X as a sum stores it; none for X that is a sum, which a sum
  // stores flat (#709), or not of rank 2, which key_of does not note: X is
  // then not read back.
  static holder core(std::size_t m, holder const &x);

  // Member m on X as the projector functions build it; for X not of rank 2,
  // the projection of its first index pair.
  static holder make(std::size_t m, holder const &x);
};

} // namespace numsim::cas::tensor_rules

// A tensor sum as a factor: where an operand gives its sign and its scalar
// coefficient, a sum gives its sign and its numeric content.
namespace numsim::cas::tensor_detail::simplifier {

using sum_holder = expression_holder<tensor_expression>;

// The sum e as c*S: its sign and its numeric content c taken out. Nothing if
// c is 1 or e is no sum.
[[nodiscard]] std::optional<std::pair<scalar_number, sum_holder>>
sum_factor(sum_holder const &e);

// c*S for a number c other than 0 and a sum S: the sum of c*t over the
// terms t of S, as a number times one sum is stored.
[[nodiscard]] sum_holder
distributed(expression_holder<scalar_expression> const &c,
            tensor_add const &sum);

// c*t for the factor c a sum gave to t.
[[nodiscard]] sum_holder with_factor(scalar_number const &c, sum_holder t);

// A product of the operands that is linear in each, as A*B, otimes or an
// inner product of A and B.
using bilinear_product =
    std::function<sum_holder(sum_holder const &, sum_holder const &)>;

// make(A,B) with the signs, scalars and tensor-to-scalar factors of A and B
// moved out, make(s*A,B*g) = s*(make(A,B)*g) and make(-A,B) = -make(A,B), so a
// product has one coefficient whatever the bracketing; nullopt if A and B
// have none, if the joined factor folds to zero, if it overflows from finite
// factors (unless moves_overflow) or if make(A,B) is the zero.
[[nodiscard]] std::optional<sum_holder>
factor_out_scalars(sum_holder const &lhs, sum_holder const &rhs,
                   bilinear_product const &make, bool moves_overflow = false);

} // namespace numsim::cas::tensor_detail::simplifier

#endif // TENSOR_FUNCTION_RULES_H
