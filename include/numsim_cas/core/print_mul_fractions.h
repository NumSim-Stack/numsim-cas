#ifndef PRINT_MUL_FRACTIONS_H
#define PRINT_MUL_FRACTIONS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/printer_base.h>
#include <optional>
#include <utility>
#include <vector>

namespace numsim::cas {

template <typename ExprHolder> struct fraction_entry {
  ExprHolder base;
  scalar_number pos_exponent;
};

// The exponent 1/2 of a denominator, printed as sqrt(b) as the node is
// spelled (docs/canonical-spellings.md).
inline bool prints_as_root(scalar_number const &k) {
  return is_exact(k) && k == scalar_number{1, 2};
}

// A pole 0^(-1/2) stays in the numerator: 1/sqrt(0) would read back as 1/0.
inline bool zero_root(std::optional<scalar_number> const &base,
                      scalar_number const &k) {
  return base && *base == scalar_number{0} && prints_as_root(k);
}

// Splits the factors of a product into numerator and denominator, keeping the
// order of `factors` in both.
template <typename Traits, typename Factors>
requires basic_expression_domain<typename Traits::expression_type>
auto partition_mul_fractions(Factors const &factors)
    -> std::pair<std::vector<typename Traits::expr_holder_t>,
                 std::vector<fraction_entry<typename Traits::expr_holder_t>>> {
  using expr_holder_t = typename Traits::expr_holder_t;
  using pow_type = typename Traits::pow_type;

  std::vector<expr_holder_t> numerator;
  std::vector<fraction_entry<expr_holder_t>> denominator;

  for (auto const &child : factors) {
    if (auto pow_expr = is_same_r<pow_type>(child)) {
      auto const &exponent = pow_expr->get().expr_rhs();
      // numeric_less, not operator< (which is rank-lexicographic order)
      auto const &base = pow_expr->get().expr_lhs();
      if (auto num = Traits::try_numeric(exponent);
          num && numeric_less(*num, scalar_number{0}) &&
          !zero_root(Traits::try_numeric(base), -(*num))) {
        denominator.push_back({base, -(*num)});
        continue;
      }
    }
    numerator.push_back(child);
  }

  return {std::move(numerator), std::move(denominator)};
}

// Prints the denominator of a product: b, sqrt(b), pow(b,k) or
// (b1*pow(b2,k)).
template <typename Stream, typename ExprHolder, typename Apply>
void print_denominator(Stream &out,
                       std::vector<fraction_entry<ExprHolder>> const &denom,
                       Apply apply) {
  const bool multi = denom.size() > 1;
  if (multi)
    out << "(";
  for (std::size_t i = 0; i < denom.size(); ++i) {
    if (i > 0)
      out << "*";
    if (prints_as_root(denom[i].pos_exponent)) {
      out << "sqrt(";
      apply(denom[i].base, Precedence::None);
      out << ")";
    } else if (denom[i].pos_exponent != scalar_number{1}) {
      out << "pow(";
      apply(denom[i].base, Precedence::None);
      out << "," << denom[i].pos_exponent << ")";
    } else {
      apply(denom[i].base, Precedence::Division_RHS);
    }
  }
  if (multi)
    out << ")";
}

} // namespace numsim::cas

#endif // PRINT_MUL_FRACTIONS_H
