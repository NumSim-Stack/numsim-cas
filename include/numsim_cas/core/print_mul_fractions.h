#ifndef PRINT_MUL_FRACTIONS_H
#define PRINT_MUL_FRACTIONS_H

#include <algorithm>
#include <iterator>
#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/printer_base.h>
#include <optional>
#include <ranges>
#include <type_traits>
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

// Whether 1/b^k, written as the divisor pow(b,k) or sqrt(b), is read back as
// factor = pow(b,-k). b^k may fold: hypot1(b)^2 is 1+b^2, sign(b)^3 is sign(b).
template <typename Traits>
bool divisor_reads_back(typename Traits::expr_holder_t const &factor,
                        typename Traits::expr_holder_t const &base,
                        scalar_number const &k) {
  if (k == scalar_number{1})
    return true;
  auto const divisor =
      prints_as_root(k) ? sqrt(base) : pow(base, Traits::make_constant(k));
  return pow(divisor, Traits::make_constant(scalar_number{-1})) == factor;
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

  struct split_factor {
    expr_holder_t child;
    std::optional<fraction_entry<expr_holder_t>> divisor;
    bool zero = false;
    bool nested = false;
  };
  // The base under all powers: y for pow(pow(y,-1),-1).
  auto const root = [](expr_holder_t e) {
    while (auto p = is_same_r<pow_type>(e)) {
      auto next = p->get().expr_lhs();
      e = std::move(next);
    }
    return e;
  };
  // A zero base: the number, or the kept zero 0*e, which a product folds too.
  auto const zero_base = [](expr_holder_t const &b) {
    if (Traits::try_numeric(b) == scalar_number{0})
      return true;
    using mul_type = typename Traits::mul_type;
    if constexpr (!std::is_void_v<mul_type>) {
      auto const m = is_same_r<mul_type>(b);
      return m && m->get().coeff().is_valid() &&
             Traits::try_numeric(m->get().coeff()) == scalar_number{0};
    }
    return false;
  };
  std::vector<split_factor> split;
  std::size_t divisors = 0, zeros = 0;
  bool first_power = true;

  for (auto const &child : factors) {
    if (auto pow_expr = is_same_r<pow_type>(child)) {
      auto const &base = pow_expr->get().expr_lhs();
      auto const &exponent = pow_expr->get().expr_rhs();
      // numeric_less, not operator< (which is rank-lexicographic order).
      // A power of a power is a divisor only as its base: pow(pow(y,-1),2)
      // folds, so /pow(pow(y,-1),2) would not read back as pow(pow(y,-1),-2).
      // The double exponent -1.0 stays a factor too: /y reads back as the
      // exact pow(y,-1).
      auto const num = Traits::try_numeric(exponent);
      bool const nested = is_same<pow_type>(base);
      bool const first = num && is_exact(*num) && *num == scalar_number{-1};
      bool const double_first =
          num && !is_exact(*num) && *num == scalar_number{-1};
      if (num && numeric_less(*num, scalar_number{0}) && !double_first &&
          (!nested || first) &&
          divisor_reads_back<Traits>(child, base, -(*num))) {
        bool const zero = zero_base(base);
        split.push_back({child, fraction_entry<expr_holder_t>{base, -(*num)},
                         zero, nested});
        ++divisors;
        zeros += zero ? 1 : 0;
        first_power = is_exact(*num) && *num == scalar_number{-1};
        continue;
      }
    }
    split.push_back({child, std::nullopt});
  }

  // A zero base is read back as the divisor only alone and to the exact power
  // -1: 0*x, pow(0,2) or pow(0,1.0) in a denominator folds. Else it stays a
  // power.
  bool const zero_stays = zeros > 0 && (divisors > 1 || !first_power);
  // A nested divisor next to another divisor of the same base stays a factor:
  // x/(pow(y,-2)*y) reads back as x/pow(y,-1).
  auto const shares_base = [&](split_factor const &f) {
    auto const r = root(f.divisor->base);
    return std::ranges::any_of(split, [&](split_factor const &g) {
      return &g != &f && g.divisor && root(g.divisor->base) == r;
    });
  };
  std::vector<bool> divides;
  divides.reserve(split.size());
  for (auto const &f : split)
    divides.push_back(f.divisor && !(zero_stays && f.zero) &&
                      !(f.nested && shares_base(f)));
  std::vector<expr_holder_t> numerator;
  std::vector<fraction_entry<expr_holder_t>> denominator;
  for (std::size_t i = 0; i < split.size(); ++i) {
    if (divides[i])
      denominator.push_back(std::move(*split[i].divisor));
    else
      numerator.push_back(std::move(split[i].child));
  }
  return {std::move(numerator), std::move(denominator)};
}

// A wrapped scalar factor of a product, split as its own domain prints a
// product: the coefficient and numerator factors, then the reciprocal
// factors. order sorts the factors of a product for print.
template <typename Traits, typename Order>
requires requires { typename Traits::inner_traits; }
auto wrapped_fractions(typename Traits::expr_holder_t const &wrapped,
                       Order order) {
  using inner = typename Traits::inner_traits;
  using holder_t = typename inner::expr_holder_t;
  auto const &scalar =
      wrapped.template get<typename Traits::constant_type>().expr();
  std::vector<holder_t> numerator, factors{scalar};
  if (is_same<typename inner::mul_type>(scalar)) {
    auto const &product = scalar.template get<typename inner::mul_type>();
    if (product.coeff().is_valid())
      numerator.push_back(product.coeff());
    factors = order(product.symbol_map() | std::views::values);
  }
  auto [rest, reciprocals] = partition_mul_fractions<inner>(factors);
  std::ranges::move(rest, std::back_inserter(numerator));
  return std::pair{std::move(numerator), std::move(reciprocals)};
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
