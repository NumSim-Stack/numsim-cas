#include <numsim_cas/scalar/scalar_function_domains.h>

#include <numsim_cas/core/simplifier/simplifier_pow.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>

namespace numsim::cas {

namespace {
using holder = expression_holder<scalar_expression>;
using traits = domain_traits<scalar_expression>;

template <typename... Nodes> bool binary_operands_defined(holder const &e) {
  return ((is_same<Nodes>(e) &&
           defined_everywhere(e.template get<Nodes>().expr_lhs()) &&
           defined_everywhere(e.template get<Nodes>().expr_rhs())) ||
          ...);
}

template <typename Nary> bool terms_defined(Nary const &n) {
  for (auto const &kv : n.symbol_map())
    if (!defined_everywhere(kv.second))
      return false;
  return true;
}

// x^a as evaluated: x > 0; x >= 0 with a >= 0; any x with an integer a >= 0;
// x != 0 with an integer a.
bool power_defined(scalar_pow const &p) {
  auto const &b = p.expr_lhs();
  if (traits::positive(b))
    return true;
  auto const a = traits::try_numeric(p.expr_rhs());
  if (!a)
    return false;
  bool const nonneg = !numeric_less(*a, scalar_number{0});
  if (detail::is_integer_exponent_number(*a))
    return nonneg || traits::nonzero(b);
  return nonneg && traits::nonnegative(b);
}
} // namespace

bool defined_everywhere(holder const &e) {
  if (traits::try_numeric(e) || is_same<scalar>(e))
    return true;
  if (is_same<scalar_add>(e))
    return terms_defined(e.get<scalar_add>());
  if (is_same<scalar_mul>(e))
    return terms_defined(e.get<scalar_mul>());
  if (is_same<scalar_pow>(e)) {
    auto const &p = e.get<scalar_pow>();
    return power_defined(p) && defined_everywhere(p.expr_lhs()) &&
           defined_everywhere(p.expr_rhs());
  }
  if (scalar_function_domains::defined<traits>(e, defined_everywhere))
    return true;
  // Piecewise nodes and named expressions are not followed.
  return binary_operands_defined<scalar_lt, scalar_gt, scalar_le, scalar_ge,
                                 scalar_eq, scalar_ne, scalar_max, scalar_min>(
      e);
}

} // namespace numsim::cas
