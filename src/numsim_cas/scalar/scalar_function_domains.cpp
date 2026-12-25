#include <numsim_cas/scalar/scalar_function_domains.h>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/definedness.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>

namespace numsim::cas {

namespace {
using holder = expression_holder<scalar_expression>;
using traits = domain_traits<scalar_expression>;

// TEMPORARY (removed in the next commit): the uncached scalar walk, compared
// with the generic one on every query.
bool legacy_defined_everywhere(holder const &e);

template <typename... Nodes> bool binary_operands_defined(holder const &e) {
  return ((is_same<Nodes>(e) &&
           legacy_defined_everywhere(e.template get<Nodes>().expr_lhs()) &&
           legacy_defined_everywhere(e.template get<Nodes>().expr_rhs())) ||
          ...);
}

template <typename Nary> bool terms_defined(Nary const &n) {
  for (auto const &kv : n.symbol_map())
    if (!legacy_defined_everywhere(kv.second))
      return false;
  return true;
}

bool legacy_power_defined(scalar_pow const &p) {
  auto const &b = p.expr_lhs();
  if (traits::positive(b))
    return true;
  auto const a = traits::try_numeric(p.expr_rhs());
  if (!a)
    return false;
  bool const nonneg = !numeric_less(*a, scalar_number{0});
  if (detail::pow_integer_exponent(*a))
    return nonneg || traits::nonzero(b);
  return nonneg && traits::nonnegative(b);
}

bool legacy_defined_everywhere(holder const &e) {
  if (traits::try_numeric(e) || is_same<scalar>(e))
    return true;
  if (is_same<scalar_add>(e))
    return terms_defined(e.get<scalar_add>());
  if (is_same<scalar_mul>(e))
    return terms_defined(e.get<scalar_mul>());
  if (is_same<scalar_pow>(e)) {
    auto const &p = e.get<scalar_pow>();
    return legacy_power_defined(p) && legacy_defined_everywhere(p.expr_lhs()) &&
           legacy_defined_everywhere(p.expr_rhs());
  }
  if (scalar_function_table::defined<traits>(e, legacy_defined_everywhere))
    return true;
  return binary_operands_defined<scalar_lt, scalar_gt, scalar_le, scalar_ge,
                                 scalar_eq, scalar_ne, scalar_max, scalar_min>(
      e);
}
} // namespace

bool defined_everywhere(holder const &e) {
  bool const defined = detail::defined_everywhere<traits>(e);
  if (defined != legacy_defined_everywhere(e))
    throw internal_error("defined_everywhere: the generic walk differs from "
                         "the scalar walk");
  return defined;
}

} // namespace numsim::cas
