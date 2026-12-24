#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>

#include <algorithm>
#include <optional>
#include <ranges>
#include <utility>

namespace numsim::cas::detail {

// The number a wrapped scalar gives a product: w(c*s) gives c and w(-s) gives
// -1, keeping w(s), split as the scalar sign and abs rules split.
template <typename Inner> struct product_number {
  using holder = typename Inner::expr_holder_t;

  static scalar_number join(scalar_number const &a, scalar_number const &b) {
    return a * b;
  }

  // Whether s has such a number; builds nothing.
  static bool holds(holder const &s) {
    if (is_same<typename Inner::negative_type>(s))
      return true;
    auto const *mul = as<typename Inner::mul_type>(s);
    if (!mul || !mul->coeff().is_valid())
      return false;
    auto const c = Inner::try_numeric(mul->coeff());
    return c && *c != scalar_number{1} && *c != scalar_number{-1};
  }

  static std::pair<scalar_number, holder> split(holder s) {
    scalar_number c{1};
    if (auto const *n = as<typename Inner::negative_type>(s)) {
      c = -c;
      s = holder{n->expr()};
    }
    if (auto const p = split_coefficient<Inner>(s)) {
      c = c * p->first;
      s = p->second;
    }
    return {c, std::move(s)};
  }
};

// The number a wrapped scalar gives a sum: w(c+s) gives c and w(-(c+s))
// gives -c, keeping w(s) or w(-s).
template <typename Inner> struct sum_number {
  using holder = typename Inner::expr_holder_t;
  using add_type = typename Inner::add_type;

  static scalar_number join(scalar_number const &a, scalar_number const &b) {
    return a + b;
  }

  static bool holds(holder const &s) {
    auto const *add = as<add_type>(sum_of(s));
    return add && add->coeff().is_valid() &&
           Inner::try_numeric(add->coeff()).has_value();
  }

  // The rest is s minus the number, built by the scalar -, so it has the
  // form every scalar sum has.
  static std::pair<scalar_number, holder> split(holder const &s) {
    auto const &sum = sum_of(s).template get<add_type>();
    auto c = *Inner::try_numeric(sum.coeff());
    bool const negated = is_same<typename Inner::negative_type>(s);
    if (negated)
      c = -c;
    auto rest = s - Inner::make_constant(c);
    // A number that does not cancel (inf, NaN) is taken off the node instead.
    if (holds(rest)) {
      rest = make_expression<add_type>(sum);
      rest.template get<add_type>().set_coeff({});
      rest = finalize_add<Inner>(std::move(rest));
      if (negated)
        rest = -rest;
    }
    return {c, std::move(rest)};
  }

private:
  static holder const &sum_of(holder const &s) {
    auto const *n = as<typename Inner::negative_type>(s);
    return n ? n->expr() : s;
  }
};

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H
