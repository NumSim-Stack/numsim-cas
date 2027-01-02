#ifndef NUMSIM_TENSCAS_CORE_PRODUCT_RULE_H
#define NUMSIM_TENSCAS_CORE_PRODUCT_RULE_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/simplifier/simplifier_product.h>

#include <iterator>
#include <type_traits>
#include <utility>

namespace numsim::tenscas::detail {

// The product of the factors of `mul` other than the one at `skip`, without
// the coefficient, in normal form; invalid if there is none. Its form can
// differ from the same factors multiplied one by one where the merge of a
// base's powers depends on their order (#682).
template <typename Traits, typename Iterator>
typename Traits::expr_holder_t
product_without(typename Traits::mul_type const &mul, Iterator skip) {
  auto const &factors = mul.symbol_map();
  if (factors.size() == 1)
    return {};
  if (factors.size() == 2)
    return (skip == factors.begin() ? std::next(factors.begin())
                                    : factors.begin())
        ->second;
  return product_form<Traits>::without(mul, skip->first);
}

// sum_i d(f_i) * prod_{j != i} f_j over the factors of `mul`; the caller
// applies the coefficient. Each factor is differentiated once and one whose
// derivative is zero adds no term, so k dependent factors of n cost O(n k).
// `derive(f)` gives nullopt for a zero derivative, `term(rest, d)` combines
// the other factors with one derivative. Invalid if no term remains.
template <typename Traits, typename Derive, typename Term>
auto product_rule(typename Traits::mul_type const &mul, Derive derive,
                  Term term) {
  using derivative_t = typename std::invoke_result_t<
      Derive, typename Traits::expr_holder_t const &>::value_type;
  derivative_t sum;
  auto const &factors = mul.symbol_map();
  for (auto it = factors.begin(); it != factors.end(); ++it) {
    auto d = derive(it->second);
    if (!d)
      continue;
    auto rest = product_without<Traits>(mul, it);
    sum += rest.is_valid() ? derivative_t(term(std::move(rest), std::move(*d)))
                           : std::move(*d);
  }
  return sum;
}

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_PRODUCT_RULE_H
