#ifndef NUMSIM_CAS_CORE_PRODUCT_RULE_H
#define NUMSIM_CAS_CORE_PRODUCT_RULE_H

#include <numsim_cas/basic_functions.h>

#include <iterator>
#include <type_traits>
#include <utility>

namespace numsim::cas::detail {

// The product of the factors of `mul` other than the one at `skip`, without
// the coefficient; invalid if there is none. A product in normal form stays
// in normal form when a factor leaves it, so one copy and one erase build it.
template <typename Traits, typename Iterator>
typename Traits::expr_holder_t
product_without(typename Traits::mul_type const &mul, Iterator skip) {
  using mul_type = typename Traits::mul_type;
  auto const &factors = mul.symbol_map();
  if (factors.size() == 1)
    return {};
  if (factors.size() == 2)
    return (skip == factors.begin() ? std::next(factors.begin())
                                    : factors.begin())
        ->second;
  auto rest = make_expression<mul_type>(mul);
  auto &node = rest.template get<mul_type>();
  node.erase_term(skip->first);
  node.set_coeff({});
  return rest;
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

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_PRODUCT_RULE_H
