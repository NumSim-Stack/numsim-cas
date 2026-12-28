#include <numsim_cas/substitution_guard.h>

#include <numsim_cas/core/contains_expression.h>
#include <numsim_cas/scalar/scalar.h>
#include <numsim_cas/scalar/visitors/scalar_substitution.h>
#include <numsim_cas/tensor/tensor.h>
#include <numsim_cas/tensor/visitors/tensor_substitution.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <string>
#include <type_traits>

namespace numsim::cas::detail {

namespace {

// No parsed name starts with a control character, so the copy cannot meet
// another symbol of the pattern.
std::string fresh_name(std::string const &name) { return "\x1f" + name; }

// The unchecked typed call: the copy itself is not a user substitution.
template <class Base>
expression_holder<Base> free_copy(expression_holder<Base> e,
                                  assumed_symbols const &found) {
  if (found.scalars.empty() && found.tensors.empty())
    return {};
  for (auto const &s : found.scalars)
    e = substitute(
        std::type_identity<Base>{}, std::type_identity<scalar_expression>{}, e,
        s,
        make_expression<scalar>(fresh_name(s.template get<scalar>().name())));
  if constexpr (!std::is_same_v<Base, scalar_expression>) {
    for (auto const &t : found.tensors) {
      auto const &sym = t.template get<tensor>();
      e = substitute(std::type_identity<Base>{},
                     std::type_identity<tensor_expression>{}, e, t,
                     make_expression<tensor>(fresh_name(sym.name()), sym.dim(),
                                             sym.rank()));
    }
  }
  return e;
}

} // namespace

expression_holder<scalar_expression>
without_assertions(expression_holder<scalar_expression> const &e) {
  return free_copy(e, find_assumed_symbols(e));
}

expression_holder<tensor_expression>
without_assertions(expression_holder<tensor_expression> const &e) {
  return free_copy(e, find_assumed_symbols(e));
}

expression_holder<tensor_to_scalar_expression>
without_assertions(expression_holder<tensor_to_scalar_expression> const &e) {
  return free_copy(e, find_assumed_symbols(e));
}

} // namespace numsim::cas::detail
