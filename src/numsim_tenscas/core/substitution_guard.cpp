#include <numsim_tenscas/substitution_guard.h>

#include <numsim_tenscas/core/contains_expression.h>
#include <numsim_tenscas/scalar/scalar.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>
#include <numsim_tenscas/tensor/tensor.h>
#include <numsim_tenscas/tensor/visitors/tensor_substitution.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::tenscas::detail {

namespace {

// No parsed name starts with a control character, so the copy cannot meet
// another symbol of the pattern.
std::string fresh_name(std::string const &name) { return "\x1f" + name; }

// Renames every listed symbol in one walk: the fresh symbol travels as the
// rest of the match, which rebuild hands back.
template <class Traits, class Symbol>
class rename_match final : public match_strategy<Traits> {
public:
  using typename match_strategy<Traits>::holder_t;
  using typename match_strategy<Traits>::residual_t;

  void add(holder_t const &symbol, holder_t fresh) {
    m_fresh.emplace(symbol.template get<Symbol>().name(), std::move(fresh));
  }

  [[nodiscard]] std::optional<residual_t>
  match(holder_t const &node, holder_t const &) const override {
    if (!is_same<Symbol>(node))
      return std::nullopt;
    auto const it = m_fresh.find(node.template get<Symbol>().name());
    if (it == m_fresh.end())
      return std::nullopt;
    return residual_t{it->second, scalar_number{std::int64_t{1}}, &rest_of};
  }

private:
  static holder_t rest_of(holder_t const &, scalar_number const &,
                          holder_t const &rest) {
    return rest;
  }

  std::map<std::string, holder_t> m_fresh;
};

// A strategy of its own, not the checked call: the copy is not a user
// substitution. The context's old and new values go unused.
template <class Symbol, class Base, class Target, class MakeFresh>
expression_holder<Base>
renamed(expression_holder<Base> const &e,
        std::vector<expression_holder<Target>> const &symbols,
        MakeFresh make_fresh) {
  if (symbols.empty())
    return e;
  rename_match<domain_traits<Target>, Symbol> match;
  for (auto const &s : symbols)
    match.add(s, make_fresh(s.template get<Symbol>()));
  substitution_context<Target> ctx(symbols.front(), symbols.front(), match);
  return substitute(std::type_identity<Base>{}, ctx, e);
}

template <class Base>
expression_holder<Base> free_copy(expression_holder<Base> e,
                                  assumed_symbols const &found) {
  if (found.scalars.empty() && found.tensors.empty())
    return {};
  e = renamed<scalar>(e, found.scalars, [](scalar const &sym) {
    return make_expression<scalar>(fresh_name(sym.name()));
  });
  if constexpr (!std::is_same_v<Base, scalar_expression>) {
    e = renamed<tensor>(e, found.tensors, [](tensor const &sym) {
      return make_expression<tensor>(fresh_name(sym.name()), sym.dim(),
                                     sym.rank());
    });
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

} // namespace numsim::tenscas::detail
