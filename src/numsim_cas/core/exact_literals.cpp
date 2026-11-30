#include <numsim_cas/core/exact_literals.h>

#include <numsim_cas/core/any_number.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_cas/tensor/visitors/tensor_rebuild_visitor.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_rebuild_visitor.h>

#include <array>
#include <charconv>
#include <cmath>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>

namespace numsim::cas {

std::optional<scalar_number> exact_value(double value) {
  if (!std::isfinite(value))
    return std::nullopt;
  if (value == std::trunc(value)) {
    if (std::abs(value) >= 0x1p63)
      return std::nullopt;
    return scalar_number{static_cast<std::int64_t>(value)};
  }

  // [-]d[.ddd]e-XX
  std::array<char, 64> text{};
  auto const written = std::to_chars(text.data(), text.data() + text.size(),
                                     value, std::chars_format::scientific);
  std::string_view const all(text.data(),
                             static_cast<std::size_t>(written.ptr - &text[0]));
  auto const split = all.find('e');
  int exponent = 0;
  auto const tail = all.substr(split + 1);
  // from_chars accepts no leading plus
  auto const *first = tail.data() + (tail.front() == '+' ? 1 : 0);
  std::from_chars(first, tail.data() + tail.size(), exponent);

  std::int64_t numerator = 0; // at most 17 digits
  bool fraction = false;
  for (char const c : all.substr(0, split)) {
    if (c == '.')
      fraction = true;
    else if (c != '-') {
      numerator = 10 * numerator + (c - '0');
      exponent -= fraction ? 1 : 0;
    }
  }
  if (exponent < -18 || exponent > 0)
    return std::nullopt;
  std::int64_t denominator = 1;
  for (int i = exponent; i < 0; ++i)
    denominator *= 10;
  return scalar_number{value < 0 ? -numerator : numerator, denominator};
}

bool is_inexact(scalar_number const &value) {
  return std::holds_alternative<double>(value.raw());
}

namespace {

// Shared by the three visitors, which recurse into each other. Expressions
// are shared DAGs, so each node is rewritten once, by address, and a node
// without a rewritten literal keeps its identity.
struct rewrite_state {
  template <class Holder> struct rewritten {
    Holder source; // keeps the address alive
    Holder result;
  };
  template <class Domain>
  using memo =
      std::unordered_map<void const *, rewritten<expression_holder<Domain>>>;

  memo<scalar_expression> scalars{};
  memo<tensor_expression> tensors{};
  memo<tensor_to_scalar_expression> t2s{};
  std::size_t changes{0};

  template <class Holder, class Memo, class Rebuild>
  Holder apply(Memo &known, Holder const &expr, Rebuild const &rebuild) {
    if (!expr.is_valid())
      return expr;
    auto const *key = expr.data().get();
    if (auto const pos = known.find(key); pos != known.end()) {
      changes += pos->second.result.data().get() != key ? 1 : 0;
      return pos->second.result;
    }
    auto const before = changes;
    auto result = rebuild();
    if (changes == before)
      result = expr;
    known.emplace(key, rewritten<Holder>{expr, result});
    return result;
  }
};

expression_holder<scalar_expression>
rewrite(expression_holder<scalar_expression> const &, rewrite_state &);
expression_holder<tensor_expression>
rewrite(expression_holder<tensor_expression> const &, rewrite_state &);
expression_holder<tensor_to_scalar_expression>
rewrite(expression_holder<tensor_to_scalar_expression> const &,
        rewrite_state &);

class scalar_rewriter final : public scalar_rebuild_visitor {
public:
  explicit scalar_rewriter(rewrite_state &state) : m_state(state) {}

  expr_holder_t apply(expr_holder_t const &expr) override {
    return m_state.apply(m_state.scalars, expr, [&] {
      auto const number = domain_traits<scalar_expression>::try_numeric(expr);
      if (!number)
        return scalar_rebuild_visitor::apply(expr);
      auto const *d = std::get_if<double>(&number->raw());
      auto const exact = d ? exact_value(*d) : std::nullopt;
      if (!exact)
        return expr;
      ++m_state.changes;
      return domain_traits<scalar_expression>::make_constant(*exact);
    });
  }

private:
  rewrite_state &m_state;
};

class tensor_rewriter final : public tensor_rebuild_visitor {
public:
  explicit tensor_rewriter(rewrite_state &state) : m_state(state) {}

  tensor_holder_t apply(tensor_holder_t const &expr) override {
    return m_state.apply(m_state.tensors, expr,
                         [&] { return tensor_rebuild_visitor::apply(expr); });
  }
  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    return rewrite(expr, m_state);
  }
  t2s_holder_t apply_t2s(t2s_holder_t const &expr) override {
    return rewrite(expr, m_state);
  }

private:
  rewrite_state &m_state;
};

class t2s_rewriter final : public tensor_to_scalar_rebuild_visitor {
public:
  explicit t2s_rewriter(rewrite_state &state) : m_state(state) {}

  t2s_holder_t apply(t2s_holder_t const &expr) override {
    return m_state.apply(m_state.t2s, expr, [&] {
      return tensor_to_scalar_rebuild_visitor::apply(expr);
    });
  }
  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    return rewrite(expr, m_state);
  }
  tensor_holder_t apply_tensor(tensor_holder_t const &expr) override {
    return rewrite(expr, m_state);
  }

private:
  rewrite_state &m_state;
};

expression_holder<scalar_expression>
rewrite(expression_holder<scalar_expression> const &expr,
        rewrite_state &state) {
  return scalar_rewriter(state).apply(expr);
}
expression_holder<tensor_expression>
rewrite(expression_holder<tensor_expression> const &expr,
        rewrite_state &state) {
  return tensor_rewriter(state).apply(expr);
}
expression_holder<tensor_to_scalar_expression>
rewrite(expression_holder<tensor_to_scalar_expression> const &expr,
        rewrite_state &state) {
  return t2s_rewriter(state).apply(expr);
}

template <class Holder> Holder with_exact_literals_imp(Holder const &expr) {
  if (!any_number(expr, is_inexact))
    return expr;
  exactness_scope const scope;
  rewrite_state state;
  auto result = rewrite(expr, state);
  return scope.lost() ? expr : result;
}

} // namespace

template <>
expression_holder<scalar_expression>
with_exact_literals(expression_holder<scalar_expression> const &expr) {
  return with_exact_literals_imp(expr);
}

template <>
expression_holder<tensor_expression>
with_exact_literals(expression_holder<tensor_expression> const &expr) {
  return with_exact_literals_imp(expr);
}

template <>
expression_holder<tensor_to_scalar_expression> with_exact_literals(
    expression_holder<tensor_to_scalar_expression> const &expr) {
  return with_exact_literals_imp(expr);
}

} // namespace numsim::cas
