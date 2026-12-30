#include <algorithm>
#include <ranges>
#include <sstream>
#include <vector>

#include <numsim_tenscas/core/print_mul_fractions.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/visitors/scalar_comparison_print_helper.h>
#include <numsim_tenscas/scalar/visitors/scalar_printer.h>

namespace numsim::tenscas {

template <typename Stream>
void scalar_printer<Stream>::apply(
    expression_holder<scalar_expression> const &expr,
    [[maybe_unused]] Precedence parent_precedence) {
  if (!expr.is_valid()) {
    m_out << "<invalid>";
    return;
  }
  m_parent_precedence = parent_precedence;
  static_cast<const scalar_visitable_t &>(expr.get())
      .accept(static_cast<base_visitor &>(*this));
  m_first_term = false;
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  m_out << visitable.name();
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_named_expression const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  m_out << visitable.name();
  if (m_first_term) {
    m_out << " = ";
    apply(visitable.expr());
  }
}

template <typename Stream>
void scalar_printer<Stream>::operator()(
    [[maybe_unused]] scalar_constant const &visitable) {
  auto const &value = visitable.value();
  if (is_exact(value) && !is_integer(value)) {
    constexpr auto precedence{Precedence::Division_LHS};
    const auto parent_precedence{m_parent_precedence};
    begin(precedence, parent_precedence);
    m_out << *exact_numerator(value) << "/" << *exact_denominator(value);
    end(precedence, parent_precedence);
  } else {
    m_out << visitable.value();
  }
}

template <typename Stream>
void scalar_printer<Stream>::operator()(
    [[maybe_unused]] scalar_one const &visitable) {
  m_out << "1";
}

template <typename Stream>
void scalar_printer<Stream>::operator()(
    [[maybe_unused]] scalar_zero const &visitable) {
  m_out << "0";
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_mul const &visitable) {
  using traits = domain_traits<scalar_expression>;
  constexpr auto precedence{Precedence::Multiplication};
  const auto parent_precedence{m_parent_precedence};

  begin(precedence, parent_precedence);

  auto [num, denom] = partition_mul_fractions<traits>(
      this->ordered_factors(visitable.symbol_map() | std::views::values));

  bool first = true;
  if (visitable.coeff().is_valid()) {
    apply(visitable.coeff(), precedence);
    first = false;
  }
  for (auto &child : num) {
    if (!first)
      m_out << "*";
    apply(child, precedence);
    first = false;
  }
  if (first) {
    // all children went to the denominator: print "1/..."
    m_out << "1";
  }

  if (!denom.empty()) {
    m_out << "/";
    print_denominator(m_out, denom, [this](auto const &e, Precedence p) {
      this->apply(e, p);
    });
  }
  end(precedence, parent_precedence);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_add const &visitable) {
  constexpr auto precedence{Precedence::Addition};
  const auto parent_precedence{m_parent_precedence};
  begin(precedence, parent_precedence);
  bool first{false};
  if (visitable.coeff().is_valid()) {
    apply(visitable.coeff(), precedence);
    first = true;
  }

  for (auto &child : this->ordered_terms(visitable.symbol_map_values())) {
    if (first && !is_same<scalar_negative>(child)) {
      m_out << "+";
    }
    apply(child, precedence);
    first = true;
  }
  end(precedence, parent_precedence);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_negative const
                                            &visitable /*,
Precedence parent_precedence*/) {
  constexpr auto precedence{Precedence::Negative};
  const auto parent_precedence{m_parent_precedence};

  m_out << "-";
  begin(precedence, parent_precedence);
  apply(visitable.expr(), precedence);
  end(precedence, parent_precedence);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_log const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("log", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_sqrt const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("sqrt", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_exp const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("exp", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_sinh const &visitable) {
  print_unary("sinh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_cosh const &visitable) {
  print_unary("cosh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_tanh const &visitable) {
  print_unary("tanh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_asinh const &visitable) {
  print_unary("asinh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_acosh const &visitable) {
  print_unary("acosh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_atanh const &visitable) {
  print_unary("atanh", visitable);
}

template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_hypot1 const &visitable) {
  print_unary("hypot1", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_sign const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("sign", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_abs const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("abs", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_pow const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  const auto &lhs{visitable.expr_lhs()};
  const auto &rhs{visitable.expr_rhs()};
  m_out << "pow(";
  apply(lhs);
  m_out << ",";
  apply(rhs);
  m_out << ")";
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_tan const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("tan", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_sin const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("sin", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_cos const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("cos", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_atan const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("atan", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_asin const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("asin", visitable);
}

template<typename Stream>
  void scalar_printer<Stream>::operator()(scalar_acos const &visitable/*,
                   [[maybe_unused]] Precedence parent_precedence*/) {
  print_unary("acos", visitable);
}

// ─── Comparison nodes (#136) ───────────────────────────────────────
// Printed in C-style infix form, parenthesised so the indicator
// product `(a < b) * x` stays unambiguous.
#define NUMSIM_DEFINE_PRINT_COMPARISON(Node, OpStr)                            \
  template <typename Stream>                                                   \
  void scalar_printer<Stream>::operator()(Node const &v) {                     \
    detail::print_infix_comparison(m_out, v, "(", OpStr, ")",                  \
                                   [this](auto const &e) { apply(e); });       \
  }

NUMSIM_DEFINE_PRINT_COMPARISON(scalar_lt, "<")
NUMSIM_DEFINE_PRINT_COMPARISON(scalar_gt, ">")
NUMSIM_DEFINE_PRINT_COMPARISON(scalar_le, "<=")
NUMSIM_DEFINE_PRINT_COMPARISON(scalar_ge, ">=")
NUMSIM_DEFINE_PRINT_COMPARISON(scalar_eq, "==")
NUMSIM_DEFINE_PRINT_COMPARISON(scalar_ne, "!=")

#undef NUMSIM_DEFINE_PRINT_COMPARISON

// ─── Min / max (#137) ──────────────────────────────────────────────
// Function-call notation: `max(a, b)` / `min(a, b)`. Operands always
// emitted at outermost precedence inside the parens.
#define NUMSIM_DEFINE_PRINT_MINMAX(Node, FnName)                               \
  template <typename Stream>                                                   \
  void scalar_printer<Stream>::operator()(Node const &v) {                     \
    m_out << FnName << "(";                                                    \
    apply(v.expr_lhs(), Precedence::None);                                     \
    m_out << ",";                                                              \
    apply(v.expr_rhs(), Precedence::None);                                     \
    m_out << ")";                                                              \
  }

NUMSIM_DEFINE_PRINT_MINMAX(scalar_max, "max")
NUMSIM_DEFINE_PRINT_MINMAX(scalar_min, "min")

#undef NUMSIM_DEFINE_PRINT_MINMAX

// ─── if_then_else (#135) ───────────────────────────────────────────
// Function-call notation: if_then_else(cond, then, else). Each operand
// at outermost precedence so the parens disambiguate.
template <typename Stream>
void scalar_printer<Stream>::operator()(scalar_if_then_else const &v) {
  m_out << "if_then_else(";
  apply(v.expr_cond(), Precedence::None);
  m_out << ",";
  apply(v.expr_then(), Precedence::None);
  m_out << ",";
  apply(v.expr_else(), Precedence::None);
  m_out << ")";
}

template class scalar_printer<std::ostream>;
template class scalar_printer<std::stringstream>;

} // namespace numsim::tenscas
