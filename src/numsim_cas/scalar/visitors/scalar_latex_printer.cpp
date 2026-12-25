#include <algorithm>
#include <ranges>
#include <sstream>
#include <vector>

#include <numsim_cas/core/print_mul_fractions.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/visitors/scalar_comparison_print_helper.h>
#include <numsim_cas/scalar/visitors/scalar_latex_printer.h>
#include <numsim_cas/scalar/visitors/scalar_printer.h>

namespace numsim::cas {

template <typename Stream>
void scalar_latex_printer<Stream>::apply(
    expression_holder<scalar_expression> const &expr,
    Precedence parent_precedence) {
  if (!expr.is_valid()) {
    m_out << "<invalid>";
    return;
  }
  m_parent_precedence = parent_precedence;
  static_cast<const scalar_visitable_t &>(expr.get())
      .accept(static_cast<base_visitor &>(*this));
  m_first_term = false;
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar const &visitable) {
  m_out << visitable.name();
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(
    scalar_named_expression const &visitable) {
  m_out << visitable.name();
  if (m_first_term) {
    m_out << " = ";
    apply(visitable.expr());
  }
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(
    scalar_constant const &visitable) {
  auto const &value = visitable.value();
  if (is_exact(value) && !is_integer(value)) {
    m_out << "\\frac{" << *exact_numerator(value) << "}{"
          << *exact_denominator(value) << "}";
  } else {
    write_number(m_out, visitable.value(),
                 number_format{.mark_whole_double = false});
  }
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(
    [[maybe_unused]] scalar_one const &visitable) {
  m_out << "1";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(
    [[maybe_unused]] scalar_zero const &visitable) {
  m_out << "0";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_mul const &visitable) {
  using traits = domain_traits<scalar_expression>;
  const auto parent_precedence{m_parent_precedence};

  auto [num, denom] = partition_mul_fractions<traits>(
      this->ordered_factors(visitable.symbol_map() | std::views::values));

  if (!denom.empty()) {
    // \frac{numerator}{denominator}
    m_out << "\\frac{";

    bool first = true;
    if (visitable.coeff().is_valid()) {
      apply(visitable.coeff(), Precedence::None);
      first = false;
    }
    for (auto &child : num) {
      if (!first)
        m_out << " \\cdot ";
      apply(child, Precedence::None);
      first = false;
    }
    if (first) {
      // numerator is empty (all went to denom), write "1"
      m_out << "1";
    }

    m_out << "}{";

    bool dfirst = true;
    for (auto &entry : denom) {
      if (!dfirst)
        m_out << " \\cdot ";
      if (prints_as_root(entry.pos_exponent)) {
        m_out << "\\sqrt{";
        apply(entry.base, Precedence::None);
        m_out << "}";
      } else if (entry.pos_exponent != scalar_number{1}) {
        m_out << "{";
        apply(entry.base, Precedence::Unary);
        m_out << "}^{";
        m_out << entry.pos_exponent;
        m_out << "}";
      } else {
        apply(entry.base, Precedence::Unary);
      }
      dfirst = false;
    }

    m_out << "}";
  } else {
    // no denominator: a \cdot b
    constexpr auto precedence{Precedence::Multiplication};
    begin(precedence, parent_precedence);

    bool first = true;
    if (visitable.coeff().is_valid()) {
      apply(visitable.coeff(), precedence);
      first = false;
    }
    for (auto &child : num) {
      if (!first)
        m_out << " \\cdot ";
      apply(child, precedence);
      first = false;
    }

    end(precedence, parent_precedence);
  }
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_add const &visitable) {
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
void scalar_latex_printer<Stream>::operator()(
    scalar_negative const &visitable) {
  constexpr auto precedence{Precedence::Negative};
  const auto parent_precedence{m_parent_precedence};

  // A power base is wrapped whole: {\left(-x\right)}^{2}.
  if (parent_precedence == Precedence::Unary) {
    m_out << "\\left(-";
    apply(visitable.expr(), precedence);
    m_out << "\\right)";
    return;
  }
  m_out << "-";
  begin(precedence, parent_precedence);
  apply(visitable.expr(), precedence);
  end(precedence, parent_precedence);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_log const &visitable) {
  print_unary("\\ln", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_sqrt const &visitable) {
  m_out << "\\sqrt{";
  apply(visitable.expr());
  m_out << "}";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_exp const &visitable) {
  print_unary("\\exp", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_sinh const &visitable) {
  print_unary("\\sinh", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_cosh const &visitable) {
  print_unary("\\cosh", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_tanh const &visitable) {
  print_unary("\\tanh", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_asinh const &visitable) {
  print_unary("\\operatorname{arsinh}", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_acosh const &visitable) {
  print_unary("\\operatorname{arcosh}", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_atanh const &visitable) {
  print_unary("\\operatorname{artanh}", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_hypot1 const &visitable) {
  m_out << "\\operatorname{hypot}\\left(";
  apply(visitable.expr());
  m_out << ", 1\\right)";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_sign const &visitable) {
  print_unary("\\operatorname{sgn}", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_abs const &visitable) {
  m_out << "\\left|";
  apply(visitable.expr());
  m_out << "\\right|";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_pow const &visitable) {
  const auto &lhs{visitable.expr_lhs()};
  const auto &rhs{visitable.expr_rhs()};
  m_out << "{";
  apply(lhs, Precedence::Unary);
  m_out << "}^{";
  apply(rhs);
  m_out << "}";
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_tan const &visitable) {
  print_unary("\\tan", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_sin const &visitable) {
  print_unary("\\sin", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_cos const &visitable) {
  print_unary("\\cos", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_atan const &visitable) {
  print_unary("\\arctan", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_asin const &visitable) {
  print_unary("\\arcsin", visitable);
}

template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_acos const &visitable) {
  print_unary("\\arccos", visitable);
}

// ─── Comparison nodes (#136) ───────────────────────────────────────
// Printed as `\left( lhs op rhs \right)` for all six ops; the only
// per-op variation is the operator glyph.
#define NUMSIM_DEFINE_LATEX_COMPARISON(Node, OpStr)                            \
  template <typename Stream>                                                   \
  void scalar_latex_printer<Stream>::operator()(Node const &v) {               \
    detail::print_infix_comparison(this->m_out, v, "\\left(", OpStr,           \
                                   "\\right)",                                 \
                                   [this](auto const &e) { apply(e); });       \
  }

NUMSIM_DEFINE_LATEX_COMPARISON(scalar_lt, "<")
NUMSIM_DEFINE_LATEX_COMPARISON(scalar_gt, ">")
NUMSIM_DEFINE_LATEX_COMPARISON(scalar_le, "\\le")
NUMSIM_DEFINE_LATEX_COMPARISON(scalar_ge, "\\ge")
NUMSIM_DEFINE_LATEX_COMPARISON(scalar_eq, "=")
NUMSIM_DEFINE_LATEX_COMPARISON(scalar_ne, "\\ne")

#undef NUMSIM_DEFINE_LATEX_COMPARISON

// ─── Min / max (#137) ──────────────────────────────────────────────
// LaTeX function-call notation: `\max\!\left( a, b \right)`. The
// `\!` is a thin-space corrector that pulls the operand block close
// to the operator name in the typeset form, matching the usual
// physics/math convention.
#define NUMSIM_DEFINE_LATEX_MINMAX(Node, FnName)                               \
  template <typename Stream>                                                   \
  void scalar_latex_printer<Stream>::operator()(Node const &v) {               \
    this->m_out << "\\" FnName "\\!\\left(";                                   \
    apply(v.expr_lhs());                                                       \
    this->m_out << ", ";                                                       \
    apply(v.expr_rhs());                                                       \
    this->m_out << "\\right)";                                                 \
  }

NUMSIM_DEFINE_LATEX_MINMAX(scalar_max, "max")
NUMSIM_DEFINE_LATEX_MINMAX(scalar_min, "min")

#undef NUMSIM_DEFINE_LATEX_MINMAX

// ─── if_then_else (#135) ───────────────────────────────────────────
// Typeset as a named operator with three comma-separated arguments:
// `\operatorname{if\_then\_else}\!\left( cond, then, else \right)`.
// Matches the plain-text printer's function-call form. The thin-space
// corrector `\!` pulls the operand block close to the operator name
// in the typeset output. An Iverson-bracket-style form was
// considered but the function-call form is consistent with the rest
// of the visitor (sin, max, etc.) and survives nesting better in
// inline math.
template <typename Stream>
void scalar_latex_printer<Stream>::operator()(scalar_if_then_else const &v) {
  this->m_out << "\\operatorname{if\\_then\\_else}\\!\\left(";
  apply(v.expr_cond());
  this->m_out << ", ";
  apply(v.expr_then());
  this->m_out << ", ";
  apply(v.expr_else());
  this->m_out << "\\right)";
}

template class scalar_latex_printer<std::ostream>;
template class scalar_latex_printer<std::stringstream>;

} // namespace numsim::cas
