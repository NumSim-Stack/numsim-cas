#ifndef PRINTER_BASE_H
#define PRINTER_BASE_H

#include <algorithm>
#include <memory>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/number_text.h>
#include <numsim_tenscas/term_order.h>
#include <ranges>
#include <string_view>
#include <vector>

namespace numsim::tenscas {
// Define a strongly-typed enum class for operation precedence
enum class Precedence {
  None,     // No precedence (for top-level calls)
  Addition, // Addition / Subtraction precedence
  Negative,
  Division_LHS,
  Multiplication, // Multiplication and Division precedence
  Division_RHS,
  Unary // Unary operations like negation
};

// The precedence a non-commutative product passes to a factor that must keep
// its brackets when it is itself a product, A*(B*C) and A:(B*C).
inline constexpr Precedence nested_factor_precedence{Precedence::Division_RHS};

template <typename Derived, typename StreamType> class printer_base {
public:
  friend Derived;

  // Takes the stream's field width, as one formatted insertion would: it
  // would otherwise pad only the first token of the expression. The width
  // is taken here, so also by a printer that never prints.
  printer_base(StreamType &out, print_order const &order)
      : m_out(out), m_print_order(order.for_one_print()),
        m_order(m_print_order ? *m_print_order : order) {
    m_out.width(0);
  }

  template <typename ExprType>
  auto apply(expression_holder<ExprType> const &expr,
             Precedence parent_precedence = Precedence::None) {
    static_cast<Derived &>(*this).apply(expr, parent_precedence);
  }

protected:
  // The terms of a sum and the factors of a product in print order; ties
  // keep the stored order.
  template <std::ranges::input_range Range>
  [[nodiscard]] auto ordered_terms(Range &&terms) const {
    auto result = to_vector(std::forward<Range>(terms));
    domain_order(result).sort_terms(result);
    return result;
  }

  template <std::ranges::input_range Range>
  [[nodiscard]] auto ordered_factors(Range &&factors) const {
    auto result = to_vector(std::forward<Range>(factors));
    domain_order(result).sort_factors(result);
    return result;
  }

  template <typename Range> static auto to_vector(Range &&operands) {
    return std::vector<std::ranges::range_value_t<Range>>(
        std::ranges::begin(operands), std::ranges::end(operands));
  }

  // The domain's own base, so no other domain's holder type is needed.
  template <typename Holder>
  auto const &domain_order(std::vector<Holder> const &) const {
    return static_cast<term_order<typename Holder::expr_type> const &>(m_order);
  }

  template <typename Stream, typename Container>
  static void print_sequence(Stream &out, Container const &data, char spacer) {
    bool first{false};
    std::for_each(std::begin(data), std::end(data), [&](auto const &el) {
      if (first)
        out << spacer;
      out << el;
      first = true;
    });
  }

  template <typename Stream, typename Container, typename AdditionalCheck>
  static void print_sequence(Stream &out, Container const &data, char spacer,
                             AdditionalCheck check) {
    bool first{false};
    std::for_each(std::begin(data), std::end(data), [&](auto const &el) {
      if (first && check(el))
        out << spacer;
      out << el;
      first = true;
    });
  }

  void begin(Precedence current_precedence,
             Precedence parent_precedence) noexcept {
    if (current_precedence < parent_precedence)
      m_out << "(";
  }

  void end(Precedence current_precedence,
           Precedence parent_precedence) noexcept {
    if (current_precedence < parent_precedence)
      m_out << ")";
  }

  /**
   * @brief Prints a unary scalar operation.
   *
   * @param name The name of the unary operation.
   * @param visitable The scalar expression to which the unary operation
   * applies.
   * @param parent_precedence The precedence of the parent expression.
   */
  template <typename Visitable>
  void print_unary(std::string_view name, Visitable const &visitable) {
    m_out << name << "(";
    static_cast<Derived &>(*this).apply(visitable.expr());
    m_out << ")";
  }

  StreamType &m_out;
  // Set in the outermost printer of a print: the printers it creates get
  // m_order, so they share its cache.
  std::unique_ptr<print_order> const m_print_order;
  print_order const &m_order;

  bool m_first_term{true};
};

} // namespace numsim::tenscas

#endif // PRINTER_BASE_H
