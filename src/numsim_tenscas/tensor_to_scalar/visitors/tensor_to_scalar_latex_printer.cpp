#include <algorithm>
#include <iterator>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_mul.h>
#include <numsim_tenscas/scalar/visitors/scalar_latex_printer.h>
#include <numsim_tenscas/tensor/visitors/tensor_latex_printer.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h>
#include <variant>
#include <vector>

namespace numsim::tenscas {

template <typename Stream>
void tensor_to_scalar_latex_printer<Stream>::apply(
    expression_holder<tensor_expression> const &expr,
    Precedence parent_precedence) {
  tensor_latex_printer<Stream> p(m_out, m_config, m_order);
  p.apply(expr, parent_precedence);
}

template <typename Stream>
void tensor_to_scalar_latex_printer<Stream>::apply(
    expression_holder<scalar_expression> const &expr,
    Precedence parent_precedence) {
  scalar_latex_printer<Stream> p(m_out, m_config, m_order);
  p.apply(expr, parent_precedence);
}

// The reciprocal factors of the wrapped scalar of a product join the
// denominator of the fraction, ahead of the tensor-to-scalar ones, so
// tr(A)*w(pow(x,-1)) is \frac{tr(A)}{x}.
template <typename Stream>
void tensor_to_scalar_latex_printer<Stream>::operator()(
    tensor_to_scalar_mul const &visitable) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  using inner = traits::inner_traits;
  const auto parent_precedence{m_parent_precedence};

  auto [num, denom] = partition_mul_fractions<traits>(
      this->ordered_factors(visitable.symbol_map() | std::views::values));

  std::vector<std::variant<traits::expr_holder_t, inner::expr_holder_t>>
      numerator;
  std::vector<fraction_entry<inner::expr_holder_t>> scalar_denom;
  if (visitable.coeff().is_valid())
    numerator.emplace_back(visitable.coeff());
  for (auto const &child : num) {
    if (!is_same<tensor_to_scalar_scalar_wrapper>(child)) {
      numerator.emplace_back(child);
      continue;
    }
    auto [scalar_num, reciprocals] =
        wrapped_fractions<traits>(child, [this](auto &&factors) {
          return this->ordered_factors(factors);
        });
    std::ranges::move(scalar_num, std::back_inserter(numerator));
    std::ranges::move(reciprocals, std::back_inserter(scalar_denom));
  }
  auto const print_numerator = [&](Precedence precedence) {
    bool first = true;
    for (auto const &factor : numerator) {
      if (!first)
        m_out << " \\cdot ";
      std::visit([&](auto const &e) { apply(e, precedence); }, factor);
      first = false;
    }
    if (first)
      m_out << "1";
  };

  if (denom.empty() && scalar_denom.empty()) {
    // no denominator: a \cdot b
    constexpr auto precedence{Precedence::Multiplication};
    begin(precedence, parent_precedence);
    print_numerator(precedence);
    end(precedence, parent_precedence);
    return;
  }

  // \frac{num}{denom}
  m_out << "\\frac{";
  // a lone factor needs no brackets, a sum among factors does
  print_numerator(numerator.size() > 1 ? Precedence::Multiplication
                                       : Precedence::None);
  m_out << "}{";
  bool first = true;
  auto const print_entry = [&](auto const &entry) {
    if (!first)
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
    first = false;
  };
  std::ranges::for_each(scalar_denom, print_entry);
  std::ranges::for_each(denom, print_entry);
  m_out << "}";
}

template class tensor_to_scalar_latex_printer<std::ostream>;
template class tensor_to_scalar_latex_printer<std::stringstream>;

} // namespace numsim::tenscas
