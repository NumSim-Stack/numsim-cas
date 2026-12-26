#include <algorithm>
#include <iterator>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_mul.h>
#include <numsim_cas/scalar/visitors/scalar_printer.h>
#include <numsim_cas/tensor/visitors/tensor_printer.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

namespace numsim::cas {
template <typename Stream>
void tensor_to_scalar_printer<Stream>::apply(
    expression_holder<tensor_expression> const &expr,
    Precedence parent_precedence) {
  tensor_printer<std::ostream> p(m_out, m_order);
  p.apply(expr, parent_precedence);
}

template <typename Stream>
void tensor_to_scalar_printer<Stream>::apply(
    expression_holder<scalar_expression> const &expr,
    Precedence parent_precedence) {
  scalar_printer<std::ostream> p(m_out, m_order);
  p.apply(expr, parent_precedence);
}

// A wrapped scalar factor is laid out as the scalar printer lays out a
// product: its reciprocal factors follow the numerator as a denominator of
// their own, so tr(A)*w(pow(x,-1)) prints tr(A)/x.
template <typename Stream>
void tensor_to_scalar_printer<Stream>::operator()(
    tensor_to_scalar_mul const &visitable) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  using inner = traits::inner_traits;
  constexpr auto precedence{Precedence::Multiplication};
  const auto parent_precedence{m_parent_precedence};
  begin(precedence, parent_precedence);

  auto [num, denom] = partition_mul_fractions<traits>(
      this->ordered_factors(visitable.symbol_map() | std::views::values));

  bool first = true;
  auto const print_factor = [&](auto const &factor) {
    if (!first)
      m_out << "*";
    apply(factor, precedence);
    first = false;
  };
  if (visitable.coeff().is_valid())
    print_factor(visitable.coeff());
  std::vector<fraction_entry<inner::expr_holder_t>> scalar_denom;
  for (auto const &child : num) {
    if (!is_same<tensor_to_scalar_scalar_wrapper>(child)) {
      print_factor(child);
      continue;
    }
    auto const &scalar =
        child.template get<tensor_to_scalar_scalar_wrapper>().expr();
    std::vector<inner::expr_holder_t> factors{scalar};
    if (is_same<scalar_mul>(scalar)) {
      auto const &product = scalar.template get<scalar_mul>();
      if (product.coeff().is_valid())
        print_factor(product.coeff());
      factors =
          this->ordered_factors(product.symbol_map() | std::views::values);
    }
    auto [scalar_num, reciprocals] = partition_mul_fractions<inner>(factors);
    std::ranges::for_each(scalar_num, print_factor);
    std::ranges::move(reciprocals, std::back_inserter(scalar_denom));
  }
  if (first) {
    // all children went to the denominator: print "1/..."
    m_out << "1";
  }

  auto const print_operand = [this](auto const &e, Precedence p) {
    this->apply(e, p);
  };
  if (!scalar_denom.empty()) {
    m_out << "/";
    print_denominator(m_out, scalar_denom, print_operand);
  }
  if (!denom.empty()) {
    m_out << "/";
    print_denominator(m_out, denom, print_operand);
  }

  end(precedence, parent_precedence);
}

template class tensor_to_scalar_printer<std::ostream>;
template class tensor_to_scalar_printer<std::stringstream>;
} // namespace numsim::cas
