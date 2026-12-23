#ifndef TERMORDERTEST_H
#define TERMORDERTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <sstream>
#include <string>
#include <tuple>

namespace numsim::cas {

namespace {

// Orders operands by their printed form, last first: shows that the printers
// take any print_order.
class descending_text_order final : public print_order {
public:
  bool less(expression_holder<scalar_expression> const &l,
            expression_holder<scalar_expression> const &r) const override {
    return to_string(r, m_text) < to_string(l, m_text);
  }
  bool
  less(expression_holder<tensor_to_scalar_expression> const &l,
       expression_holder<tensor_to_scalar_expression> const &r) const override {
    return to_string(r, m_text) < to_string(l, m_text);
  }
  bool less(expression_holder<tensor_expression> const &l,
            expression_holder<tensor_expression> const &r) const override {
    return to_string(r, m_text) < to_string(l, m_text);
  }

private:
  hash_term_order m_text;
};

auto tensors() {
  return make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                              std::tuple{"B", std::size_t{3}, std::size_t{2}});
}

} // namespace

TEST(TermOrder, HashOrderKeepsThePreviousLayout) {
  hash_term_order const old;
  auto [a, z, mu, lambda] = make_scalar_variable("a", "z", "mu", "lambda");
  EXPECT_EQ(to_string(mu * lambda * a * z, old), "a*z*mu*lambda");
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(to_string(x * y + pow(x, 2) + sin(x) + 3, old),
            "3+pow(x,2)+sin(x)+x*y");
}

TEST(TermOrder, PrintersTakeAnyOrder) {
  descending_text_order const descending;
  auto [a, b, c] = make_scalar_variable("a", "b", "c");
  EXPECT_EQ(to_string(a + b + c, descending), "c+b+a");
  EXPECT_EQ(to_string(a * b * c, descending), "c*b*a");
  std::ostringstream os;
  print(os, a + b + c, descending);
  EXPECT_EQ(os.str(), "c+b+a");
  auto [A, B] = tensors();
  EXPECT_EQ(to_string(A + B, descending), "B+A");
  EXPECT_EQ(to_string(trace(A) + det(B), descending), "tr(A)+det(B)");
  EXPECT_EQ(to_string(trace(A) * det(B), descending), "tr(A)*det(B)");
}

TEST(TermOrder, LatexTakesAnOrder) {
  descending_text_order const descending;
  auto [a, b, c] = make_scalar_variable("a", "b", "c");
  EXPECT_EQ(to_latex(c + a + b, latex_config::default_config(), descending),
            "c+b+a");
}

} // namespace numsim::cas

#endif // TERMORDERTEST_H
