#ifndef TERMORDERTEST_H
#define TERMORDERTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace numsim::tenscas {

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

TEST(TermOrder, IssueExamplesFollowTheDocumentedOrder) {
  auto [a, z, mu, lambda] = make_scalar_variable("a", "z", "mu", "lambda");
  EXPECT_EQ(to_string(mu * lambda * a * z), "a*lambda*mu*z");
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(to_string(x * y + pow(x, 2) + sin(x) + 3), "3+sin(x)+x*y+pow(x,2)");
}

TEST(TermOrder, NumbersFirstThenDegree) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(to_string(pow(y, 3) + x * y + x + 5), "5+x+x*y+pow(y,3)");
  EXPECT_EQ(to_string(pow(x, 2) + y), "y+pow(x,2)");
  EXPECT_EQ(to_string(x / y + y + x), "x/y+x+y");
}

TEST(TermOrder, SignAndCoefficientDoNotMoveATerm) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  EXPECT_EQ(to_string(3 * z - y + x), "x-y+3*z");
  EXPECT_EQ(to_string(z - 2 * x * y + 7 * x), "7*x+z-2*x*y");
}

TEST(TermOrder, FactorsSortByBaseFirst) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  EXPECT_EQ(to_string(z * y * pow(x, 2)), "pow(x,2)*y*z");
  EXPECT_EQ(to_string(2 * z * pow(y, 3) * x), "2*x*pow(y,3)*z");
}

TEST(TermOrder, RenamingASymbolMovesOnlyItsTerm) {
  auto [a, b, c, d] = make_scalar_variable("a", "b", "c", "d");
  EXPECT_EQ(to_string(2 * b + sin(a) + c * d), "2*b+sin(a)+c*d");

  // b and c compare against the others by degree and node id before names.
  auto [zz] = make_scalar_variable("zz");
  EXPECT_EQ(to_string(2 * zz + sin(a) + c * d), "2*zz+sin(a)+c*d");
  auto [aa] = make_scalar_variable("aa");
  EXPECT_EQ(to_string(2 * b + sin(a) + aa * d), "2*b+sin(a)+aa*d");

  // Among symbols only the renamed one moves, to its place by name.
  EXPECT_EQ(to_string(a + b + c + d), "a+b+c+d");
  auto [e] = make_scalar_variable("e");
  EXPECT_EQ(to_string(a + e + c + d), "a+c+d+e");
  EXPECT_EQ(to_string(aa + b + c + d), "aa+b+c+d");
}

TEST(TermOrder, NamesCompareAsUnsignedBytes) {
  // "α" is 0xCE 0xB1: after every ASCII name on every platform.
  auto [alpha, b, Z] = make_scalar_variable("\xCE\xB1", "b", "Z");
  EXPECT_EQ(to_string(alpha + b + Z), "Z+b+\xCE\xB1");
  EXPECT_EQ(to_string(alpha * b * Z), "Z*b*\xCE\xB1");
}

TEST(TermOrder, TensorSumsFollowTheOrder) {
  auto [A, B] = tensors();
  EXPECT_EQ(to_string(B + A), "A+B");
  EXPECT_EQ(to_string(2 * B + A), "A+2*B");
  EXPECT_EQ(to_string(B - A), "-A+B");
}

TEST(TermOrder, TensorToScalarTermsFollowTheOrder) {
  auto [A, B] = tensors();
  auto [x] = make_scalar_variable("x");
  EXPECT_EQ(to_string(det(B) + trace(A)), "tr(A)+det(B)");
  EXPECT_EQ(to_string(norm(A) * trace(A)), "tr(A)*norm(A)");
  EXPECT_EQ(to_string(det(A) + x * trace(A)), "x*tr(A)+det(A)");
}

// The order reads no hash: this corpus prints the same bytes on every
// platform, for non-ASCII names too.
TEST(TermOrder, CorpusIsPinned) {
  auto [x, y, sigma, eps] = make_scalar_variable("x", "y", "\xCF\x83", "eps");
  auto [A, B] = tensors();
  EXPECT_EQ(to_string(sigma * eps + pow(eps, 2) / 2 + exp(-x) * y - 1),
            "-1+eps*\xCF\x83+y*exp(-x)+(1/2)*pow(eps,2)");
  EXPECT_EQ(to_string(x * trace(A) + det(B) * sigma + pow(norm(A), 2)),
            "x*tr(A)+\xCF\x83*det(B)+pow(norm(A),2)");
  EXPECT_EQ(to_string(x * A + trace(B) * B + y * B), "x*A+y*B+tr(B)*B");
}

TEST(TermOrder, LatexUsesTheStructuralOrder) {
  auto [a, b, c] = make_scalar_variable("a", "b", "c");
  EXPECT_EQ(to_latex(c + a + b), "a+b+c");
}

// The sort that computes each key once gives the order of less().
TEST(TermOrder, SortMatchesLess) {
  structural_term_order const order;
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  std::vector<expression_holder<scalar_expression>> terms{
      pow(x, 2), 3 * y, -x, sin(x) * y, x / y, z, y + 2, x * y * z, -2 * z};
  auto by_less = terms;
  std::ranges::stable_sort(by_less, [&order](auto const &l, auto const &r) {
    return order.less(l, r);
  });
  auto by_key = terms;
  order.sort_terms(by_key);
  EXPECT_EQ(by_key, by_less);
  auto factors = terms;
  std::ranges::stable_sort(factors, [&order](auto const &l, auto const &r) {
    return order.less_factor(l, r);
  });
  order.sort_factors(terms);
  EXPECT_EQ(terms, factors);
}

// Nodes that differ only in a field other than a name (a projector's space,
// an isotropic function) keep their order when the symbols are renamed.
TEST(TermOrder, RenamingKeepsProjectorsAndFunctions) {
  auto [G, K, mu, kappa] = make_scalar_variable("G", "K", "mu", "kappa");
  EXPECT_EQ(to_string(2 * G * P_devi(3) + 3 * K * P_vol(3)),
            "3*K*P_vol{4}+2*G*P_dev{4}");
  EXPECT_EQ(to_string(2 * mu * P_devi(3) + 3 * kappa * P_vol(3)),
            "3*kappa*P_vol{4}+2*mu*P_dev{4}");
  auto [A, Z] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"Z", std::size_t{3}, std::size_t{2}});
  EXPECT_EQ(to_string(exp(A) + log(A)), "exp(A)+log(A)");
  EXPECT_EQ(to_string(exp(Z) + log(Z)), "exp(Z)+log(Z)");
  EXPECT_EQ(to_string(log(A) + sqrt(A) + exp(A)), "exp(A)+log(A)+sqrt(A)");
}

// Degrees of a product sum in a fixed order, so double exponents compare
// alike whatever the stored order of the factors.
TEST(TermOrder, DoubleDegreesSumInAFixedOrder) {
  auto [x, y, z, w] = make_scalar_variable("x", "y", "z", "w");
  // The stored order of the factors is not ascending by exponent; summed in
  // that order the degrees round apart from pow(w,d) and the terms swap.
  auto const check = [&w](auto const &t, double d, std::string const &want) {
    EXPECT_EQ(to_string(t + pow(w, d)), want);
    EXPECT_EQ(to_string(pow(w, d) + t), want);
  };
  check(pow(x, 0.1) * pow(y, 0.2) / pow(z, 0.2), 0.1,
        "pow(x,0.1)*pow(y,0.2)/pow(z,0.2)+pow(w,0.1)");
  check(pow(x, 0.2) * pow(y, 0.5) / pow(z, 0.6), 0.1,
        "pow(w,0.1)+pow(x,0.2)*pow(y,0.5)/pow(z,0.6)");
  check(pow(x, 0.3) * pow(y, 0.7) / pow(z, 0.7), 0.3,
        "pow(x,0.3)*pow(y,0.7)/pow(z,0.7)+pow(w,0.3)");
}

// One print reads the degree of each node once, however deep the nesting:
// twice the levels of a Horner polynomial take about twice the reads.
TEST(TermOrder, OnePrintReadsEachNodeOnce) {
  auto const reads = [](int levels) {
    auto [x] = make_scalar_variable("x");
    auto e = make_expression<scalar>("a");
    for (int i = 0; i < levels; ++i)
      e = make_expression<scalar>("a" + std::to_string(i)) + x * e;
    auto const before = detail::structural_degree_visits();
    EXPECT_FALSE(to_string(e).empty());
    return detail::structural_degree_visits() - before;
  };
  auto const half = reads(40);
  EXPECT_LE(reads(80), 2 * half + 4);
}

} // namespace numsim::tenscas

#endif // TERMORDERTEST_H
