#ifndef EXACTONEIDENTITYTEST_H
#define EXACTONEIDENTITYTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#ifdef NUMSIM_CAS_PARSER_ENABLED
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>
#endif

// Only the exact 1 is the identity of a product and of an exponent; a double
// 1.0 is a number like any other, in the three domains.
namespace numsim::cas {

namespace exact_one_test {

template <typename Holder> std::string str(Holder e) { return to_string(e); }

// The results of a op b op c over every order and both bracketings.
template <typename Holder, typename Op>
std::set<std::string> forms(std::array<Holder, 3> const &operands, Op op) {
  std::set<std::string> out;
  std::array<std::size_t, 3> order{0, 1, 2};
  do {
    auto const &p = operands[order[0]];
    auto const &q = operands[order[1]];
    auto const &r = operands[order[2]];
    out.insert(str(op(op(p, q), r)));
    out.insert(str(op(p, op(q, r))));
  } while (std::next_permutation(order.begin(), order.end()));
  return out;
}

template <typename Holder>
std::set<std::string> products(std::array<Holder, 3> const &operands) {
  return forms(operands, [](auto const &a, auto const &b) { return a * b; });
}

template <typename Holder>
std::set<std::string> sums(std::array<Holder, 3> const &operands) {
  return forms(operands, [](auto const &a, auto const &b) { return a + b; });
}

using names = std::set<std::string>;

} // namespace exact_one_test

TEST(ExactOneIdentity, ScalarProductsKeepADoubleOne) {
  using namespace exact_one_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const one = c(1.0);
  EXPECT_NE(one * x, x);
  EXPECT_EQ(str(one * x), "1.0*x");
  EXPECT_EQ(x * one, one * x);
  EXPECT_EQ(str(c(-1.0) * x), "-1.0*x");
  EXPECT_EQ(-(one * x), c(-1.0) * x);
  EXPECT_EQ(one * (-x), c(-1.0) * x);
  EXPECT_EQ(x / one, one * x);
  EXPECT_EQ(str(x * (one * y)), "1.0*x*y");
  EXPECT_EQ(one * c(3), c(3.0));
  EXPECT_EQ(one * c(rational_t{1, 2}), c(0.5));
  EXPECT_EQ(c(-1.0) * c(3), c(-3.0));
  EXPECT_EQ((c(0.5) * c(2.0)) * c(3), c(3.0));
  EXPECT_EQ(c(0.5) * (c(2.0) * c(3)), c(3.0));
  EXPECT_EQ((c(2.0) * c(rational_t{1, 2})) * x, one * x);
  EXPECT_EQ((c(0.5) * x) * c(2), one * x);
  EXPECT_EQ(str(one * (x + y)), "1.0*(x+y)");
  EXPECT_EQ(str(c(-1.0) * (x + y)), "-1.0*(x+y)");
  // the exact one stays the identity
  EXPECT_EQ(c(1) * x, x);
  EXPECT_EQ(x / c(1), x);
  EXPECT_EQ(c(-1) * x, -x);
  EXPECT_EQ((x * c(2)) * c(rational_t{1, 2}), x);
}

TEST(ExactOneIdentity, ScalarSumsKeepADoubleCoefficient) {
  using namespace exact_one_test;
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const one = c(1.0);
  EXPECT_EQ(str(x + one * x), "2.0*x");
  EXPECT_EQ(c(0.5) * x + c(0.5) * x, one * x);
  EXPECT_EQ(c(2.0) * x - x, one * x);
  EXPECT_EQ(c(1.5) * x - x / c(2), one * x);
  EXPECT_EQ(str(c(2.0) * x + c(3) * x), "5.0*x");
  // a cancelled term leaves the exact zero, and a zero of any kind drops
  EXPECT_TRUE(is_same<scalar_zero>(x - one * x));
  EXPECT_TRUE(is_same<scalar_zero>(c(2.0) * x - c(2) * x));
  EXPECT_EQ(x + c(0.0), x);
  EXPECT_EQ((x + c(1)) + c(0.0), x + c(1));
  EXPECT_EQ(c(1) + c(0.0), c(1));
}

TEST(ExactOneIdentity, ScalarExponentsKeepADoubleOne) {
  using namespace exact_one_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const one = c(1.0);
  EXPECT_EQ(str(pow(x, one)), "pow(x,1.0)");
  EXPECT_EQ(str(pow(one, x)), "pow(1.0,x)");
  EXPECT_EQ(str(pow(one * x, 2)), "1.0*pow(x,2)");
  EXPECT_EQ(str(pow(c(-1.0) * x, 3)), "-1.0*pow(x,3)");
  EXPECT_EQ(pow(x, c(2.0) * c(rational_t{1, 2})), pow(x, one));
  EXPECT_EQ(str(pow(x, one * y)), "pow(x,1.0*y)");
  EXPECT_EQ(str(pow(x, c(2.0)) * x), "pow(x,3.0)");
  // the exact one stays the identity, and pow(1.0, nan) is NaN
  EXPECT_EQ(pow(x, c(1)), x);
  EXPECT_EQ(pow(c(1), x), c(1));
  EXPECT_EQ(str(pow(one, c(std::numeric_limits<double>::quiet_NaN()))), "nan");
  // a function of a scaled operand keeps the coefficient
  EXPECT_EQ(str(sin(one * x)), "sin(1.0*x)");
  EXPECT_EQ(str(abs(c(-1.0) * x)), "1.0*abs(x)");
  EXPECT_EQ(str(exp(x) * exp(one * x)), "exp(2.0*x)");
}

TEST(ExactOneIdentity, T2sKeepsADoubleOne) {
  using namespace exact_one_test;
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t = [](auto v) {
    return domain_traits<tensor_to_scalar_expression>::make_constant(
        scalar_number{v});
  };
  auto const tr = trace(A);
  auto const one = c(1.0);
  EXPECT_NE(one * tr, tr);
  EXPECT_EQ(str(one * tr), "1.0*tr(A)");
  EXPECT_EQ(tr * one, one * tr);
  EXPECT_EQ(tr / one, one * tr);
  EXPECT_EQ(t(1.0) * tr, one * tr);
  EXPECT_EQ(tr / t(1.0), one * tr);
  EXPECT_EQ(str(tr + one * tr), "2.0*tr(A)");
  EXPECT_EQ(c(0.5) * tr + c(0.5) * tr, one * tr);
  EXPECT_EQ(str(pow(tr, t(1.0))), "pow(tr(A),1.0)");
  EXPECT_EQ(str(pow(t(1.0), tr)), "pow(1.0,tr(A))");
  EXPECT_EQ(str((one * x) * tr), "1.0*x*tr(A)");
  EXPECT_EQ(str(trace(one * A)), "1.0*tr(A)");
  // the exact one stays the identity
  EXPECT_EQ(c(1) * tr, tr);
  EXPECT_EQ(pow(tr, t(1)), tr);
  EXPECT_EQ(str(pow(t(1), tr)), "1");
}

TEST(ExactOneIdentity, TensorKeepsADoubleOne) {
  using namespace exact_one_test;
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const one = c(1.0);
  EXPECT_NE(one * A, A);
  EXPECT_EQ(str(one * A), "1.0*A");
  EXPECT_EQ(str(c(-1.0) * A), "-1.0*A");
  EXPECT_EQ(A / one, one * A);
  EXPECT_EQ(c(2.0) * (c(rational_t{1, 2}) * A), one * A);
  EXPECT_EQ(str(A + one * A), "2.0*A");
  EXPECT_EQ(c(0.5) * A + c(0.5) * A, one * A);
  EXPECT_TRUE(is_same<tensor_zero>(A - one * A));
  EXPECT_EQ(str(pow(A, one)), "pow(A,1.0)");
  EXPECT_EQ((one * x) * A, x * (one * A));
  EXPECT_EQ(str(one * (A + B)), "1.0*(A+B)");
  // the exact one stays the identity
  EXPECT_EQ(c(1) * A, A);
  EXPECT_EQ(A / c(1), A);
  EXPECT_EQ(c(-1) * A, -A);
  EXPECT_EQ(pow(A, c(1)), A);
}

// Every order and bracketing of three operands gives one form.
TEST(ExactOneIdentity, OneFormOverEveryGrouping) {
  using namespace exact_one_test;
  using scalar_holder = expression_holder<scalar_expression>;
  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  using tensor_holder = expression_holder<tensor_expression>;
  auto [x, y] = make_scalar_variable("x", "y");
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t = [](scalar_holder const &s) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(s);
  };
  std::vector<std::tuple<std::array<scalar_holder, 3>, names>> const scalar{
      {{c(1.0), x, y}, {"1.0*x*y"}},
      {{c(0.5), c(2.0), x}, {"1.0*x"}},
      {{c(0.5), c(2.0), c(3)}, {"3.0"}},
      {{c(-1.0), c(-1), x}, {"1.0*x"}},
      {{c(1.0), x, pow(x, -1)}, {"1.0*x/x"}},
      {{c(1.0), c(0.0), log(x)}, {"0.0*log(x)"}}};
  for (auto const &[operands, expected] : scalar)
    EXPECT_EQ(products(operands), expected) << *expected.begin();
  EXPECT_EQ(sums(std::array{c(0.5) * x, c(0.5) * x, x}), names{"2.0*x"});
  // the kind of a cancelled double is not kept: the accepted class of a
  // double fold that lands on zero, as in SymEngine and SymPy
  EXPECT_EQ(sums(std::array{x, x, c(-1.0) * x}), (names{"1.0*x", "x"}));

  auto const tr = trace(A);
  EXPECT_EQ(products(std::array<t2s_holder, 3>{t(c(1.0)), t(x), tr}),
            names{"1.0*x*tr(A)"});
  EXPECT_EQ(products(std::array<t2s_holder, 3>{t(c(0.5)), t(c(2.0)), tr}),
            names{"1.0*tr(A)"});
  EXPECT_EQ(sums(std::array{c(0.5) * tr, c(0.5) * tr, tr}), names{"2.0*tr(A)"});

  auto const scaled = [](scalar_holder const &a, scalar_holder const &b,
                         tensor_holder const &T) {
    return names{str((a * b) * T), str((b * a) * T), str(a * (b * T)),
                 str(b * (a * T))};
  };
  EXPECT_EQ(scaled(c(0.5), c(2.0), A), names{"1.0*A"});
  EXPECT_EQ(scaled(c(1.0), x, A), names{"1.0*x*A"});
  EXPECT_EQ(scaled(c(-1.0), c(-1), A), names{"1.0*A"});
  EXPECT_EQ(sums(std::array{c(0.5) * A, c(0.5) * A, A}), names{"2.0*A"});
}

// Exponents of one sign class merge whatever the kind of their numbers:
// the class reads the coefficients by value.
TEST(ExactOneIdentity, ExponentsMergeWhateverTheKindOfTheirNumbers) {
  using namespace exact_one_test;
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  std::vector<std::pair<expression_holder<scalar_expression>,
                        expression_holder<scalar_expression>>> const pairs{
      {y + z, c(2.0) * y + c(2.0) * z},
      {c(1.0) * y + z, c(2.0) * y + c(2) * z},
      {c(1.0) * y + c(2) * z, y + c(2) * z}};
  for (auto const &[a, b] : pairs) {
    auto const product = pow(x, a) * pow(x, b);
    EXPECT_TRUE(is_same<scalar_pow>(product)) << str(product);
    EXPECT_EQ(product, pow(x, a + b)) << str(product);
  }
  EXPECT_EQ(str(pow(x, y + z) * pow(x, c(2.0) * y + c(2.0) * z)),
            "pow(x,3.0*y+3.0*z)");
}

// pow(A,1.0) is A by value, and so is its derivative.
TEST(ExactOneIdentity, DerivativeOfATensorToTheDoubleOne) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const d = diff(pow(A, make_scalar_constant(1.0)), A);
  EXPECT_EQ(d, diff(A, A));
  EXPECT_TRUE(is_same<tensor_zero>(d - diff(A, A)));
}

#ifdef NUMSIM_CAS_PARSER_ENABLED
// The print of a kept double one reads back to the same expression.
TEST(ExactOneIdentity, PrintReadsBackWithTheDoubleOne) {
  using namespace exact_one_test;
  parser::symbol_table st;
  auto const x = st.get_or_declare_scalar("x");
  auto const y = st.get_or_declare_scalar("y");
  auto const A = st.get_or_declare_tensor("A", 2, 3);
  auto const B = st.get_or_declare_tensor("B", 2, 3);
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const one = c(1.0);
  auto const same = [](auto const &e, auto const &read) {
    EXPECT_EQ(read, e) << str(e) << " read as " << str(read);
    EXPECT_EQ(read.get().hash_value(), e.get().hash_value()) << str(e);
  };
  for (auto const &e :
       {one * x, c(-1.0) * x, x * (one * y), one * (x + y), c(-1.0) * (x + y),
        x + one * x, c(0.5) * x + c(0.5) * x, pow(x, one), pow(one, x),
        pow(one * x, 2), pow(x, one * y), sin(one * x), abs(c(-1.0) * x),
        exp(x) * exp(one * x), x / one, one * c(3)})
    same(e, parser::parse_scalar(str(e), st));
  auto const tr = trace(A);
  for (auto const &e : {one * tr, tr + one * tr, tr / one, (one * x) * tr})
    same(e, parser::parse_t2s(str(e), st));
  // (the parser reads no tensor power: pow(A,1.0) is left out, as pow(A,2))
  for (auto const &e : {one * A, c(-1.0) * A, A / one, A + one * A,
                        one * (A + B), (one * x) * A})
    same(e, parser::parse_tensor(str(e), st));
  // a parsed 1.0 is the double: "1.0*x" is not x
  EXPECT_EQ(parser::parse_scalar("1.0*x", st), one * x);
  EXPECT_EQ(parser::parse_scalar("x/1.0", st), one * x);
  EXPECT_EQ(parser::parse_scalar("x^1.0", st), pow(x, one));
  EXPECT_EQ(parser::parse_tensor("-1.0*A", st), c(-1.0) * A);
}
#endif

#ifdef NUMSIM_CAS_INCLUDE_DIR
// An identity is decided by is_one alone: a comparison of a number with 1 or
// -1 by value is left only where a one of either kind is meant (printers, the
// number layer, the NaN exponent of pow, an exponent -1 of either kind). The
// scan reads scalar_number{1}, value() and a dereferenced *c against 1.
TEST(ExactOneIdentity, OnlyIsOneDecidesTheIdentity) {
  namespace fs = std::filesystem;
  std::map<std::string, int> const allowed{
      {"include/numsim_cas/core/scalar_number.h", 1},
      {"include/numsim_cas/core/print_mul_fractions.h", 5},
      {"include/numsim_cas/core/simplifier/simplifier_product.h", 1},
      {"include/numsim_cas/scalar/scalar_std.h", 1},
      {"include/numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h", 1},
      {"include/numsim_cas/tensor/visitors/tensor_latex_printer.h", 1},
      {"src/numsim_cas/core/scalar_number.cpp", 2},
      {"src/numsim_cas/scalar/visitors/scalar_latex_printer.cpp", 1},
      {"src/numsim_cas/tensor_to_scalar/visitors/"
       "tensor_to_scalar_latex_printer.cpp",
       1}};
  std::regex const by_value{R"((==|!=)\s*scalar_number\{-?1(\.0)?\})"
                            R"(|scalar_number\{-?1(\.0)?\}\s*(==|!=))"
                            R"(|(value\(\)|\*\w+)\s*(==|!=)\s*-?1\b(?!\.[1-9]))"
                            R"(|\b-?1(\.0)?\s*(==|!=)\s*\*\w+)"};
  fs::path const root = fs::path{NUMSIM_CAS_INCLUDE_DIR}.parent_path();
  std::map<std::string, int> found;
  for (auto const *dir : {"include", "src"}) {
    ASSERT_TRUE(fs::is_directory(root / dir)) << (root / dir);
    for (auto const &entry : fs::recursive_directory_iterator(root / dir)) {
      auto const ext = entry.path().extension();
      if (!entry.is_regular_file() || (ext != ".h" && ext != ".cpp"))
        continue;
      std::ifstream in(entry.path());
      std::string line;
      int n = 0;
      while (std::getline(in, line))
        n += std::regex_search(line, by_value) ? 1 : 0;
      if (n > 0)
        found[fs::relative(entry.path(), root).generic_string()] = n;
    }
  }
  EXPECT_EQ(found, allowed);
}
#endif

} // namespace numsim::cas

#endif // EXACTONEIDENTITYTEST_H
