#ifndef LOCALEFREENUMBERTEST_H
#define LOCALEFREENUMBERTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <complex>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <numsim_tenscas/core/number_text.h>
#include <numsim_tenscas/scalar/visitors/scalar_latex_printer.h>
#include <numsim_tenscas/tensor/visitors/tensor_latex_printer.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_eigenvalue.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

namespace numsim::tenscas {
namespace locale_free_number_test {

// Groups every digit, so even a two-digit integer changes: no installed
// locale is needed.
struct digit_grouping : std::numpunct<char> {
  char do_thousands_sep() const override { return '.'; }
  char do_decimal_point() const override { return ','; }
  std::string do_grouping() const override { return "\1"; }
};

inline std::locale grouping_locale() {
  return std::locale(std::locale::classic(), new digit_grouping);
}

// Every format setting that changes how a stream writes a number.
inline void make_loud(std::ostream &os) {
  os.imbue(grouping_locale());
  os << std::showpos << std::showbase << std::showpoint << std::uppercase
     << std::hex << std::scientific << std::setprecision(3)
     << std::setfill('*');
}

// Sets the grouping locale as the global one for a scope.
struct global_grouping {
  global_grouping() : m_old(std::locale::global(grouping_locale())) {}
  ~global_grouping() { std::locale::global(m_old); }
  global_grouping(global_grouping const &) = delete;
  global_grouping &operator=(global_grouping const &) = delete;
  std::locale m_old;
};

template <typename T> std::string plain_text(T const &value) {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << value;
  return os.str();
}

template <typename T> std::string loud_text(T const &value) {
  std::ostringstream os;
  make_loud(os);
  os << value;
  return os.str();
}

template <template <typename> class Printer, typename Expr>
std::string latex_text(Expr const &expr, bool loud) {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  if (loud) {
    make_loud(os);
    os.width(12);
  }
  // Named: the printer keeps a reference to its config.
  auto const config = latex_config::default_config();
  Printer<std::ostream> printer(os, config);
  printer.apply(expr);
  return os.str();
}

inline scalar_number two_to(int k) {
  return *pow(scalar_number{2}, scalar_number{k});
}

inline std::vector<scalar_number> sample_numbers() {
  return {scalar_number{1000},
          scalar_number{-1234567},
          scalar_number{std::numeric_limits<std::int64_t>::min()},
          scalar_number{1000, 3001},
          scalar_number{-25, 1024},
          two_to(100),
          two_to(100) / scalar_number{3},
          -two_to(70) / two_to(100) / scalar_number{7},
          scalar_number{1234.5},
          scalar_number{2000.0},
          scalar_number{1e22},
          scalar_number{-1.25e-7},
          scalar_number{0.1},
          scalar_number{std::complex<double>{1500.5, -2.0}},
          scalar_number{std::complex<double>{1.0 / 3.0, 1e10}}};
}

struct samples {
  using scalar_holder = expression_holder<scalar_expression>;
  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  using tensor_holder = expression_holder<tensor_expression>;

  scalar_holder x{std::get<0>(make_scalar_variable("x"))};
  scalar_holder y{std::get<0>(make_scalar_variable("y"))};
  tensor_holder A{std::get<0>(
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}}))};
  tensor_holder B{std::get<0>(
      make_tensor_variable(std::tuple{"B", std::size_t{3}, std::size_t{2}}))};

  std::vector<scalar_holder> scalars() const {
    auto const c = [](scalar_number const &n) {
      return make_scalar_constant(n);
    };
    return {c(1000),
            c(scalar_number{1000, 3001}),
            c(two_to(100)),
            c(two_to(100) / scalar_number{3}),
            c(1234.5),
            c(2000.0),
            1000 * x + c(scalar_number{1000, 3001}) * y,
            pow(x, 1234) / pow(y, c(scalar_number{15, 11})),
            c(two_to(90)) * x + 1500.25 * pow(y, 2000.0)};
  }

  std::vector<t2s_holder> t2s() const {
    return {1000 * trace(A),
            make_scalar_constant(scalar_number{1000, 3001}) * det(A),
            pow(trace(A), 1234) + 1500.25 * det(B),
            make_scalar_constant(two_to(100)) * trace(B),
            dot_product(A, sequence{1, 2}, B, sequence{2, 1}),
            make_expression<tensor_to_scalar_eigenvalue>(A, 2),
            make_expression<tensor_to_scalar_divided_difference>(
                A, isotropic_kind::log, std::vector<std::size_t>{0, 1})};
  }

  std::vector<tensor_holder> tensors() const {
    return {1000 * A,
            make_scalar_constant(scalar_number{1000, 3001}) * A + 1500.25 * B,
            make_scalar_constant(two_to(100)) * B,
            pow(A, 12),
            permute_indices(A, sequence{2, 1}),
            inner_product(A, sequence{2}, B, sequence{1}),
            make_expression<identity_tensor>(3, std::size_t{4}),
            make_expression<tensor_zero>(3, std::size_t{2}),
            1000 * trace(A) * B};
  }
};

} // namespace locale_free_number_test

TEST(LocaleFreeNumber, IntegerStringIgnoresTheGlobalLocale) {
  locale_free_number_test::global_grouping const guard;
  EXPECT_EQ(detail::integer_string(1000), "1000");
  EXPECT_EQ(detail::integer_string(std::int64_t{-1234567}), "-1234567");
  EXPECT_EQ(detail::integer_string(std::size_t{12}), "12");
  EXPECT_EQ(detail::integer_string(std::numeric_limits<std::int64_t>::min()),
            "-9223372036854775808");
  EXPECT_EQ(detail::integer_string(std::numeric_limits<std::uint64_t>::max()),
            "18446744073709551615");
}

TEST(LocaleFreeNumber, NumbersPrintTheSameOnAnyStream) {
  using namespace locale_free_number_test;
  EXPECT_EQ(plain_text(scalar_number{1000}), "1000");
  EXPECT_EQ(plain_text(scalar_number{1000, 3001}), "1000/3001");
  EXPECT_EQ(plain_text(two_to(70)), "1180591620717411303424");
  EXPECT_EQ(plain_text(scalar_number{1234.5}), "1234.5");
  for (auto const &n : sample_numbers()) {
    auto const expected = plain_text(n);
    EXPECT_EQ(loud_text(n), expected);
    EXPECT_EQ(number_string(n), expected);
    global_grouping const guard;
    std::ostringstream os;
    os << n;
    EXPECT_EQ(os.str(), expected);
  }
}

// Each part in the shortest spelling that reads back, whatever the stream's
// precision.
TEST(LocaleFreeNumber, ComplexPartsAreLossless) {
  using namespace locale_free_number_test;
  scalar_number const third{std::complex<double>{1.0 / 3.0, 0.1}};
  EXPECT_EQ(plain_text(third), "(0.3333333333333333,0.1)");
  EXPECT_EQ(loud_text(third), "(0.3333333333333333,0.1)");
  std::ostringstream os;
  os << std::setprecision(17) << third;
  EXPECT_EQ(os.str(), "(0.3333333333333333,0.1)");
  EXPECT_EQ(plain_text(scalar_number{std::complex<double>{1500.5, -2.0}}),
            "(1500.5,-2)");
  EXPECT_EQ(plain_text(scalar_number{std::complex<double>{-0.0, 1234567.0}}),
            "(-0,1234567)");
  EXPECT_EQ(plain_text(scalar_number{std::complex<double>{1e-5, 1e22}}),
            "(1e-05,1e+22)");
}

TEST(LocaleFreeNumber, WidthPadsTheWholeNumber) {
  using namespace locale_free_number_test;
  std::ostringstream os;
  os << std::setfill('*') << std::setw(10) << scalar_number{1, 3};
  EXPECT_EQ(os.str(), "*******1/3");
  EXPECT_EQ(os.width(), 0);
  os.str("");
  os << std::left << std::setw(8) << two_to(70) / scalar_number{3} << "|"
     << std::setw(6) << scalar_number{12} << "|";
  EXPECT_EQ(os.str(), "1180591620717411303424/3|12****|");
}

TEST(LocaleFreeNumber, TextPrintersIgnoreLocaleFlagsAndWidth) {
  using namespace locale_free_number_test;
  samples const s;
  auto const check = [](auto const &exprs) {
    for (auto const &e : exprs) {
      auto const expected = plain_text(e);
      EXPECT_EQ(loud_text(e), expected);
      std::ostringstream os;
      make_loud(os);
      os << std::setw(40) << e;
      EXPECT_EQ(os.str(), expected);
      os.str("");
      os << std::left << std::setw(40);
      print(os, e, default_print_order());
      EXPECT_EQ(os.str(), expected);
    }
  };
  check(s.scalars());
  check(s.t2s());
  check(s.tensors());
  EXPECT_EQ(loud_text(s.scalars()[6]), "1000*x+(1000/3001)*y");
  EXPECT_EQ(loud_text(s.tensors()[4]), plain_text(s.tensors()[4]));
  EXPECT_EQ(loud_text(sequence{11, 2}), "{11, 2}");
  std::ostringstream os;
  os << std::setfill('*') << std::setw(9) << sequence{11, 2};
  EXPECT_EQ(os.str(), "**{11, 2}");
}

TEST(LocaleFreeNumber, LatexPrintersIgnoreLocaleFlagsAndWidth) {
  using namespace locale_free_number_test;
  samples const s;
  for (auto const &e : s.scalars())
    EXPECT_EQ(latex_text<scalar_latex_printer>(e, true),
              latex_text<scalar_latex_printer>(e, false));
  for (auto const &e : s.t2s())
    EXPECT_EQ(latex_text<tensor_to_scalar_latex_printer>(e, true),
              latex_text<tensor_to_scalar_latex_printer>(e, false));
  for (auto const &e : s.tensors())
    EXPECT_EQ(latex_text<tensor_latex_printer>(e, true),
              latex_text<tensor_latex_printer>(e, false));
  EXPECT_EQ(latex_text<scalar_latex_printer>(s.scalars()[0], true), "1000");
  EXPECT_EQ(latex_text<scalar_latex_printer>(s.scalars()[1], true),
            "\\frac{1000}{3001}");
}

// to_string and to_latex write to a stream of their own, which takes the
// global locale.
TEST(LocaleFreeNumber, StringFormsIgnoreTheGlobalLocale) {
  using namespace locale_free_number_test;
  samples const s;
  auto const check = [](auto const &exprs) {
    // By value: the tensor to_string takes a non-const holder.
    for (auto e : exprs) {
      auto const text = to_string(e);
      auto const latex = to_latex(e);
      EXPECT_EQ(text, plain_text(e));
      global_grouping const guard;
      EXPECT_EQ(to_string(e), text);
      EXPECT_EQ(to_latex(e), latex);
    }
  };
  check(s.scalars());
  check(s.t2s());
  check(s.tensors());
}

TEST(LocaleFreeNumber, TheCallersStreamKeepsItsState) {
  using namespace locale_free_number_test;
  samples const s;
  std::ostringstream os;
  make_loud(os);
  auto const flags = os.flags();
  auto const locale = os.getloc();
  auto const check = [&](auto const &value) {
    os.width(30);
    os << value;
    EXPECT_EQ(os.flags(), flags);
    EXPECT_EQ(os.getloc(), locale);
    EXPECT_EQ(os.fill(), '*');
    EXPECT_EQ(os.precision(), 3);
    // Taken, as by any formatted insertion.
    EXPECT_EQ(os.width(), 0);
    EXPECT_TRUE(os.good());
  };
  for (auto const &n : sample_numbers())
    check(n);
  for (auto const &e : s.scalars())
    check(e);
  for (auto const &e : s.t2s())
    check(e);
  for (auto const &e : s.tensors())
    check(e);
  os.width(30);
  auto const config = latex_config::default_config();
  scalar_latex_printer<std::ostream> printer(os, config);
  printer.apply(s.scalars()[7]);
  EXPECT_EQ(os.flags(), flags);
  EXPECT_EQ(os.getloc(), locale);
  // The stream still formats the caller's own numbers its own way.
  os.str("");
  os << std::dec << 1000;
  EXPECT_EQ(os.str(), "+1.0.0.0");
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
// Under a grouping locale 1000 used to print as 1.000, which reads back as
// the double 1.
TEST(LocaleFreeNumber, PrintedFormsReadBackUnderAGroupingLocale) {
  using namespace locale_free_number_test;
  parser::symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  auto y = st.get_or_declare_scalar("y");
  auto A = st.get_or_declare_tensor("A", 2, 3);
  auto B = st.get_or_declare_tensor("B", 2, 3);
  auto const c = [](scalar_number const &n) { return make_scalar_constant(n); };
  global_grouping const guard;

  for (auto const &e : {c(1000), c(scalar_number{1000, 3001}), c(two_to(100)),
                        c(two_to(100) / scalar_number{3}), c(1234.5), c(2000.0),
                        1000 * x + c(scalar_number{1000, 3001}) * y,
                        pow(x, 1234) / pow(y, c(scalar_number{15, 11})),
                        c(two_to(90)) * x + 1500.25 * pow(y, 2000.0)}) {
    auto const text = to_string(e);
    EXPECT_TRUE(*parser::parse_scalar(text, st) == *e) << text;
    std::ostringstream os;
    make_loud(os);
    os << std::setw(40) << e;
    EXPECT_TRUE(*parser::parse_scalar(os.str(), st) == *e) << os.str();
  }
  for (auto const &e :
       {1000 * trace(A), c(scalar_number{1000, 3001}) * det(A),
        pow(trace(A), 1234) + 1500.25 * det(B), c(two_to(100)) * trace(B)}) {
    auto const text = to_string(e);
    EXPECT_TRUE(*parser::parse_t2s(text, st) == *e) << text;
  }
  for (auto e : {1000 * A, c(scalar_number{1000, 3001}) * A + 1500.25 * B,
                 c(two_to(100)) * B}) {
    auto const text = to_string(e);
    EXPECT_TRUE(*parser::parse_tensor(text, st) == *e) << text;
  }
}

// Line and column of a parse error are numbers in a message too.
TEST(LocaleFreeNumber, ParseErrorsIgnoreTheGlobalLocale) {
  using namespace locale_free_number_test;
  auto const message = [] {
    parser::symbol_table st;
    try {
      [[maybe_unused]] auto const e =
          parser::parse_scalar("1000+1000+1000+)", st);
    } catch (std::exception const &error) {
      return std::string(error.what());
    }
    return std::string();
  };
  auto const expected = message();
  EXPECT_NE(expected.find("1:15"), std::string::npos) << expected;
  global_grouping const guard;
  EXPECT_EQ(message(), expected);
}
#endif

} // namespace numsim::tenscas

#endif // LOCALEFREENUMBERTEST_H
