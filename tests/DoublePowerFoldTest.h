#ifndef DOUBLEPOWERFOLDTEST_H
#define DOUBLEPOWERFOLDTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// A power of two numbers with a double among them folds to the double the
// evaluator gives it, where it is real and no pole, in the scalar and the
// tensor-to-scalar domain. pow(e, 0) is the 1 of the exponent's kind.
namespace numsim::tenscas {

namespace double_power_test {

using scalar_holder = expression_holder<scalar_expression>;

inline auto c(scalar_number v) { return make_scalar_constant(v); }
inline auto t(scalar_number v) {
  return domain_traits<tensor_to_scalar_expression>::make_constant(v);
}
template <typename Holder> std::string str(Holder e) { return to_string(e); }

inline std::optional<double> double_of(scalar_holder const &e) {
  auto const v = domain_traits<scalar_expression>::try_numeric(e);
  if (!v || is_exact(*v))
    return std::nullopt;
  return detail::as_double(*v);
}

// The same double, bit for bit; a constant has no sign of zero.
inline bool same_bits(double a, double b) {
  return (std::isnan(a) && std::isnan(b)) || (a == 0.0 && b == 0.0) ||
         std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// 10^n, exact; 2^64; (2^54+1)/2, whose double is the integer 2^53.
inline scalar_number ten_to(std::int64_t n) {
  return *pow(scalar_number{10}, scalar_number{n});
}
inline scalar_number const two_64 =
    *scalar_number::from_decimal_integer("18446744073709551616");
inline scalar_number const half_odd =
    *scalar_number::from_decimal_integer("18014398509481985") /
    scalar_number{2};

constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double inf = std::numeric_limits<double>::infinity();

} // namespace double_power_test

TEST(DoublePowerFold, PowersOfNumbersWithADoubleAreDoubles) {
  using namespace double_power_test;
  using double_power_test::scalar_holder;
  struct row {
    scalar_holder base, exponent;
    double value;
  };
  auto const half = c(scalar_number{1, 2});
  auto const third = c(scalar_number{1, 3});
  std::vector<row> const rows{
      {c(2), c(0.5), std::pow(2.0, 0.5)},
      {third, c(0.5), std::pow(1.0 / 3, 0.5)},
      {third, c(-1.0 / 3), std::pow(1.0 / 3, -1.0 / 3)},
      {c(2), c(1.5), std::pow(2.0, 1.5)},
      {c(1.5), c(1.5), std::pow(1.5, 1.5)},
      {c(4), c(0.5), 2.0},
      {c(8), c(1.0 / 3), std::pow(8.0, 1.0 / 3)},
      {c(2.5), third, std::pow(2.5, 1.0 / 3)},
      {c(0), c(0.5), 0.0},
      {c(0.0), c(0.5), 0.0},
      {c(0.0), half, 0.0},
      {c(1.0), c(2), 1.0},
      {c(1.0), c(0.5), 1.0},
      {c(1), c(0.5), 1.0},
      // a negative base with an integer or infinite exponent is real
      {c(-2.0), c(3), -8.0},
      {c(-8.0), c(-1.0), -0.125},
      {c(-2.0), c(inf), inf},
      {c(-0.5), c(inf), 0.0},
      // outside the range of a double, the C result
      {c(2), c(1e30), inf},
      {c(2), c(inf), inf},
      {c(0.5), c(-inf), inf},
      {c(2), c(-1e30), 0.0},
  };
  for (auto const &r : rows) {
    auto const p = pow(r.base, r.exponent);
    auto const where = str(r.base) + " ^ " + str(r.exponent) + " = " + str(p);
    auto const v = double_of(p);
    ASSERT_TRUE(v.has_value()) << where;
    EXPECT_TRUE(same_bits(*v, r.value)) << where;
  }
  EXPECT_EQ(str(pow(c(2), c(0.5))), "1.4142135623730951");
  EXPECT_EQ(str(pow(c(8), c(1.0 / 3))), "2.0");
  // the exact exponent folds only where the power is exact; the exponent 1/2
  // of a double is the sqrt node and its function rules
  EXPECT_EQ(str(pow(c(2), half)), "sqrt(2)");
  EXPECT_EQ(pow(c(2.0), half), sqrt(c(2.0)));
}

TEST(DoublePowerFold, NotRealOrAPoleStays) {
  using namespace double_power_test;
  using double_power_test::scalar_holder;
  auto const half = c(scalar_number{1, 2});
  auto const third = c(scalar_number{1, 3});
  for (auto const &[base, exponent] :
       std::vector<std::pair<scalar_holder, scalar_holder>>{
           {c(-8), c(1.0 / 3)},
           {c(-2.0), c(0.5)},
           {c(-8.0), third},
           {c(-2.0), half},
           {c(-inf), c(0.5)},
           {c(-inf), third},
           {c(-1.0), c(std::nextafter(2.0, 3.0))},
           {c(0), c(-0.5)},
           {c(0.0), c(-1)},
           {c(0.0), c(-1.0)},
           {c(0.0), c(-0.5)},
           {c(0.0), c(-inf)},
           {c(0.0), c(scalar_number{-1, 2})},
       }) {
    auto const p = pow(base, exponent);
    EXPECT_FALSE(double_of(p).has_value())
        << str(base) << " ^ " << str(exponent) << " = " << str(p);
  }
  EXPECT_EQ(str(pow(c(-2.0), c(0.5))), "pow(-2.0,0.5)");
  EXPECT_EQ(str(pow(c(0.0), c(-0.5))), "pow(0.0,-0.5)");
}

TEST(DoublePowerFold, ANaNOperandGivesNaN) {
  using namespace double_power_test;
  for (auto const &p :
       {pow(c(1.0), c(nan)), pow(c(1), c(nan)), pow(c(nan), c(0.5)),
        pow(c(2), c(nan)), pow(c(nan), c(2)), pow(c(-2.0), c(nan)),
        pow(c(0.0), c(nan))})
    EXPECT_EQ(str(p), "nan");
  EXPECT_EQ(str(pow(t(1.0), t(nan))), "nan");
  EXPECT_EQ(str(pow(t(nan), t(0.5))), "nan");
}

TEST(DoublePowerFold, ZeroPowerIsTheOneOfTheExponentsKind) {
  using namespace double_power_test;
  auto [x] = make_scalar_variable("x");
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const tr = trace(A);
  // the exact 0: the exact 1, whatever the base
  for (auto const &p : {pow(c(2.0), c(0)), pow(c(1.0), c(0)), pow(c(0.0), c(0)),
                        pow(c(nan), c(0)), pow(c(inf), c(0)), pow(x, c(0))})
    EXPECT_TRUE(is_same<scalar_one>(p)) << str(p);
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(pow(t(2.0), t(0))));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(pow(tr, t(0))));
  EXPECT_TRUE(is_same<identity_tensor>(pow(A, 0)));
  // the double 0: the double 1.0
  for (auto const &p :
       {pow(c(2), c(0.0)), pow(c(0.0), c(0.0)), pow(c(0), c(0.0)),
        pow(c(nan), c(0.0)), pow(c(inf), c(0.0)), pow(x, c(0.0))})
    EXPECT_EQ(p, c(1.0)) << str(p);
  EXPECT_EQ(pow(t(2), t(0.0)), t(1.0));
  EXPECT_EQ(pow(tr, t(0.0)), t(1.0));
  EXPECT_EQ(pow(tr, c(0.0)), t(1.0));
  EXPECT_EQ(str(pow(A, c(0.0))), "1.0*I");
  EXPECT_EQ(pow(pow(A, 2), c(0.0)), pow(A, c(0.0)));
}

TEST(DoublePowerFold, T2sNumbersFoldAsScalars) {
  using namespace double_power_test;
  EXPECT_EQ(pow(t(2), t(0.5)), t(std::pow(2.0, 0.5)));
  EXPECT_EQ(pow(t(1), t(0.5)), t(1.0));
  EXPECT_EQ(str(pow(t(-8), t(1.0 / 3))), "pow(-8,0.3333333333333333)");
  EXPECT_EQ(str(pow(t(0), t(-0.5))), "pow(0,-0.5)");
}

// The real domain and the sign are decided on the exact operands, the double
// gives only the value.
TEST(DoublePowerFold, ExactOperandsKeepTheirSignAndParity) {
  using namespace double_power_test;
  auto const inf_c = c(inf);
  // a negative base to an exact non-integer has no real value, though the
  // double of the exponent is the whole 2^53
  for (double const base : {-1.0, -2.0, -0.5}) {
    EXPECT_FALSE(double_of(pow(c(base), c(half_odd))).has_value()) << base;
    EXPECT_FALSE(domain_traits<tensor_to_scalar_expression>::try_numeric(
                     pow(t(base), t(half_odd)))
                     .has_value())
        << base;
  }
  // a negative exact base that underflows is still negative
  EXPECT_FALSE(double_of(pow(c(-ten_to(-400)), c(0.5))).has_value());
  EXPECT_FALSE(domain_traits<tensor_to_scalar_expression>::try_numeric(
                   pow(t(-ten_to(-400)), t(0.5)))
                   .has_value());
  EXPECT_EQ(pow(c(-ten_to(-400)), c(3.0)), c(0.0));
  // the sign of a negative base to an integer past int64 is its parity
  auto const odd = two_64 + scalar_number{1};
  for (double const base : {-2.0, -1.5, -1.0000000000000002}) {
    EXPECT_EQ(pow(c(base), c(odd)), -inf_c) << base;
    EXPECT_EQ(pow(c(base), c(two_64)), inf_c) << base;
    EXPECT_EQ(pow(t(base), t(odd)), t(-inf)) << base;
  }
  EXPECT_EQ(pow(c(-0.5), c(odd)), c(0.0));
  EXPECT_EQ(pow(c(-1.0), c(odd)), c(-1.0));
  // outside the range of a double, the C result, but never across a pole
  EXPECT_EQ(pow(c(ten_to(400)), c(0.5)), inf_c);
  EXPECT_EQ(pow(c(ten_to(-400)), c(0.5)), c(0.0));
  EXPECT_EQ(pow(c(-ten_to(400)), c(3.0)), -inf_c);
  EXPECT_EQ(pow(t(ten_to(400)), t(0.5)), t(inf));
  EXPECT_FALSE(double_of(pow(c(ten_to(-400)), c(-0.5))).has_value());
  // a whole double exponent of an exact base is the exact power, rounded
  EXPECT_EQ(pow(c(-ten_to(-400)), c(-1.0)), -inf_c);
  EXPECT_FALSE(double_of(pow(c(0.0), c(-ten_to(-400)))).has_value());
  EXPECT_FALSE(double_of(pow(c(0.0), c(ten_to(-400)))).has_value());
  EXPECT_FALSE(double_of(pow(c(2.0), c(ten_to(-400)))).has_value());
}

// Over the border cases of values_of_power and poles_of_power, a power folds
// exactly where the evaluator gives the unfolded node a value without asking
// its policy, and the folded number is that value, bit for bit.
TEST(DoublePowerFold, FoldIsTheEvaluatorValueOnTheTableBorder) {
  using namespace double_power_test;
  double const tiny = std::numeric_limits<double>::denorm_min();
  std::vector<scalar_number> const bases{-inf,
                                         -1e300,
                                         -2.0,
                                         -1.0,
                                         -tiny,
                                         -0.0,
                                         0.0,
                                         tiny,
                                         0.5,
                                         1.0,
                                         2.0,
                                         1e300,
                                         inf,
                                         nan,
                                         scalar_number{-8},
                                         scalar_number{0},
                                         scalar_number{1},
                                         scalar_number{2},
                                         scalar_number{1, 3},
                                         scalar_number{-1, 2},
                                         ten_to(400),
                                         -ten_to(400),
                                         ten_to(-400),
                                         -ten_to(-400),
                                         two_64 + scalar_number{1}};
  std::vector<scalar_number> const exponents{-inf,
                                             -2.0,
                                             -1.5,
                                             -1.0,
                                             -0.5,
                                             -tiny,
                                             tiny,
                                             0.5,
                                             std::nextafter(1.0, 0.0),
                                             1.0,
                                             std::nextafter(1.0, 2.0),
                                             2.0,
                                             std::nextafter(2.0, 3.0),
                                             3.0,
                                             1e30,
                                             9007199254740993.0,
                                             inf,
                                             nan,
                                             scalar_number{-1, 2},
                                             scalar_number{1, 2},
                                             scalar_number{1, 3},
                                             scalar_number{3},
                                             scalar_number{-3},
                                             two_64,
                                             two_64 + scalar_number{1},
                                             -two_64 - scalar_number{1},
                                             half_odd,
                                             -half_odd,
                                             ten_to(400),
                                             ten_to(-400),
                                             -ten_to(-400)};
  throw_on_undefined<double> const strict;
  std::size_t folded = 0, kept = 0;
  for (auto const &a : bases) {
    for (auto const &b : exponents) {
      // the exponent 1/2 is the sqrt node, folded by its function rules
      if ((is_exact(a) && is_exact(b)) ||
          (is_exact(b) && b == scalar_number{1, 2}))
        continue;
      auto const p = pow(c(a), c(b));
      auto const node = make_expression<scalar_pow>(c(a), c(b));
      auto const where = str(c(a)) + " ^ " + str(c(b)) + " = " + str(p);
      scalar_evaluator<double> ev(strict);
      double value = 0.0;
      bool defined = true;
      try {
        value = ev.apply(node);
      } catch (evaluation_error const &) {
        defined = false;
      }
      auto const number = double_of(p);
      // Where a double loses the class of an exact operand, the class
      // decides: a negative base that underflows, a non-integer exponent
      // whose double is whole (or 0: no zero power), the parity of an
      // integer past 2^53.
      double const ad = *detail::as_double(a), bd = *detail::as_double(b);
      bool const negative = numeric_less(a, scalar_number{0});
      bool const b_integer = is_exact(b)
                                 ? is_integer(b)
                                 : !std::isfinite(bd) || bd == std::trunc(bd);
      bool const b_lost = is_exact(b) && !b_integer && bd == std::trunc(bd);
      bool const a_lost = is_exact(a) && negative && ad == 0.0 && !b_integer;
      if (a_lost || (b_lost && (negative || bd == 0.0)))
        defined = false;
      if (defined && negative && is_exact(b) && b_integer)
        value = is_integer(b / scalar_number{2}) ? std::abs(value)
                                                 : -std::abs(value);
      // a whole double exponent of an exact base is the exact power rounded
      // once, which can be closer than std::pow of the rounded base, and is
      // no pole where the base only rounds to 0
      bool const exact_power =
          is_exact(a) && std::isfinite(bd) && bd == std::trunc(bd);
      if (exact_power && ad == 0.0 && a != scalar_number{0} && bd < 0.0) {
        defined = true;
        value = negative && std::fmod(bd, 2.0) != 0.0 ? -inf : inf;
      }
      EXPECT_EQ(number.has_value(), defined) << where;
      if (number && defined) {
        if (exact_power && !same_bits(*number, value))
          EXPECT_NEAR(*number, value,
                      std::abs(value) * std::numeric_limits<double>::epsilon())
              << where;
        else
          EXPECT_TRUE(same_bits(*number, value)) << where;
        ++folded;
      } else if (!number) {
        ++kept;
      }
      // the t2s power is the scalar one
      EXPECT_EQ(str(pow(t(a), t(b))), str(p)) << where;
    }
  }
  EXPECT_GT(folded, 300u);
  EXPECT_GT(kept, 30u);
}

} // namespace numsim::tenscas

#endif // DOUBLEPOWERFOLDTEST_H
