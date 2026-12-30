#ifndef UNBOUNDEDEXACTNUMBERTEST_H
#define UNBOUNDEDEXACTNUMBERTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::tenscas {
namespace {

std::string number_text(scalar_number const &n) {
  std::ostringstream os;
  os << n;
  return os.str();
}

scalar_number two_to(int k) { return *pow(scalar_number{2}, scalar_number{k}); }

hash_t number_hash(scalar_number const &n) {
  hash_t h = 0;
  hash_combine(h, n);
  return h;
}

// The double an exact number converts to.
double nearest(scalar_number const &n) {
  return std::visit(
      [](auto const &x) -> double {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, rational_t> ||
                      std::is_same_v<T, big_exact>)
          return x.to_double();
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return x.real();
        else
          return static_cast<double>(x);
      },
      n.raw());
}

} // namespace

TEST(UnboundedExactNumber, IntegerFoldsStayExactPastInt64) {
  constexpr auto max = std::numeric_limits<std::int64_t>::max();
  constexpr auto min = std::numeric_limits<std::int64_t>::min();
  auto const p62 = scalar_number{std::int64_t{1} << 62};
  EXPECT_EQ(number_text(scalar_number{max} + scalar_number{1}),
            "9223372036854775808");
  EXPECT_EQ(number_text(scalar_number{min} - scalar_number{1}),
            "-9223372036854775809");
  EXPECT_EQ(number_text(p62 * scalar_number{4}), "18446744073709551616");
  EXPECT_EQ(number_text(-scalar_number{min}), "9223372036854775808");
  EXPECT_EQ(number_text(scalar_number{min}.abs()), "9223372036854775808");
  EXPECT_EQ(number_text(two_to(100)), "1267650600228229401496703205376");
  EXPECT_TRUE(is_exact(two_to(100)));
  EXPECT_TRUE(is_integer(two_to(100)));
}

TEST(UnboundedExactNumber, RationalFoldsStayExactPastInt64) {
  auto const big = std::int64_t{1} << 40;
  auto const a = scalar_number(rational_t{big + 1, big});
  auto const b = scalar_number(rational_t{big + 3, big + 2});
  auto const s = a + b;
  ASSERT_TRUE(is_exact(s));
  EXPECT_FALSE(is_integer(s));
  EXPECT_EQ(s - b, a);
  EXPECT_EQ((s - a) * scalar_number{big + 2}, scalar_number{big + 3});
  EXPECT_EQ(number_text(scalar_number{1} / two_to(64)),
            "1/18446744073709551616");
  // int64 min against a rational: exact, and whole where it is whole
  constexpr auto min = std::numeric_limits<std::int64_t>::min();
  auto const half = scalar_number(1, 2);
  EXPECT_EQ(scalar_number{min} * half, scalar_number{min / 2});
  EXPECT_TRUE(
      std::holds_alternative<std::int64_t>((scalar_number{min} * half).raw()));
  EXPECT_EQ(scalar_number{min} / half, scalar_number{min} * scalar_number{2});
  EXPECT_EQ(scalar_number(min, 3) * scalar_number{3}, scalar_number{min});
}

// A value has one representation, so a big intermediate that comes back into
// range is an int64 again and hashes as one.
TEST(UnboundedExactNumber, ValuesBackInRangeAreInt64) {
  auto const back = (two_to(70) + scalar_number{5}) - two_to(70);
  ASSERT_TRUE(std::holds_alternative<std::int64_t>(back.raw()));
  EXPECT_EQ(number_hash(back), number_hash(scalar_number{5}));
  auto const q =
      (two_to(70) + scalar_number{1}) / (two_to(71) + scalar_number{2});
  auto const *r = std::get_if<rational_t>(&q.raw());
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->num, 1);
  EXPECT_EQ(r->den, 2);
  EXPECT_EQ(number_hash(q), number_hash(scalar_number(1, 2)));
}

// Big values hash by value, the same on every target.
TEST(UnboundedExactNumber, BigHashesArePinned) {
  EXPECT_EQ(number_hash(two_to(64)),
            number_hash(two_to(63) * scalar_number{2}));
  EXPECT_NE(number_hash(two_to(64)), number_hash(-two_to(64)));
  EXPECT_NE(number_hash(two_to(64)),
            number_hash(scalar_number{1} / two_to(64)));
  EXPECT_EQ(number_hash(two_to(64)), 3005401531174826846u);
  EXPECT_EQ(number_hash(-scalar_number{1} / two_to(64)), 3005401618080670173u);
}

TEST(UnboundedExactNumber, DecimalIntegersReadExactly) {
  auto const n =
      scalar_number::from_decimal_integer("-000123456789012345678901");
  ASSERT_TRUE(n.has_value());
  EXPECT_EQ(number_text(*n), "-123456789012345678901");
  EXPECT_EQ(scalar_number::from_decimal_integer("0042"), scalar_number{42});
  EXPECT_FALSE(scalar_number::from_decimal_integer("12a").has_value());
  EXPECT_FALSE(scalar_number::from_decimal_integer("-").has_value());
  EXPECT_EQ(scalar_number{std::numeric_limits<std::uint64_t>::max()},
            two_to(64) - scalar_number{1});
}

// Exact numbers and doubles compare by exact value: no value is rounded onto
// another, so == is an equivalence and < a strict weak order across kinds.
TEST(UnboundedExactNumber, CrossKindComparisonIsExact) {
  auto const third = scalar_number(1, 3);
  auto const third_double = scalar_number{1.0 / 3.0};
  // the exact value of the double 1/3
  auto const third_double_exact = scalar_number{6004799503160661} / two_to(54);
  EXPECT_NE(third, third_double);
  EXPECT_EQ(third_double, third_double_exact);
  EXPECT_TRUE(numeric_less(third_double, third));
  auto const p62 = std::int64_t{1} << 62;
  EXPECT_NE(scalar_number{p62 + 1}, scalar_number{static_cast<double>(p62)});
  EXPECT_TRUE(numeric_less(scalar_number{static_cast<double>(p62)},
                           scalar_number{p62 + 1}));
  EXPECT_EQ(scalar_number{p62}, scalar_number{static_cast<double>(p62)});
  EXPECT_EQ(two_to(70), scalar_number{std::ldexp(1.0, 70)});
  EXPECT_NE(two_to(70) + scalar_number{1}, scalar_number{std::ldexp(1.0, 70)});
  EXPECT_TRUE(numeric_less(two_to(1100), scalar_number{HUGE_VAL}));
  EXPECT_TRUE(numeric_less(scalar_number{DBL_MAX}, two_to(1100)));
  EXPECT_TRUE(
      numeric_less(scalar_number{0.0}, scalar_number{1} / two_to(1100)));
  EXPECT_EQ(scalar_number{-0.0}, scalar_number{0});
  EXPECT_EQ(scalar_number(std::complex<double>{2.0, 0.0}), scalar_number{2});
  EXPECT_NE(scalar_number(std::complex<double>{0.5, 0.0}), scalar_number(1, 3));
}

TEST(UnboundedExactNumber, OrderIsStrictWeakAcrossKinds) {
  auto const p62 = std::int64_t{1} << 62;
  std::vector<scalar_number> const corpus = {
      scalar_number{0},
      scalar_number{-0.0},
      scalar_number{0.0},
      scalar_number(1, 3),
      scalar_number{1.0 / 3.0},
      scalar_number{6004799503160661} / two_to(54),
      scalar_number{p62},
      scalar_number{p62 + 1},
      scalar_number{p62 + 2},
      scalar_number{static_cast<double>(p62)},
      two_to(70),
      two_to(70) + scalar_number{1},
      scalar_number{std::ldexp(1.0, 70)},
      -two_to(70),
      scalar_number{1} / two_to(70),
      scalar_number{std::ldexp(1.0, -70)},
      scalar_number{std::numeric_limits<double>::infinity()},
      scalar_number{-std::numeric_limits<double>::infinity()},
      scalar_number{std::numeric_limits<double>::quiet_NaN()},
      scalar_number{std::numeric_limits<std::int64_t>::min()},
      scalar_number{-9223372036854775808.0},
  };
  auto const equivalent = [](scalar_number const &a, scalar_number const &b) {
    return !(a < b) && !(b < a);
  };
  for (auto const &a : corpus) {
    EXPECT_FALSE(a < a) << a;
    for (auto const &b : corpus) {
      if (a < b) {
        EXPECT_FALSE(b < a) << a << " " << b;
      }
      for (auto const &c : corpus) {
        if (a < b && b < c) {
          EXPECT_TRUE(a < c) << a << " " << b << " " << c;
        }
        if (equivalent(a, b) && equivalent(b, c)) {
          EXPECT_TRUE(equivalent(a, c)) << a << " " << b << " " << c;
        }
        if (a == b && b == c) {
          EXPECT_TRUE(a == c) << a << " " << b << " " << c;
        }
      }
    }
  }
}

// #760: -2^63 is the exact int64 min, whichever grouping builds it.
TEST(UnboundedExactNumber, MostNegativeInt64StaysExact) {
  auto c = [](auto v) { return make_scalar_constant(v); };
  auto const p62 = std::int64_t{1} << 62;
  auto const x = make_expression<scalar>("x");
  EXPECT_EQ((c(-2) * c(p62)) * c(2), c(-2) * (c(p62) * c(2)));
  EXPECT_EQ(c(-2) * c(p62), c(std::numeric_limits<std::int64_t>::min()));
  EXPECT_EQ(to_string((c(-2) * c(p62)) * c(2)), "-18446744073709551616");
  EXPECT_EQ((x * c(-2) * c(p62)) * c(2), x * (c(-2) * (c(p62) * c(2))));
}

// #737: a power that an exact number holds is that number, whichever
// spelling builds it.
TEST(UnboundedExactNumber, ExactPowersHaveOneForm) {
  auto c = [](auto v) { return make_scalar_constant(v); };
  auto const half = c(scalar_number(1, 2));
  EXPECT_EQ(pow(c(2), c(62)) * c(2), pow(c(2), c(63)));
  EXPECT_EQ(pow(c(2), half) * pow(c(2), c(62)) * c(2),
            pow(c(2), c(scalar_number(127, 2))));
  EXPECT_EQ(pow(c(scalar_number(1, 10)), c(41)), pow(c(10), c(-41)));
  EXPECT_EQ(pow(c(10), c(400)) - pow(c(10), c(400)), c(0));
  EXPECT_EQ(c(10) * pow(c(10), c(40)), pow(c(10), c(41)));
  // past the size bound an exact power stays a power
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(3), c(100000))));
}

// One rounding to the nearest double, ties to even, for every exact kind;
// the subnormal range and the overflow edge included.
TEST(UnboundedExactNumber, ConversionToDoubleRoundsOnce) {
  auto const one = scalar_number{1};
  auto const tiny = (two_to(112) + two_to(60) + one) / two_to(1135);
  EXPECT_EQ(nearest(tiny), 0x0.8000000000001p-1022);
  EXPECT_EQ(nearest(-tiny), -0x0.8000000000001p-1022);
  auto const r = scalar_number{2356064425258417221, 3306906422018949273};
  ASSERT_TRUE(std::holds_alternative<rational_t>(r.raw()));
  EXPECT_EQ(nearest(r), 0x1.6cc8952dcb750p-1);

  auto const min_sub = one / two_to(1074);
  EXPECT_EQ(nearest(min_sub), 0x0.0000000000001p-1022);
  EXPECT_EQ(nearest(min_sub / scalar_number{2}), 0.0); // tie to even
  EXPECT_TRUE(std::signbit(nearest(-min_sub / scalar_number{2})));
  EXPECT_EQ(nearest(min_sub / scalar_number{2} + one / two_to(1200)),
            0x0.0000000000001p-1022);
  EXPECT_EQ(nearest(scalar_number{3} / two_to(1076)), 0x0.0000000000001p-1022);
  EXPECT_EQ(nearest(one / two_to(1022) - one / two_to(1076)), 0x1p-1022);
  EXPECT_EQ(nearest(one / two_to(1022) - one / two_to(1075)), 0x1p-1022);

  auto const max = (two_to(53) - one) * two_to(971);
  auto const half_ulp = two_to(970);
  EXPECT_EQ(nearest(max), DBL_MAX);
  EXPECT_EQ(nearest(max + half_ulp - one), DBL_MAX);
  EXPECT_EQ(nearest(max + half_ulp), std::numeric_limits<double>::infinity());
  EXPECT_EQ(nearest(-(max + half_ulp)),
            -std::numeric_limits<double>::infinity());

  scalar_evaluator<double> ev;
  EXPECT_EQ(ev.apply(make_scalar_constant(tiny)), 0x0.8000000000001p-1022);
  EXPECT_EQ(ev.apply(make_scalar_constant(r)), 0x1.6cc8952dcb750p-1);
}

// The powers of 0, 1 and -1 stay bounded, so they fold for an integer
// exponent of any size; 0 to a negative power is undefined.
TEST(UnboundedExactNumber, UnitBasesFoldPastInt64Exponents) {
  auto c = [](auto v) { return make_scalar_constant(v); };
  auto const big = two_to(64);
  auto const odd = big + scalar_number{1};
  EXPECT_EQ(pow(c(-1), c(odd)), c(-1));
  EXPECT_EQ(pow(c(-1), c(big)), c(1));
  EXPECT_EQ(pow(c(-1), c(-odd)), c(-1));
  EXPECT_EQ(pow(c(1), c(big)), c(1));
  EXPECT_EQ(pow(c(1), c(-big)), c(1));
  EXPECT_EQ(pow(c(0), c(big)), c(0));
  EXPECT_FALSE(pow(scalar_number{0}, -big).has_value());
  EXPECT_FALSE(pow(scalar_number{0}, -odd).has_value());
  auto const neg_one = pow(scalar_number{-1.0}, odd);
  ASSERT_TRUE(neg_one.has_value());
  EXPECT_TRUE(std::holds_alternative<double>(neg_one->raw()));
  EXPECT_EQ(*neg_one, scalar_number{-1.0});
  // other bases and a non-integer exponent stay powers
  EXPECT_FALSE(pow(scalar_number{2}, big).has_value());
  EXPECT_FALSE(pow(scalar_number{-1}, big / scalar_number{3}).has_value());
}

// A moved-from big value still holds its number.
TEST(UnboundedExactNumber, MovedFromBigValueIsReadable) {
  auto const value = two_to(100) / scalar_number{3};
  auto from = value;
  auto const to = std::move(from);
  EXPECT_EQ(to, value);
  EXPECT_EQ(from, value); // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(number_hash(from), number_hash(value));
  EXPECT_EQ(from.abs(), value);
}

// Scalar numbers are the coefficients of tensor-to-scalar and tensor terms.
TEST(UnboundedExactNumber, CoefficientsStayExactInEveryDomain) {
  auto c = [](auto v) { return make_scalar_constant(v); };
  auto const p62 = std::int64_t{1} << 62;
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const tr = trace(X);
  auto const big = c(p62) * c(4);
  EXPECT_EQ((c(p62) * tr) * c(4), big * tr);
  EXPECT_EQ(c(p62) * (c(4) * tr), big * tr);
  EXPECT_EQ((c(p62) * X) * c(4), big * X);
  EXPECT_EQ(c(p62) * (c(4) * X), big * X);
  EXPECT_EQ((big * X) * (c(1) / c(4)), c(p62) * X);
  EXPECT_EQ((c(p62) * X + c(p62) * X) + c(p62) * X + c(p62) * X, big * X);
}

} // namespace numsim::tenscas

#endif // UNBOUNDEDEXACTNUMBERTEST_H
