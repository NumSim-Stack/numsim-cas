#ifndef NUMERICEXPONENTTEST_H
#define NUMERICEXPONENTTEST_H

#include <cfenv>
#include <cfloat>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>

#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace numsim::cas {

namespace {

template <class H> scalar_number constant_value(H const &h) {
  if (is_same<scalar_negative>(h))
    return -constant_value(h.template get<scalar_negative>().expr());
  return *get_scalar_number(h);
}

// scalar_number holds int64; larger unsigned values are stored as doubles.
template <class T> scalar_number expected_value(T v) {
  if constexpr (std::is_unsigned_v<T>) {
    if (static_cast<std::uintmax_t>(v) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max()))
      return scalar_number{static_cast<double>(v)};
  }
  return scalar_number{static_cast<std::int64_t>(v)};
}

} // namespace

// Every call below must compile for every standard integer type, signed and
// unsigned.
static_assert(requires(expression_holder<scalar_expression> x,
                       expression_holder<tensor_expression> A,
                       expression_holder<tensor_to_scalar_expression> q) {
  make_scalar_constant(2u);
  make_scalar_constant(std::size_t{2});
  make_scalar_constant(2ull);
  pow(x, 2u);
  pow(A, 2u);
  pow(q, 2u);
  pow(A, std::size_t{2});
  pow(q, std::size_t{2});
});

// Numbers are arithmetic but never bool.
static_assert(requires(expression_holder<scalar_expression> x,
                       expression_holder<tensor_expression> A,
                       expression_holder<tensor_to_scalar_expression> q) {
  x * 2u;
  2u * x;
  x / 2u;
  A * 2u;
  A / 2u;
  q * 2u;
  q / 2u;
  x + char{2};
  A / char{2};
  pow(x, char{2});
  pow(A, char{2});
  pow(q, char{2});
});

using scalar_h = expression_holder<scalar_expression>;
using tensor_h = expression_holder<tensor_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;
// requires-expressions need a dependent type to be a soft failure
template <class B>
constexpr bool accepts_constant = requires(B b) { make_scalar_constant(b); };
template <class E, class B>
constexpr bool accepts_binary = requires(E e, B b) { e *b; };
template <class E, class B>
constexpr bool accepts_lhs = requires(E e, B b) { b *e; };
template <class E, class B>
constexpr bool accepts_sum = requires(E e, B b) { e + b; };
template <class E, class B>
constexpr bool accepts_quotient = requires(E e, B b) { e / b; };
template <class E, class B>
constexpr bool accepts_pow = requires(E e, B b) { pow(e, b); };
static_assert(!accepts_constant<bool>);
static_assert(!accepts_constant<bool const &>);
static_assert(!accepts_binary<scalar_h, bool>);
static_assert(!accepts_lhs<scalar_h, bool>);
static_assert(!accepts_sum<scalar_h, bool>);
static_assert(!accepts_quotient<scalar_h, bool>);
static_assert(!accepts_pow<scalar_h, bool>);
static_assert(!accepts_binary<tensor_h, bool>);
static_assert(!accepts_quotient<tensor_h, bool>);
static_assert(!accepts_pow<tensor_h, bool>);
static_assert(!accepts_binary<t2s_h, bool>);
static_assert(!accepts_sum<t2s_h, bool>);
static_assert(!accepts_pow<t2s_h, bool>);
#ifdef __SIZEOF_INT128__
// scalar_number holds at most 64 bits, so wider integers are refused.
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;
static_assert(!accepts_constant<i128>);
static_assert(!accepts_constant<u128>);
static_assert(!accepts_binary<scalar_h, i128>);
static_assert(!accepts_lhs<scalar_h, u128>);
static_assert(!accepts_sum<scalar_h, i128>);
static_assert(!accepts_quotient<scalar_h, u128>);
static_assert(!accepts_pow<scalar_h, i128>);
static_assert(!accepts_binary<tensor_h, u128>);
static_assert(!accepts_quotient<tensor_h, i128>);
static_assert(!accepts_pow<tensor_h, u128>);
static_assert(!accepts_binary<t2s_h, i128>);
static_assert(!accepts_sum<t2s_h, u128>);
static_assert(!accepts_pow<t2s_h, i128>);
#endif
static_assert(accepts_binary<scalar_h, unsigned> &&
              accepts_quotient<tensor_h, unsigned> &&
              accepts_pow<t2s_h, unsigned>);

constexpr auto int64_max = std::numeric_limits<std::int64_t>::max();

// Exponents whose magnitude does not fit int64: -2^63 and unsigned values
// above int64.
template <class T> bool exponent_in_range(T v) {
  if constexpr (std::is_unsigned_v<T>) {
    return static_cast<std::uintmax_t>(v) <=
           static_cast<std::uintmax_t>(int64_max);
  } else {
    return static_cast<long long>(v) != std::numeric_limits<long long>::min();
  }
}

template <class H> bool holds_int64(H const &h) {
  if (is_same<scalar_negative>(h))
    return holds_int64(h.template get<scalar_negative>().expr());
  return std::holds_alternative<std::int64_t>(get_scalar_number(h)->raw());
}

template <class T> class NumericExponent : public ::testing::Test {};

using ExponentTypes =
    ::testing::Types<char, signed char, unsigned char, wchar_t, char8_t,
                     char16_t, char32_t, short, unsigned short, int, unsigned,
                     long, unsigned long, long long, unsigned long long,
                     std::size_t, std::ptrdiff_t>;
TYPED_TEST_SUITE(NumericExponent, ExponentTypes);

TYPED_TEST(NumericExponent, ExtremeValuesBuildExactConstants) {
  using T = TypeParam;
  for (T const v : {std::numeric_limits<T>::min(),
                    std::numeric_limits<T>::max(), T{0}, T{1}, T{2}}) {
    auto const c = make_scalar_constant(v);
    EXPECT_TRUE(constant_value(c) == expected_value(v));
    EXPECT_EQ(to_string(c).find("--"), std::string::npos) << to_string(c);

    auto const x = make_expression<scalar>("x");
    auto const A = make_expression<tensor>("A", 3, 2);
    auto const q = trace(A);
    // The arithmetic scalar pow skips the exponent 0 and 1 shortcuts.
    if (v != 0 && v != 1) {
      EXPECT_TRUE(*pow(x, v) == *pow(x, c));
    }
    if (exponent_in_range(v)) {
      EXPECT_TRUE(holds_int64(c));
      auto const n = try_int_constant(c);
      ASSERT_TRUE(n.has_value());
      EXPECT_EQ(*n, static_cast<long long>(v));
      EXPECT_TRUE(*pow(A, v) == *pow(A, c));
    } else {
      EXPECT_FALSE(holds_int64(c));
      EXPECT_FALSE(try_int_constant(c).has_value());
      EXPECT_THROW((void)pow(A, v), invalid_expression_error);
    }
    EXPECT_TRUE(*pow(q, v) == *pow(q, c));
  }
}

TEST(NumericExponentLimits, TensorPowRefusesExponentsBeyondInt64Magnitude) {
  auto const A = make_expression<tensor>("A", 3, 2);
  EXPECT_THROW((void)pow(A, std::numeric_limits<long long>::min()),
               invalid_expression_error);
  EXPECT_THROW((void)pow(A, 9223372036854775808ull), invalid_expression_error);
  EXPECT_THROW((void)pow(A, std::numeric_limits<unsigned long long>::max()),
               invalid_expression_error);
}

TEST(NumericExponentLimits, TryIntConstantOfDoubles) {
  for (double const v : {0x1p63, -0x1p63, 1e300, -1e300,
                         std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
    auto const c = make_scalar_constant(v);
    std::feclearexcept(FE_ALL_EXCEPT);
    EXPECT_FALSE(try_int_constant(c).has_value()) << v;
    EXPECT_FALSE(std::fetestexcept(FE_INVALID)) << v;
  }
  // the largest doubles below 2^63 are whole numbers
  for (long long const v : {9223372036854774784LL, -9223372036854774784LL}) {
    auto const n =
        try_int_constant(make_scalar_constant(static_cast<double>(v)));
    ASSERT_TRUE(n.has_value());
    EXPECT_EQ(*n, v);
  }
}

TEST(NumericExponentLimits, TryIntConstantRefusesNegatedInt64Min) {
  auto const c =
      make_expression<scalar_negative>(make_expression<scalar_constant>(
          std::numeric_limits<std::int64_t>::min()));
  EXPECT_FALSE(try_int_constant(c).has_value());
}

namespace {
std::string printed(scalar_number const &n) {
  std::ostringstream os;
  os << n;
  return os.str();
}
} // namespace

TEST(NumericPrinting, WholeDoublesFromTwoPow53AreShortestRoundTrip) {
  EXPECT_EQ(printed(scalar_number{0x1p53}), "9007199254740992");
  EXPECT_EQ(printed(scalar_number{0x1p53 + 2}), "9007199254740994");
  EXPECT_EQ(printed(scalar_number{-0x1p53}), "-9007199254740992");
  EXPECT_EQ(printed(scalar_number{0x1p63}), "9223372036854775808");
  EXPECT_EQ(printed(scalar_number{0x1p64}), "18446744073709551616");
  EXPECT_EQ(printed(scalar_number{DBL_MAX}), "1.7976931348623157e+308");
  EXPECT_EQ(to_string(make_scalar_constant(LLONG_MIN)), "-9223372036854775808");
  // below 2^53 the stream's default form is kept
  EXPECT_EQ(printed(scalar_number{0x1p53 - 1}), "9.0072e+15");
}

TEST(NumericPrinting, LargeDoubleConsumesStreamWidth) {
  std::ostringstream os;
  os << std::setw(30) << scalar_number{0x1p53} << "|" << scalar_number{1};
  EXPECT_EQ(os.str(), "              9007199254740992|1");
}

TEST(NumericExponentLimits, MostNegativeIntegersNegateWithoutOverflow) {
  auto const tr = trace(make_expression<tensor>("A", 3, 2));
  for (long long const v :
       {static_cast<long long>(std::numeric_limits<int>::min()),
        std::numeric_limits<long long>::min()}) {
    auto const c = make_scalar_constant(v);
    ASSERT_TRUE(is_same<scalar_negative>(c));
    EXPECT_TRUE(numeric_less(constant_value(c), scalar_number{0}));
    EXPECT_EQ(to_string(pow(tr, v)).find("--"), std::string::npos);
  }
  EXPECT_TRUE(
      constant_value(make_scalar_constant(std::numeric_limits<int>::min())) ==
      scalar_number{std::int64_t{std::numeric_limits<int>::min()}});
  // -2^63 fits a long long but its magnitude does not; it is the exact double.
  EXPECT_TRUE(constant_value(make_scalar_constant(
                  std::numeric_limits<long long>::min())) ==
              scalar_number{-9223372036854775808.0});
}

TEST(NumericExponentLimits, MostNegativeExponentEvaluatesToZero) {
  tensor_to_scalar_evaluator<double> ev;
  auto const A = make_expression<tensor>("A", 2, 2);
  auto data = std::make_shared<tensor_data<double, 2, 2>>();
  data->raw_data()[0] = 3.0;
  data->raw_data()[1] = 0.0;
  data->raw_data()[2] = 0.0;
  data->raw_data()[3] = 2.0;
  ev.set(A, data);
  EXPECT_EQ(ev.apply(pow(trace(A), std::numeric_limits<int>::min())), 0.0);
  EXPECT_EQ(ev.apply(pow(trace(A), std::numeric_limits<long long>::min())),
            0.0);
}

} // namespace numsim::cas

#endif // NUMERICEXPONENTTEST_H
