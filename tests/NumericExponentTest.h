#ifndef NUMERICEXPONENTTEST_H
#define NUMERICEXPONENTTEST_H

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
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
    // A matrix power needs an exponent that fits a long long; the stored
    // double for -2^63 or an unsigned value above int64 does not.
    if (try_int_constant(c)) {
      EXPECT_TRUE(*pow(A, v) == *pow(A, c));
    } else {
      EXPECT_THROW((void)pow(A, v), invalid_expression_error);
    }
    EXPECT_TRUE(*pow(q, v) == *pow(q, c));
  }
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
  // -2^63 is not an int64 magnitude; it is stored as the exact double.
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
