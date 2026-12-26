#ifndef CHECKEDAPPLYTEST_H
#define CHECKEDAPPLYTEST_H

#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <numsim_cas/core/piecewise_kernel.h>
#include <numsim_cas/core/undefined_policy.h>

namespace numsim::cas {

namespace checked_apply_test {

// The evaluators' checks before checked_apply: a function value that is NaN
// although no operand is goes to the policy, and so does pow of -inf with a
// finite non-integer exponent. The functions without a check were plain IEEE
// calls. checked_apply must give the same bits under propagate_undefined.
struct reference_kernel {
  undefined_policy<double> const &policy;

  template <typename... Operands>
  [[nodiscard]] double in_domain(std::string_view node, double value,
                                 Operands... operands) const {
    return std::isnan(value) && !(std::isnan(operands) || ...)
               ? policy.on_domain_error(node)
               : value;
  }
  [[nodiscard]] double log(double u) const {
    return in_domain("log", std::log(u), u);
  }
  [[nodiscard]] double sqrt(double u) const {
    return in_domain("sqrt", std::sqrt(u), u);
  }
  [[nodiscard]] double asin(double u) const {
    return in_domain("asin", std::asin(u), u);
  }
  [[nodiscard]] double acos(double u) const {
    return in_domain("acos", std::acos(u), u);
  }
  [[nodiscard]] double acosh(double u) const {
    return in_domain("acosh", std::acosh(u), u);
  }
  [[nodiscard]] double atanh(double u) const {
    return in_domain("atanh", std::atanh(u), u);
  }
  [[nodiscard]] double pow(double a, double b) const {
    if (std::isinf(a) && a < 0 && std::isfinite(b) && b != std::trunc(b))
      return policy.on_domain_error("pow");
    return in_domain("pow", std::pow(a, b), a, b);
  }
};

inline std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

// ±0, ±inf, NaN of either sign, subnormals, the poles and domain edges with
// their neighbours, and points inside and outside every domain.
inline std::vector<double> special_values() {
  using limits = std::numeric_limits<double>;
  std::vector<double> v;
  for (double const x :
       {0.0, limits::infinity(), limits::quiet_NaN(), limits::denorm_min(),
        limits::min(), limits::max(), 0.5, 1.0, std::nextafter(1.0, 2.0),
        std::nextafter(1.0, 0.0), 1.0 / 3.0, 1.5, 2.0, 3.0, 710.0, 1e300}) {
    v.push_back(x);
    v.push_back(-x);
  }
  return v;
}

template <typename Fn>
void expect_same_bits(piecewise_kernel<double> const &k,
                      std::function<double(double)> const &reference) {
  for (double const u : special_values())
    EXPECT_EQ(bits(k.template checked_apply<Fn>(u)), bits(reference(u)))
        << Fn::name << " at " << u;
}

// Records each decision it is asked for and returns a fixed value.
class recording_policy final : public undefined_policy<double> {
public:
  [[nodiscard]] double on_unordered(std::string_view node) const override {
    calls.push_back("unordered " + std::string(node));
    return 5.0;
  }
  [[nodiscard]] double on_domain_error(std::string_view node) const override {
    calls.push_back("domain " + std::string(node));
    return 6.0;
  }
  [[nodiscard]] double on_pole(std::string_view node,
                               double const &value) const override {
    calls.push_back("pole " + std::string(node) + " " +
                    (value < 0 ? "-inf" : "inf"));
    return 7.0;
  }
  mutable std::vector<std::string> calls;
};

} // namespace checked_apply_test

// Under the default policy checked_apply reads the function table and gives
// the bits of the former checks at every special value.
TEST(CheckedApply, MatchesTheFormerChecksBitForBitUnderTheDefaultPolicy) {
  using namespace checked_apply_test;
  const piecewise_kernel<double> k;
  const reference_kernel old{default_undefined_policy<double>()};
  expect_same_bits<detail::fn_log>(k, [&](double u) { return old.log(u); });
  expect_same_bits<detail::fn_sqrt>(k, [&](double u) { return old.sqrt(u); });
  expect_same_bits<detail::fn_asin>(k, [&](double u) { return old.asin(u); });
  expect_same_bits<detail::fn_acos>(k, [&](double u) { return old.acos(u); });
  expect_same_bits<detail::fn_acosh>(k, [&](double u) { return old.acosh(u); });
  expect_same_bits<detail::fn_atanh>(k, [&](double u) { return old.atanh(u); });
  expect_same_bits<detail::fn_exp>(k, [](double u) { return std::exp(u); });
  expect_same_bits<detail::fn_sin>(k, [](double u) { return std::sin(u); });
  expect_same_bits<detail::fn_cos>(k, [](double u) { return std::cos(u); });
  expect_same_bits<detail::fn_tan>(k, [](double u) { return std::tan(u); });
  expect_same_bits<detail::fn_atan>(k, [](double u) { return std::atan(u); });
  expect_same_bits<detail::fn_sinh>(k, [](double u) { return std::sinh(u); });
  expect_same_bits<detail::fn_cosh>(k, [](double u) { return std::cosh(u); });
  expect_same_bits<detail::fn_tanh>(k, [](double u) { return std::tanh(u); });
  expect_same_bits<detail::fn_asinh>(k, [](double u) { return std::asinh(u); });
  expect_same_bits<detail::fn_hypot1>(
      k, [](double u) { return std::hypot(u, 1.0); });
  for (double const a : special_values())
    for (double const b : special_values())
      EXPECT_EQ(bits(k.checked_apply<detail::fn_pow>(a, b)),
                bits(old.pow(a, b)))
          << "pow at " << a << ", " << b;

  // The kernel's own functions agree with the reference too.
  for (double const u : special_values()) {
    EXPECT_EQ(bits(k.log(u)), bits(old.log(u))) << u;
    EXPECT_EQ(bits(k.sqrt(u)), bits(old.sqrt(u))) << u;
    EXPECT_EQ(bits(k.asin(u)), bits(old.asin(u))) << u;
    EXPECT_EQ(bits(k.acos(u)), bits(old.acos(u))) << u;
    EXPECT_EQ(bits(k.acosh(u)), bits(old.acosh(u))) << u;
    EXPECT_EQ(bits(k.atanh(u)), bits(old.atanh(u))) << u;
    for (double const b : special_values())
      EXPECT_EQ(bits(k.pow(u, b)), bits(old.pow(u, b))) << u << ", " << b;
  }
}

// A pole asks on_pole with the IEEE value, a point outside the domain asks
// on_domain_error, and a NaN operand or a point inside asks nothing.
TEST(CheckedApply, AsksThePolicyAtPolesAndOutsideTheDomain) {
  using namespace checked_apply_test;
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  const recording_policy policy;
  const piecewise_kernel<double> k(policy);
  EXPECT_EQ(k.checked_apply<detail::fn_log>(0.0), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_log>(-0.0), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_atanh>(1.0), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_atanh>(-1.0), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(-0.0, -0.5), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(0.0, -inf), 7.0);
  EXPECT_EQ(k.checked_apply<detail::fn_log>(-1.0), 6.0);
  EXPECT_EQ(k.checked_apply<detail::fn_atanh>(-inf), 6.0);
  EXPECT_EQ(k.checked_apply<detail::fn_acosh>(0.5), 6.0);
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(-inf, 0.5), 6.0);
  EXPECT_EQ(policy.calls,
            (std::vector<std::string>{
                "pole log -inf", "pole log -inf", "pole atanh inf",
                "pole atanh -inf", "pole pow inf", "pole pow inf", "domain log",
                "domain atanh", "domain acosh", "domain pow"}));
  policy.calls.clear();
  EXPECT_TRUE(std::isnan(k.checked_apply<detail::fn_log>(nan)));
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(nan, 0.0), 1.0);
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(0.0, 0.0), 1.0);
  EXPECT_EQ(k.checked_apply<detail::fn_pow>(-2.0, inf), inf);
  EXPECT_EQ(k.checked_apply<detail::fn_sqrt>(4.0), 2.0);
  EXPECT_TRUE(std::isnan(k.checked_apply<detail::fn_sin>(inf)));
  EXPECT_TRUE(policy.calls.empty());
  EXPECT_FALSE(
      piecewise_kernel<double>::outside_domain_of<detail::fn_log>(0.0));
  EXPECT_TRUE(
      piecewise_kernel<double>::outside_domain_of<detail::fn_log>(-1.0));
  EXPECT_FALSE(
      piecewise_kernel<double>::outside_domain_of<detail::fn_log>(nan));

  // throw_on_undefined throws at a pole naming the function; the default
  // policy keeps the IEEE value.
  const throw_on_undefined<double> strict;
  const piecewise_kernel<double> s(strict);
  try {
    [[maybe_unused]] const double v = s.checked_apply<detail::fn_atanh>(1.0);
    FAIL() << "throw_on_undefined returned at a pole";
  } catch (evaluation_error const &e) {
    EXPECT_NE(std::string(e.what()).find("atanh"), std::string::npos);
  }
  EXPECT_EQ(piecewise_kernel<double>{}.checked_apply<detail::fn_log>(0.0),
            -inf);
}

} // namespace numsim::cas

#endif // CHECKEDAPPLYTEST_H
