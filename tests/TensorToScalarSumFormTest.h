#ifndef TENSORTOSCALARSUMFORMTEST_H
#define TENSORTOSCALARSUMFORMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace numsim::cas {

namespace sum_form_test {
using T = expression_holder<tensor_to_scalar_expression>;
inline auto c(auto v) { return make_scalar_constant(v); }
inline T w(expression_holder<scalar_expression> s) {
  return make_expression<tensor_to_scalar_scalar_wrapper>(std::move(s));
}
} // namespace sum_form_test

// The number of a wrapped scalar sum is the coefficient of the sum, and only
// its symbolic rest is wrapped, whichever order the terms come in.
TEST(TensorToScalarSumForm, WrappedNumberIsTheCoefficient) {
  using sum_form_test::c;
  auto [x] = make_scalar_variable("x");
  auto C = make_expression<tensor>("C", 3, 2);
  auto const t = trace(C);
  auto const a = x + t + c(1);
  EXPECT_EQ(a, (x + c(1)) + t);
  EXPECT_EQ(a, t + (x + c(1)));
  EXPECT_EQ(a, (x + c(2)) + (t - c(1)));
  EXPECT_EQ(a, (t + c(3)) + (x - c(2)));
  EXPECT_EQ(a, t - (c(-1) - x));
  EXPECT_EQ(to_string((x + c(1)) + t), to_string(a));
  // the negation of a wrapped sum gives the negated number
  EXPECT_EQ((-(x + c(1))) + t, t - x - c(1));
}

// A wrapped scalar of a sum is a term, never the coefficient, and the wrapped
// scalars of a sum are one, however the sum was built: by +, by -, from a
// symbolic left operand or from two sums.
TEST(TensorToScalarSumForm, WrappedScalarsAreOneTerm) {
  using sum_form_test::c;
  using sum_form_test::w;
  auto [s, y] = make_scalar_variable("s", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const X = w(s) - (t + d);
  EXPECT_EQ((w(c(7)) - X) + w(c(3)), w(c(10) - s) + (t + d));
  EXPECT_EQ(to_string((w(c(7)) - X) + w(c(3))),
            to_string(w(c(10) - s) + (t + d)));
  EXPECT_EQ(to_string(X - w(s)), "-tr(A)-det(A)");
  EXPECT_EQ(w(s) + (-(t + d)), X);
  EXPECT_EQ((s + t) + (y + d), (s + y) + t + d);
  EXPECT_EQ((s + t) - (y + d), (s - y) + t - d);
  EXPECT_EQ(w(s) - (t + c(2)), (s - c(2)) - t);
  EXPECT_EQ((s + t) - (d + c(1)), (s - c(1)) + t - d);
  EXPECT_EQ((t + s) - (y - d), (s - y) + t + d);
  auto const merged = (s + t) + (y + d);
  auto const *sum = detail::as<tensor_to_scalar_add>(merged);
  ASSERT_NE(sum, nullptr);
  EXPECT_FALSE(sum->coeff().is_valid());
  EXPECT_EQ(sum->size(), 3u);
}

// The derivative handlers of a sum skip its coefficient, which is sound only
// while the coefficient is a number: the merged and sub-built spellings keep
// it one, and d/ds agrees with a central difference.
TEST(TensorToScalarSumForm, CoefficientIsANumberAndDerivativesAgree) {
  using sum_form_test::c;
  using sum_form_test::T;
  using sum_form_test::w;
  auto [s, y] = make_scalar_variable("s", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const X = w(s) - (t + d);
  struct derivative_case {
    std::string name;
    T built;
  };
  std::vector<derivative_case> const cases{
      {"w(s)-(tr+det)", X},
      {"(w(7)-X)+w(3)", (w(c(7)) - X) + w(c(3))},
      {"(s*w(s)+tr)-(y+det)", (s * w(s) + t) - (y + d)},
      {"(s+tr)+(y+det)", (s + t) + (y + d)},
      {"(s+1+tr)-(det-s*y)", (s + c(1) + t) - (d - s * y)},
  };
  tmech::tensor<double, 3, 2> m;
  m(0, 0) = 1.5;
  m(0, 1) = 0.25;
  m(1, 1) = 2;
  m(2, 2) = 0.5;
  auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
  auto const eval = [&](T const &e, double sv) {
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, data);
    ev.set_scalar(s, sv);
    ev.set_scalar(y, 0.7);
    return ev.apply(e);
  };
  for (auto const &cs : cases) {
    if (auto const *sum = detail::as<tensor_to_scalar_add>(cs.built)) {
      EXPECT_TRUE(
          !sum->coeff().is_valid() ||
          domain_traits<tensor_to_scalar_expression>::try_numeric(sum->coeff()))
          << cs.name;
    }
    auto const ds = diff(cs.built, s);
    for (double const sv : {-1.5, 0.3, 2.0}) {
      double const h = 1e-6;
      double const fd =
          (eval(cs.built, sv + h) - eval(cs.built, sv - h)) / (2 * h);
      EXPECT_NEAR(eval(ds, sv), fd, 1e-6 * std::max(1.0, std::abs(fd)))
          << cs.name << " at s = " << sv;
    }
  }
}

// A sum left with wrapped scalars alone is one wrapped scalar, the form a sum
// of scalars has when it enters the domain.
TEST(TensorToScalarSumForm, ScalarTermsAloneAreOneScalar) {
  using sum_form_test::c;
  using sum_form_test::w;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  EXPECT_EQ((t + c(1) + x) - t, w(x + c(1)));
  EXPECT_EQ(((x + c(1)) + t) - t, w(x + c(1)));
}

// Q - (Q + c) and Q - (c + Q + R) collect Q, in both domains.
TEST(TensorToScalarSumForm, LeftOperandCollectsInTheSubtractedSum) {
  using sum_form_test::c;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  EXPECT_EQ(t - (t + c(-1)), domain_traits<tensor_to_scalar_expression>::one());
  EXPECT_EQ(to_string(t - (c(-3) + t)), "3");
  EXPECT_EQ(to_string(t - (c(2) + t + d)), "-2-det(A)");
  EXPECT_EQ(t - (d + t), -d);
  for (auto const &q : {x, sin(x)}) {
    EXPECT_EQ(q - (q + c(-1)), get_scalar_one());
    EXPECT_EQ(to_string(q - (c(-3) + q)), "3");
    EXPECT_EQ(to_string(q - (c(2) + q + y)), "-2-y");
    EXPECT_EQ(q - (y + q), -y);
  }
}

// Each rewrite keeps the value and where it is defined: at 0, at +-inf and at
// NaN the result is what the operands give in plain double arithmetic.
TEST(TensorToScalarSumForm, RewritesKeepValueAndDomain) {
  using sum_form_test::c;
  using sum_form_test::T;
  using sum_form_test::w;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  struct value_case {
    std::string name;
    T built;
    std::function<double(double, double, double, double)> input;
  };
  std::vector<value_case> const cases{
      {"(x+1)+tr", (x + c(1)) + t,
       [](double xv, double, double tv, double) { return (xv + 1) + tv; }},
      {"(x+2)+(tr-1)", (x + c(2)) + (t - c(1)),
       [](double xv, double, double tv, double) {
         return (xv + 2) + (tv - 1);
       }},
      {"-(x+1)+tr", (-(x + c(1))) + t,
       [](double xv, double, double tv, double) { return -(xv + 1) + tv; }},
      {"(x+tr)+(y+det)", (x + t) + (y + d),
       [](double xv, double yv, double tv, double dv) {
         return (xv + tv) + (yv + dv);
       }},
      {"(x+tr)-(det+0.5)", (x + t) - (d + c(0.5)),
       [](double xv, double, double tv, double dv) {
         return (xv + tv) - (dv + 0.5);
       }},
      {"w(x)-(tr+2)", w(x) - (t + c(2)),
       [](double xv, double, double tv, double) { return xv - (tv + 2); }},
      {"(1/x+tr)+(log(y)-det)", (pow(x, -1) + t) + (log(y) - d),
       [](double xv, double yv, double tv, double dv) {
         return (1 / xv + tv) + (std::log(yv) - dv);
       }},
  };
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (auto const &cs : cases)
    for (double const xv : {-2.0, 0.0, 0.5, inf, -inf, nan})
      for (double const yv : {0.0, 2.0, inf, nan})
        for (double const a : {-2.0, 0.0, 1.5, inf, -inf, nan}) {
          tmech::tensor<double, 3, 2> m;
          m(0, 0) = a;
          m(1, 1) = 1;
          m(2, 2) = 1;
          auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
          auto const eval = [&](T const &e) {
            tensor_to_scalar_evaluator<double> ev;
            ev.set(A, data);
            ev.set_scalar(x, xv);
            ev.set_scalar(y, yv);
            return ev.apply(e);
          };
          double const want = cs.input(xv, yv, eval(t), eval(d));
          double const got = eval(cs.built);
          auto const where = cs.name + " at " + std::to_string(xv) + ", " +
                             std::to_string(yv) + ", " + std::to_string(a);
          if (std::isnan(want))
            EXPECT_TRUE(std::isnan(got)) << where;
          else if (std::isinf(want))
            EXPECT_EQ(got, want) << where;
          else
            EXPECT_NEAR(got, want, 1e-12 * std::max(1.0, std::abs(want)))
                << where;
        }
}

// Two sums merge their wrapped scalars, so 1/x cancels in
// (1/x + tr) + (y - 1/x + det), as it does when the scalars meet one at a time
// in ((1/x + tr) + (y - 1/x)) + det. The cancelled 1/x stays as 0/x, so it
// has no value at x = 0 and x = NaN, where 1/x has none.
TEST(TensorToScalarSumForm, MergedSumsCancelAsTheScalarSumDoes) {
  using sum_form_test::T;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const inv_x = pow(x, -1);
  auto const merged = (inv_x + t) + (y - inv_x + d);
  EXPECT_EQ(merged, ((inv_x + t) + (y - inv_x)) + d);
  EXPECT_EQ(merged, y + t + d + make_scalar_constant(0) / x);
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (double const xv : {-2.0, 0.5, inf, -inf, 0.0, nan})
    for (double const yv : {0.0, 2.0, inf, nan})
      for (double const a : {-2.0, 1.5, inf, nan}) {
        tmech::tensor<double, 3, 2> m;
        m(0, 0) = a;
        m(1, 1) = 1;
        m(2, 2) = 1;
        auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
        auto const eval = [&](T const &e) {
          tensor_to_scalar_evaluator<double> ev;
          ev.set(A, data);
          ev.set_scalar(x, xv);
          ev.set_scalar(y, yv);
          return ev.apply(e);
        };
        double const tv = eval(t), dv = eval(d);
        bool const pole = xv == 0.0 || std::isnan(xv);
        double const want = pole ? nan : (1 / xv + tv) + (yv - 1 / xv + dv);
        double const got = eval(merged);
        auto const where = std::to_string(xv) + ", " + std::to_string(yv) +
                           ", " + std::to_string(a);
        if (std::isnan(want))
          EXPECT_TRUE(std::isnan(got)) << where;
        else if (std::isinf(want))
          EXPECT_EQ(got, want) << where;
        else
          EXPECT_NEAR(got, want, 1e-12 * std::max(1.0, std::abs(want)))
              << where;
      }
}

// Q - (Q + c) is Q - Q + c: it cancels Q as Q - Q does, so it agrees where Q
// is finite; at a pole of Q it is the class of e - e (#629).
TEST(TensorToScalarSumForm, CollectedLeftOperandKeepsTheValue) {
  using sum_form_test::c;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const q = log(x);
  auto const r = q - (c(2) + q + y);
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (double const xv : {0.5, 1.0, 3.0})
    for (double const yv :
         {-2.0, 0.0, std::numeric_limits<double>::infinity(), nan}) {
      scalar_evaluator<double> ev;
      ev.set(x, xv);
      ev.set(y, yv);
      double const want = std::log(xv) - (2 + std::log(xv) + yv);
      double const got = ev.apply(r);
      if (std::isnan(want))
        EXPECT_TRUE(std::isnan(got)) << xv << ", " << yv;
      else if (std::isinf(want))
        EXPECT_EQ(got, want) << xv << ", " << yv;
      else
        EXPECT_NEAR(got, want, 1e-12) << xv << ", " << yv;
    }
}

} // namespace numsim::cas

#endif // TENSORTOSCALARSUMFORMTEST_H
