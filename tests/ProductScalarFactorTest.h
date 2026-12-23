#ifndef PRODUCTSCALARFACTORTEST_H
#define PRODUCTSCALARFACTORTEST_H

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include <numsim_cas/core/diff.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace numsim::cas {

namespace product_scalar_factor_test {

using scalar_t = expression_holder<scalar_expression>;
using tensor_t = expression_holder<tensor_expression>;
using t2s_t = expression_holder<tensor_to_scalar_expression>;

// Two bracketings of one product.
template <typename Holder> struct bracketings {
  std::string name;
  Holder first;
  Holder second;
};

struct symbols {
  explicit symbols(std::size_t dim)
      : B{make_expression<tensor>("B", dim, 2)},
        C{make_expression<tensor>("C", dim, 2)} {
    std::tie(y, p, n) = make_scalar_variable("y", "p", "n");
  }
  scalar_t y, p, n;
  tensor_t B, C;
};

inline scalar_t c(scalar_number const &v) { return make_scalar_constant(v); }

inline std::vector<bracketings<t2s_t>> t2s_pairs(symbols const &s) {
  auto const &[y, p, n, B, C] = s;
  return {
      {"(y*p)*norm(B)", (y * p) * norm(B), y * (p * norm(B))},
      {"(y*-2)*norm(B)", (y * c(-2)) * norm(B), y * (c(-2) * norm(B))},
      {"(y*tr(B))*(p*det(B))", (y * trace(B)) * (p * det(B)),
       (y * p) * (trace(B) * det(B))},
      {"(2*y)*(tr(B)*(p*det(B)))", (c(2) * y) * (trace(B) * (p * det(B))),
       ((y * trace(B)) * c(2)) * (p * det(B))},
  };
}

inline std::vector<bracketings<tensor_t>> tensor_pairs(symbols const &s) {
  auto const &[y, p, n, B, C] = s;
  return {
      {"B*(n*B)", B * (n * B), (B * n) * B},
      {"B*(B*2)", B * (B * c(2)), (B * B) * c(2)},
      {"(1/3*B)*B", (c({1, 3}) * B) * B, c({1, 3}) * (B * B)},
      {"(2*B)*C", (c(2) * B) * C, c(2) * (B * C)},
      {"(-B)*(y*C)", (-B) * (y * C), -(y * (B * C))},
      {"(tr(B)*B)*(n*C)", (trace(B) * B) * (n * C), n * (trace(B) * (B * C))},
      {"B*(C*B)", B * (C * B), (B * C) * B},
      {"B*(B*C)", B * (B * C), (B * B) * C},
      {"det(B)*(y*C)", det(B) * (y * C), (det(B) * y) * C},
      {"(-1/2*tr(B))*C", (c({-1, 2}) * trace(B)) * C,
       c({-1, 2}) * (trace(B) * C)},
      {"(B*C)*(C*C)", (B * C) * (C * C), B * (C * (C * C))},
      {"(B*(C*C))*C", (B * (C * C)) * C, (B * C) * (C * C)},
  };
}

// A non-symmetric point away from the kink of norm, and scalar values.
template <std::size_t Dim> tmech::tensor<double, Dim, 2> point();
template <> inline tmech::tensor<double, 2, 2> point<2>() {
  return {1.3, 0.4, -0.7, 2.1};
}
template <> inline tmech::tensor<double, 3, 2> point<3>() {
  return {1.3, 0.4, -0.7, 0.2, 2.1, 0.5, 0.9, -0.3, 1.7};
}
template <std::size_t Dim> tmech::tensor<double, Dim, 2> other() {
  return tmech::trans(point<Dim>()) + tmech::eye<double, Dim, 2>();
}
constexpr double y_value = 0.7, p_value = -1.9, n_value = 2.3;

template <typename Evaluator, std::size_t Dim>
void bind_values(Evaluator &ev, symbols const &s,
                 std::shared_ptr<tensor_data<double, Dim, 2>> const &b) {
  ev.set(s.B, b);
  ev.set(s.C, std::make_shared<tensor_data<double, Dim, 2>>(other<Dim>()));
  ev.set_scalar(s.y, y_value);
  ev.set_scalar(s.p, p_value);
  ev.set_scalar(s.n, n_value);
}

template <std::size_t Dim>
double value(symbols const &s, t2s_t const &e,
             tmech::tensor<double, Dim, 2> const &b) {
  tensor_to_scalar_evaluator<double> ev;
  bind_values(ev, s, std::make_shared<tensor_data<double, Dim, 2>>(b));
  return ev.apply(e);
}

template <std::size_t Dim>
tmech::tensor<double, Dim, 2> value(symbols const &s, tensor_t const &e,
                                    tmech::tensor<double, Dim, 2> const &b) {
  tensor_evaluator<double> ev;
  bind_values(ev, s, std::make_shared<tensor_data<double, Dim, 2>>(b));
  auto const r = ev.apply(e);
  return static_cast<tensor_data<double, Dim, 2> const &>(*r).data();
}

// The value of each tensor pair in plain tmech arithmetic.
template <std::size_t Dim>
std::vector<tmech::tensor<double, Dim, 2>> tensor_values() {
  auto const B = point<Dim>();
  auto const C = other<Dim>();
  tmech::tensor<double, Dim, 2> const BB = B * B, BC = B * C;
  return {n_value * BB,
          2.0 * BB,
          BB / 3.0,
          2.0 * BC,
          -y_value * BC,
          n_value * tmech::trace(B) * BC,
          tmech::tensor<double, Dim, 2>(BC * B),
          tmech::tensor<double, Dim, 2>(BB * C),
          tmech::det(B) * y_value * C,
          -0.5 * tmech::trace(B) * C,
          tmech::tensor<double, Dim, 2>(BC * C * C),
          tmech::tensor<double, Dim, 2>(BC * C * C)};
}

// diff(e, B) at the point against a central difference of e.
template <std::size_t Dim>
std::string check_derivative(symbols const &s, t2s_t const &e) {
  try {
    auto const at = point<Dim>();
    auto const b = std::make_shared<tensor_data<double, Dim, 2>>(at);
    tensor_evaluator<double> ev;
    bind_values(ev, s, b);
    auto const r = ev.apply(diff(e, s.B));
    auto const &symbolic =
        static_cast<tensor_data<double, Dim, 2> const &>(*r).data();
    auto const numeric = tmech::num_diff_central(
        [&](auto const &x) { return value<Dim>(s, e, x); }, at);
    double err = 0;
    for (std::size_t i = 0; i < Dim * Dim; ++i)
      err = std::max(err,
                     std::abs(symbolic.raw_data()[i] - numeric.raw_data()[i]) /
                         std::max(1.0, std::abs(numeric.raw_data()[i])));
    return err < 1e-6 ? std::string{}
                      : "differs from the central difference by " +
                            std::to_string(err);
  } catch (std::exception const &ex) {
    return std::string("throws: ") + ex.what();
  }
}

template <std::size_t Dim> void check_dim() {
  symbols const s{Dim};
  auto const B = point<Dim>();
  for (auto const &[name, first, second] : t2s_pairs(s)) {
    EXPECT_EQ(first, second) << Dim << ": " << name;
    EXPECT_EQ(to_string(first), to_string(second)) << Dim << ": " << name;
    EXPECT_NEAR(value<Dim>(s, first, B), value<Dim>(s, second, B), 1e-12)
        << Dim << ": " << name;
    EXPECT_EQ(check_derivative<Dim>(s, first), "") << Dim << ": " << name;
    EXPECT_EQ(diff(first, s.B), diff(second, s.B)) << Dim << ": " << name;
  }
  auto const pairs = tensor_pairs(s);
  auto const expected = tensor_values<Dim>();
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    auto const &[name, first, second] = pairs[k];
    EXPECT_EQ(first, second) << Dim << ": " << name;
    EXPECT_EQ(to_string(tensor_t{first}), to_string(tensor_t{second}))
        << Dim << ": " << name;
    for (auto const *e : {&first, &second}) {
      auto const got = value<Dim>(s, *e, B);
      for (std::size_t i = 0; i < Dim * Dim; ++i)
        EXPECT_NEAR(got.raw_data()[i], expected[k].raw_data()[i], 1e-12)
            << Dim << ": " << name;
    }
    // The derivative through a tensor-to-scalar function of the product.
    EXPECT_EQ(check_derivative<Dim>(s, trace(first * s.C)), "")
        << Dim << ": " << name;
    EXPECT_EQ(diff(first, s.B), diff(second, s.B)) << Dim << ": " << name;
  }
}

} // namespace product_scalar_factor_test

// The scalar factors of a product are one coefficient whatever bracketing
// brought them in; both bracketings print alike and keep the value.
TEST(ProductScalarFactor, BracketingGivesOneForm) {
  product_scalar_factor_test::check_dim<2>();
  product_scalar_factor_test::check_dim<3>();
}

// The forms themselves: one wrapped scalar in a tensor-to-scalar product and
// the coefficient outside a tensor product, B*B being pow(B,2).
TEST(ProductScalarFactor, PinnedForms) {
  using product_scalar_factor_test::c;
  auto [y, p, n] = make_scalar_variable("y", "p", "n");
  auto B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ(to_string(y * (p * norm(B))), to_string((y * p) * norm(B)));
  EXPECT_EQ(y * (p * norm(B)),
            domain_traits<tensor_to_scalar_expression>::from_scalar(y * p) *
                norm(B));
  EXPECT_EQ(y * (c(-2) * norm(B)), -(c(2) * ((y * norm(B)))));
  EXPECT_EQ(B * (n * B), n * pow(B, 2));
  EXPECT_EQ(B * (B * c(2)), c(2) * pow(B, 2));
  EXPECT_EQ((c({1, 3}) * B) * B, c({1, 3}) * pow(B, 2));
  EXPECT_TRUE(is_same<tensor_scalar_mul>(B * (n * B)));
  auto C = make_expression<tensor>("C", 3, 2);
  EXPECT_EQ(B * (B * C), pow(B, 2) * C);
  auto const scaled = (y * det(B)) * C;
  ASSERT_TRUE(is_same<tensor_scalar_mul>(scaled));
  EXPECT_EQ(scaled.get<tensor_scalar_mul>().expr_rhs(), C * det(B));
}

} // namespace numsim::cas

#endif // PRODUCTSCALARFACTORTEST_H
