#ifndef TENSORCOFACTORTEST_H
#define TENSORCOFACTORTEST_H

// The derivatives of cof(A) against central differences of tmech::cof. cof
// is quadratic in A (linear in 2D), so central differences are exact up to
// rounding.

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/tensor/data/tensor_data.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <memory>
#include <vector>

namespace numsim::tenscas {
namespace cofactor_test {

template <std::size_t D> using matrix_t = tmech::tensor<double, D, 2>;

template <std::size_t D>
matrix_t<D> matrix(std::array<double, D * D> const &entries) {
  matrix_t<D> m;
  std::copy(entries.begin(), entries.end(), m.raw_data());
  return m;
}

template <std::size_t D> matrix_t<D> cofactor(matrix_t<D> const &a) {
  return tmech::eval(tmech::cof(a));
}

template <std::size_t D>
std::shared_ptr<tensor_data<double, D, 2>> data(matrix_t<D> const &m) {
  return std::make_shared<tensor_data<double, D, 2>>(m);
}

// An invertible, a singular and a non-symmetric point.
template <std::size_t D> std::vector<matrix_t<D>> points() {
  if constexpr (D == 2)
    return {matrix<2>({2, 1, 1, 3}), matrix<2>({1, 2, 2, 4}),
            matrix<2>({0.5, -1.25, 2.5, 0.75})};
  else
    return {matrix<3>({2, 1, 0, 1, 3, 1, 0, 1, 4}),
            matrix<3>({1, 2, 3, 2, 4, 6, 0, 0, 1}),
            matrix<3>({0.5, -1.25, 2, 1.5, 0.75, -0.5, -2, 0.25, 1.5})};
}

constexpr double h = 1e-3;
constexpr double tol = 1e-9;

// d cof(A) / dA, entry (i,j,k,l) = d cof(A)_ij / d A_kl.
template <std::size_t D> void check_tensor_argument() {
  auto const A = make_expression<tensor>("A", D, 2);
  auto const d = diff(cof(A), A);
  for (auto const &a : points<D>()) {
    tensor_evaluator<double> ev;
    ev.set(A, data<D>(a));
    auto const value = ev.apply(d);
    for (std::size_t kl = 0; kl < D * D; ++kl) {
      auto plus = a, minus = a;
      plus.raw_data()[kl] += h;
      minus.raw_data()[kl] -= h;
      auto const cp = cofactor<D>(plus), cm = cofactor<D>(minus);
      for (std::size_t ij = 0; ij < D * D; ++ij)
        EXPECT_NEAR(value->raw_data()[ij * D * D + kl],
                    (cp.raw_data()[ij] - cm.raw_data()[ij]) / (2 * h), tol)
            << "dim " << D << " ij " << ij << " kl " << kl;
    }
  }
}

// d cof(x B + A) / dx.
template <std::size_t D> void check_scalar_argument() {
  auto const A = make_expression<tensor>("A", D, 2);
  auto const B = make_expression<tensor>("B", D, 2);
  auto const x = make_expression<scalar>("x");
  auto const d = diff(cof(x * B + A), x);
  auto const b = points<D>().back();
  double const x0 = 0.7;
  for (auto const &a : points<D>()) {
    tensor_evaluator<double> ev;
    ev.set(A, data<D>(a));
    ev.set(B, data<D>(b));
    ev.set_scalar(x, x0);
    auto const value = ev.apply(d);
    matrix_t<D> const plus = tmech::eval((x0 + h) * b + a);
    matrix_t<D> const minus = tmech::eval((x0 - h) * b + a);
    auto const cp = cofactor<D>(plus), cm = cofactor<D>(minus);
    for (std::size_t ij = 0; ij < D * D; ++ij)
      EXPECT_NEAR(value->raw_data()[ij],
                  (cp.raw_data()[ij] - cm.raw_data()[ij]) / (2 * h), tol)
          << "dim " << D << " ij " << ij;
  }
}

} // namespace cofactor_test

TEST(CofactorDerivative, TensorArgumentMatchesFiniteDifferences) {
  cofactor_test::check_tensor_argument<2>();
  cofactor_test::check_tensor_argument<3>();
}

TEST(CofactorDerivative, ScalarArgumentMatchesFiniteDifferences) {
  cofactor_test::check_scalar_argument<2>();
  cofactor_test::check_scalar_argument<3>();
}

} // namespace numsim::tenscas

#endif // TENSORCOFACTORTEST_H
