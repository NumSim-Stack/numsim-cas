#ifndef DERIVATIVEDOMAINTEST_H
#define DERIVATIVEDOMAINTEST_H

// The derivative of a function is defined inside its domain: for every
// function of the domain tables and every point inside dom f, d f evaluates
// without asking the undefined_policy.

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/scalar_function_domains.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor/data/tensor_data.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "numsim_tenscas/tensor_to_scalar/tensor_to_scalar_function_domains.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace numsim::tenscas {
namespace derivative_domain_test {

// Counts every call, poles included.
class counting_policy final : public undefined_policy<double> {
public:
  double on_unordered(std::string_view) const override { return count(); }
  double on_singular(std::string_view) const override { return count(); }
  double on_domain_error(std::string_view) const override { return count(); }
  double on_pole(std::string_view, double const &) const override {
    return count();
  }
  [[nodiscard]] std::size_t calls() const noexcept { return m_calls; }

private:
  double count() const {
    ++m_calls;
    return std::nan("");
  }
  mutable std::size_t m_calls{0};
};

// Points off every edge of the tables' domains (0, ±1).
constexpr std::array<double, 6> points{-2.5, -0.6, 0.3, 0.7, 1.5, 3.0};

template <typename Entry> bool inside(double u) {
  return Entry::values::admit_value(u) && !Entry::poles::at(u);
}

template <typename... Entries, typename F>
void for_each_entry(detail::function_table<Entries...> const *, F &&f) {
  (f(std::type_identity<Entries>{}), ...);
}

using tensor3 = tensor_data<double, 3, 2>;

inline expression_holder<scalar_expression> const &x() {
  static auto const symbol = make_expression<scalar>("x");
  return symbol;
}

inline std::shared_ptr<tensor3> matrix(std::array<double, 9> const &entries) {
  auto d = std::make_shared<tensor3>();
  std::copy(entries.begin(), entries.end(), d->raw_data());
  return d;
}

// Every entry of the derivative is finite and no policy was asked; x = 1/2.
inline void expect_defined(expression_holder<tensor_expression> const &d,
                           expression_holder<tensor_expression> const &A,
                           std::shared_ptr<tensor3> const &point,
                           std::string const &what) {
  counting_policy policy;
  tensor_evaluator<double> ev(policy);
  ev.set(A, point);
  ev.set_scalar(x(), 0.5);
  auto const value = ev.apply(d);
  EXPECT_EQ(policy.calls(), 0u) << what;
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_TRUE(std::isfinite(value->raw_data()[i])) << what << " entry " << i;
}

} // namespace derivative_domain_test

TEST(DerivativeDomain, ScalarFunctions) {
  using namespace derivative_domain_test;
  auto const &x = derivative_domain_test::x();
  for_each_entry(static_cast<scalar_function_table const *>(nullptr),
                 [&]<typename Entry>(std::type_identity<Entry>) {
                   auto const d = diff(Entry::function::call(x), x);
                   for (double u : points) {
                     if (!inside<Entry>(u))
                       continue;
                     counting_policy policy;
                     scalar_evaluator<double> ev(policy);
                     ev.set(x, u);
                     double const value = ev.apply(d);
                     EXPECT_EQ(policy.calls(), 0u) << to_string(d) << " " << u;
                     EXPECT_TRUE(std::isfinite(value)) << to_string(d) << u;
                   }
                 });
}

// f(tr(A)) at A = (u/3) I, so the argument is u.
TEST(DerivativeDomain, TensorToScalarFunctions) {
  using namespace derivative_domain_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  for_each_entry(static_cast<tensor_to_scalar_function_table const *>(nullptr),
                 [&]<typename Entry>(std::type_identity<Entry>) {
                   auto d = diff(Entry::function::call(trace(A)), A);
                   for (double u : points) {
                     if (!inside<Entry>(u))
                       continue;
                     double const c = u / 3;
                     expect_defined(d, A, matrix({c, 0, 0, 0, c, 0, 0, 0, c}),
                                    to_string(d) + " at " + std::to_string(u));
                   }
                 });
}

// det and cof are defined at every A, so are their derivatives: at the zero
// matrix, a singular one of rank 2 and an invertible one (#670).
TEST(DerivativeDomain, DeterminantAndCofactor) {
  using namespace derivative_domain_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  std::vector derivatives{diff(det(A), A), diff(trace(cof(A)), A),
                          diff(det(x() * A), A), diff(trace(cof(x() * A)), A)};
  for (auto const &point : {matrix({0, 0, 0, 0, 0, 0, 0, 0, 0}),
                            matrix({1, 2, 3, 2, 4, 6, 0, 0, 1}),
                            matrix({2, 1, 0, -1, 3, 1, 0, 1, 4})})
    for (auto &d : derivatives)
      expect_defined(d, A, point, to_string(d));
}

} // namespace numsim::tenscas

#endif // DERIVATIVEDOMAINTEST_H
