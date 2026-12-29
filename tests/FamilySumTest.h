#ifndef FAMILYSUMTEST_H
#define FAMILYSUMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace numsim::cas {

namespace family_sum_test {
using X = expression_holder<tensor_expression>;

// Every bracketing of the terms in this order.
inline std::vector<X> bracketings(std::vector<X> const &terms, std::size_t lo,
                                  std::size_t hi) {
  if (hi - lo == 1)
    return {terms[lo]};
  std::vector<X> out;
  for (std::size_t mid = lo + 1; mid < hi; ++mid)
    for (auto const &l : bracketings(terms, lo, mid))
      for (auto const &r : bracketings(terms, mid, hi))
        out.push_back(l + r);
  return out;
}

// Every order and every bracketing of the sum of the terms.
inline std::vector<X> groupings(std::vector<X> terms) {
  std::vector<X> sums;
  std::ranges::sort(terms, {}, [](X const &t) { return to_string(t); });
  do {
    auto const b = bracketings(terms, 0, terms.size());
    sums.insert(sums.end(), b.begin(), b.end());
  } while (std::ranges::next_permutation(terms, {}, [](X const &t) {
             return to_string(t);
           }).found);
  return sums;
}

// Each grouping of the terms is `expected` and prints as `print`.
inline void expect_one_form(std::vector<X> const &terms, X const &expected,
                            std::string const &print) {
  EXPECT_EQ(to_string(expected), print);
  for (auto const &sum : groupings(terms)) {
    EXPECT_EQ(sum, expected) << to_string(sum);
    EXPECT_EQ(to_string(sum), print);
  }
}
} // namespace family_sum_test

// vol(A)+dev(A)+A-vol(A), the recipe of sweep seed 1257: the projections of
// A add up in the basis vol, dev, skew, whatever the grouping.
TEST(FamilySum, Seed1257HasOneFormInEveryGrouping) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  expect_one_form({vol(A), dev(A), A, -vol(A)}, A + dev(A), "A+dev(A)");
  EXPECT_EQ((vol(A) + dev(A)) + (A - vol(A)), A + dev(A));
  EXPECT_EQ(vol(A) + (dev(A) + (A - vol(A))), A + dev(A));
  EXPECT_EQ(((vol(A) + dev(A)) + A) - vol(A), A + dev(A));
  EXPECT_EQ((dev(A) + A) + (vol(A) - vol(A)), A + dev(A));
}

// Scaled members join as like terms do, with numeric and symbolic
// coefficients.
TEST(FamilySum, ScaledMembersJoin) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const x = make_expression<scalar>("x");
  auto const two = make_scalar_constant(2);
  auto const half = make_scalar_constant(0.5);
  expect_one_form({two * vol(A), two * dev(A)}, two * sym(A), "2*sym(A)");
  EXPECT_EQ(two * (vol(A) + dev(A)), two * sym(A));
  expect_one_form({x * vol(A), x * dev(A)}, x * sym(A), "x*sym(A)");
  EXPECT_EQ(x * (vol(A) + dev(A)), x * sym(A));
  expect_one_form({half * vol(A), half * dev(A)}, half * sym(A), "0.5*sym(A)");
  expect_one_form({vol(A), x * vol(A), dev(A), x * dev(A)}, (1 + x) * sym(A),
                  "(1+x)*sym(A)");
  expect_one_form({sym(A), x * vol(A)}, (1 + x) * vol(A) + dev(A),
                  "(1+x)*vol(A)+dev(A)");
}

// A difference of members is read back as the member it is.
TEST(FamilySum, DifferencesAreReadBack) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  expect_one_form({sym(A), -vol(A)}, dev(A), "dev(A)");
  expect_one_form({sym(A), -dev(A)}, vol(A), "vol(A)");
  expect_one_form({A, -sym(A)}, skew(A), "skew(A)");
  expect_one_form({A, -skew(A)}, sym(A), "sym(A)");
  expect_one_form({vol(A), dev(A), -vol(A)}, dev(A), "dev(A)");
}

// The orthogonal parts go first on a tie; sym and A stand only where they
// save a term.
TEST(FamilySum, TiesGoToTheOrthogonalParts) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const two = make_scalar_constant(2);
  auto const three = make_scalar_constant(3);
  expect_one_form({A, -vol(A)}, dev(A) + skew(A), "dev(A)+skew(A)");
  expect_one_form({two * sym(A), vol(A)}, three * vol(A) + two * dev(A),
                  "3*vol(A)+2*dev(A)");
  expect_one_form({-sym(A), two * vol(A)}, vol(A) - dev(A), "vol(A)-dev(A)");
  expect_one_form({two * vol(A), dev(A), skew(A)}, A + vol(A), "A+vol(A)");
  expect_one_form({vol(A), two * dev(A), two * skew(A)}, two * A - vol(A),
                  "2*A-vol(A)");
  expect_one_form({two * sym(A), skew(A)}, two * sym(A) + skew(A),
                  "2*sym(A)+skew(A)");
  expect_one_form({vol(A), dev(A), skew(A)}, A, "A");
}

// A member the space of the argument folds is spelled as the projector
// functions build it: vol(S)+dev(S) is S, as sym(S) is.
TEST(FamilySum, SymmetricArgumentIsItsOwnSym) {
  using namespace family_sum_test;
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(sym(S), S);
  expect_one_form({vol(S), dev(S)}, S, "S");
  expect_one_form({S, vol(S)}, two * vol(S) + dev(S), "2*vol(S)+dev(S)");
  expect_one_form({S, -vol(S)}, dev(S), "dev(S)");
}

// A family that sums to zero is the zero tensor, as like terms are.
TEST(FamilySum, AFamilyOfZeroIsTheZeroTensor) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const zero = make_expression<tensor_zero>(3, 2);
  expect_one_form({vol(A), dev(A), -sym(A)}, zero, "zero_tensor(3,2)");
  expect_one_form({A, -vol(A), -dev(A), -skew(A)}, zero, "zero_tensor(3,2)");
}

// A double joins a member as it joins a like term: the sum is a double.
TEST(FamilySum, MixedKindsJoinAsLikeTerms) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const one = make_scalar_constant(1.0);
  expect_one_form({vol(A), one * dev(A)}, one * sym(A), "1.0*sym(A)");
  expect_one_form({one * A, -skew(A)}, one * sym(A), "1.0*sym(A)");
}

// A member with an inf coefficient stays, as like terms with one do.
TEST(FamilySum, AnInfCoefficientStays) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const sum = inf * vol(A) + inf * dev(A);
  EXPECT_EQ(to_string(sum), "inf*vol(A)+inf*dev(A)");
}

// Every member is a linear map of its argument, and every spelling that is
// not zero holds the argument: one with a partial domain stays in the sum.
TEST(FamilySum, ARespellingKeepsAPartialArgument) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const x = make_expression<scalar>("x");
  for (auto const &[arg, mark] :
       {std::pair{inv(A), "inv(A)"}, std::pair{log(x) * A, "log(x)"}})
    for (auto const &sum : {sym(arg) - vol(arg), arg - vol(arg),
                            vol(arg) + dev(arg), arg - sym(arg)}) {
      auto const print = to_string(sum);
      EXPECT_NE(print.find(mark), std::string::npos) << print;
    }
  expect_one_form({vol(inv(A)), dev(inv(A))}, sym(inv(A)), "sym(inv(A))");
}

// Families on two arguments join each on its own.
TEST(FamilySum, TwoArgumentsJoinApart) {
  using namespace family_sum_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  expect_one_form({vol(A), dev(B), dev(A), vol(B)}, sym(A) + sym(B),
                  "sym(A)+sym(B)");
}

// A derivative projects the first index pair of a rank-4 tensor: its members
// join, and the tensor itself is not read back, as for a sum argument.
TEST(FamilySum, ARankFourArgumentJoinsItsProjections) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const dv = diff(vol(inv(A)), A);
  auto const dd = diff(dev(inv(A)), A);
  auto const di = diff(inv(A), A);
  EXPECT_EQ(dv - di, -di + dv);
  EXPECT_EQ((dv + dd) - di, dv + (dd - di));
  EXPECT_EQ(dv + dd, dd + dv);
  EXPECT_NE(dv + dd, dv);
}

} // namespace numsim::cas

#endif // FAMILYSUMTEST_H
