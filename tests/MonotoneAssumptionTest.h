#ifndef MONOTONE_ASSUMPTION_TEST_H
#define MONOTONE_ASSUMPTION_TEST_H

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <thread>
#include <vector>

namespace numsim::cas {
TEST(MonotoneAssumptions, DomainInferenceRemainsSoundAfterNegativeAssertion) {
  auto [x] = make_scalar_variable("domain_x");
  x.assumption(real_tag{});
  auto root = sqrt(x);
  auto power = pow(x, 0.5);
  EXPECT_FALSE(is_nonnegative(root));
  EXPECT_FALSE(is_real(power));
  x.assumption(negative{});
  EXPECT_FALSE(is_nonnegative(root));
  EXPECT_FALSE(is_real(root));
  EXPECT_FALSE(is_real(power));
}

TEST(MonotoneAssumptions, ImproperRotationRejectsDefinitenessInEitherOrder) {
  auto [a, b, c] = make_tensor_variable(std::tuple{"improper_a", 3, 2},
                                        std::tuple{"improper_b", 3, 2},
                                        std::tuple{"improper_c", 3, 2});
  assume_improper_rotation(a);
  EXPECT_THROW(a.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_THROW(a.assumption(positive_semidefinite{}), invalid_assumption_error);
  EXPECT_FALSE(is_positive_definite(a));
  b.assumption(positive_definite{});
  EXPECT_THROW(assume_improper_rotation(b), invalid_assumption_error);
  c.assumption(positive_semidefinite{});
  EXPECT_THROW(assume_improper_rotation(c), invalid_assumption_error);
}

TEST(MonotoneAssumptions, SetTermsDoesNotTransferWritableAliases) {
  auto [x, y] = make_scalar_variable("alias_x", "alias_y");
  auto sum = make_expression<scalar_add>();
  auto terms = sum.get<scalar_add>().symbol_map();
  terms.emplace(x, x);
  auto &alias = terms.begin()->second;
  sum.get<scalar_add>().set_terms(std::move(terms));
  alias = y;
  EXPECT_EQ(sum.get<scalar_add>().symbol_map().begin()->second, x);
}

TEST(MonotoneAssumptions, UnaryTensorEditPreservesShape) {
  auto [a, v] = make_tensor_variable(std::tuple{"shape_a", 3, 2},
                                     std::tuple{"shape_v", 3, 1});
  auto inverse = make_expression<tensor_inv>(a);
  EXPECT_THROW(inverse.get<tensor_inv>().set_expr(v), invalid_expression_error);
  EXPECT_EQ(inverse.get<tensor_inv>().expr(), a);
}

TEST(MonotoneAssumptions, EmptySumHasNoStrictSign) {
  auto sum = make_expression<scalar_add>();
  EXPECT_FALSE(is_positive(sum));
  EXPECT_FALSE(is_negative(sum));
  EXPECT_FALSE(is_nonzero(sum));
  EXPECT_TRUE(is_nonnegative(sum));
}

static_assert(std::is_const_v<std::remove_reference_t<
                  decltype(std::declval<scalar_add &>().symbol_map())>>);
static_assert(std::is_const_v<std::remove_reference_t<
                  decltype(std::declval<tensor_mul &>().data())>>);
static_assert(std::is_const_v<std::remove_reference_t<
                  decltype(std::declval<scalar_mul &>().coeff())>>);

TEST(MonotoneAssumptions, ControlledNaryEditInvalidatesCachedProof) {
  auto [x] = make_scalar_variable("nary_edit_x");
  auto sum = make_expression<scalar_add>();
  sum.data()->assumptions().insert_derived(positive{});
  sum.get<scalar_add>().emplace_term(x, x);
  EXPECT_FALSE(sum.data()->assumptions().contains(positive{}));
  auto factors = make_expression<tensor_mul>(3, 2);
  EXPECT_THROW(factors.get<tensor_mul>().erase_factor(0), std::out_of_range);
}

TEST(MonotoneAssumptions, OtherOperandEditsDropOldProofs) {
  auto [x, y] = make_scalar_variable("other_edit_x", "other_edit_y");
  auto unary = make_expression<scalar_negative>(x);
  unary.data()->assumptions().insert_derived(positive{});
  unary.get<scalar_negative>().set_expr(y);
  EXPECT_FALSE(unary.data()->assumptions().contains(positive{}));

  auto ternary = make_expression<scalar_if_then_else>(x, x, x);
  ternary.data()->assumptions().insert_derived(positive{});
  ternary.get<scalar_if_then_else>().set_expr_else(y);
  EXPECT_FALSE(ternary.data()->assumptions().contains(positive{}));
}

TEST(MonotoneAssumptions, TensorNaryEditDropsOldAlgebraProof) {
  auto [a, b] = make_tensor_variable(std::tuple{"nary_a", 3, 2},
                                     std::tuple{"nary_b", 3, 2});
  auto sum = make_expression<tensor_add>(3, 2);
  sum.get<tensor_add>().push_back(a);
  sum.data()->tensor_algebra_assumptions().insert_derived(orthogonal{});
  sum.get<tensor_add>().push_back(b);
  EXPECT_FALSE(sum.data()->tensor_algebra_assumptions().contains(orthogonal{}));
}

TEST(MonotoneAssumptions, BinaryOperandEditDropsOldProof) {
  auto [x, y] = make_scalar_variable("edit_x", "edit_y");
  x.assumption(positive{});
  y.assumption(negative{});
  auto original = pow(x, 3);
  EXPECT_TRUE(is_positive(original));
  auto edited = make_expression<scalar_pow>(original.get<scalar_pow>());
  edited.get<scalar_pow>().set_expr_lhs(y);
  EXPECT_FALSE(is_positive(edited));
  auto [z] = make_scalar_variable("edit_z");
  z.assumption(positive{});
  EXPECT_FALSE(is_positive(edited));
}

TEST(MonotoneAssumptions, PositiveDefiniteAndDeviatoricRejectBothOrders) {
  auto [a, b] = make_tensor_variable(std::tuple{"pd_dev_a", 3, 2},
                                     std::tuple{"pd_dev_b", 3, 2});
  a.assumption(positive_definite{});
  EXPECT_THROW(a.assumption(DeviatoricTag{}), invalid_assumption_error);
  EXPECT_TRUE(is_positive_definite(a));
  EXPECT_FALSE(is_deviatoric(a));
  b.assumption(DeviatoricTag{});
  EXPECT_THROW(b.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_TRUE(is_deviatoric(b));
  EXPECT_FALSE(is_positive_definite(b));
}

namespace monotone_assumption_test {

template <typename Manager, typename First, typename Extra>
void check_manager(Manager &facts, First first, Extra extra) {
  auto before = detail::current_assumption_epoch();
  facts.insert(first);
  EXPECT_EQ(detail::current_assumption_epoch(), before + 1);
  before = detail::current_assumption_epoch();
  facts.insert(first);
  EXPECT_EQ(detail::current_assumption_epoch(), before);

  EXPECT_THROW(facts.erase(first), invalid_assumption_error);
  EXPECT_THROW(facts.erase(extra), invalid_assumption_error);
  EXPECT_THROW(facts.clear(), invalid_assumption_error);
  EXPECT_THROW(facts.reset_derived(), invalid_assumption_error);
  EXPECT_THROW(facts = Manager{}, invalid_assumption_error);
  EXPECT_TRUE(facts.contains(first));
  EXPECT_EQ(detail::current_assumption_epoch(), before);

  // Snapshots may be edited, and moving from an attached manager cannot
  // silently take the symbol's facts away.
  auto snapshot = facts;
  snapshot.clear();
  EXPECT_TRUE(facts.contains(first));
  auto moved = std::move(facts);
  EXPECT_TRUE(facts.contains(first));
  EXPECT_TRUE(moved.contains(first));
  EXPECT_EQ(detail::current_assumption_epoch(), before);

  moved.insert(extra);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_NO_THROW(facts = moved);
  EXPECT_TRUE(facts.contains(extra));
  EXPECT_EQ(detail::current_assumption_epoch(), before + 1);
  before = detail::current_assumption_epoch();
  EXPECT_NO_THROW(facts = std::move(moved));
  EXPECT_EQ(detail::current_assumption_epoch(), before);

  Manager destination;
  destination = std::move(facts);
  EXPECT_TRUE(facts.contains(first));
  EXPECT_TRUE(facts.contains(extra));
  destination.clear();
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}
} // namespace monotone_assumption_test

TEST(MonotoneAssumptions, NumericManagerUsesSharedSymbolPolicy) {
  auto [x] = make_scalar_variable("x");
  monotone_assumption_test::check_manager(x.data()->assumptions(), positive{},
                                          integer{});
}

TEST(MonotoneAssumptions, TensorManagerUsesSharedSymbolPolicy) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  monotone_assumption_test::check_manager(
      A.data()->tensor_algebra_assumptions(), positive_definite{},
      orthogonal{});
  // The numeric manager inherited by a tensor symbol is protected too.
  monotone_assumption_test::check_manager(A.data()->assumptions(), positive{},
                                          integer{});
}

TEST(MonotoneAssumptions, EmptySymbolsRejectWithdrawalWithoutAdvancingEpoch) {
  auto [x] = make_scalar_variable("x");
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto const before = detail::current_assumption_epoch();
  EXPECT_THROW(x.data()->assumptions().clear(), invalid_assumption_error);
  EXPECT_THROW(A.data()->tensor_algebra_assumptions().clear(),
               invalid_assumption_error);
  EXPECT_THROW(A.data()->clear_space(), invalid_assumption_error);
  EXPECT_TRUE(x.get().assumptions().data().empty());
  EXPECT_FALSE(A.get().space());
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

TEST(MonotoneAssumptions, SpaceRefinementPreservesAllPriorConstraints) {
  auto [A, C] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"C", 3, 4});
  auto before = detail::current_assumption_epoch();
  A.assumption(Symmetric{});
  EXPECT_EQ(detail::current_assumption_epoch(), before + 1);
  A.assumption(VolumetricTag{});
  EXPECT_TRUE(is_volumetric(A));
  before = detail::current_assumption_epoch();
  A.assumption(Symmetric{});
  EXPECT_TRUE(is_volumetric(A));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_THROW(A.data()->set_space({Skew{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_THROW(A.data()->clear_space(), invalid_assumption_error);
  EXPECT_TRUE(is_volumetric(A));
  EXPECT_EQ(detail::current_assumption_epoch(), before);

  C.assumption(Minor{});
  C.assumption(Major{});
  ASSERT_TRUE(C.get().space());
  EXPECT_TRUE(std::holds_alternative<MinorMajor>(C.get().space()->perm));
  before = detail::current_assumption_epoch();
  C.assumption(Minor{});
  EXPECT_TRUE(std::holds_alternative<MinorMajor>(C.get().space()->perm));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

TEST(MonotoneAssumptions, CompoundAndConstantEditsDoNotAdvanceEpoch) {
  auto [x] = make_scalar_variable("x");
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  x.assumption(positive{});
  A.assumption(positive_definite{});
  auto s = x + 1;
  auto t = 2 * A;
  ASSERT_TRUE(is_positive(s));
  ASSERT_TRUE(is_positive_definite(t));
  auto const before = detail::current_assumption_epoch();
  EXPECT_NO_THROW(s.data()->assumptions().clear());
  EXPECT_NO_THROW(t.data()->tensor_algebra_assumptions().clear());
  EXPECT_NO_THROW(t.data()->clear_space());
  EXPECT_TRUE(is_positive(s));
  auto one = make_expression<scalar_one>();
  EXPECT_NO_THROW(one.data()->assumptions().clear());
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

TEST(MonotoneAssumptions, CrossDomainProofsSurviveAllPermittedChanges) {
  auto [x, unrelated] = make_scalar_variable("x", "unrelated");
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  x.assumption(positive{});
  A.assumption(positive_definite{});
  B.assumption(Symmetric{});
  auto scaled = x * A;
  auto structural = 2 * B;
  auto d = det(A);
  auto product = d * d;
  auto folded = abs(x);
  auto const before = detail::current_assumption_epoch();
  EXPECT_THROW(x.data()->assumptions().clear(), invalid_assumption_error);
  EXPECT_THROW(A.data()->tensor_algebra_assumptions().clear(),
               invalid_assumption_error);
  EXPECT_THROW(B.data()->clear_space(), invalid_assumption_error);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  unrelated.assumption(integer{});
  x.assumption(integer{});
  A.assumption(orthogonal{});
  B.assumption(VolumetricTag{});
  EXPECT_TRUE(is_positive_definite(scaled));
  EXPECT_TRUE(is_symmetric(structural));
  EXPECT_TRUE(positivity::read(d).contains(positive{}));
  EXPECT_TRUE(positivity::read(product).contains(positive{}));
  EXPECT_TRUE(abs(x) == folded);
}

TEST(MonotoneAssumptions, ScalarWrapperReadsFactsAddedAfterConstruction) {
  auto [x] = make_scalar_variable("x");
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_FALSE(positivity::read(wrapped).contains(positive{}));
  x.assumption(positive{});
  EXPECT_TRUE(positivity::read(wrapped).contains(positive{}));
  EXPECT_TRUE(positivity::read(wrapped).contains(nonzero{}));
}

TEST(MonotoneAssumptions, TransparentWrapperDoesNotOwnSymbolAssertions) {
  auto [x] = make_scalar_variable("x");
  x.assumption(positive{});
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  auto const before = detail::current_assumption_epoch();
  auto product = wrapped * make_expression<tensor_to_scalar_one>();
  EXPECT_TRUE(positivity::read(product).contains(positive{}));
  EXPECT_NO_THROW(wrapped.data()->assumptions().clear());
  EXPECT_TRUE(is_positive(x));
  EXPECT_TRUE(positivity::read(wrapped).contains(positive{}));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

TEST(MonotoneAssumptions, ConcurrentInferencePublishesMonotoneFacts) {
  auto [x, y] = make_scalar_variable("x", "y");
  x.assumption(positive{});
  y.assumption(positive{});
  auto e = x + sin(y) * sin(y) + 1;
  auto const before = detail::current_assumption_epoch();
  std::atomic<unsigned> failures{0};
  std::vector<std::thread> readers;
  for (int i = 0; i < 4; ++i)
    readers.emplace_back([&] {
      for (int j = 0; j < 500; ++j)
        if (!is_positive(e))
          failures.fetch_add(1, std::memory_order_relaxed);
    });
  for (auto &reader : readers)
    reader.join();
  EXPECT_EQ(failures.load(), 0u);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

TEST(MonotoneAssumptions, MovedSymbolsRetainTheirWritePolicy) {
  scalar x{"x"};
  x.assumptions().insert(positive{});
  scalar moved_x{std::move(x)};
  EXPECT_TRUE(moved_x.assumptions().contains(positive{}));
  EXPECT_THROW(moved_x.assumptions().clear(), invalid_assumption_error);
  tensor A{"A", 3, 2};
  A.tensor_algebra_assumptions().insert(positive_definite{});
  tensor moved_A{std::move(A)};
  EXPECT_TRUE(
      moved_A.tensor_algebra_assumptions().contains(positive_definite{}));
  EXPECT_THROW(moved_A.tensor_algebra_assumptions().clear(),
               invalid_assumption_error);
  EXPECT_THROW(moved_A.clear_space(), invalid_assumption_error);
}

} // namespace numsim::cas

#endif // MONOTONE_ASSUMPTION_TEST_H
