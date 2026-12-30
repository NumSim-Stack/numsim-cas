#ifndef MONOTONE_ASSUMPTION_TEST_H
#define MONOTONE_ASSUMPTION_TEST_H

#include "SealTestHelpers.h"
#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <thread>
#include <vector>

namespace numsim::tenscas {
TEST(MonotoneAssumptions, NegativeAssertionAfterADomainProofThrows) {
  auto [x] = make_scalar_variable("domain_x");
  x.assumption(real_tag{});
  auto root = sqrt(x);
  auto power = pow(x, 0.5);
  EXPECT_TRUE(is_nonnegative(root));
  EXPECT_TRUE(is_real(power));
  // a late fact could contradict the proofs already taken; x is in use
  EXPECT_SEALED(x.assumption(negative{}));
  EXPECT_FALSE(is_negative(x));
  auto fresh_root = sqrt(x);
  EXPECT_TRUE(fresh_root == root);
  EXPECT_TRUE(is_nonnegative(fresh_root));
  EXPECT_TRUE(is_real(pow(x, 0.5)));
}

TEST(MonotoneAssumptions, NonnegativeBaseWithRealExponentIsReal) {
  auto [x, p] = make_scalar_variable("pow_base", "pow_exp");
  x.assumption(nonnegative{});
  p.assumption(real_tag{});
  EXPECT_TRUE(is_real(pow(x, p)));
  EXPECT_TRUE(is_real(pow(x, 0.5)));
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
  EXPECT_THROW(factors.get<tensor_mul>().erase_factor(0),
               invalid_expression_error);
}

// Edits are reached only through the edit methods; a retained view of a
// node's children follows them, and nothing cached describes the old form.
TEST(NaryEditBoundary, RetainedTermViewSeesEditAfterInference) {
  auto [x, y] = make_scalar_variable("rv_x", "rv_y", positive{});
  auto [z] = make_scalar_variable("rv_z", negative{});
  auto sum = x + y;
  auto const &terms = sum.get<scalar_add>().symbol_map();
  auto values = sum.get<scalar_add>().symbol_map_values();
  ASSERT_TRUE(is_positive(sum));
  [[maybe_unused]] auto const cached = sum.get().value_hash();
  sum.get<scalar_add>().push_back(z);
  EXPECT_EQ(terms.size(), 3u);
  EXPECT_EQ(std::ranges::distance(values), 3);
  EXPECT_FALSE(sum.get().assumptions().contains(positive{}));
  EXPECT_FALSE(is_positive(sum));
  auto const expected = x + y + z;
  EXPECT_EQ(sum, expected);
  EXPECT_EQ(sum.get().hash_value(), expected.get().hash_value());
  EXPECT_EQ(sum.get().value_hash(), expected.get().value_hash());

  sum.get<scalar_add>().erase_term(z);
  EXPECT_EQ(std::ranges::distance(values), 2);
  EXPECT_TRUE(is_positive(sum));
  auto const restored = x + y;
  EXPECT_EQ(sum, restored);
  EXPECT_EQ(sum.get().hash_value(), restored.get().hash_value());
  EXPECT_EQ(sum.get().value_hash(), restored.get().value_hash());
}

TEST(NaryEditBoundary, RetainedCoefficientViewSeesEditAfterInference) {
  auto [x, y] = make_scalar_variable("rc_x", "rc_y", positive{});
  auto prod = 2 * x * y;
  auto const &coeff = prod.get<scalar_mul>().coeff();
  ASSERT_TRUE(is_positive(prod));
  auto const structural = prod.get().hash_value();
  [[maybe_unused]] auto const cached = prod.get().value_hash();
  prod.get<scalar_mul>().set_coeff(make_scalar_constant(5));
  EXPECT_EQ(coeff, make_scalar_constant(5));
  EXPECT_FALSE(prod.get().assumptions().contains(positive{}));
  EXPECT_TRUE(is_positive(prod));
  auto const expected = 5 * x * y;
  EXPECT_EQ(prod, expected);
  EXPECT_EQ(prod.get().hash_value(), structural);
  EXPECT_EQ(prod.get().value_hash(), expected.get().value_hash());
}

TEST(NaryEditBoundary, RetainedFactorViewSeesEditAfterProof) {
  auto [q] = make_tensor_variable(std::tuple{"rf_q", 3, 2}, orthogonal{});
  auto [s] =
      make_tensor_variable(std::tuple{"rf_s", 3, 2}, positive_definite{});
  auto [c] = make_tensor_variable(std::tuple{"rf_c", 3, 2});
  auto product_of = [](auto const &...factors) {
    auto node = make_expression<tensor_mul>(3, 2);
    (node.template get<tensor_mul>().push_back(factors), ...);
    return node;
  };
  // Q^T S Q is proved positive definite and symmetric by the product.
  auto prod = trans(q) * s * q;
  ASSERT_TRUE(is_same<tensor_mul>(prod));
  auto const &factors = prod.get<tensor_mul>().data();
  ASSERT_EQ(factors.size(), 3u);
  ASSERT_TRUE(is_positive_definite(prod));
  ASSERT_TRUE(is_symmetric(prod));
  auto const front = factors[0];
  [[maybe_unused]] auto const cached = prod.get().value_hash();
  prod.get<tensor_mul>().push_back(c);
  EXPECT_EQ(factors.size(), 4u);
  EXPECT_FALSE(is_positive_definite(prod));
  EXPECT_FALSE(is_symmetric(prod));
  auto const expected = product_of(front, s, q, c);
  EXPECT_EQ(prod, expected);
  EXPECT_EQ(prod.get().hash_value(), expected.get().hash_value());
  EXPECT_EQ(prod.get().value_hash(), expected.get().value_hash());

  prod.get<tensor_mul>().erase_factor(0);
  auto const shorter = product_of(s, q, c);
  EXPECT_EQ(factors.size(), 3u);
  EXPECT_EQ(prod, shorter);
  EXPECT_EQ(prod.get().hash_value(), shorter.get().hash_value());
  EXPECT_EQ(prod.get().value_hash(), shorter.get().value_hash());
}

// The unary, binary and ternary tensor shapes drop their proved algebra
// facts and space on an edit, as the n-ary ones do.
TEST(NaryEditBoundary, TensorOperandEditsDropFactsAndSpace) {
  auto [s, t] = make_tensor_variable(
      std::tuple{"ts_s", 3, 2}, std::tuple{"ts_t", 3, 2}, positive_definite{});
  auto [g] = make_tensor_variable(std::tuple{"ts_g", 3, 2});
  auto [x] = make_scalar_variable("ts_x");

  auto unary = make_expression<tensor_inv>(s);
  ASSERT_TRUE(is_positive_definite(unary));
  ASSERT_TRUE(is_symmetric(unary));
  unary.get<tensor_inv>().set_expr(g);
  EXPECT_FALSE(is_positive_definite(unary));
  EXPECT_FALSE(unary.get().tensor_algebra_assumptions().contains(
      positive_semidefinite{}));
  EXPECT_FALSE(unary.get().space().has_value());

  auto binary = make_expression<tensor_scalar_mul>(x, s);
  ASSERT_TRUE(is_symmetric(binary));
  binary.get<tensor_scalar_mul>().set_expr_rhs(g);
  EXPECT_FALSE(binary.get().space().has_value());

  auto ternary = make_expression<tensor_if_then_else_scalar>(x, s, t);
  ASSERT_TRUE(is_symmetric(ternary));
  ternary.get<tensor_if_then_else_scalar>().set_expr_else(g);
  EXPECT_FALSE(ternary.get().space().has_value());
}

TEST(NaryEditBoundary, TensorSumKeepsItsSpaceAcrossEdits) {
  auto [a, b, c] =
      make_tensor_variable(std::tuple{"rs_a", 3, 2}, std::tuple{"rs_b", 3, 2},
                           std::tuple{"rs_c", 3, 2}, Symmetric{});
  auto [g] = make_tensor_variable(std::tuple{"rs_g", 3, 2});
  auto sum = make_expression<tensor_add>(3, 2);
  auto &node = sum.get<tensor_add>();
  node.push_back(a);
  node.push_back(b);
  auto const &terms = node.symbol_map();
  ASSERT_TRUE(is_symmetric(sum));
  node.push_back(c);
  EXPECT_TRUE(is_symmetric(sum));
  node.push_back(g);
  EXPECT_FALSE(is_symmetric(sum));
  node.erase_term(g);
  EXPECT_TRUE(is_symmetric(sum));
  EXPECT_EQ(terms.size(), 3u);
}

// A node once used as an operand keeps its structure: its parents cached its
// hash, their facts about it and its position in their maps. Edit a copy.
TEST(NaryEditBoundary, OperandEditsAreRefused) {
  auto [x, y, z] = make_scalar_variable("op_x", "op_y", "op_z");
  auto prod = 2 * x * y;
  auto parent = prod + z;
  ASSERT_TRUE(prod.get().seal().closed());
  auto const hash = parent.get().hash_value();
  auto const value = parent.get().value_hash();

  auto &mul = prod.get<scalar_mul>();
  auto const three = make_scalar_constant(3);
  EXPECT_THROW(mul.set_coeff(three), invalid_expression_error);
  EXPECT_THROW(mul.push_back(z), invalid_expression_error);
  EXPECT_THROW(mul.merge_or_insert_mul(z), invalid_expression_error);
  EXPECT_THROW(mul.emplace_term(z, z), invalid_expression_error);
  EXPECT_THROW(mul.erase_term(x), invalid_expression_error);
  EXPECT_THROW(mul.set_terms(mul.symbol_map()), invalid_expression_error);
  EXPECT_THROW(mul.clear_terms(), invalid_expression_error);
  EXPECT_THROW(mul.invalidate_hash(), invalid_expression_error);
  EXPECT_THROW(mul.reset_derived_facts(), invalid_expression_error);

  // A child copied out of the parent's read-only view shares the node.
  int shared_children{0};
  for (auto child : parent.get<scalar_add>().symbol_map_values()) {
    if (is_same<scalar_mul>(child)) {
      ++shared_children;
      EXPECT_THROW(child.get<scalar_mul>().set_coeff(three),
                   invalid_expression_error);
    }
  }
  EXPECT_EQ(shared_children, 1);

  EXPECT_EQ(prod, 2 * x * y);
  EXPECT_EQ(parent.get().hash_value(), hash);
  EXPECT_EQ(parent.get().value_hash(), value);
  EXPECT_EQ(parent, 2 * x * y + z);

  auto edited = make_expression<scalar_mul>(mul);
  edited.get<scalar_mul>().set_coeff(three);
  EXPECT_EQ(edited, 3 * x * y);
  EXPECT_EQ(parent, 2 * x * y + z);

  // Moving from an operand copies its operands instead of emptying it.
  auto moved = make_expression<scalar_mul>(std::move(mul));
  EXPECT_EQ(moved, 2 * x * y);
  EXPECT_EQ(prod, 2 * x * y);
  EXPECT_EQ(parent.get().hash_value(), hash);
  EXPECT_EQ(parent.get().value_hash(), value);
}

TEST(NaryEditBoundary, OperandEditsAreRefusedForEveryNodeShape) {
  auto [x, y, z] =
      make_scalar_variable("shape_op_x", "shape_op_y", "shape_op_z");
  auto sum = make_expression<scalar_add>();
  sum.get<scalar_add>().push_back(x);
  auto unary = make_expression<scalar_negative>(x);
  auto binary = make_expression<scalar_pow>(x, y);
  auto ternary = make_expression<scalar_if_then_else>(x, y, z);
  // The parents die at once; the seal stays closed.
  for (auto const *operand : {&sum, &unary, &binary, &ternary}) {
    [[maybe_unused]] auto parent = make_expression<scalar_negative>(*operand);
  }
  EXPECT_THROW(sum.get<scalar_add>().merge_or_insert(y),
               invalid_expression_error);
  EXPECT_THROW(unary.get<scalar_negative>().set_expr(y),
               invalid_expression_error);
  EXPECT_THROW(binary.get<scalar_pow>().set_expr_lhs(z),
               invalid_expression_error);
  EXPECT_THROW(binary.get<scalar_pow>().set_expr_rhs(z),
               invalid_expression_error);
  EXPECT_THROW(ternary.get<scalar_if_then_else>().set_expr_cond(z),
               invalid_expression_error);
  EXPECT_THROW(ternary.get<scalar_if_then_else>().set_expr_then(z),
               invalid_expression_error);
  EXPECT_THROW(ternary.get<scalar_if_then_else>().set_expr_else(z),
               invalid_expression_error);
  EXPECT_EQ(sum.get<scalar_add>().size(), 1u);
  EXPECT_EQ(unary, make_expression<scalar_negative>(x));
  EXPECT_EQ(binary, make_expression<scalar_pow>(x, y));
  EXPECT_EQ(ternary, make_expression<scalar_if_then_else>(x, y, z));

  auto moved = make_expression<scalar_pow>(std::move(binary.get<scalar_pow>()));
  EXPECT_EQ(moved, make_expression<scalar_pow>(x, y));
  EXPECT_EQ(binary, make_expression<scalar_pow>(x, y));
  auto moved_unary =
      make_expression<scalar_negative>(std::move(unary.get<scalar_negative>()));
  EXPECT_EQ(moved_unary, make_expression<scalar_negative>(x));
  EXPECT_EQ(unary, make_expression<scalar_negative>(x));

  auto [a, b] = make_tensor_variable(std::tuple{"shape_op_a", 3, 2},
                                     std::tuple{"shape_op_b", 3, 2});
  auto prod = make_expression<tensor_mul>(3, 2);
  prod.get<tensor_mul>().push_back(a);
  prod.get<tensor_mul>().push_back(b);
  auto tsum = make_expression<tensor_add>(3, 2);
  tsum.get<tensor_add>().push_back(prod);
  auto const hash = tsum.get().hash_value();
  EXPECT_THROW(prod.get<tensor_mul>().push_back(a), invalid_expression_error);
  EXPECT_THROW(prod.get<tensor_mul>().erase_factor(0),
               invalid_expression_error);
  EXPECT_THROW(prod.get<tensor_mul>().set_coeff(a), invalid_expression_error);
  EXPECT_EQ(prod.get<tensor_mul>().size(), 2u);
  EXPECT_EQ(tsum.get().hash_value(), hash);
  // The parent itself is not an operand and stays editable.
  EXPECT_NO_THROW(tsum.get<tensor_add>().push_back(a));
}

// A refusal must reach the caller, not std::terminate.
static_assert(!noexcept(std::declval<scalar_mul &>().set_coeff(
    std::declval<expression_holder<scalar_expression>>())));
static_assert(!noexcept(std::declval<tensor_mul &>().set_coeff(
    std::declval<expression_holder<tensor_expression>>())));
static_assert(!noexcept(std::declval<scalar_add &>().clear_terms()));
static_assert(!noexcept(std::declval<scalar_add &>().invalidate_hash()));
// Only constructors carry facts over from another node.
namespace nary_edit_boundary_test {
template <typename Node>
concept carries_facts_publicly =
    requires(Node &node) { node.carry_derived_facts(node); };
} // namespace nary_edit_boundary_test
static_assert(!nary_edit_boundary_test::carries_facts_publicly<scalar_add>);
static_assert(!nary_edit_boundary_test::carries_facts_publicly<tensor_mul>);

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
  EXPECT_TRUE(is_minor(C));
  C.assumption(Major{});
  EXPECT_TRUE(is_minor(C));
  EXPECT_TRUE(is_major(C));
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
  // refinements of used symbols are rejected too; unused ones take facts
  EXPECT_SEALED(x.assumption(integer{}));
  EXPECT_SEALED(A.assumption(orthogonal{}));
  EXPECT_SEALED(B.assumption(VolumetricTag{}));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  unrelated.assumption(integer{});
  EXPECT_TRUE(is_positive_definite(scaled));
  EXPECT_TRUE(is_symmetric(structural));
  EXPECT_TRUE(positivity::read(d).contains(positive{}));
  EXPECT_TRUE(positivity::read(product).contains(positive{}));
  EXPECT_TRUE(abs(x) == folded);
}

TEST(MonotoneAssumptions, ScalarWrapperUsesItsScalar) {
  auto [x] = make_scalar_variable("x");
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_FALSE(positivity::read(wrapped).contains(positive{}));
  EXPECT_SEALED(x.assumption(positive{}));
  EXPECT_FALSE(positivity::read(wrapped).contains(positive{}));
  EXPECT_FALSE(positivity::read(wrapped).contains(nonzero{}));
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

TEST(MonotoneAssumptions, EpochIsReadAndAdvancedThroughLibraryFunctions) {
  auto const before = detail::current_assumption_epoch();
  detail::advance_assumption_epoch();
  EXPECT_EQ(detail::current_assumption_epoch(), before + 1);
  auto [x] = make_scalar_variable("epoch_fn_x");
  x.assumption(positive{});
  EXPECT_GT(detail::current_assumption_epoch(), before + 1);
}

TEST(MonotoneAssumptions, ManyTermTensorSumKeepsItsJoinedSpace) {
  constexpr int n = 64;
  std::vector<expression_holder<tensor_expression>> terms;
  for (int i = 0; i < n; ++i) {
    auto t = make_expression<tensor>("sum_sym_" + std::to_string(i),
                                     std::size_t{3}, std::size_t{2});
    t.assumption(Symmetric{});
    terms.push_back(t);
  }
  auto sum = terms.front();
  for (int i = 1; i < n; ++i)
    sum = sum + terms[static_cast<std::size_t>(i)];
  ASSERT_TRUE(is_same<tensor_add>(sum));
  EXPECT_EQ(sum.get<tensor_add>().size(), static_cast<std::size_t>(n));
  EXPECT_TRUE(is_symmetric(sum));

  auto general =
      make_expression<tensor>("sum_general", std::size_t{3}, std::size_t{2});
  auto mixed = sum + general;
  EXPECT_FALSE(is_symmetric(mixed));
}

TEST(MonotoneAssumptions, CopyOfTreeKeepsFactsUntilMutated) {
  auto [x, y] = make_scalar_variable("copy_x", "copy_y");
  x.assumption(positive{});
  y.assumption(positive{});
  auto sum = x + y;
  ASSERT_TRUE(is_positive(sum));
  scalar_add copy(sum.get<scalar_add>());
  EXPECT_TRUE(copy.assumptions().contains(positive{}));
  copy.clear_terms();
  EXPECT_FALSE(copy.assumptions().contains(positive{}));

  tensor_add source(3, 2);
  source.tensor_algebra_assumptions().insert(positive_definite{});
  tensor_add tcopy(source);
  EXPECT_TRUE(tcopy.tensor_algebra_assumptions().contains(positive_definite{}));
  tcopy.clear_terms();
  EXPECT_FALSE(
      tcopy.tensor_algebra_assumptions().contains(positive_definite{}));
}

namespace monotone_assumption_test {
template <typename M> void assign(M &to, M const &from) { to = from; }
template <typename M> void move_assign(M &to, M &&from) {
  to = std::move(from);
}
} // namespace monotone_assumption_test

TEST(MonotoneAssumptions, SelfAssignmentKeepsSymbolFacts) {
  scalar x{"self_x"};
  x.assumptions().insert(positive{});
  auto &m = x.assumptions();
  EXPECT_NO_THROW(monotone_assumption_test::assign(m, m));
  EXPECT_NO_THROW(monotone_assumption_test::move_assign(m, std::move(m)));
  EXPECT_TRUE(m.contains(positive{}));
  tensor A{"self_A", 3, 2};
  A.tensor_algebra_assumptions().insert(positive_definite{});
  auto &t = A.tensor_algebra_assumptions();
  EXPECT_NO_THROW(monotone_assumption_test::assign(t, t));
  EXPECT_TRUE(t.contains(positive_definite{}));
}

TEST(MonotoneAssumptions, SwapOfManagersRequiresEqualFactSets) {
  scalar a{"swap_a"}, b{"swap_b"};
  a.assumptions().insert(positive{});
  b.assumptions().insert(positive{});
  EXPECT_NO_THROW(std::swap(a.assumptions(), b.assumptions()));
  EXPECT_TRUE(a.assumptions().contains(positive{}));
  EXPECT_TRUE(b.assumptions().contains(positive{}));
  b.assumptions().insert(integer{});
  EXPECT_THROW(std::swap(a.assumptions(), b.assumptions()),
               invalid_assumption_error);
  EXPECT_TRUE(b.assumptions().contains(integer{}));
  EXPECT_TRUE(b.assumptions().contains(positive{}));
}

TEST(MonotoneAssumptions, WrapperAssertionRejectsContradiction) {
  auto [x] = make_scalar_variable("wrapped_x");
  x.assumption(positive{});
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_THROW(wrapped.assumption(negative{}), invalid_assumption_error);
  EXPECT_TRUE(is_positive(x));
  // wrapping used x: a new fact is rejected, a held one is a no-op
  EXPECT_SEALED(wrapped.assumption(integer{}));
  EXPECT_FALSE(is_integer(x));
  EXPECT_NO_THROW(wrapped.assumption(positive{}));
}

TEST(MonotoneAssumptions, RawSetSpaceKeepsYoungAndPartialTraceFacts) {
  tensor_space young{Young{{{1, 2}, {3}}}, AnyTraceTag{}};
  auto Y = make_expression<tensor>("raw_young", std::size_t{3}, std::size_t{3});
  Y.data()->set_space(young);
  EXPECT_NO_THROW(Y.data()->set_space(young));
  EXPECT_THROW(Y.data()->set_space({Young{{{1}, {2, 3}}}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_THROW(Y.data()->set_space({Skew{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_EQ(Y.get().space()->perm, young.perm);

  tensor_space traced{General{}, PartialTraceTag{{{1, 2}}}};
  auto P = make_expression<tensor>("raw_trace", std::size_t{3}, std::size_t{3});
  P.data()->set_space(traced);
  EXPECT_NO_THROW(P.data()->set_space(traced));
  EXPECT_THROW(P.data()->set_space({General{}, PartialTraceTag{{{1, 3}}}}),
               invalid_assumption_error);
  EXPECT_THROW(P.data()->set_space({General{}, DeviatoricTag{}}),
               invalid_assumption_error);
  EXPECT_EQ(P.get().space()->trace, traced.trace);
}

TEST(MonotoneAssumptions, RationalAndIrrationalAreContradictory) {
  auto holder = make_expression<scalar>("rat_y");
  holder.data()->assumptions().insert(irrational{});
  EXPECT_THROW(holder.assumption(rational{}), invalid_assumption_error);
  EXPECT_THROW(holder.assumption(integer{}), invalid_assumption_error);
  EXPECT_THROW(holder.assumption(prime{}), invalid_assumption_error);
  EXPECT_FALSE(holder.data()->assumptions().contains(rational{}));
  auto [q] = make_scalar_variable("rat_q");
  q.assumption(rational{});
  EXPECT_TRUE(detail::contradicting_fact(q.data()->assumptions(),
                                         numeric_assumption{irrational{}}));
}

} // namespace numsim::tenscas

#endif // MONOTONE_ASSUMPTION_TEST_H
