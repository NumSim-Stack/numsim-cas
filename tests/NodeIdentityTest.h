#ifndef NODEIDENTITYTEST_H
#define NODEIDENTITYTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/tensor/tensor_definitions.h"
#include "numsim_cas/tensor_to_scalar/tensor_to_scalar_divided_difference.h"
#include "gtest/gtest.h"

#include <string>
#include <vector>

namespace numsim::cas {

namespace node_identity_detail {

// Reaches the cached hash, to give a node the hash of another one: only
// the nodes' fields can then tell them apart.
struct hash_access : expression {
  static void force(expression const &e, hash_t value) {
    const_cast<expression &>(e).*(&hash_access::m_hash_value) = value;
  }
};

template <typename Holder>
void expect_distinct_under_collision(Holder const &a, Holder const &b) {
  ASSERT_NE(a.get().hash_value(), 0u);
  hash_access::force(b.get(), a.get().hash_value());
  ASSERT_EQ(a.get().hash_value(), b.get().hash_value());
  EXPECT_FALSE(a == b);
  EXPECT_FALSE(b == a);
  EXPECT_NE(a < b, b < a);
}

} // namespace node_identity_detail

// Two nodes of one type with equal operands and different fields stay
// unequal, and ordered, when their hashes collide.
TEST(NodeIdentity, IsotropicFunctionKindSurvivesHashCollision) {
  auto A = make_expression<tensor>("A", 3, 2);
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor_isotropic_function>(A, isotropic_kind::exp),
      make_expression<tensor_isotropic_function>(A, isotropic_kind::log));
}

TEST(NodeIdentity, EigenIndexSurvivesHashCollision) {
  auto A = make_expression<tensor>("A", 3, 2);
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor_to_scalar_eigenvalue>(A, 0),
      make_expression<tensor_to_scalar_eigenvalue>(A, 1));
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor_eigenprojection>(A, 0),
      make_expression<tensor_eigenprojection>(A, 2));
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor_eigenvector>(A, 1),
      make_expression<tensor_eigenvector>(A, 2));
}

TEST(NodeIdentity, DividedDifferenceFieldsSurviveHashCollision) {
  auto A = make_expression<tensor>("A", 3, 2);
  auto const dd = [&A](isotropic_kind kind, std::vector<std::size_t> idx) {
    return make_expression<tensor_to_scalar_divided_difference>(A, kind,
                                                                std::move(idx));
  };
  node_identity_detail::expect_distinct_under_collision(
      dd(isotropic_kind::log, {0, 1}), dd(isotropic_kind::exp, {0, 1}));
  node_identity_detail::expect_distinct_under_collision(
      dd(isotropic_kind::log, {0, 1}), dd(isotropic_kind::log, {0, 2}));
}

TEST(NodeIdentity, ProductIndicesSurviveHashCollision) {
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  node_identity_detail::expect_distinct_under_collision(
      make_expression<inner_product_wrapper>(A, sequence{2}, B, sequence{1}),
      make_expression<inner_product_wrapper>(A, sequence{1}, B, sequence{1}));
  node_identity_detail::expect_distinct_under_collision(
      make_expression<outer_product_wrapper>(A, sequence{1, 2}, B,
                                             sequence{3, 4}),
      make_expression<outer_product_wrapper>(A, sequence{1, 3}, B,
                                             sequence{2, 4}));
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor_inner_product_to_scalar>(A, sequence{1, 2}, B,
                                                      sequence{1, 2}),
      make_expression<tensor_inner_product_to_scalar>(A, sequence{1, 2}, B,
                                                      sequence{2, 1}));
  node_identity_detail::expect_distinct_under_collision(
      make_expression<permute_indices_wrapper>(A, sequence{2, 1}),
      make_expression<permute_indices_wrapper>(A, sequence{1, 2}));
}

TEST(NodeIdentity, NamedExpressionNameSurvivesHashCollision) {
  auto x = make_expression<scalar>("x");
  node_identity_detail::expect_distinct_under_collision(
      make_expression<scalar_named_expression>("f", x),
      make_expression<scalar_named_expression>("g", x));
}

// The name is part of the hash too, not only of ==.
TEST(NodeIdentity, NamedExpressionsOfOneValueAreDistinct) {
  auto x = make_expression<scalar>("x");
  auto f = make_expression<scalar_named_expression>("f", x);
  auto g = make_expression<scalar_named_expression>("g", x);
  EXPECT_NE(f, g);
  EXPECT_NE(f.get().hash_value(), g.get().hash_value());
}

TEST(NodeIdentity, TensorShapeSurvivesHashCollision) {
  node_identity_detail::expect_distinct_under_collision(
      make_expression<tensor>("A", 3, 2), make_expression<tensor>("A", 2, 2));
}

// Nodes of two domains with one hash and one node id are ordered by a fixed
// domain number, scalar before tensor, not by the run's type_info order.
TEST(NodeIdentity, CrossDomainTieIsOrderedByDomain) {
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  expression const &s = x.get();
  expression const &t = A.get();
  ASSERT_EQ(s.id(), t.id());
  node_identity_detail::hash_access::force(t, s.hash_value());
  EXPECT_FALSE(s == t);
  EXPECT_TRUE(s < t);
  EXPECT_FALSE(t < s);
}

} // namespace numsim::cas

#endif // NODEIDENTITYTEST_H
