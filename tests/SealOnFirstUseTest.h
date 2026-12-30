#ifndef SEAL_ON_FIRST_USE_TEST_H
#define SEAL_ON_FIRST_USE_TEST_H

#include "SealTestHelpers.h"
#include <functional>
#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <string>

namespace numsim::tenscas {
namespace {
using seal_scalar = expression_holder<scalar_expression>;
using seal_tensor = expression_holder<tensor_expression>;

// Builds an expression from a fresh symbol and reports whether that symbol
// still takes a new fact afterwards.
bool scalar_takes_fact_after(
    std::function<void(seal_scalar const &, seal_scalar const &)> build) {
  auto [s, other] = make_scalar_variable("s", "other");
  build(s, other);
  try {
    s.assumption(positive{});
  } catch (invalid_assumption_error const &) {
    return false;
  }
  return true;
}

bool tensor_takes_fact_after(
    std::function<void(seal_tensor const &, seal_tensor const &,
                       seal_scalar const &)>
        build) {
  auto [T, other] =
      make_tensor_variable(std::tuple{"T", 3, 2}, std::tuple{"other", 3, 2});
  auto [s] = make_scalar_variable("s");
  build(T, other, s);
  try {
    T.assumption(Symmetric{});
  } catch (invalid_assumption_error const &) {
    return false;
  }
  return true;
}
} // namespace

TEST(SealOnFirstUse, ScalarSymbolTakesFactsUntilItIsAnOperand) {
  // observing a symbol is not using it
  EXPECT_TRUE(scalar_takes_fact_after([](auto const &s, auto const &other) {
    [[maybe_unused]] auto h = s.get().hash_value();
    [[maybe_unused]] bool eq = s == other;
    [[maybe_unused]] bool pos = is_positive(s);
    [[maybe_unused]] auto text = to_string(s);
  }));
  // every kind of node that stores the symbol uses it
  EXPECT_FALSE(scalar_takes_fact_after(
      [](auto const &s, auto const &) { [[maybe_unused]] auto e = abs(s); }));
  EXPECT_FALSE(scalar_takes_fact_after(
      [](auto const &s, auto const &) { [[maybe_unused]] auto e = -s; }));
  EXPECT_FALSE(scalar_takes_fact_after([](auto const &s, auto const &other) {
    [[maybe_unused]] auto e = pow(s, other);
  }));
  EXPECT_FALSE(scalar_takes_fact_after([](auto const &s, auto const &other) {
    [[maybe_unused]] auto e = (s + other);
  }));
  EXPECT_FALSE(scalar_takes_fact_after([](auto const &s, auto const &other) {
    [[maybe_unused]] auto e = (s * other);
  }));
  EXPECT_FALSE(scalar_takes_fact_after([](auto const &s, auto const &other) {
    [[maybe_unused]] auto e = if_then_else(other, s, other * other);
  }));
  // a fold that returns the symbol itself stores nothing
  EXPECT_TRUE(scalar_takes_fact_after(
      [](auto const &s, auto const &) { [[maybe_unused]] auto e = s + 0; }));
  // the expression need not outlive the statement
  EXPECT_FALSE(scalar_takes_fact_after(
      [](auto const &s, auto const &) { [[maybe_unused]] auto e = sin(s); }));
}

TEST(SealOnFirstUse, TensorSymbolTakesFactsUntilItIsAnOperand) {
  EXPECT_TRUE(tensor_takes_fact_after(
      [](auto const &T, auto const &other, auto const &) {
        [[maybe_unused]] bool eq = T == other;
        [[maybe_unused]] bool sym = is_symmetric(T);
      }));
  EXPECT_FALSE(
      tensor_takes_fact_after([](auto const &T, auto const &, auto const &) {
        [[maybe_unused]] auto e = trans(T);
      }));
  EXPECT_FALSE(tensor_takes_fact_after(
      [](auto const &T, auto const &other, auto const &) {
        [[maybe_unused]] auto e = (T + other);
      }));
  EXPECT_FALSE(tensor_takes_fact_after(
      [](auto const &T, auto const &other, auto const &) {
        [[maybe_unused]] auto e = (T * other);
      }));
  EXPECT_FALSE(
      tensor_takes_fact_after([](auto const &T, auto const &, auto const &s) {
        [[maybe_unused]] auto e = (s * T);
      }));
  EXPECT_FALSE(tensor_takes_fact_after(
      [](auto const &T, auto const &other, auto const &s) {
        [[maybe_unused]] auto e = if_then_else(s, T, other);
      }));
  // a tensor-to-scalar node uses its tensor too
  EXPECT_FALSE(
      tensor_takes_fact_after([](auto const &T, auto const &, auto const &) {
        [[maybe_unused]] auto e = trace(T);
      }));
}

TEST(SealOnFirstUse, UsedTensorRejectsSpaceAndAlgebraFacts) {
  auto [A, B] = make_tensor_variable(std::tuple{"A", 3, 2},
                                     std::tuple{"B", 3, 2}, Symmetric{});
  // trans(A) folds to A and stores nothing; A * B stores A
  auto transposed = trans(A);
  [[maybe_unused]] auto product = A * B;
  auto const before = detail::current_assumption_epoch();
  // facts A already has stay accepted
  EXPECT_NO_THROW(A.assumption(Symmetric{}));
  // refinements and new algebra facts throw, the epoch stays
  EXPECT_SEALED(A.assumption(VolumetricTag{}));
  EXPECT_SEALED(A.assumption(orthogonal{}));
  EXPECT_SEALED(A.assumption(positive_definite{}));
  EXPECT_SEALED(A.data()->set_space({Symmetric{}, DeviatoricTag{}}));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_FALSE(is_volumetric(A));
  EXPECT_FALSE(is_orthogonal(A));
  EXPECT_FALSE(is_positive_definite(A));
  EXPECT_TRUE(transposed == A);
}

TEST(SealOnFirstUse, UsedScalarRejectsRefinementsButKeepsHeldFacts) {
  auto [x] = make_scalar_variable("x", positive{});
  // abs(x) folds to x and stores nothing; x + 1 stores x
  auto folded = abs(x);
  [[maybe_unused]] auto shifted = x + 1;
  auto const before = detail::current_assumption_epoch();
  EXPECT_NO_THROW(x.assumption(positive{}));
  EXPECT_NO_THROW(x.assumption(nonnegative{}, nonzero{}, real_tag{}));
  EXPECT_SEALED(x.assumption(integer{}));
  EXPECT_SEALED(x.data()->assumptions().insert(integer{}));
  auto facts = x.get().assumptions();
  facts.insert(integer{});
  EXPECT_SEALED(x.data()->assumptions() = facts);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_FALSE(is_integer(x));
  EXPECT_TRUE(folded == x);
}

TEST(SealOnFirstUse, T2sWrapperUsesItsScalar) {
  auto [x, y] = make_scalar_variable("x", "y");
  y.assumption(positive{});
  auto wx = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  auto wy = make_expression<tensor_to_scalar_scalar_wrapper>(y);
  // through the scalar and through the wrapper alike
  EXPECT_SEALED(x.assumption(positive{}));
  EXPECT_SEALED(wx.assumption(positive{}));
  EXPECT_NO_THROW(wy.assumption(positive{}));
  EXPECT_SEALED(wy.assumption(integer{}));
  EXPECT_FALSE(is_positive(x));
  EXPECT_FALSE(is_integer(y));
  EXPECT_FALSE(positivity::read(wx).contains(positive{}));
  EXPECT_TRUE(positivity::read(wy).contains(positive{}));
}

TEST(SealOnFirstUse, MessageNamesTheRemedy) {
  auto [x] = make_scalar_variable("x");
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  [[maybe_unused]] auto e = x * trans(A);
  std::string const expected =
      "symbol already used in an expression; assert facts before building "
      "with it, or use a new symbol";
  auto message = [](auto &&assert_fact) -> std::string {
    try {
      assert_fact();
    } catch (invalid_assumption_error const &error) {
      return error.what();
    }
    return "no throw";
  };
  EXPECT_EQ(message([&] { x.assumption(positive{}); }), expected);
  EXPECT_EQ(message([&] { A.assumption(Symmetric{}); }), expected);
  EXPECT_EQ(message([&] { A.assumption(orthogonal{}); }), expected);
}

TEST(SealOnFirstUse, DeepCopyStartsUnused) {
  auto [x, y] = make_scalar_variable("x", "y", positive{});
  [[maybe_unused]] auto e = sin(x) + y;
  EXPECT_SEALED(x.assumption(integer{}));
  // a copied symbol is a new symbol with the same facts
  auto cx = deep_copy(x);
  EXPECT_TRUE(cx == x);
  EXPECT_TRUE(is_positive(cx));
  EXPECT_NO_THROW(cx.assumption(integer{}));
  EXPECT_TRUE(is_integer(cx));
  EXPECT_FALSE(is_integer(x));
  // the symbols of a copied tree are operands of the copy
  auto ce = deep_copy(sin(x));
  auto inner = operands(ce).at(0);
  EXPECT_TRUE(inner == x);
  EXPECT_FALSE(inner.data() == x.data());
  EXPECT_SEALED(inner.assumption(integer{}));
}

TEST(SealOnFirstUse, FactoriesTakeFacts) {
  auto [x, y] = make_scalar_variable("x", "y", positive{}, integer{});
  EXPECT_TRUE(is_positive(x) && is_integer(x));
  EXPECT_TRUE(is_positive(y) && is_integer(y));
  EXPECT_EQ(abs(x), x);
  auto [A, B] = make_tensor_variable(std::tuple{"A", 3, 2},
                                     std::tuple{"B", 3, 2}, Symmetric{});
  EXPECT_TRUE(is_symmetric(A) && is_symmetric(B));
  EXPECT_EQ(trans(A), A);
  EXPECT_TRUE(is_same<tensor_zero>(skew(B)));
  auto [C] = make_tensor_variable(std::tuple{"C", 3, 2}, positive_definite{});
  EXPECT_TRUE(is_positive_definite(C) && is_symmetric(C));
  // without facts the factories are unchanged
  auto [p] = make_scalar_variable("p");
  auto [P] = make_tensor_variable(std::tuple{"P", 3, 4});
  EXPECT_TRUE(p.get().assumptions().data().empty());
  EXPECT_FALSE(P.get().space().has_value());
  EXPECT_EQ(P.get().rank(), 4u);
  // contradicting facts are rejected as with assumption()
  EXPECT_THROW(make_scalar_variable("n", positive{}, negative{}),
               invalid_assumption_error);
  EXPECT_THROW(make_tensor_variable(std::tuple{"S", 3, 2}, Symmetric{}, Skew{}),
               invalid_assumption_error);
}

// The case the seal exists for: two equal trees that disagree on a fact.
TEST(SealOnFirstUse, EqualTreesCannotDisagreeOnFacts) {
  auto [x] = make_scalar_variable("x", real_tag{});
  auto root = sqrt(x);
  EXPECT_SEALED(x.assumption(negative{}));
  auto fresh = sqrt(x);
  ASSERT_TRUE(root == fresh);
  EXPECT_EQ(is_real(root), is_real(fresh));
  EXPECT_EQ(is_nonnegative(root), is_nonnegative(fresh));
  // declared up front, the fact is in every tree built from x
  auto [n] = make_scalar_variable("n", real_tag{}, negative{});
  EXPECT_FALSE(is_real(sqrt(n)));
}

// Late annotation can no longer leave a stale shape behind.
TEST(SealOnFirstUse, NoStaleShapeAfterAFact) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto before = trans(A);
  EXPECT_SEALED(A.assumption(Symmetric{}));
  EXPECT_TRUE(trans(A) == before);
  auto [z] = make_scalar_variable("z");
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  auto scaled = abs(z) * B;
  EXPECT_SEALED(z.assumption(positive{}));
  EXPECT_TRUE(abs(z) * B == scaled);
}

// A fact implied by the facts a used symbol holds stays a no-op.
TEST(SealOnFirstUse, ImpliedFactIsANoOpAfterUse) {
  auto [R, Q] =
      make_tensor_variable(std::tuple{"R", 3, 2}, std::tuple{"Q", 3, 2});
  assume_proper_rotation(R);
  assume_improper_rotation(Q);
  [[maybe_unused]] auto used = trace(R) + trace(Q);
  auto const before = detail::current_assumption_epoch();
  EXPECT_NO_THROW(R.assumption(orthogonal{}));
  EXPECT_NO_THROW(Q.assumption(orthogonal{}));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_TRUE(is_orthogonal(R) && is_proper_rotation(R));
  EXPECT_SEALED(R.assumption(positive_definite{}));

  auto [x] = make_scalar_variable("x", prime{});
  auto [P] = make_tensor_variable(std::tuple{"P", 3, 2}, positive_definite{});
  [[maybe_unused]] auto product = x * P;
  auto const after_use = detail::current_assumption_epoch();
  EXPECT_NO_THROW(
      x.assumption(positive{}, integer{}, rational{}, nonnegative{}));
  EXPECT_NO_THROW(P.assumption(positive_semidefinite{}, Symmetric{}));
  EXPECT_EQ(detail::current_assumption_epoch(), after_use);
}

// trans(trans(Y)) folds back to the used symbol Y and writes the derived
// orthogonal fact on it; a rotation of either chirality already holds it.
// No skew matrix has det -1, so the improper chirality runs on a general Y.
TEST(SealOnFirstUse, DerivedOrthogonalOnUsedRotationIsANoOp) {
  auto check = [](seal_tensor Y, seal_tensor const &once) {
    EXPECT_TRUE(is_orthogonal(once));
    auto const before = detail::current_assumption_epoch();
    auto twice = seal_tensor{};
    EXPECT_NO_THROW(twice = trans(once));
    EXPECT_TRUE(twice == Y);
    EXPECT_TRUE(is_orthogonal(twice));
    EXPECT_EQ(detail::current_assumption_epoch(), before);
    EXPECT_NO_THROW(Y.assumption(orthogonal{}));
  };
  auto [Y] = make_tensor_variable(std::tuple{"Y", 2, 2}, Skew{});
  assume_proper_rotation(Y);
  auto once = trans(Y);
  EXPECT_TRUE(once == -Y);
  check(Y, once);

  auto [Q] = make_tensor_variable(std::tuple{"Q", 2, 2});
  assume_improper_rotation(Q);
  check(Q, trans(Q));
}

} // namespace numsim::tenscas

#endif // SEAL_ON_FIRST_USE_TEST_H
