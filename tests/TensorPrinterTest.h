#ifndef TENSORPRINTERTEST_H
#define TENSORPRINTERTEST_H

#include <gtest/gtest.h>
#include <sstream>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_printer.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

namespace numsim::tenscas {

// ---------------------------------------------------------------------------
// Audit #77 (2026-05-17): tensor_printer overload coverage verified.
// All 16 node types in NUMSIM_TENSCAS_TENSOR_NODE_LIST have explicit operator()
// overrides in tensor_printer. Fallback uses static_assert(sizeof(T) == 0,
// ...) so a new node type without an override is a compile error.
// These tests pin the print output for each node type, locking in the
// contract against silent print-path regressions.
// ---------------------------------------------------------------------------

namespace {
auto print(expression_holder<tensor_expression> const &expr) {
  std::stringstream ss;
  tensor_printer<std::stringstream> p(ss);
  p.apply(expr);
  return ss.str();
}
} // namespace

TEST(TensorPrinterAudit, Tensor) {
  auto A = make_expression<tensor>("A", 3, 2);
  EXPECT_EQ(print(A), "A");
}

TEST(TensorPrinterAudit, TensorZero) {
  auto Z = make_expression<tensor_zero>(3, 2);
  auto s = print(Z);
  EXPECT_EQ(s, "zero_tensor(3,2)");
}

TEST(TensorPrinterAudit, IdentityTensor) {
  // Lock in the rank-dependent print form introduced by #188:
  //   - rank-2 identity_tensor prints as "I" (Kronecker-delta form;
  //     preserved from the former kronecker_delta node so existing
  //     user-facing output is unchanged).
  //   - rank >= 4 identity_tensor prints as "I{rank}" so the minor-
  //     identity form is distinguishable from outer-product
  //     identities in printed output.
  auto I2 = make_expression<identity_tensor>(3, std::size_t{2});
  EXPECT_EQ(print(I2), "I");

  auto I4 = make_expression<identity_tensor>(3, std::size_t{4});
  EXPECT_EQ(print(I4), "I{4}");
}

TEST(TensorPrinterAudit, TensorProjector) {
  auto P = P_sym(3);
  auto s = print(P);
  EXPECT_FALSE(s.empty()) << "tensor_projector print produced empty output";
}

TEST(TensorPrinterAudit, TensorAdd) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto s = print(A + B);
  EXPECT_NE(s.find("+"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, TensorMul) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto s = print(A * B);
  EXPECT_NE(s.find("*"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, TensorPow) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto s = print(pow(A, 2));
  EXPECT_TRUE(s.find("^") != std::string::npos ||
              s.find("pow") != std::string::npos)
      << "got: " << s;
}

TEST(TensorPrinterAudit, TensorNegative) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto s = print(-A);
  EXPECT_NE(s.find("-"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, TensorScalarMul) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto two = make_scalar_constant(2);
  auto s = print(two * A);
  EXPECT_NE(s.find("*"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, TensorInv) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{4}, std::size_t{2}});
  auto s = print(inv(A));
  EXPECT_NE(s.find("inv"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, PermuteIndices) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto s = print(trans(A));
  // trans(A) prints as permute_indices-shaped output
  EXPECT_FALSE(s.empty())
      << "trans/permute_indices print produced empty output";
}

TEST(TensorPrinterAudit, InnerProduct) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto s = print(inner_product(A, sequence{2}, B, sequence{1}));
  EXPECT_FALSE(s.empty()) << "inner_product print produced empty output";
}

TEST(TensorPrinterAudit, OuterProduct) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto s = print(otimes(A, B));
  EXPECT_FALSE(s.empty()) << "outer_product print produced empty output";
}

TEST(TensorPrinterAudit, SimpleOuterProduct) {
  // simple_outer_product is the "outer(...)" form used internally.
  auto u = make_expression<tensor>("u", 3, 1);
  auto v = make_expression<tensor>("v", 3, 1);
  auto sop =
      make_expression<simple_outer_product>(std::size_t{3}, std::size_t{2});
  sop.template get<simple_outer_product>().push_back(u);
  sop.template get<simple_outer_product>().push_back(v);
  auto s = print(sop);
  EXPECT_NE(s.find("outer"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinterAudit, TensorToScalarWithTensorMul) {
  // tensor_to_scalar_with_tensor_mul is constructed internally by t2s
  // differentiation. d(log(det(A)))/dA produces an expression whose root is
  // a tensor_to_scalar_with_tensor_mul (1/det(A) scaling the cofactor). Assert
  // the node type first so a future change to the differentiation result shape
  // doesn't silently let this test pass vacuously without exercising the
  // printer's overload for this node.
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto expr = diff(log(det(A)), A);
  ASSERT_TRUE(is_same<tensor_to_scalar_with_tensor_mul>(expr))
      << "Expected d(log(det(A)))/dA to be a tensor_to_scalar_with_tensor_mul, "
         "got: "
      << to_string(expr);
  auto s = print(expr);
  // Node prints as "<t2s_scalar>*<tensor>" — must contain '*'.
  EXPECT_NE(s.find("*"), std::string::npos) << "got: " << s;
}

TEST(TensorPrinter, NegativeExponentPrintsAsWrittenInsideProducts) {
  auto C = make_expression<tensor>("C", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(print(B * pow(C, -1)), "B*pow(C,-1)");
  EXPECT_EQ(print(2 * pow(C, -1)), "2*pow(C,-1)");
  EXPECT_EQ(print((1 + x) * pow(C, -1)), "(1+x)*pow(C,-1)");
  EXPECT_EQ(print(B * pow(C, -3)), "B*pow(C,-3)");
}

TEST(TensorPrinter, PowExponentIsPrintedWithoutOuterPrecedence) {
  auto C = make_expression<tensor>("C", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(print(B * pow(C, -x)), "B*pow(C,-x)");
  EXPECT_EQ(print(B * pow(C, x + 1)), "B*pow(C,1+x)");
  EXPECT_EQ(print(B * pow(C, -2 * x)), "B*pow(C,-2*x)");
}

TEST(TensorPrinter, FunctionArgumentsAreNotParenthesisedByTheParent) {
  auto C = make_expression<tensor>("C", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ(print(C * trans(B + C)), "C*(trans(B)+trans(C))");
  EXPECT_EQ(print(2 * trans(B + C)), "2*trans(B)+2*trans(C)");
  EXPECT_EQ(print(C * inv(B + C)), "C*inv(B+C)");
  EXPECT_EQ(print(2 * inv(B + C)), "2*inv(B+C)");
  EXPECT_EQ(print(C * permute_indices(B + C, sequence{1, 2})),
            "C*permute_indices(B+C, {1, 2})");
}

TEST(TensorPrinter, TensorToScalarSumFactorIsBracketed) {
  auto C = make_expression<tensor>("C", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto I = make_expression<identity_tensor>(3, std::size_t{2});
  auto x = make_expression<scalar>("x");
  auto lambda = make_expression<scalar>("lambda");
  EXPECT_EQ(print(diff(lambda / 2 * pow(trace((C - I) / 2), 2), C)),
            "-(1/4)*lambda*(3-tr(C))*I");
  EXPECT_EQ(print((x + trace(A)) * (A + B)), "(x+tr(A))*(A+B)");
  EXPECT_EQ(print((trace(A) - 3) * (A * B)), "-(3-tr(A))*A*B");
  EXPECT_EQ(print(-(trace(A) + det(A)) * A), "-(tr(A)+det(A))*A");
  // a product or a negation needs no brackets
  EXPECT_EQ(print(trace(A) * det(A) * A), "tr(A)*det(A)*A");
  EXPECT_EQ(print(-trace(A) * A), "-tr(A)*A");
}

TEST(TensorPrinter, ConstHolderCanBePrinted) {
  auto const A = make_expression<tensor>("A", 3, 2);
  EXPECT_EQ(to_string(A), "A");
}

} // namespace numsim::tenscas

#endif // TENSORPRINTERTEST_H
