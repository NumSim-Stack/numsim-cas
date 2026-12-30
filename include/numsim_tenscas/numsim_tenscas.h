#ifndef NUMSIM_TENSCAS_H
#define NUMSIM_TENSCAS_H

// spectral decomposition facade (bridges tensor / tensor_to_scalar)
#include <numsim_tenscas/eigen_decomposition.h>

// result of solve, shared by the scalar and the tensor solver
#include <numsim_tenscas/solve_result.h>
#include <numsim_tenscas/version.h>

// scalar expression
#include <numsim_tenscas/scalar/scalar.h>
#include <numsim_tenscas/scalar/scalar_abs.h>
#include <numsim_tenscas/scalar/scalar_acos.h>
#include <numsim_tenscas/scalar/scalar_acosh.h>
#include <numsim_tenscas/scalar/scalar_add.h>
#include <numsim_tenscas/scalar/scalar_asin.h>
#include <numsim_tenscas/scalar/scalar_asinh.h>
#include <numsim_tenscas/scalar/scalar_atan.h>
#include <numsim_tenscas/scalar/scalar_atanh.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/scalar/scalar_cos.h>
#include <numsim_tenscas/scalar/scalar_cosh.h>
#include <numsim_tenscas/scalar/scalar_exp.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/scalar/scalar_functions.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_hypot1.h>
#include <numsim_tenscas/scalar/scalar_log.h>
#include <numsim_tenscas/scalar/scalar_mul.h>
#include <numsim_tenscas/scalar/scalar_named_expression.h>
#include <numsim_tenscas/scalar/scalar_negative.h>
#include <numsim_tenscas/scalar/scalar_one.h>
#include <numsim_tenscas/scalar/scalar_power.h>
#include <numsim_tenscas/scalar/scalar_sign.h>
#include <numsim_tenscas/scalar/scalar_sin.h>
#include <numsim_tenscas/scalar/scalar_sinh.h>
#include <numsim_tenscas/scalar/scalar_sqrt.h>
#include <numsim_tenscas/scalar/scalar_tan.h>
#include <numsim_tenscas/scalar/scalar_tanh.h>
#include <numsim_tenscas/scalar/scalar_visitor_typedef.h>
#include <numsim_tenscas/scalar/scalar_zero.h>

#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_program.h>
#include <numsim_tenscas/scalar/scalar_solve.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/visitors/scalar_differentiation.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/scalar/visitors/scalar_printer.h>

#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>

// substitute(expr, old, new) — the CPO plus the per-domain tag_invoke
// overloads it dispatches to.
#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>
#include <numsim_tenscas/tensor/visitors/tensor_substitution.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

// limits
#include <numsim_tenscas/core/limit_algebra.h>
#include <numsim_tenscas/core/limit_memo.h>
#include <numsim_tenscas/core/limit_result.h>
#include <numsim_tenscas/core/limit_sign.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

// contains_expression / depends_on_tensor
#include <numsim_tenscas/core/contains_expression.h>

// opt-in rewrite passes
#include <numsim_tenscas/scalar/simplifier/scalar_function_simplifier.h>

#include <numsim_tenscas/scalar/scalar_latex_io.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/levi_civita_tensor.h>
#include <numsim_tenscas/tensor/tensor_latex_io.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_latex_io.h>

// tensor expression
#include <numsim_tenscas/tensor/tensor.h>
#include <numsim_tenscas/tensor/tensor_negative.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_zero.h>

#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_io.h>
#include <numsim_tenscas/tensor/tensor_isotropic_functions.h>
#include <numsim_tenscas/tensor/tensor_solve.h>

// tensor based scalar expression
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_io.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#endif // NUMSIM_TENSCAS_H
