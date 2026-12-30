#ifndef TENSOR_DEFINITIONS_H
#define TENSOR_DEFINITIONS_H

#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/levi_civita_tensor.h>
#include <numsim_tenscas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_tenscas/tensor/operators/tensor/tensor_add.h>
#include <numsim_tenscas/tensor/operators/tensor/tensor_mul.h>
#include <numsim_tenscas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_tenscas/tensor/projection_tensor.h>
#include <numsim_tenscas/tensor/tensor.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_scalar.h>
#include <numsim_tenscas/tensor/tensor_if_then_else_t2s.h>
#include <numsim_tenscas/tensor/tensor_negative.h>
#include <numsim_tenscas/tensor/tensor_zero.h>
#include <numsim_tenscas/tensor/wrappers/inner_product_wrapper.h>
#include <numsim_tenscas/tensor/wrappers/outer_product_wrapper.h>
#include <numsim_tenscas/tensor/wrappers/permute_indices_wrapper.h>
#include <numsim_tenscas/tensor/wrappers/simple_outer_product.h>
#include <numsim_tenscas/tensor/wrappers/tensor_cof.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenprojection.h>
#include <numsim_tenscas/tensor/wrappers/tensor_eigenvector.h>
#include <numsim_tenscas/tensor/wrappers/tensor_inv.h>
#include <numsim_tenscas/tensor/wrappers/tensor_isotropic_function.h>
#include <numsim_tenscas/tensor/wrappers/tensor_pow.h>
#include <numsim_tenscas/tensor/wrappers/tensor_spectral_guard.h>

#endif // TENSOR_DEFINITIONS_H
