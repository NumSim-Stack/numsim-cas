#ifndef NUMSIM_TENSCAS_TENSOR_DATA_ISOTROPIC_H
#define NUMSIM_TENSCAS_TENSOR_DATA_ISOTROPIC_H

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "spectral_decomposition_cache.h"
#include "tensor_data.h"
#include <numsim_tenscas/core/piecewise_kernel.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/numsim_tenscas_type_traits.h>
#include <numsim_tenscas/tensor/isotropic_kind.h>

namespace numsim::tenscas {

namespace iso_detail {

// Keep the symbolic enum independent of the numerical library's API. Dispatch
// to the established scalar functors rather than duplicating their derivatives.
template <typename Function>
decltype(auto) with_numerical_function(isotropic_kind kind, Function &&apply) {
  try {
    switch (kind) {
    case isotropic_kind::log:
      return std::forward<Function>(apply)(tmech::isotropic_log{});
    case isotropic_kind::exp:
      return std::forward<Function>(apply)(tmech::isotropic_exp{});
    case isotropic_kind::sqrt:
      return std::forward<Function>(apply)(tmech::isotropic_sqrt{});
    }
  } catch (std::invalid_argument const &error) {
    throw evaluation_error(error.what());
  }
  throw evaluation_error("unknown isotropic function");
}

// The function of the function table that `kind` applies.
template <typename Apply>
decltype(auto) with_table_function(isotropic_kind kind, Apply &&apply) {
  switch (kind) {
  case isotropic_kind::log:
    return std::forward<Apply>(apply)(detail::fn_log{});
  case isotropic_kind::exp:
    return std::forward<Apply>(apply)(detail::fn_exp{});
  case isotropic_kind::sqrt:
    return std::forward<Apply>(apply)(detail::fn_sqrt{});
  }
  throw evaluation_error("unknown isotropic function");
}

template <typename V>
V apply_fderiv(isotropic_kind kind, V x, std::size_t order) {
  return with_numerical_function(kind, [&](auto function) {
    return tmech::isotropic_scalar_derivative(function, x, order);
  });
}

template <typename V>
V confluent_dd(isotropic_kind kind, std::vector<V> points) {
  if (points.empty())
    throw evaluation_error("a divided difference needs at least one point");
  return with_numerical_function(kind, [&](auto function) {
    return tmech::confluent_divided_difference(function, std::move(points));
  });
}

} // namespace iso_detail

// f(A) = Σ_i f(λ_i) E_i for a symmetric rank-2 tensor (#227). Basis-invariant,
// so robust at coincident eigenvalues. evaluate(dim, rank) returns false where
// an eigenvalue is outside the domain of f; at a pole the kernel's policy
// decides f(λ).
template <typename ValueType>
class tensor_data_isotropic_value_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_isotropic_value_wrapper<ValueType>, ValueType> {
public:
  tensor_data_isotropic_value_wrapper(tensor_data_base<ValueType> &result,
                                      tensor_data_base<ValueType> const &input,
                                      isotropic_kind kind,
                                      piecewise_kernel<ValueType> const &kernel)
      : m_result(result), m_input(input), m_kind(kind), m_kernel(kernel) {}

  template <std::size_t Dim, std::size_t Rank> bool evaluate_imp() {
    if constexpr (Rank == 2 && (Dim == 2 || Dim == 3)) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto const &in = static_cast<const Tensor &>(m_input).data();
      auto const &d = spectral::cached_decompose<ValueType, Dim>(in);
      tmech::tensor<ValueType, Dim, 2> out;
      for (std::size_t i = 0; i < Dim; ++i) {
        const ValueType lambda = d.eigenvalues[i];
        const auto value =
            iso_detail::with_table_function(m_kind, [&]<typename Fn>(Fn) {
              return m_kernel.template apply_inside_domain<Fn>(lambda);
            });
        if (!value)
          return false;
        out += *value * tmech::otimes(d.eigenvectors[i], d.eigenvectors[i]);
      }
      static_cast<Tensor &>(m_result).data() = out;
      return true;
    } else {
      throw evaluation_error(
          "tensor_data_isotropic_value_wrapper: requires rank-2 dim 2/3");
    }
  }

  bool mismatch([[maybe_unused]] std::size_t dim,
                [[maybe_unused]] std::size_t rank) {
    throw evaluation_error("tensor_data_isotropic_value_wrapper: bad dim/rank");
  }

private:
  using kernel_t = piecewise_kernel<ValueType>;

  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
  isotropic_kind m_kind;
  kernel_t const &m_kernel;
};

// [f; λ_{i0}, ..., λ_{ik}] — the confluent divided difference of f over a
// multiset of eigenvalues of a symmetric rank-2 tensor (#326). Scalar-valued.
// The building block of the symbolic spectral tangent: it evaluates safely at
// coincident eigenvalues and differentiates to a higher divided difference,
// so the isotropic tensor function is differentiable to any order. The kernel
// checks the points as it checks f: the policy decides outside dom f and at
// a pole.
template <typename ValueType>
class tensor_data_divided_difference_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_divided_difference_wrapper<ValueType>, ValueType> {
public:
  tensor_data_divided_difference_wrapper(
      tensor_data_base<ValueType> const &input, isotropic_kind kind,
      std::vector<std::size_t> const &indices,
      piecewise_kernel<ValueType> const &kernel)
      : m_input(input), m_kind(kind), m_indices(indices), m_kernel(kernel) {}

  template <std::size_t Dim, std::size_t Rank> ValueType evaluate_imp() {
    if constexpr (Rank == 2 && (Dim == 2 || Dim == 3)) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto const &in = static_cast<const Tensor &>(m_input).data();
      auto const &lam =
          spectral::cached_decompose<ValueType, Dim>(in).eigenvalues;
      std::vector<ValueType> points;
      points.reserve(m_indices.size());
      for (std::size_t idx : m_indices) {
        if (idx >= Dim)
          throw evaluation_error(
              "tensor_data_divided_difference_wrapper: index out of range");
        points.push_back(lam[idx]);
      }
      return iso_detail::with_table_function(m_kind, [&]<typename Fn>(Fn) {
        return m_kernel.template checked_divided_difference<Fn>(
            points, [&] { return iso_detail::confluent_dd(m_kind, points); });
      });
    } else {
      throw evaluation_error(
          "tensor_data_divided_difference_wrapper: requires rank-2 dim 2/3");
    }
  }

  ValueType mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0 || rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_divided_difference_wrapper: bad dim/rank");
    return ValueType{};
  }

private:
  tensor_data_base<ValueType> const &m_input;
  isotropic_kind m_kind;
  std::vector<std::size_t> m_indices;
  piecewise_kernel<ValueType> const &m_kernel;
};

// The policy's value of every entry of a spectral derivative of f at the
// eigenvalues of a symmetric rank-2 tensor, or nullopt where it has a value
// (tensor_spectral_guard).
template <typename ValueType>
class tensor_data_spectral_guard_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_spectral_guard_wrapper<ValueType>, ValueType> {
public:
  tensor_data_spectral_guard_wrapper(tensor_data_base<ValueType> const &input,
                                     isotropic_kind kind,
                                     piecewise_kernel<ValueType> const &kernel)
      : m_input(input), m_kind(kind), m_kernel(kernel) {}

  template <std::size_t Dim, std::size_t Rank>
  std::optional<ValueType> evaluate_imp() {
    if constexpr (Rank == 2 && (Dim == 2 || Dim == 3)) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto const &in = static_cast<const Tensor &>(m_input).data();
      auto const &lam =
          spectral::cached_decompose<ValueType, Dim>(in).eigenvalues;
      return iso_detail::with_table_function(m_kind, [&]<typename Fn>(Fn) {
        return m_kernel.template spectral_derivative_undefined<Fn>(lam);
      });
    } else {
      throw evaluation_error(
          "tensor_data_spectral_guard_wrapper: requires rank-2 dim 2/3");
    }
  }

  std::optional<ValueType> mismatch([[maybe_unused]] std::size_t dim,
                                    [[maybe_unused]] std::size_t rank) {
    throw evaluation_error("tensor_data_spectral_guard_wrapper: bad dim/rank");
  }

private:
  tensor_data_base<ValueType> const &m_input;
  isotropic_kind m_kind;
  piecewise_kernel<ValueType> const &m_kernel;
};

} // namespace numsim::tenscas

#endif // NUMSIM_TENSCAS_TENSOR_DATA_ISOTROPIC_H
