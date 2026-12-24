#ifndef NUMSIM_CAS_TENSOR_DATA_ISOTROPIC_H
#define NUMSIM_CAS_TENSOR_DATA_ISOTROPIC_H

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "spectral_decomposition_cache.h"
#include "tensor_data.h"
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/numsim_cas_type_traits.h>
#include <numsim_cas/tensor/isotropic_kind.h>

namespace numsim::cas {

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

template <typename V> V apply_f(isotropic_kind kind, V x) {
  return with_numerical_function(kind, [&](auto function) {
    return tmech::isotropic_scalar_derivative(function, x, 0);
  });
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

// Dispatch on the output rank. Every order reads the same cached eigenpairs
// as explicit eigenvalue, projector and divided-difference expressions.
template <typename ValueType>
class tensor_data_isotropic_value_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_isotropic_value_wrapper<ValueType>, ValueType> {
public:
  tensor_data_isotropic_value_wrapper(tensor_data_base<ValueType> &result,
                                      tensor_data_base<ValueType> const &input,
                                      isotropic_kind kind)
      : m_result(result), m_input(input), m_kind(kind) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    if constexpr (Rank % 2 == 0 && (Dim == 2 || Dim == 3)) {
      if (m_input.rank() != 2 || m_input.dim() != Dim ||
          m_result.rank() != Rank || m_result.dim() != Dim)
        throw evaluation_error(
            "isotropic function: inconsistent tensor shapes");
      using Input = tensor_data<ValueType, Dim, 2>;
      auto const &in = static_cast<const Input &>(m_input).data();
      // tmech's derivative<N>() is noexcept and its eigensolver can drop a NaN
      // off-diagonal, so reject nonfinite input before decomposing it.
      if constexpr (Rank > 2)
        for (std::size_t i = 0; i < Dim * Dim; ++i)
          if (!std::isfinite(in.raw_data()[i]))
            throw evaluation_error(
                "isotropic function derivative: nonfinite input component");
      auto const &pairs = spectral::cached_decompose<ValueType, Dim>(in);
      auto &out =
          static_cast<tensor_data<ValueType, Dim, Rank> &>(m_result).data();
      iso_detail::with_numerical_function(m_kind, [&](auto function) {
        auto native = tmech::isotropic_tensor_function(pairs, function);
        if constexpr (Rank == 2)
          out = native;
        else
          out = native.template derivative<Rank / 2 - 1>();
      });
    } else {
      throw evaluation_error(
          "isotropic function: expected even output rank and dimension 2 or 3");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0 || rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_isotropic_value_wrapper: bad dim/rank");
  }

private:
  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
  isotropic_kind m_kind;
};

// [f; λ_{i0}, ..., λ_{ik}] — the confluent divided difference of f over a
// multiset of eigenvalues of a symmetric rank-2 tensor (#326). Scalar-valued.
// The building block of the symbolic spectral tangent: it evaluates safely at
// coincident eigenvalues and differentiates to a higher divided difference,
// so the isotropic tensor function is differentiable to any order.
template <typename ValueType>
class tensor_data_divided_difference_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_divided_difference_wrapper<ValueType>, ValueType> {
public:
  tensor_data_divided_difference_wrapper(
      tensor_data_base<ValueType> const &input, isotropic_kind kind,
      std::vector<std::size_t> const &indices)
      : m_input(input), m_kind(kind), m_indices(indices) {}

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
      return iso_detail::confluent_dd(m_kind, std::move(points));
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
};

} // namespace numsim::cas

#endif // NUMSIM_CAS_TENSOR_DATA_ISOTROPIC_H
