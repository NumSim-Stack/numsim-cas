#ifndef TENSOR_DATA_UNARY_WRAPPER_H
#define TENSOR_DATA_UNARY_WRAPPER_H

#include "spectral_decomposition_cache.h"
#include "tensor_data.h"
#include <numsim_tenscas/core/piecewise_kernel.h>
#include <numsim_tenscas/core/tenscas_error.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>

namespace numsim::tenscas {

// ─── Generic unary wrapper: dispatches runtime (dim,rank) to tmech Op ────────
//
// Op must provide:
//   static constexpr bool is_valid<Dim, Rank>()   — compile-time guard
//   static auto apply(tmech_tensor const&)         — the tmech call
//
template <typename Op, typename ValueType>
class tensor_data_unary_wrapper final
    : public tensor_data_eval_up_unary<tensor_data_unary_wrapper<Op, ValueType>,
                                       ValueType> {
public:
  tensor_data_unary_wrapper(tensor_data_base<ValueType> &result,
                            tensor_data_base<ValueType> const &input)
      : m_result(result), m_input(input) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    if constexpr (Op::template is_valid<Dim, Rank>()) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto const &in = static_cast<const Tensor &>(m_input).data();
      static_cast<Tensor &>(m_result).data() = Op::apply(in);
    } else {
      throw evaluation_error("tensor_data_unary_wrapper: invalid dim/rank");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0)
      throw evaluation_error(
          "tensor_data_unary_wrapper: dim > MaxDim || dim == 0");
    if (rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_unary_wrapper: rank > MaxRank || rank == 0");
  }

private:
  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
};

// ─── Unary tmech Op with a domain ───────────────────────────────────────────
//
// An Op that has no value at some inputs (where tmech may assert) provides
//   static bool try_apply<Dim, Rank>(tmech_tensor const&, tmech_tensor&)
//     — writes the value and returns true, or returns false outside the domain;
//   static ValueType undefined(piecewise_kernel const&)
//     — the policy's value for an entry outside the domain.
template <typename Op>
concept tmech_op_with_domain =
    requires(tmech::tensor<double, 2, 2> const &in,
             tmech::tensor<double, 2, 2> &out,
             piecewise_kernel<double> const &kernel) {
      { Op::template try_apply<2, 2>(in, out) } -> std::same_as<bool>;
      { Op::undefined(kernel) } -> std::same_as<double>;
    };

// evaluate(dim, rank) writes Op of the input and returns true, or returns
// false where Op has no value and leaves the result as it is.
template <tmech_op_with_domain Op, typename ValueType>
class tensor_data_unary_checked_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_unary_checked_wrapper<Op, ValueType>, ValueType> {
public:
  tensor_data_unary_checked_wrapper(tensor_data_base<ValueType> &result,
                                    tensor_data_base<ValueType> const &input)
      : m_result(result), m_input(input) {}

  template <std::size_t Dim, std::size_t Rank> bool evaluate_imp() {
    if constexpr (Op::template is_valid<Dim, Rank>()) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      return Op::template try_apply<Dim, Rank>(
          static_cast<const Tensor &>(m_input).data(),
          static_cast<Tensor &>(m_result).data());
    } else {
      throw evaluation_error(
          "tensor_data_unary_checked_wrapper: invalid dim/rank");
    }
  }

  bool mismatch([[maybe_unused]] std::size_t dim,
                [[maybe_unused]] std::size_t rank) {
    throw evaluation_error(
        "tensor_data_unary_checked_wrapper: dim or rank out of range");
  }

private:
  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
};

// ─── Eigenprojection wrapper: E_i = n_i ⊗ n_i of a symmetric rank-2 tensor
//     (#226). Runtime index selects the i-th (ascending-eigenvalue)
//     eigenpair, so E_index pairs with the eigenvalue node's λ_index. ─────
//
template <typename ValueType>
class tensor_data_eigenprojection_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_eigenprojection_wrapper<ValueType>, ValueType> {
public:
  tensor_data_eigenprojection_wrapper(tensor_data_base<ValueType> &result,
                                      tensor_data_base<ValueType> const &input,
                                      std::size_t index)
      : m_result(result), m_input(input), m_index(index) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    if constexpr (Rank == 2 && (Dim == 2 || Dim == 3)) {
      if (m_index >= Dim)
        throw evaluation_error(
            "tensor_data_eigenprojection_wrapper: index out of range");
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto const &in = static_cast<const Tensor &>(m_input).data();
      auto const &n =
          spectral::cached_decompose<ValueType, Dim>(in).eigenvectors[m_index];
      static_cast<Tensor &>(m_result).data() = tmech::otimes(n, n);
    } else {
      throw evaluation_error("tensor_data_eigenprojection_wrapper: requires a "
                             "rank-2 tensor of dim 2 or 3");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0)
      throw evaluation_error(
          "tensor_data_eigenprojection_wrapper: dim > MaxDim || dim == 0");
    if (rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_eigenprojection_wrapper: rank > MaxRank || rank == 0");
  }

private:
  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
  std::size_t m_index;
};

// ─── Eigenvector wrapper: n_i of a symmetric rank-2 tensor (#226). Runtime
//     index selects the i-th (ascending-eigenvalue) eigenvector; output is
//     a rank-1 tensor. Sign follows tmech's convention. ──────────────────
//
template <typename ValueType>
class tensor_data_eigenvector_wrapper final
    : public tensor_data_eval_up_unary<
          tensor_data_eigenvector_wrapper<ValueType>, ValueType> {
public:
  tensor_data_eigenvector_wrapper(tensor_data_base<ValueType> &result,
                                  tensor_data_base<ValueType> const &input,
                                  std::size_t index)
      : m_result(result), m_input(input), m_index(index) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    // Input is rank-2 (dim 2/3); output is rank-1 (dispatched on the
    // result's own rank, so Rank == 1 here).
    if constexpr (Rank == 1 && (Dim == 2 || Dim == 3)) {
      if (m_index >= Dim)
        throw evaluation_error(
            "tensor_data_eigenvector_wrapper: index out of range");
      using InTensor = tensor_data<ValueType, Dim, 2>;
      using OutTensor = tensor_data<ValueType, Dim, 1>;
      auto const &in = static_cast<const InTensor &>(m_input).data();
      static_cast<OutTensor &>(m_result).data() =
          spectral::cached_decompose<ValueType, Dim>(in).eigenvectors[m_index];
    } else {
      throw evaluation_error("tensor_data_eigenvector_wrapper: requires a "
                             "rank-2 input of dim 2 or 3");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0)
      throw evaluation_error(
          "tensor_data_eigenvector_wrapper: dim > MaxDim || dim == 0");
    if (rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_eigenvector_wrapper: rank > MaxRank || rank == 0");
  }

private:
  tensor_data_base<ValueType> &m_result;
  tensor_data_base<ValueType> const &m_input;
  std::size_t m_index;
};

// ─── Identity tensor creation via tmech::eye ─────────────────────────────────

template <typename ValueType>
class tensor_data_identity final
    : public tensor_data_eval_up_unary<tensor_data_identity<ValueType>,
                                       ValueType> {
public:
  explicit tensor_data_identity(tensor_data_base<ValueType> &result)
      : m_result(result) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    if constexpr (Rank % 2 == 0) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto &data = static_cast<Tensor &>(m_result).data();
      if constexpr (Rank == 2) {
        data = tmech::eye<ValueType, Dim, 2>();
      } else if constexpr (Rank == 4) {
        // Minor identity: I_{ijkl} = delta_ik * delta_jl
        // This is the 4th-order identity for differentiation: dA_ij/dA_kl
        auto I2 = tmech::eye<ValueType, Dim, 2>();
        data = tmech::otimesu(I2, I2);
      } else {
        // General minor identity for rank 2R:
        // I_{i0,...,iR-1,j0,...,jR-1} = prod_k delta(i_k, j_{k})
        constexpr std::size_t R = Rank / 2;
        constexpr std::size_t total = []() {
          std::size_t s = 1;
          for (std::size_t i = 0; i < Rank; ++i)
            s *= Dim;
          return s;
        }();
        auto *raw = data.raw_data();
        for (std::size_t idx = 0; idx < total; ++idx) {
          // Decompose flat index into multi-index
          std::size_t tmp = idx;
          std::size_t indices[Rank];
          for (std::size_t k = Rank; k > 0; --k) {
            indices[k - 1] = tmp % Dim;
            tmp /= Dim;
          }
          // Check if i_k == i_{R+k} for all k in [0, R)
          ValueType val{1};
          for (std::size_t k = 0; k < R; ++k) {
            if (indices[k] != indices[R + k]) {
              val = 0;
              break;
            }
          }
          raw[idx] = val;
        }
      }
    } else {
      throw evaluation_error(
          "tensor_data_identity: identity requires even rank");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0)
      throw evaluation_error("tensor_data_identity: dim > MaxDim || dim == 0");
    if (rank > this->MaxRank_ || rank == 0)
      throw evaluation_error(
          "tensor_data_identity: rank > MaxRank || rank == 0");
  }

private:
  tensor_data_base<ValueType> &m_result;
};

// ─── Levi-Civita tensor creation via parity counting ─────────────────────────
//
// Populates a `tensor_data<ValueType, Dim, Dim>` with the permutation symbol
// ε_{i₁…i_Dim}. Rank is always equal to Dim (the LC symbol's rank is its
// dimension by definition).
//
// **Evaluation domain.** The framework's `tensor_data_eval_up_unary` is
// instantiated at `MaxDim = 3` (see `numsim_tenscas_type_traits.h`), so
// `evaluate(dim=4, rank=4)` triggers the `mismatch()` path. Construction
// of `levi_civita_tensor(4)` is still allowed at the symbolic layer — the
// dim-4 case is useful inside expressions that ultimately collapse before
// numerical evaluation — but `tensor_evaluator::apply` on a bare
// `levi_civita_tensor(4)` will throw. Lifting that ceiling is part of the
// broader MaxDim-bump effort (#270).
template <typename ValueType>
class tensor_data_levi_civita final
    : public tensor_data_eval_up_unary<tensor_data_levi_civita<ValueType>,
                                       ValueType> {
public:
  explicit tensor_data_levi_civita(tensor_data_base<ValueType> &result)
      : m_result(result) {}

  template <std::size_t Dim, std::size_t Rank> void evaluate_imp() {
    if constexpr (Dim == Rank && (Dim == 2 || Dim == 3 || Dim == 4)) {
      using Tensor = tensor_data<ValueType, Dim, Rank>;
      auto &data = static_cast<Tensor &>(m_result).data();
      constexpr std::size_t total = []() {
        std::size_t s = 1;
        for (std::size_t i = 0; i < Rank; ++i)
          s *= Dim;
        return s;
      }();
      auto *raw = data.raw_data();
      for (std::size_t idx = 0; idx < total; ++idx) {
        std::size_t tmp = idx;
        std::size_t indices[Rank];
        for (std::size_t k = Rank; k > 0; --k) {
          indices[k - 1] = tmp % Dim;
          tmp /= Dim;
        }
        raw[idx] = parity_sign(indices);
      }
    } else {
      throw evaluation_error("tensor_data_levi_civita: only Dim == Rank with "
                             "Dim ∈ {2, 3, 4} are supported");
    }
  }

  void mismatch(std::size_t dim, std::size_t rank) {
    if (dim != rank) {
      throw evaluation_error(
          "tensor_data_levi_civita: rank must equal dim (LC at dim N is "
          "rank-N by definition)");
    }
    if (dim < 2 || dim > 4) {
      throw evaluation_error(
          "tensor_data_levi_civita: only Dim ∈ {2, 3, 4} are supported");
    }
  }

private:
  // Computes ε_{indices} by bubble-sort parity counting.
  // Returns 0 if any index repeats (the permutation is degenerate);
  // otherwise +1 for an even permutation and -1 for an odd one.
  // The choice of bubble sort is O(N²) but `Rank` is bounded by 4
  // here — the work is negligible.
  template <std::size_t Rank>
  static constexpr ValueType parity_sign(std::size_t (&indices)[Rank]) {
    std::size_t idx[Rank];
    for (std::size_t i = 0; i < Rank; ++i) {
      idx[i] = indices[i];
    }
    for (std::size_t i = 0; i < Rank; ++i) {
      for (std::size_t j = i + 1; j < Rank; ++j) {
        if (idx[i] == idx[j])
          return ValueType{0};
      }
    }
    std::size_t swaps = 0;
    for (std::size_t i = 0; i + 1 < Rank; ++i) {
      for (std::size_t j = i + 1; j < Rank; ++j) {
        if (idx[i] > idx[j]) {
          std::swap(idx[i], idx[j]);
          ++swaps;
        }
      }
    }
    return (swaps % 2 == 0) ? ValueType{1} : ValueType{-1};
  }

  tensor_data_base<ValueType> &m_result;
};

// ─── tmech operation policy structs ──────────────────────────────────────────

namespace tmech_ops {

struct sym {
  template <std::size_t, std::size_t Rank> static constexpr bool is_valid() {
    return Rank == 2;
  }
  template <typename T> static constexpr auto apply(T const &t) {
    return tmech::sym(t);
  }
};

struct dev {
  template <std::size_t, std::size_t Rank> static constexpr bool is_valid() {
    return Rank == 2;
  }
  template <typename T> static constexpr auto apply(T const &t) {
    // P_dev is the symmetric-deviatoric projector: P_dev : X = sym(X) - vol(X).
    // tmech::dev(X) = X - vol(X) which only matches for symmetric X.
    // Apply symmetrization first to match the projector semantics.
    return tmech::dev(tmech::sym(t));
  }
};

struct vol {
  template <std::size_t, std::size_t Rank> static constexpr bool is_valid() {
    return Rank == 2;
  }
  template <typename T> static constexpr auto apply(T const &t) {
    return tmech::vol(t);
  }
};

namespace detail {

// True where the LU factorization with partial pivoting that tmech's rank-4
// inverses run on the N x N matrix `a` meets a pivot whose reciprocal is not
// finite (zero or subnormal), i.e. where tmech's result is not finite. Mirrors
// inverse_wrapper_base::lu_detail of tmech v1.3.0 (a5aef9c); `a` is consumed.
template <std::size_t N, typename V>
bool lu_has_zero_pivot(std::array<V, N * N> &a) {
  for (std::size_t i = 0; i < N; ++i) {
    std::size_t piv = i;
    V maxv = a[i * N + i] >= V{0} ? a[i * N + i] : -a[i * N + i];
    for (std::size_t k = i + 1; k < N; ++k) {
      const V v = a[k * N + i] >= V{0} ? a[k * N + i] : -a[k * N + i];
      if (v > maxv) {
        maxv = v;
        piv = k;
      }
    }
    if (maxv == V{0} || !std::isfinite(V{1} / maxv))
      return true;
    for (std::size_t k = 0; k < N; ++k)
      std::swap(a[i * N + k], a[piv * N + k]);
    const V inv_pivot = V{1} / a[i * N + i];
    for (std::size_t j = i + 1; j < N; ++j)
      a[j * N + i] *= inv_pivot;
    for (std::size_t j = i + 1; j < N; ++j)
      for (std::size_t k = i + 1; k < N; ++k)
        a[j * N + k] -= a[j * N + i] * a[i * N + k];
  }
  return false;
}

// True where the Dim^2 x Dim^2 matrix of the rank-4 tensor `t` has two equal
// rows (ij) and (ji), or two equal columns (kl) and (lk): then it is singular
// by construction, e.g. when `t` is exactly minor-symmetric.
template <std::size_t Dim, typename T> bool has_swapped_pair_equal(T const &t) {
  constexpr std::size_t n = Dim * Dim;
  auto const *a = t.raw_data();
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t j = i + 1; j < Dim; ++j) {
      bool rows = true;
      bool columns = true;
      for (std::size_t m = 0; m < n; ++m) {
        rows = rows && a[(i * Dim + j) * n + m] == a[(j * Dim + i) * n + m];
        columns = columns && a[m * n + i * Dim + j] == a[m * n + j * Dim + i];
      }
      if (rows || columns)
        return true;
    }
  return false;
}

// Rank 2: adj / det from the determinant that was checked, so tmech's inverse
// (which asserts det != 0) is not called. Returns false where det is zero.
template <typename T> bool try_invert_rank2(T const &t, T &out) {
  const auto det = tmech::det(t);
  if (det == 0)
    return false;
  out = tmech::adj(t);
  const auto inv_det = decltype(det){1} / det;
  for (std::size_t i = 0; i < T::size(); ++i)
    out.raw_data()[i] *= inv_det;
  return true;
}

} // namespace detail

// An inverse has no value at a singular operand: at rank 2 a zero determinant,
// at rank 4 a zero pivot in the matrix tmech inverts. Here that is the 6x6
// (2D: 3x3) Voigt matrix, shear columns doubled as tmech builds it.
struct inv {
  template <std::size_t Dim, std::size_t Rank>
  static constexpr bool is_valid() {
    return (Rank == 2 || Rank == 4) && (Dim == 2 || Dim == 3);
  }
  template <std::size_t Dim, std::size_t Rank, typename T>
  static bool try_apply(T const &t, T &out) {
    if constexpr (Rank == 2) {
      return detail::try_invert_rank2(t, out);
    } else {
      constexpr std::size_t n = Dim == 2 ? 3 : 6;
      std::array<typename T::value_type, n * n> voigt{};
      tmech::convert_tensor_to_voigt(t, voigt.data());
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = Dim; j < n; ++j)
          voigt[i * n + j] *= 2;
      if (detail::lu_has_zero_pivot<n>(voigt))
        return false;
      out = tmech::inv(t);
      return true;
    }
  }
  template <typename Kernel> static auto undefined(Kernel const &kernel) {
    return kernel.singular_inverse();
  }
};

// As inv, with the full 9x9 (2D: 4x4) matrix; rank 4 only. Two equal rows or
// columns make it singular even where rounding leaves a nonzero pivot.
struct invf {
  template <std::size_t Dim, std::size_t Rank>
  static constexpr bool is_valid() {
    return Rank == 4 && (Dim == 2 || Dim == 3);
  }
  template <std::size_t Dim, std::size_t Rank, typename T>
  static bool try_apply(T const &t, T &out) {
    static_assert(Rank == 4, "tmech_ops::invf: rank-4 operand required");
    constexpr std::size_t n = Dim * Dim;
    if (detail::has_swapped_pair_equal<Dim>(t))
      return false;
    std::array<typename T::value_type, n * n> matrix{};
    std::copy_n(t.raw_data(), n * n, matrix.begin());
    if (detail::lu_has_zero_pivot<n>(matrix))
      return false;
    out = tmech::invf(t);
    return true;
  }
  template <typename Kernel> static auto undefined(Kernel const &kernel) {
    return kernel.singular_inverse();
  }
};

struct adj {
  template <std::size_t Dim, std::size_t Rank>
  static constexpr bool is_valid() {
    return Rank == 2 && (Dim == 2 || Dim == 3);
  }
  template <typename T> static constexpr auto apply(T const &t) {
    return tmech::adj(t);
  }
};

struct cof {
  template <std::size_t Dim, std::size_t Rank>
  static constexpr bool is_valid() {
    return Rank == 2 && (Dim == 2 || Dim == 3);
  }
  template <typename T> static constexpr auto apply(T const &t) {
    return tmech::cof(t);
  }
};

struct skew {
  template <std::size_t, std::size_t Rank> static constexpr bool is_valid() {
    return Rank == 2;
  }
  template <typename T> static constexpr auto apply(T const &t) {
    return tmech::skew(t);
  }
};

struct neg {
  template <std::size_t, std::size_t> static constexpr bool is_valid() {
    return true;
  }
  template <typename T> static constexpr auto apply(T const &t) { return -t; }
};

} // namespace tmech_ops

} // namespace numsim::tenscas

#endif // TENSOR_DATA_UNARY_WRAPPER_H
