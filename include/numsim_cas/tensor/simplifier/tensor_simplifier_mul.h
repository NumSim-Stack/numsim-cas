#ifndef TENSOR_SIMPLIFIER_MUL_H
#define TENSOR_SIMPLIFIER_MUL_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_std.h>

#include <optional>

namespace numsim::cas {
namespace tensor_detail {
namespace simplifier {

template <typename Derived>
class mul_default : public tensor_visitor_return_expr_t {
public:
  using expr_holder_t = expression_holder<tensor_expression>;

  mul_default(expr_holder_t lhs, expr_holder_t rhs)
      : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  // expr * 0 --> 0
  expr_holder_t dispatch(tensor_zero const &) { return m_rhs; }

  expr_holder_t dispatch(identity_tensor const &n) {
    // Rank-2 identity is the multiplicative identity for tensor_mul
    // (which is the rank-2 contraction): X · I = X. Higher-rank
    // identity_tensors aren't the multiplicative identity for tensor_mul
    // — fall through to the default.
    if (n.rank() == 2)
      return m_lhs;
    return get_default();
  }

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return get_default();
  }

protected:
  expr_holder_t get_default() {
    // pow takes rank 2 only; X*X of another rank stays a product.
    if (m_lhs.get().rank() == 2 && m_lhs == m_rhs) {
      return pow(std::move(m_lhs), 2);
    }
    // One index of each operand is contracted.
    auto mul_new{make_expression<tensor_mul>(
        m_lhs.get().dim(), m_lhs.get().rank() + m_rhs.get().rank() - 2)};
    auto &add{mul_new.template get<tensor_mul>()};
    add.push_back(m_lhs);
    add.push_back(m_rhs);
    return mul_new;
  }

protected:
#define NUMSIM_ADD_OVR(T)                                                      \
  expr_holder_t operator()(T const &n) override {                              \
    if constexpr (std::is_void_v<Derived>) {                                   \
      return dispatch(n);                                                      \
    } else {                                                                   \
      return static_cast<Derived *>(this)->dispatch(n);                        \
    }                                                                          \
  }
  NUMSIM_CAS_TENSOR_NODE_LIST(NUMSIM_ADD_OVR, NUMSIM_ADD_OVR)
#undef NUMSIM_ADD_OVR

protected:
  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

class tensor_pow_mul final : public mul_default<tensor_pow_mul> {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  using base = mul_default<tensor_pow_mul>;
  using base::dispatch;
  using base::get_default;

  tensor_pow_mul(expr_holder_t lhs, expr_holder_t rhs);

  expr_holder_t dispatch([[maybe_unused]] tensor const &rhs);

  expr_holder_t dispatch([[maybe_unused]] tensor_pow const &rhs);

private:
  using base::m_lhs;
  using base::m_rhs;
  tensor_pow const &m_lhs_node;
};

class identity_tensor_mul final : public mul_default<identity_tensor_mul> {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  using base = mul_default<identity_tensor_mul>;
  using base::dispatch;
  using base::get_default;

  identity_tensor_mul(expr_holder_t lhs, expr_holder_t rhs);

  // I_ij*expr_jkmnop.... --> expr_ikmnop....  (only valid at rank 2)
  template <typename Expr>
  expr_holder_t dispatch([[maybe_unused]] Expr const &rhs);

private:
  using base::m_lhs;
  using base::m_rhs;
  identity_tensor const &m_lhs_node;
};

class symbol_mul final : public mul_default<symbol_mul> {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  using base = mul_default<symbol_mul>;
  using base::dispatch;
  using base::get_default;

  symbol_mul(expr_holder_t lhs, expr_holder_t rhs);

  /// X*X --> pow(X,2)
  expr_holder_t dispatch(tensor const &rhs);

  /// X * pow(X,expr) --> pow(X,expr+1)
  expr_holder_t dispatch(tensor_pow const &rhs);

private:
  using base::m_lhs;
  using base::m_rhs;
  tensor const &m_lhs_node;
};

class n_ary_mul final : public mul_default<n_ary_mul> {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  using base = mul_default<n_ary_mul>;
  using base::dispatch;

  n_ary_mul(expr_holder_t lhs, expr_holder_t rhs);

  // check if last element == rhs; if not just pushback element
  template <typename Expr>
  expr_holder_t dispatch([[maybe_unused]] Expr const &rhs);

  // merge to tensor_mul objects
  expr_holder_t dispatch([[maybe_unused]] tensor_mul const &rhs);

private:
  using base::m_lhs;
  using base::m_rhs;
  tensor_mul const &m_lhs_node;
};

class mul_base final : public tensor_visitor_return_expr_t {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  mul_base(expr_holder_t lhs, expr_holder_t rhs);

protected:
#define NUMSIM_ADD_OVR_FIRST(T)                                                \
  expr_holder_t operator()(T const &lhs) override { return dispatch(lhs); }
#define NUMSIM_ADD_OVR_NEXT(T)                                                 \
  expr_holder_t operator()(T const &lhs) override { return dispatch(lhs); }
  NUMSIM_CAS_TENSOR_NODE_LIST(NUMSIM_ADD_OVR_FIRST, NUMSIM_ADD_OVR_NEXT)
#undef NUMSIM_ADD_OVR_FIRST
#undef NUMSIM_ADD_OVR_NEXT

  expr_holder_t dispatch(tensor const &);

  expr_holder_t dispatch(tensor_zero const &);

  expr_holder_t dispatch(tensor_pow const &);

  expr_holder_t dispatch(identity_tensor const &);

  expr_holder_t dispatch(tensor_mul const &);

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
    mul_default<void> visitor(std::move(m_lhs), std::move(m_rhs));
    return _rhs.accept(visitor);
  }

  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

// The number of leading factors of Y1*...*Yn that stay one factor Q when
// P*(Y1*...*Yn) becomes P*Q*Yk*...*Yn: X*(Q*Y) = (X*Q)*Y only when Q has rank
// >= 2, so each prefix Y1*...*Yj with j >= k-1 needs that rank. n: none joins.
[[nodiscard]] std::size_t nested_prefix(tensor_mul const &product);

// Y1*...*Yk of product = Y1*...*Yn for k < n as one expression, Y1 itself
// for k = 1.
[[nodiscard]] expression_holder<tensor_expression>
leading_factors(tensor_mul const &product, std::size_t count);

// A*B with the signs, scalars and tensor-to-scalar factors of A and B moved
// out, (s*A)*(B*g) = s*((A*B)*g) and (-A)*B = -(A*B), so a product has one
// coefficient whatever the bracketing; nullopt if A and B have none or if the
// joined factor under- or overflows.
[[nodiscard]] std::optional<expression_holder<tensor_expression>>
factor_out_scalars(expression_holder<tensor_expression> const &lhs,
                   expression_holder<tensor_expression> const &rhs);

} // namespace simplifier
} // namespace tensor_detail
} // namespace numsim::cas

#endif // TENSOR_SIMPLIFIER_MUL_H
