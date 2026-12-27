#ifndef NUMSIM_CAS_TENSOR_OPERATORS_H
#define NUMSIM_CAS_TENSOR_OPERATORS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/make_constant.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/promote_expr.h>
#include <numsim_cas/core/simplifier/function_rules.h>

#include <array>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/tensor/identity_tensor.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/operators/tensor/tensor_mul.h>
#include <numsim_cas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_sum_form.h>
#include <numsim_cas/tensor/simplifier/tensor_with_scalar_simplifier_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_with_tensor_to_scalar_simplifier_mul.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/wrappers/tensor_inv.h>
#include <numsim_cas/tensor/wrappers/tensor_pow.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_one.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_zero.h>
#include <optional>
#include <unordered_map>
#include <utility>
#include <variant>

namespace numsim::cas::tensor_detail::simplifier {

// lhs + rhs and lhs - rhs in the normal form of sums; a sum lhs that no other
// handle holds is edited in place. rhs must not be lhs. An operand of a form
// the operators never build is first taken as they build it.
[[nodiscard]] expression_holder<tensor_expression>
add_terms(expression_holder<tensor_expression> &&lhs,
          expression_holder<tensor_expression> const &rhs);
[[nodiscard]] expression_holder<tensor_expression>
sub_terms(expression_holder<tensor_expression> &&lhs,
          expression_holder<tensor_expression> const &rhs);

} // namespace numsim::cas::tensor_detail::simplifier

namespace numsim::cas::detail {

inline bool is_transpose_node(expression_holder<tensor_expression> const &e) {
  return is_same<permute_indices_wrapper>(e) &&
         e.template get<permute_indices_wrapper>().indices() == sequence{2, 1};
}

inline std::optional<bool>
transpose_parity(expression_holder<tensor_expression> const &a,
                 expression_holder<tensor_expression> const &x);

/// transpose_parity of two sums: each term of a the transpose of a term of x,
/// all with one sign. Stops at the first term that has no partner.
std::optional<bool> sum_transpose_parity(tensor_add const &a,
                                         tensor_add const &x);

/// Hashes that a and x share whenever transpose_parity(a, x) is set, read off
/// the whole structure without building anything: terms bucketed by them find
/// their transpose partners without a search over all terms. One object per
/// query computes each node once.
class transpose_keys {
public:
  hash_t operator()(expression_holder<tensor_expression> const &e);

private:
  std::unordered_map<tensor_expression const *, hash_t> m_keys;
};

// transpose_parity of two rank-2 operands of one node type, read off their
// operands.
inline std::optional<bool>
operand_transpose_parity(expression_holder<tensor_expression> const &a,
                         expression_holder<tensor_expression> const &x) {
  if (auto const *n = as<tensor_scalar_mul>(x)) {
    auto const *m = as<tensor_scalar_mul>(a);
    if (!m || !(m->expr_lhs() == n->expr_lhs()))
      return std::nullopt;
    return transpose_parity(m->expr_rhs(), n->expr_rhs());
  }
  if (auto const *n = as<tensor_to_scalar_with_tensor_mul>(x)) {
    auto const *m = as<tensor_to_scalar_with_tensor_mul>(a);
    if (!m || !(m->expr_rhs() == n->expr_rhs()))
      return std::nullopt;
    return transpose_parity(m->expr_lhs(), n->expr_lhs());
  }
  if (auto const *n = as<tensor_pow>(x)) {
    // pow(-B, k) is pow(B, k) for an even k and -pow(B, k) for an odd one;
    // it has no sign of its own for a symbolic k
    auto const *m = as<tensor_pow>(a);
    if (!m || !(m->expr_rhs() == n->expr_rhs()))
      return std::nullopt;
    auto const p = transpose_parity(m->expr_lhs(), n->expr_lhs());
    if (p != std::optional<bool>{true})
      return p;
    auto const k = try_int_constant(n->expr_rhs());
    return k ? std::optional<bool>{*k % 2 != 0} : std::nullopt;
  }
  if (auto const *n = as<tensor_add>(x)) {
    auto const *m = as<tensor_add>(a);
    return m ? sum_transpose_parity(*m, *n) : std::nullopt;
  }
  if (auto const *n = as<tensor_inv>(x)) {
    // inv(-B) = -inv(B), so the sign of the operand carries over
    auto const *m = as<tensor_inv>(a);
    return m ? transpose_parity(m->expr(), n->expr()) : std::nullopt;
  }
  if (auto const *n = as<tensor_mul>(x)) {
    // trans() reverses the factors; each skew factor moves a sign out
    auto const *m = as<tensor_mul>(a);
    if (!m || m->data().size() != n->data().size())
      return std::nullopt;
    auto const &xs = n->data();
    auto const &as_ = m->data();
    bool odd{false};
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (xs[i].get().rank() != 2)
        return std::nullopt;
      auto const p = transpose_parity(as_[i], xs[xs.size() - 1 - i]);
      if (!p)
        return std::nullopt;
      odd = odd != *p;
    }
    return odd;
  }
  return std::nullopt;
}

// transpose_parity of two operands without an outer sign.
inline std::optional<bool>
unsigned_transpose_parity(expression_holder<tensor_expression> const &a,
                          expression_holder<tensor_expression> const &x) {
  if (is_transpose_node(a) &&
      a.template get<permute_indices_wrapper>().expr() == x)
    return false;
  if (a.get().rank() != 2 || x.get().rank() != 2)
    return std::nullopt;
  if (is_transpose_node(x) &&
      x.template get<permute_indices_wrapper>().expr() == a)
    return false;
  // trans() keeps a symmetric operand and negates a skew one. The facts of x
  // are read only where they decide: they cost more than the structure.
  auto const self = a == x;
  auto const p = self ? std::nullopt : operand_transpose_parity(a, x);
  if (!self && !p)
    return std::nullopt;
  if (auto const &sp = tensor_facts(x).space) {
    if (std::holds_alternative<Symmetric>(sp->perm))
      return self ? std::optional<bool>{false} : std::nullopt;
    if (std::holds_alternative<Skew>(sp->perm))
      return self ? std::optional<bool>{true} : std::nullopt;
  }
  return self ? operand_transpose_parity(a, x) : p;
}

// Whether a is trans(x) (false) or -trans(x) (true), read off the structure
// of trans()'s normal form without building it; nullopt when neither is seen.
// Linear in the size of x.
inline std::optional<bool>
transpose_parity(expression_holder<tensor_expression> const &a,
                 expression_holder<tensor_expression> const &x) {
  bool sign{false};
  auto const *pa = &a;
  auto const *px = &x;
  while (auto const *n = as<tensor_negative>(*pa)) {
    sign = !sign;
    pa = &n->expr();
  }
  while (auto const *n = as<tensor_negative>(*px)) {
    sign = !sign;
    px = &n->expr();
  }
  auto const p = unsigned_transpose_parity(*pa, *px);
  if (!p)
    return std::nullopt;
  return *p != sign;
}

/// Terms bucketed by transpose_keys, for transpose_partner.
using transpose_buckets =
    std::unordered_multimap<hash_t,
                            expression_holder<tensor_expression> const *>;

/// The term of `terms` that is trans(x) (parity false) or -trans(x) (true),
/// trans(x) first, among those `allowed(term, parity)` accepts. It builds
/// nothing and compares only the terms with the key of x.
template <typename Allow>
std::optional<std::pair<expression_holder<tensor_expression> const *, bool>>
transpose_partner(transpose_buckets const &terms, transpose_keys &keys,
                  expression_holder<tensor_expression> const &x,
                  Allow const &allowed) {
  std::array<expression_holder<tensor_expression> const *, 2> found{};
  auto const [first, last] = terms.equal_range(keys(x));
  for (auto it = first; it != last; ++it) {
    auto const p = transpose_parity(*it->second, x);
    if (p && !found[*p] && allowed(*it->second, *p))
      found[*p] = it->second;
  }
  for (bool const negated : {false, true})
    if (found[negated])
      return std::pair{found[negated], negated};
  return std::nullopt;
}

// True iff `a` is trans(inner_target), read off the structure without
// building the transpose (see transpose_parity). Used by the add, sub and mul
// orthogonal fold R*trans(R) = I.
inline bool
is_trans_of(expression_holder<tensor_expression> const &a,
            expression_holder<tensor_expression> const &inner_target) {
  // the structure first: the facts of a long product cost more to derive
  if (transpose_parity(a, inner_target) != std::optional<bool>{false})
    return false;
  // a symmetric or skew operand is its own transpose up to the sign, and its
  // sums and products keep their finer tags (Dev, Vol) through the operators
  auto const *core = &inner_target;
  while (auto const *n = as<tensor_negative>(*core))
    core = &n->expr();
  if (auto const &sp = tensor_facts(*core).space)
    return !std::holds_alternative<Symmetric>(sp->perm) &&
           !std::holds_alternative<Skew>(sp->perm);
  return true;
}

// A tensor scaled by a zero number: the kept zero 0*T.
inline bool is_zero_scaled(expression_holder<tensor_expression> const &t) {
  auto const *mul = as<tensor_scalar_mul>(t);
  return mul && domain_traits<scalar_expression>::try_numeric(
                    mul->expr_lhs()) == scalar_number{0};
}

// The zero tensor beside the factors a zero keeps, s*zero_tensor or
// zero_tensor*g: a kept zero, which has no sign.
inline bool is_zero_tensor_term(expression_holder<tensor_expression> t) {
  if (auto const *n = as<tensor_negative>(t))
    t = n->expr();
  if (auto const *m = as<tensor_scalar_mul>(t))
    return is_same<tensor_zero>(m->expr_rhs());
  if (auto const *m = as<tensor_to_scalar_with_tensor_mul>(t))
    return is_same<tensor_zero>(m->expr_lhs());
  return false;
}

// The zero tensor of the shape of t.
inline expression_holder<tensor_expression>
zero_tensor_like(expression_holder<tensor_expression> const &t) {
  return make_expression<tensor_zero>(t.get().dim(), t.get().rank());
}

// zero*s for the zero tensor and a scalar or tensor-to-scalar s: as 0*s, the
// numbers of s fold into the zero (0*inf is NaN) and it has no sign, the
// factors s keeps beside a zero stay beside the zero tensor (build), and the
// zero tensor alone where s may be dropped.
template <typename Traits, typename Build>
expression_holder<tensor_expression>
zero_tensor_times(typename Traits::expr_holder_t const &s,
                  expression_holder<tensor_expression> zero, Build build) {
  using mul_type = typename Traits::mul_type;
  auto const kept =
      kept_zero<Traits>(Traits::make_constant(scalar_number{0}), s);
  if (auto const v = Traits::try_numeric(kept))
    return is_nan(*v) ? domain_traits<tensor_expression>::nan_form(zero) : zero;
  // a kept zero of a wrapped scalar is the scalar factor
  if constexpr (requires { typename Traits::inner_traits; })
    if (auto const *w = as<typename Traits::constant_type>(kept))
      return zero_tensor_times<typename Traits::inner_traits>(
          w->expr(), std::move(zero), [](auto factors, auto z) {
            return make_expression<tensor_scalar_mul>(std::move(factors),
                                                      std::move(z));
          });
  auto const *mul = as<mul_type>(kept);
  if (!mul || mul->size() == 0)
    return build(s, std::move(zero));
  if (mul->size() == 1)
    return build(mul->symbol_map().begin()->second, std::move(zero));
  auto factors = make_expression<mul_type>(*mul);
  factors.template get<mul_type>().set_coeff({});
  return build(std::move(factors), std::move(zero));
}

// The zero tensor beside the tensor-to-scalar factors a zero keeps; a
// wrapped scalar is the scalar factor, as in tensor * scalar.
inline expression_holder<tensor_expression>
t2s_beside_zero(expression_holder<tensor_to_scalar_expression> factors,
                expression_holder<tensor_expression> zero) {
  if (auto const *w = as<tensor_to_scalar_scalar_wrapper>(factors))
    return make_expression<tensor_scalar_mul>(w->expr(), std::move(zero));
  return make_expression<tensor_to_scalar_with_tensor_mul>(std::move(zero),
                                                           std::move(factors));
}

// A scalar or tensor-to-scalar f times a kept zero K*zero_tensor or
// zero_tensor*g: f joins the factors beside the zero tensor, so a number,
// a sign or a factor that may be dropped meets the zero in every grouping.
template <typename F>
expression_holder<tensor_expression>
zero_term_times(F const &f, expression_holder<tensor_expression> t) {
  using scalar_traits = domain_traits<scalar_expression>;
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  if (auto const *n = as<tensor_negative>(t))
    t = n->expr();
  auto const as_t2s = [](auto const &e) {
    if constexpr (std::same_as<std::remove_cvref_t<decltype(e)>,
                               expression_holder<scalar_expression>>)
      return t2s_traits::from_scalar(e);
    else
      return e;
  };
  if (auto const *m = as<tensor_scalar_mul>(t)) {
    if constexpr (std::same_as<F, expression_holder<scalar_expression>>)
      return zero_tensor_times<scalar_traits>(
          f * m->expr_lhs(), m->expr_rhs(), [](auto factors, auto zero) {
            return make_expression<tensor_scalar_mul>(std::move(factors),
                                                      std::move(zero));
          });
    else
      return zero_tensor_times<t2s_traits>(as_t2s(m->expr_lhs()) * f,
                                           m->expr_rhs(), t2s_beside_zero);
  }
  auto const &g = t.template get<tensor_to_scalar_with_tensor_mul>();
  return zero_tensor_times<t2s_traits>(g.expr_rhs() * as_t2s(f), g.expr_lhs(),
                                       t2s_beside_zero);
}

// scalar binary ops
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(add_fn, L &&lhs,
                                                       R &&rhs) {
  using holder = expression_holder<tensor_expression>;
  validate_same_shape("tensor operator+", lhs.get(), rhs.get());
  // Only a non-const rvalue lhs may be consumed; add_fn never passes one
  // holder as an rvalue and as rhs (x += x).
  if constexpr (std::is_lvalue_reference_v<L> ||
                std::is_const_v<std::remove_reference_t<L>>)
    return tensor_detail::simplifier::add_terms(holder(lhs), rhs);
  else
    return tensor_detail::simplifier::add_terms(std::forward<L>(lhs), rhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(sub_fn, L &&lhs,
                                                       R &&rhs) {
  using holder = expression_holder<tensor_expression>;
  validate_same_shape("tensor operator-", lhs.get(), rhs.get());
  // Only a non-const rvalue lhs may be consumed; sub_fn never passes one
  // holder as an rvalue and as rhs (x -= x).
  if constexpr (std::is_lvalue_reference_v<L> ||
                std::is_const_v<std::remove_reference_t<L>>)
    return tensor_detail::simplifier::sub_terms(holder(lhs), rhs);
  else
    return tensor_detail::simplifier::sub_terms(std::forward<L>(lhs), rhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression>
tag_invoke(mul_fn, L &&lhs, [[maybe_unused]] R &&rhs) {
  validate_same_dim("tensor operator*", lhs.get(), rhs.get());
  validate_single_contraction("tensor operator*", lhs.get(), rhs.get());
  if (is_same<tensor_zero>(lhs) || is_same<tensor_zero>(rhs)) {
    const auto rank{rhs.get().rank() + lhs.get().rank() - 2};
    return make_expression<tensor_zero>(lhs.get().dim(), rank);
  }
  if (auto product = tensor_detail::simplifier::factor_out_scalars(lhs, rhs))
    return std::move(*product);
  // A*(B*C) = (A*B)*C: the factors of a product after its nested leading
  // part join one at a time, where they re-associate.
  if (is_same<tensor_mul>(rhs)) {
    auto const &mul{rhs.template get<tensor_mul>()};
    auto const lead{tensor_detail::simplifier::nested_prefix(mul)};
    if (lead < mul.data().size()) {
      auto product{std::forward<L>(lhs) *
                   tensor_detail::simplifier::leading_factors(mul, lead)};
      for (auto i = lead; i < mul.data().size(); ++i)
        product = std::move(product) * mul.data()[i];
      return product;
    }
  }
  // R · trans(R) = I and trans(R) · R = I for orthogonal R (#246 α-2c).
  // Orthogonality is a rank-2 concept (R^T R = I assumes square R) and
  // is_trans_of detects the {2,1} permutation pattern (rank-2 transpose
  // form). Gate on rank-2 so rank-4 paths fall through to the generic
  // mul simplifier.
  //
  // KNOWN MISSED SIMPLIFICATIONS:
  // - skew+orthogonal (even-dim only; e.g. 2D rotation by π/2): trans()
  //   has a Skew short-circuit that returns -R instead of a
  //   permute_indices_wrapper, so `trans(R) * R` becomes `(-R) * R`.
  //   is_trans_of fails to recognise the negated form and the fold
  //   doesn't fire, even though `(-R)·R = -R² = I` for these inputs.
  //   Structurally correct (the math evaluates fine); just not folded.
  // - symmetric+orthogonal (R = R⁻¹, i.e. an involution like R = I or a
  //   reflection): `R · R = I` directly, no transpose pattern. The
  //   current gate requires one operand to be trans(other), so this
  //   case isn't recognised. The negative test below
  //   (OrthogonalSelfMultiplyDoesNotFold) intentionally pins
  //   "no fold for generic orthogonal squared" — extending to cover
  //   sym+orth would need a separate gate, not a relaxation of this one.
  if (lhs.get().rank() == 2 && rhs.get().rank() == 2) {
    if (is_trans_of(rhs, lhs) && is_orthogonal(lhs))
      return make_expression<identity_tensor>(lhs.get().dim(), std::size_t{2});
    if (is_trans_of(lhs, rhs) && is_orthogonal(rhs))
      return make_expression<identity_tensor>(rhs.get().dim(), std::size_t{2});
  }
  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  tensor_detail::simplifier::mul_base visitor(std::forward<L>(lhs),
                                              std::forward<R>(rhs));
  return _lhs.accept(visitor);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  // T*c is c*T: one canonical form for both operand orders.
  return std::forward<R>(rhs) * std::forward<L>(lhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  using tensor_traits = domain_traits<tensor_expression>;
  auto const number = domain_traits<scalar_expression>::try_numeric(lhs);
  // a NaN takes the tensor with it and keeps its shape, as nan*x is nan; so
  // does zero times inf, which is NaN
  if (number &&
      (detail::is_nan(*number) || (is_same<tensor_zero>(rhs) &&
                                   detail::is_nan(*number * scalar_number{0}))))
    return tensor_traits::is_nan_form(rhs) ? std::forward<R>(rhs)
                                           : tensor_traits::nan_form(rhs);
  if (detail::is_zero_tensor_term(rhs))
    return zero_term_times(expression_holder<scalar_expression>(lhs), rhs);
  bool const zero_number = number && *number == scalar_number{0};
  // a kept zero times a tensor that may be dropped is the zero tensor beside
  // the kept factors, as the zero tensor times the factors is
  if ((is_same<tensor_zero>(rhs) && !number) ||
      (is_kept_zero<domain_traits<scalar_expression>>(lhs) &&
       detail::may_drop<tensor_traits>(rhs)))
    return zero_tensor_times<domain_traits<scalar_expression>>(
        lhs, zero_tensor_like(rhs), [](auto factors, auto zero) {
          return make_expression<tensor_scalar_mul>(std::move(factors),
                                                    std::move(zero));
        });
  // a zero drops a tensor-to-scalar factor that may be dropped, 0*(T*tr(A))
  // is 0*T, and a tensor that may: 0*(A*log(tr(A))) is (0*A)*log(tr(A))
  if (zero_number && is_same<tensor_to_scalar_with_tensor_mul>(rhs)) {
    auto const &m = rhs.template get<tensor_to_scalar_with_tensor_mul>();
    if (detail::may_drop<domain_traits<tensor_to_scalar_expression>>(
            m.expr_rhs()))
      return std::forward<L>(lhs) * m.expr_lhs();
    if (detail::may_drop<tensor_traits>(m.expr_lhs()))
      return zero_tensor_times<domain_traits<tensor_to_scalar_expression>>(
          m.expr_rhs(), zero_tensor_like(rhs), t2s_beside_zero);
  }
  if (is_same<tensor_zero>(rhs) || zero_number) {
    if (detail::may_drop<domain_traits<scalar_expression>>(lhs) &&
        detail::may_drop<tensor_traits>(rhs))
      return make_expression<tensor_zero>(rhs.get().dim(), rhs.get().rank());
    // a zero meets the coefficient of a scaled tensor first: 0.0*(inf*A)
    // is (0.0*inf)*A
    if (!zero_number ||
        (!is_same<tensor_scalar_mul>(rhs) && !is_same<tensor_negative>(rhs)))
      return make_expression<tensor_scalar_mul>(std::forward<L>(lhs),
                                                std::forward<R>(rhs));
  }
  if (is_constant_one(lhs)) {
    return std::forward<R>(rhs);
  }
  // a kept zero tensor drops a factor that may be dropped: x*(0*inv(A))
  if (!number && is_zero_scaled(rhs) &&
      detail::may_drop<domain_traits<scalar_expression>>(lhs))
    return std::forward<R>(rhs);
  // (-c)*T -> -(c*T): a negative coefficient moves out as in scalar products,
  // so c(-1)*A is -A and c(-3)*A is -(3*A); a sum on either side gives its
  // sign as a product's factor does, and a scalar sum its numeric content.
  if (auto const c = numeric_operand<domain_traits<scalar_expression>>(lhs)) {
    auto rest = c->second * std::forward<R>(rhs);
    if (is_one(-c->first))
      return -std::move(rest);
    return domain_traits<scalar_expression>::make_constant(c->first) *
           std::move(rest);
  }
  // a tensor sum gives its content to a coefficient that is no number: a
  // number times one sum keeps the flat sum
  if (domain_traits<scalar_expression>::try_numeric(lhs)) {
    if (auto const t = flipped_sum<domain_traits<tensor_expression>>(rhs))
      return -(std::forward<L>(lhs) * *t);
  } else if (auto const t = tensor_detail::simplifier::sum_factor(rhs)) {
    return tensor_detail::simplifier::with_factor(
        t->first, std::forward<L>(lhs) * t->second);
  }

  auto &_rhs{rhs.template get<tensor_visitable_t>()};
  tensor_with_scalar_detail::simplifier::mul_base visitor(std::forward<L>(lhs),
                                                          std::forward<R>(rhs));
  return _rhs.accept(visitor);
}

// tensor × tensor_to_scalar — produces a tensor result via the
// `tensor_to_scalar_with_tensor_mul` node. Mirrors the depth of the
// tensor × scalar path: zero/one/wrapper short-circuits inline, with
// the no-fold case dispatching to the dedicated simplifier visitor
// for nested-mul collapse and scalar-coefficient bubbling.
//
// (See issue #145 for the user-facing gap this closes — diff already
// produces this node internally; user arithmetic now matches.)
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_to_scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  // a wrapped number is a scalar factor, so zero times inf is NaN here too
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs) &&
      domain_traits<tensor_to_scalar_expression>::try_numeric(rhs))
    return std::forward<L>(lhs) *
           rhs.template get<tensor_to_scalar_scalar_wrapper>().expr();
  if (is_same<tensor_to_scalar_zero>(rhs))
    return domain_traits<scalar_expression>::zero() * std::forward<L>(lhs);
  if (is_zero_tensor_term(lhs))
    return zero_term_times(expression_holder<tensor_to_scalar_expression>(rhs),
                           lhs);
  if (is_same<tensor_zero>(lhs) ||
      (is_kept_zero<domain_traits<tensor_to_scalar_expression>>(rhs) &&
       detail::may_drop<domain_traits<tensor_expression>>(lhs)))
    return zero_tensor_times<domain_traits<tensor_to_scalar_expression>>(
        rhs, zero_tensor_like(lhs), t2s_beside_zero);
  if (is_zero_scaled(lhs) &&
      detail::may_drop<domain_traits<tensor_to_scalar_expression>>(rhs))
    return std::forward<L>(lhs);
  if (is_same<tensor_to_scalar_one>(rhs)) {
    return std::forward<L>(lhs);
  }
  // Wrapper unwrap: a t2s that's a thin shell around a scalar should
  // not double-wrap — route through the existing tensor × scalar path
  // so its full simplifier (tensor_with_scalar) is reused.
  //
  // We don't `std::forward<R>(rhs)` here: `.expr()` returns a
  // `const expression_holder<scalar_expression>&` and so cannot be
  // moved from anyway. Keeping the unwrap parameter as an lvalue ref
  // documents this — moving would gain nothing.
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs)) {
    return std::forward<L>(lhs) *
           rhs.template get<tensor_to_scalar_scalar_wrapper>().expr();
  }
  if (auto product =
          tensor_with_tensor_to_scalar_detail::simplifier::scalar_factor_out(
              lhs, rhs))
    return std::move(*product);
  // a sum gives its sign and its numeric content as a product's factor does:
  // (2*B-2*A)*g is -2*((A-B)*g)
  if (auto const t = tensor_detail::simplifier::sum_factor(lhs))
    return tensor_detail::simplifier::with_factor(
        t->first, t->second * std::forward<R>(rhs));

  // `_lhs` references the object owned by `lhs`'s shared_ptr; we then
  // forward `lhs` into the visitor's constructor, which moves the
  // shared_ptr ownership. The referenced object remains alive at the
  // same address (the shared_ptr is moved, not the pointee), so
  // dereferencing `_lhs` after the forward is safe. This is the same
  // pattern used by the `(tensor, scalar)` overload above.
  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  tensor_with_tensor_to_scalar_detail::simplifier::mul_base visitor(
      std::forward<L>(lhs), std::forward<R>(rhs));
  return _lhs.accept(visitor);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_to_scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  return std::forward<R>(rhs) * std::forward<L>(lhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(div_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_constant_one(rhs)) {
    return std::forward<L>(lhs);
  }
  return lhs * pow(rhs, -get_scalar_one());
}

// tensor ÷ tensor_to_scalar — routed through `lhs × pow(rhs, -1)`, the
// same pattern used by the t2s ÷ t2s, t2s ÷ scalar, and scalar ÷ t2s
// overloads in tensor_to_scalar_operators.h. The result reuses the
// tensor × t2s mul path (#145) plus the t2s pow simplifier.
//
// CONTRACT: this overload depends on `pow(t2s, -1)` producing a regular
// `tensor_to_scalar_pow` node (not a dedicated reciprocal). See the
// matching CONTRACT NOTE above the t2s `pow(t2s, t2s)` overload in
// `tensor_to_scalar_std.h` — if you change the inverse representation
// here, also update that note and the lock-in tests it references.
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_to_scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(div_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_same<tensor_to_scalar_one>(rhs)) {
    return std::forward<L>(lhs);
  }
  // Wrapper unwrap: a t2s that's just a scalar in disguise should
  // route through the existing tensor ÷ scalar path so its full
  // simplifier is reused (no duplication of scalar-division logic).
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs)) {
    return std::forward<L>(lhs) /
           rhs.template get<tensor_to_scalar_scalar_wrapper>().expr();
  }
  // The t2s `pow(t2s, scalar)` overload (tensor_to_scalar_std.h:73)
  // already wraps a bare scalar in tensor_to_scalar_scalar_wrapper,
  // so we pass `-get_scalar_one()` directly rather than constructing
  // the wrapper here ourselves.
  return std::forward<L>(lhs) * pow(std::forward<R>(rhs), -get_scalar_one());
}

template <class T>
requires cas_number<T>
expression_holder<scalar_expression>
tag_invoke(make_constant_fn, std::type_identity<tensor_expression>, T &&v) {
  return tag_invoke(make_constant_fn{}, std::type_identity<scalar_expression>{},
                    std::forward<T>(v));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_TENSOR_OPERATORS_H
