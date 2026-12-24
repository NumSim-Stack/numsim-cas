#include <numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h>

#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor/skew_classification.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <algorithm>
#include <ranges>

namespace numsim::cas::t2s_rules {

namespace {
std::size_t transposed_factors(tensor_mul const &product) {
  return static_cast<std::size_t>(
      std::ranges::count_if(product.data(), [](tensor_holder const &f) {
        return is_same<permute_indices_wrapper>(f) &&
               f.get<permute_indices_wrapper>().indices() == sequence{2, 1};
      }));
}

// The transpose of a matrix product when it has fewer transposed factors,
// as trans(B)*trans(A) is trans(A*B); trace and norm read it instead.
std::optional<tensor_holder> with_fewer_transposes(tensor_holder const &e) {
  if (!is_same<tensor_mul>(e) || e.get().rank() != 2)
    return {};
  auto t = trans(e);
  if (!is_same<tensor_mul>(t) || transposed_factors(t.get<tensor_mul>()) >=
                                     transposed_factors(e.get<tensor_mul>()))
    return {};
  return t;
}
} // namespace

// ── dot / dot_product ────────────────────────────────────────────────
std::optional<t2s_holder> try_dot_product_zero(tensor_holder const &lhs,
                                               tensor_holder const &rhs) {
  if (is_same<tensor_zero>(lhs) || is_same<tensor_zero>(rhs))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_dot_zero(tensor_holder const &e) {
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_dot_negative(tensor_holder const &e) {
  if (is_same<tensor_negative>(e))
    return dot(e.get<tensor_negative>().expr());
  return {};
}

// ── trace ────────────────────────────────────────────────────────────
std::optional<t2s_holder> try_trace_zero(tensor_holder const &e) {
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_trace_identity(tensor_holder const &e) {
  // the caller asserts rank 2, so this is the Kronecker delta
  if (is_same<identity_tensor>(e)) {
    auto dim = e.get().dim();
    return domain_traits<tensor_to_scalar_expression>::from_scalar(
        make_scalar_constant(static_cast<int>(dim)));
  }
  return {};
}
std::optional<t2s_holder> try_trace_of_trans(tensor_holder const &e) {
  // only the {2,1} permutation is a transpose
  if (is_same<permute_indices_wrapper>(e)) {
    auto const &perm = e.get<permute_indices_wrapper>();
    if (perm.indices() == sequence{2, 1})
      return trace(perm.expr());
  }
  if (auto t = with_fewer_transposes(e))
    return trace(*t);
  return {};
}
std::optional<t2s_holder> try_trace_scalar_mul(tensor_holder const &e) {
  if (is_same<tensor_scalar_mul>(e)) {
    auto const &sm = e.get<tensor_scalar_mul>();
    return sm.expr_lhs() * trace(sm.expr_rhs());
  }
  return {};
}
std::optional<t2s_holder> try_trace_add(tensor_holder const &e) {
  if (is_same<tensor_add>(e)) {
    auto const &add = e.get<tensor_add>();
    t2s_holder r;
    if (add.coeff().is_valid())
      r = trace(add.coeff());
    for (auto const &child : add.symbol_map() | std::views::values) {
      if (r.is_valid())
        r = r + trace(child);
      else
        r = trace(child);
    }
    return r;
  }
  return {};
}
std::optional<t2s_holder> try_trace_negative(tensor_holder const &e) {
  if (is_same<tensor_negative>(e))
    return -trace(e.get<tensor_negative>().expr());
  return {};
}
std::optional<t2s_holder> try_trace_outer_product(tensor_holder const &e) {
  if (is_same<outer_product_wrapper>(e)) {
    auto const &op = e.get<outer_product_wrapper>();
    if (op.expr_lhs().get().rank() == 1 && op.expr_rhs().get().rank() == 1)
      return dot_product(op.expr_lhs(), sequence{1}, op.expr_rhs(),
                         sequence{1});
  }
  return {};
}

// ── norm ─────────────────────────────────────────────────────────────
std::optional<t2s_holder> try_norm_zero(tensor_holder const &e) {
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_norm_of_trans(tensor_holder const &e) {
  if (is_same<permute_indices_wrapper>(e)) {
    auto const &perm = e.get<permute_indices_wrapper>();
    if (perm.indices() == sequence{2, 1})
      return norm(perm.expr());
  }
  if (auto t = with_fewer_transposes(e))
    return norm(*t);
  return {};
}
std::optional<t2s_holder> try_norm_scalar_mul(tensor_holder const &e) {
  if (is_same<tensor_scalar_mul>(e)) {
    auto const &sm = e.get<tensor_scalar_mul>();
    return abs(sm.expr_lhs()) * norm(sm.expr_rhs());
  }
  return {};
}
std::optional<t2s_holder> try_norm_negative(tensor_holder const &e) {
  if (is_same<tensor_negative>(e))
    return norm(e.get<tensor_negative>().expr());
  return {};
}

// ── det ──────────────────────────────────────────────────────────────
std::optional<t2s_holder> try_det_zero(tensor_holder const &e) {
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_det_identity(tensor_holder const &e) {
  if (is_same<identity_tensor>(e))
    return make_expression<tensor_to_scalar_one>();
  return {};
}
std::optional<t2s_holder> try_det_singular(tensor_holder const &e) {
  // the predicate inv rejects with; reads the facts present when det is built
  if (is_provably_singular(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_det_chirality(tensor_holder const &e) {
  // a bare orthogonal tensor has det ±1 with unknown sign: no fold
  if (is_proper_rotation(e))
    return make_expression<tensor_to_scalar_one>();
  if (is_improper_rotation(e))
    return -make_expression<tensor_to_scalar_one>();
  return {};
}
std::optional<t2s_holder> try_det_inv(tensor_holder const &e) {
  // t2s division yields the canonical pow(det(A), -1)
  if (is_same<tensor_inv>(e)) {
    auto const &inner = e.get<tensor_inv>().expr();
    return make_expression<tensor_to_scalar_one>() / det(inner);
  }
  return {};
}
std::optional<t2s_holder> try_det_trans(tensor_holder const &e) {
  if (is_same<permute_indices_wrapper>(e)) {
    auto const &perm = e.get<permute_indices_wrapper>();
    if (perm.indices() == sequence{2, 1})
      return det(perm.expr());
  }
  return {};
}
std::optional<t2s_holder> try_det_outer_product(tensor_holder const &e) {
  // rank-1 matrix; at dim 1 u⊗v is just a scalar
  if (is_same<outer_product_wrapper>(e) && e.get().dim() >= 2)
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_det_scalar_mul(tensor_holder const &e) {
  if (is_same<tensor_scalar_mul>(e)) {
    auto const &sm = e.get<tensor_scalar_mul>();
    auto dim = static_cast<int>(sm.expr_rhs().get().dim());
    auto dim_expr = make_scalar_constant(dim);
    return pow(sm.expr_lhs(), std::move(dim_expr)) * det(sm.expr_rhs());
  }
  return {};
}
std::optional<t2s_holder> try_det_mul(tensor_holder const &e) {
  if (is_same<tensor_mul>(e)) {
    auto const &mul = e.get<tensor_mul>();
    t2s_holder r;
    if (mul.coeff().is_valid())
      r = det(mul.coeff());
    for (auto const &child : mul.data()) {
      if (r.is_valid())
        r = r * det(child);
      else
        r = det(child);
    }
    return r;
  }
  return {};
}
std::optional<t2s_holder> try_det_negative(tensor_holder const &e) {
  if (is_same<tensor_negative>(e)) {
    auto const &inner = e.get<tensor_negative>().expr();
    if (inner.get().dim() % 2 == 0)
      return det(inner);
    return -det(inner);
  }
  return {};
}

std::optional<t2s_holder> try_value_at_zero(t2s_holder const &e, int value) {
  return detail::fold_function_at_zero<
      domain_traits<tensor_to_scalar_expression>>(e, value);
}

template <typename Fn> std::optional<t2s_holder> fold(t2s_holder const &e) {
  return detail::apply_function_rules<traits, Fn>(e);
}

template std::optional<t2s_holder> fold<detail::fn_exp>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_log>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_sqrt>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_asinh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_acosh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_atanh>(t2s_holder const &);

namespace {
template <typename Entry> std::optional<t2s_holder> apply(t2s_holder const &e) {
  return detail::apply_rule<detail::rule_of<Entry, traits>, traits>(e);
}
} // namespace

std::optional<t2s_holder> try_exp_zero(t2s_holder const &e) {
  return apply<detail::value_at_zero<1>>(e);
}
std::optional<t2s_holder> try_exp_of_log(t2s_holder const &e) {
  return apply<detail::inverse_of<detail::fn_log>>(e);
}
std::optional<t2s_holder> try_log_of_exp(t2s_holder const &e) {
  return apply<detail::inverse_of<detail::fn_exp>>(e);
}
std::optional<t2s_holder> try_sqrt_zero(t2s_holder const &e) {
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<t2s_holder> try_sqrt_one(t2s_holder const &e) {
  return apply<detail::value_at_one<1>>(e);
}
std::optional<t2s_holder> try_sqrt_wrapper_one(t2s_holder const &e) {
  return apply<detail::value_at_one<1>>(e);
}
} // namespace numsim::cas::t2s_rules
