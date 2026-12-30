#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h>

#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/simplifier/tensor_function_rules.h>
#include <numsim_tenscas/tensor/skew_classification.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/term_order.h>

#include <algorithm>
#include <limits>
#include <ranges>

namespace numsim::tenscas::t2s_rules {

namespace {
bool is_transpose(tensor_holder const &e) {
  return is_same<permute_indices_wrapper>(e) &&
         e.get<permute_indices_wrapper>().indices() == sequence{2, 1};
}

// The transposes in e, through the signs, factors, powers, inverses, products
// and sums that trans() rewrites.
std::size_t transposed_atoms(tensor_holder const &e) {
  if (is_transpose(e))
    return 1 + transposed_atoms(e.get<permute_indices_wrapper>().expr());
  if (auto const *n = detail::as<tensor_negative>(e))
    return transposed_atoms(n->expr());
  if (auto const *m = detail::as<tensor_scalar_mul>(e))
    return transposed_atoms(m->expr_rhs());
  if (auto const *m = detail::as<tensor_to_scalar_with_tensor_mul>(e))
    return transposed_atoms(m->expr_lhs());
  if (auto const *p = detail::as<tensor_pow>(e))
    return transposed_atoms(p->expr_lhs());
  if (auto const *v = detail::as<tensor_inv>(e))
    return transposed_atoms(v->expr());
  if (auto const *m = detail::as<tensor_mul>(e)) {
    std::size_t n{0};
    for (auto const &f : m->data())
      n += transposed_atoms(f);
    return n;
  }
  if (auto const *a = detail::as<tensor_add>(e)) {
    std::size_t n{a->coeff().is_valid() ? transposed_atoms(a->coeff()) : 0};
    for (auto const &t : a->symbol_map() | std::views::values)
      n += transposed_atoms(t);
    return n;
  }
  return 0;
}

bool rewritten_by_trans(tensor_holder const &e) {
  return is_transpose(e) || is_same<tensor_negative>(e) ||
         is_same<tensor_scalar_mul>(e) ||
         is_same<tensor_to_scalar_with_tensor_mul>(e) ||
         is_same<tensor_pow>(e) || is_same<tensor_mul>(e) ||
         is_same<tensor_add>(e) || is_same<tensor_inv>(e);
}

// tr, norm and det do not change under transposition, so they read e or
// trans(e), whichever has fewer transposes, the first in the structural
// order on a tie. A strict order: the choice of trans(e) keeps it.
std::optional<tensor_holder> transpose_if_simpler(tensor_holder const &e) {
  if (e.get().rank() != 2 || !rewritten_by_trans(e))
    return {};
  auto t = trans(e);
  auto const ne = transposed_atoms(e);
  auto const nt = transposed_atoms(t);
  if (nt < ne || (nt == ne && structural_term_order{}.less(t, e)))
    return t;
  return {};
}
} // namespace

// ── dot / dot_product ────────────────────────────────────────────────
namespace {
// A NaN tensor (nan*zero_tensor) contracts to NaN, as trace and det of it
// fold; a zero operand does not hide it.
t2s_holder nan_value() {
  return domain_traits<tensor_to_scalar_expression>::make_constant(
      scalar_number{std::numeric_limits<double>::quiet_NaN()});
}

// c*I for a number or t2s factor c of the rank-2 identity
struct identity_multiple {
  expression_holder<scalar_expression> scalar;
  t2s_holder t2s;

  t2s_holder times(t2s_holder value) const {
    if (t2s.is_valid())
      value = t2s * std::move(value);
    if (scalar.is_valid())
      value = scalar * std::move(value);
    return value;
  }
};

std::optional<identity_multiple> as_identity_multiple(tensor_holder e) {
  identity_multiple m;
  bool negative{false};
  while (true) {
    if (auto const *n = detail::as<tensor_negative>(e)) {
      negative = !negative;
      e = n->expr();
    } else if (auto const *k = detail::as<tensor_scalar_mul>(e)) {
      m.scalar = m.scalar.is_valid() ? m.scalar * k->expr_lhs() : k->expr_lhs();
      e = k->expr_rhs();
    } else if (auto const *w =
                   detail::as<tensor_to_scalar_with_tensor_mul>(e)) {
      m.t2s = m.t2s.is_valid() ? m.t2s * w->expr_rhs() : w->expr_rhs();
      e = w->expr_lhs();
    } else {
      break;
    }
  }
  if (!is_same<identity_tensor>(e) || e.get().rank() != 2)
    return std::nullopt;
  if (negative)
    m.scalar = m.scalar.is_valid() ? -m.scalar
                                   : -domain_traits<scalar_expression>::one();
  return m;
}
} // namespace

// I:X = tr(X) for either operand order and index order, I being symmetric
std::optional<t2s_holder> try_dot_product_identity(tensor_holder const &lhs,
                                                   tensor_holder const &rhs) {
  if (lhs.get().rank() != 2 || rhs.get().rank() != 2)
    return std::nullopt;
  if (auto const m = as_identity_multiple(lhs))
    return m->times(trace(rhs));
  if (auto const m = as_identity_multiple(rhs))
    return m->times(trace(lhs));
  return std::nullopt;
}
// (c*I):(c*I) = c*c*dim
std::optional<t2s_holder> try_dot_identity(tensor_holder const &e) {
  if (e.get().rank() != 2)
    return std::nullopt;
  if (auto const m = as_identity_multiple(e))
    return m->times(m->times(trace(
        make_expression<identity_tensor>(e.get().dim(), std::size_t{2}))));
  return std::nullopt;
}

std::optional<t2s_holder> try_dot_product_zero(tensor_holder const &lhs,
                                               tensor_holder const &rhs) {
  if (detail::is_nan_form<domain_traits<tensor_expression>>(lhs) ||
      detail::is_nan_form<domain_traits<tensor_expression>>(rhs))
    return nan_value();
  if (is_same<tensor_zero>(lhs) || is_same<tensor_zero>(rhs))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_dot_zero(tensor_holder const &e) {
  if (detail::is_nan_form<domain_traits<tensor_expression>>(e))
    return nan_value();
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
// -A and a sum read as -(S') give their sign up, so dot(S) = dot(-S)
std::optional<t2s_holder> try_dot_negative(tensor_holder const &e) {
  if (auto const u =
          detail::unsigned_operand<domain_traits<tensor_expression>>(e))
    return dot(*u);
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
  if (auto t = transpose_if_simpler(e))
    return trace(*t);
  return {};
}
// tr(B:C) with both result slots in one factor is (I:factor):other; a partial
// trace of I:C itself contracts the pair with the first slot
std::optional<t2s_holder> try_trace_contraction(tensor_holder const &e) {
  auto const *ip = detail::as<inner_product_wrapper>(e);
  if (!ip)
    return std::nullopt;
  auto const &b = ip->expr_lhs();
  auto const &c = ip->expr_rhs();
  auto const free_slots = [](tensor_holder const &f, sequence const &used) {
    sequence out;
    for (std::size_t k = 0; k < f.get().rank(); ++k)
      if (std::ranges::find(used, k) == used.end())
        out.push_back(k);
    return out;
  };
  auto const free_b = free_slots(b, ip->indices_lhs());
  auto const free_c = free_slots(c, ip->indices_rhs());
  auto const identity = [&] {
    return make_expression<identity_tensor>(e.get().dim(), std::size_t{2});
  };
  if (free_b.empty() && is_same<identity_tensor>(b) && b.get().rank() == 2) {
    if (std::ranges::find(ip->indices_rhs(), 0u) != ip->indices_rhs().end())
      return std::nullopt;
    return trace(
        inner_product(identity(), sequence{1, 2}, c, sequence{free_c}));
  }
  if (!free_b.empty() && !free_c.empty())
    return std::nullopt;
  bool const in_b = free_c.empty();
  auto const &factor = in_b ? b : c;
  auto const &traced = in_b ? free_b : free_c;
  sequence rest;
  for (auto const k : in_b ? ip->indices_lhs() : ip->indices_rhs())
    rest.push_back(k - (k > traced[0] ? 1 : 0) - (k > traced[1] ? 1 : 0));
  auto contracted =
      inner_product(identity(), sequence{1, 2}, factor, sequence{traced});
  if (in_b)
    return dot_product(contracted, std::move(rest), c,
                       sequence{ip->indices_rhs()});
  return dot_product(b, sequence{ip->indices_lhs()}, contracted,
                     std::move(rest));
}
std::optional<t2s_holder> try_trace_scalar_mul(tensor_holder const &e) {
  if (auto const *m = detail::as<tensor_to_scalar_with_tensor_mul>(e))
    return m->expr_rhs() * trace(m->expr_lhs());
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
  if (detail::is_nan_form<domain_traits<tensor_expression>>(e))
    return nan_value();
  if (is_same<tensor_zero>(e))
    return make_expression<tensor_to_scalar_zero>();
  return {};
}
std::optional<t2s_holder> try_norm_of_trans(tensor_holder const &e) {
  if (auto t = transpose_if_simpler(e))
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
// -A as (-1, A), and a sum as c*S for its sign and numeric content c
std::optional<std::pair<scalar_number, tensor_holder>>
without_number(tensor_holder const &e) {
  if (auto const *minus = detail::as<tensor_negative>(e))
    return std::pair{scalar_number{-1}, minus->expr()};
  return tensor_detail::simplifier::sum_factor(e);
}
// norm(c*S) = |c|*norm(S)
std::optional<t2s_holder> try_norm_negative(tensor_holder const &e) {
  auto const u = without_number(e);
  if (!u)
    return {};
  auto const k = u->first.abs();
  return is_one(k)
             ? norm(u->second)
             : domain_traits<tensor_to_scalar_expression>::make_constant(k) *
                   norm(u->second);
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
// det of a tensor without an inverse, for every operand: zero times the
// numbers of the operand, which join first, so det(inf*S) is NaN.
t2s_holder zero_det(tensor_holder const &e) {
  using tensor_traits = domain_traits<tensor_expression>;
  if (tensor_traits::is_nan_form(domain_traits<scalar_expression>::zero() * e))
    return domain_traits<tensor_to_scalar_expression>::make_constant(
        scalar_number{std::numeric_limits<double>::quiet_NaN()});
  return make_expression<tensor_to_scalar_zero>();
}
std::optional<t2s_holder> try_det_singular(tensor_holder const &e) {
  // the predicate inv rejects with; reads the facts present when det is built
  if (is_provably_singular(e))
    return zero_det(e);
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
  if (auto t = transpose_if_simpler(e))
    return det(*t);
  return {};
}
std::optional<t2s_holder> try_det_outer_product(tensor_holder const &e) {
  // rank-1 matrix; at dim 1 u⊗v is just a scalar. The fold drops u and v.
  if (is_same<outer_product_wrapper>(e) && e.get().dim() >= 2)
    return zero_det(e);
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
// det(c*S) = pow(c,dim)*det(S)
std::optional<t2s_holder> try_det_negative(tensor_holder const &e) {
  auto const u = without_number(e);
  if (!u)
    return {};
  auto const dim = static_cast<int>(u->second.get().dim());
  if (is_one(-u->first))
    return dim % 2 == 0 ? det(u->second) : -det(u->second);
  return pow(domain_traits<scalar_expression>::make_constant(u->first),
             make_scalar_constant(dim)) *
         det(u->second);
}

std::optional<t2s_holder> try_value_at_zero(t2s_holder const &e, int value) {
  return detail::fold_function_at_zero<
      domain_traits<tensor_to_scalar_expression>>(e, value);
}

template <typename Fn> std::optional<t2s_holder> fold(t2s_holder const &e) {
  // A function of a number or a wrapped scalar is the wrapped scalar
  // function, as pow(w(s), w(t)) is w(pow(s,t)): the form its print reads as.
  if (auto const s = tensor_to_scalar_detail::simplifier::wrapped_scalar(e);
      s.is_valid())
    return traits::from_scalar(scalar_rules::make_function<Fn>(s));
  return detail::apply_function_rules<traits, Fn>(e);
}

template std::optional<t2s_holder> fold<detail::fn_exp>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_log>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_sqrt>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_sinh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_cosh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_tanh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_asinh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_acosh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_atanh>(t2s_holder const &);
template std::optional<t2s_holder> fold<detail::fn_hypot1>(t2s_holder const &);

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
} // namespace numsim::tenscas::t2s_rules
