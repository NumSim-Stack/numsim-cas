#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/simplifier/simplifier_product.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/wrappers/inner_product_wrapper.h>
#include <numsim_cas/tensor/wrappers/outer_product_wrapper.h>
#include <numsim_cas/tensor/wrappers/simple_outer_product.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <algorithm>
#include <limits>
#include <ranges>

namespace numsim::cas {

bool domain_traits<tensor_expression>::has_no_sign(expr_holder_t const &e) {
  // a kept zero tensor has no sign
  if (detail::is_kept_zero_tensor(e))
    return true;
  auto const *scaled = detail::as<tensor_scalar_mul>(e);
  if (!scaled)
    return false;
  using scalar_traits = domain_traits<scalar_expression>;
  auto const v = scalar_traits::try_numeric(scaled->expr_lhs());
  return v ? detail::is_nan(*v) || *v == scalar_number{0}
           : detail::has_no_sign<scalar_traits>(scaled->expr_lhs());
}

expression_holder<tensor_expression>
domain_traits<tensor_expression>::nan_form(expr_holder_t const &like) {
  return make_expression<tensor_scalar_mul>(
      domain_traits<scalar_expression>::make_constant(
          scalar_number{std::numeric_limits<double>::quiet_NaN()}),
      make_expression<tensor_zero>(like.get().dim(), like.get().rank()));
}

bool domain_traits<tensor_expression>::is_nan_form(expr_holder_t const &e) {
  auto const *scaled = detail::as<tensor_scalar_mul>(e);
  if (!scaled || !is_same<tensor_zero>(scaled->expr_rhs()))
    return false;
  auto const v =
      domain_traits<scalar_expression>::try_numeric(scaled->expr_lhs());
  return v && detail::is_nan(*v);
}

expression_holder<tensor_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &e) {
  if (is_same<tensor_zero>(e))
    return e;

  // -(-x) = x
  if (is_same<tensor_negative>(e)) {
    return e.get<tensor_negative>().expr();
  }

  // a sum is stored flat: -S flips each term
  if (is_same<tensor_add>(e))
    return detail::negate_terms(e.get<tensor_add>());

  if (domain_traits<tensor_expression>::has_no_sign(e))
    return e;

  return make_expression<tensor_negative>(e);
}

namespace detail {
namespace {
using scalar_traits = domain_traits<scalar_expression>;
using t2s_traits = domain_traits<tensor_to_scalar_expression>;
using tensor_holder_t = expression_holder<tensor_expression>;

template <typename Holder> Holder times(Holder const &a, Holder const &b) {
  if (!a.is_valid())
    return b;
  return b.is_valid() ? a * b : a;
}

// The factors of a kept zero 0*f1*...*fn without its zero.
template <typename Traits>
typename Traits::expr_holder_t
without_zero(typename Traits::expr_holder_t const &kept) {
  using mul_type = typename Traits::mul_type;
  auto const &mul = kept.template get<mul_type>();
  if (mul.size() == 1)
    return mul.symbol_map().begin()->second;
  auto factors = make_expression<mul_type>(mul);
  factors.template get<mul_type>().set_coeff({});
  return factors;
}

} // namespace

bool holds_zero_operand(tensor_holder_t const &t) {
  auto const any = [](auto const &operands) {
    return std::ranges::any_of(operands, is_zero_like);
  };
  if (auto const *mul = as<tensor_mul>(t))
    return any(mul->data());
  if (auto const *outer = as<simple_outer_product>(t))
    return any(outer->data());
  if (auto const *outer = as<outer_product_wrapper>(t))
    return is_zero_like(outer->expr_lhs()) || is_zero_like(outer->expr_rhs());
  if (auto const *inner = as<inner_product_wrapper>(t))
    return is_zero_like(inner->expr_lhs()) || is_zero_like(inner->expr_rhs());
  return false;
}

bool keep_operands(tensor_holder_t const &t,
                   std::vector<tensor_holder_t> &kept) {
  if (may_drop<domain_traits<tensor_expression>>(t))
    return true;
  // a rank-2 factor of a single-contraction product leaves its shape
  if (auto const *mul = as<tensor_mul>(t)) {
    bool dropped{false};
    for (auto const &f : mul->data()) {
      if (f.get().rank() == 2)
        dropped = keep_operands(f, kept) || dropped;
      else
        kept.push_back(f);
    }
    return dropped;
  }
  // an operand of a contraction goes where the other has the shape
  if (auto const *inner = as<inner_product_wrapper>(t)) {
    auto const rank = t.get().rank();
    auto const &l = inner->expr_lhs();
    auto const &r = inner->expr_rhs();
    using traits = domain_traits<tensor_expression>;
    for (auto const *keep : {&r, &l}) {
      auto const &other = keep == &r ? l : r;
      if (keep->get().rank() == rank && may_drop<traits>(other)) {
        keep_operands(*keep, kept);
        return true;
      }
    }
  }
  kept.push_back(t);
  return false;
}

std::optional<tensor_holder_t> kept_beside_zero(tensor_holder_t const &t) {
  std::vector<tensor_holder_t> kept;
  if (!keep_operands(t, kept) || kept.empty())
    return std::nullopt;
  auto rest = std::move(kept.front());
  for (std::size_t i = 1; i < kept.size(); ++i)
    rest = std::move(rest) * kept[i];
  return rest;
}

void take_factor(zero_parts &parts, expression_holder<scalar_expression> f) {
  if (auto const v = scalar_traits::try_numeric(f);
      v && *v == scalar_number{0}) {
    parts.holds_zero = true;
    return;
  }
  if (is_kept_zero<scalar_traits>(f)) {
    parts.holds_zero = true;
    f = without_zero<scalar_traits>(f);
  }
  parts.scalar = times(parts.scalar, f);
}

void take_factor(zero_parts &parts,
                 expression_holder<tensor_to_scalar_expression> f) {
  if (auto const *w = as<tensor_to_scalar_scalar_wrapper>(f))
    return take_factor(parts, w->expr());
  if (is_kept_zero<t2s_traits>(f)) {
    parts.holds_zero = true;
    f = without_zero<t2s_traits>(f);
  }
  parts.t2s = times(parts.t2s, f);
}

namespace {
// The operands the kept zero of the parts keeps.
std::vector<tensor_holder_t> kept_operands(zero_parts const &p) {
  std::vector<tensor_holder_t> kept;
  for (auto const &t : p.tensors)
    keep_operands(t, kept);
  if (p.zero.is_valid())
    kept.push_back(p.zero);
  kept.insert(kept.end(), p.terms.begin(), p.terms.end());
  return kept;
}

void take_factors(zero_parts &parts, zero_parts const &term) {
  if (term.scalar.is_valid())
    take_factor(parts, term.scalar);
  if (term.t2s.is_valid())
    take_factor(parts, term.t2s);
  parts.holds_zero = parts.holds_zero || term.holds_zero;
}

// A zero times a sum R+k1+...+kn of kept zeros ki takes the factors of every
// term into one kept zero, as 0*(y*log(x)+0/z) is 0*log(x)/z, where the
// terms keep at most one set of operands, which keep their shape. Else the
// zero takes the factors of R, the operands of R get a kept zero of their own
// and the ki stay, as c*(r+k) is c*r+k. False for another t.
bool merge_kept_zero_terms(zero_parts &parts, tensor_holder_t const &t) {
  auto split = split_kept_zero_tensors(t);
  if (!split)
    return false;
  std::vector<zero_parts> terms;
  for (auto const &k : split->second)
    terms.push_back(read_zero_parts(k));
  if (split->first.is_valid())
    terms.push_back(read_zero_parts(split->first));
  // the terms that keep operands, one for each set of them
  std::vector<std::vector<tensor_holder_t>> kept;
  std::vector<bool> first(terms.size(), true);
  for (std::size_t i = 0; i < terms.size(); ++i) {
    auto operands = kept_operands(terms[i]);
    if (operands.empty())
      continue;
    first[i] = std::ranges::find(kept, operands) == kept.end();
    if (first[i])
      kept.push_back(std::move(operands));
  }
  if (kept.size() > 1) {
    zero_parts rest;
    if (split->first.is_valid())
      rest = std::move(terms.back());
    take_factors(parts, rest);
    parts.holds_zero = true;
    zero_parts operands;
    operands.dim = parts.dim;
    operands.rank = parts.rank;
    operands.tensors = std::move(rest.tensors);
    parts.terms.push_back(kept_zero_tensor(std::move(operands)));
    for (auto &k : split->second)
      parts.terms.push_back(std::move(k));
    return true;
  }
  for (std::size_t i = 0; i < terms.size(); ++i) {
    auto &term = terms[i];
    take_factors(parts, term);
    if (!first[i])
      continue;
    if (term.zero.is_valid())
      parts.zero = std::move(term.zero);
    for (auto &operand : term.tensors)
      parts.tensors.push_back(std::move(operand));
  }
  return true;
}
} // namespace

zero_parts read_zero_parts(tensor_holder_t t) {
  zero_parts parts;
  parts.dim = t.get().dim();
  parts.rank = t.get().rank();
  for (;;) {
    if (auto const *n = as<tensor_negative>(t)) {
      t = n->expr();
    } else if (auto const *m = as<tensor_scalar_mul>(t)) {
      take_factor(parts, m->expr_lhs());
      t = m->expr_rhs();
    } else if (auto const *g = as<tensor_to_scalar_with_tensor_mul>(t)) {
      take_factor(parts, g->expr_rhs());
      t = g->expr_lhs();
    } else if (auto const sum = tensor_detail::simplifier::sum_factor(t)) {
      take_factor(parts, scalar_traits::make_constant(sum->first));
      t = sum->second;
    } else {
      break;
    }
  }
  if (is_same<tensor_zero>(t)) {
    parts.holds_zero = true;
  } else if (merge_kept_zero_terms(parts, t)) {
  } else if (holds_zero_operand(t)) {
    parts.holds_zero = true;
    parts.zero = std::move(t);
  } else {
    parts.tensors.push_back(std::move(t));
  }
  return parts;
}

bool is_kept_zero_tensor(tensor_holder_t const &t) {
  // the zero sits in the outer factors or is the tensor itself; the walk
  // reads no sum, so most tensors leave at once
  for (auto const *e = &t;;) {
    if (auto const *n = as<tensor_negative>(*e)) {
      e = &n->expr();
    } else if (auto const *m = as<tensor_scalar_mul>(*e)) {
      auto const v = scalar_traits::try_numeric(m->expr_lhs());
      if ((v && *v == scalar_number{0}) ||
          is_kept_zero<scalar_traits>(m->expr_lhs()))
        return true;
      e = &m->expr_rhs();
    } else if (auto const *g = as<tensor_to_scalar_with_tensor_mul>(*e)) {
      if (is_kept_zero<t2s_traits>(g->expr_rhs()) ||
          (is_same<tensor_to_scalar_scalar_wrapper>(g->expr_rhs()) &&
           t2s_traits::wraps_kept_zero(g->expr_rhs())))
        return true;
      e = &g->expr_lhs();
    } else {
      return is_zero_like(*e);
    }
  }
}

std::optional<zero_parts> kept_zero_parts(tensor_holder_t const &t) {
  if (is_kept_zero_tensor(t))
    return read_zero_parts(t);
  return std::nullopt;
}

tensor_holder_t kept_zero_tensor(zero_parts parts) {
  if (!parts.terms.empty()) {
    auto terms = std::move(parts.terms);
    parts.terms.clear();
    auto out = kept_zero_tensor(std::move(parts));
    for (auto &term : terms)
      out = std::move(out) + std::move(term);
    return out;
  }
  std::vector<tensor_holder_t> operands;
  bool dropped{false};
  for (auto const &t : parts.tensors)
    dropped = keep_operands(t, operands) || dropped;
  auto const zero = scalar_traits::make_constant(scalar_number{0});
  // the factors the zero keeps, the zero among them: 0*s as a scalar, the
  // rest of the tensor-to-scalar factors g
  expression_holder<scalar_expression> kept;
  expression_holder<tensor_to_scalar_expression> g;
  if (parts.t2s.is_valid()) {
    auto const all = parts.scalar.is_valid()
                         ? t2s_traits::from_scalar(parts.scalar) * parts.t2s
                         : parts.t2s;
    auto const k =
        kept_zero<t2s_traits>(t2s_traits::make_constant(scalar_number{0}), all);
    if (auto const *w = as<tensor_to_scalar_scalar_wrapper>(k)) {
      kept = w->expr();
    } else if (auto const v = t2s_traits::try_numeric(k)) {
      kept = scalar_traits::make_constant(*v);
    } else {
      auto [s, rest] = tensor_to_scalar_detail::simplifier::scalar_factor(k);
      kept = s.is_valid() ? s : zero;
      if (!is_same<tensor_to_scalar_one>(rest))
        g = std::move(rest);
    }
  } else {
    kept = parts.scalar.is_valid()
               ? kept_zero<scalar_traits>(zero, parts.scalar)
               : zero;
  }
  auto const v = scalar_traits::try_numeric(kept);
  auto const shape = parts.zero.is_valid()
                         ? parts.zero
                         : make_expression<tensor_zero>(parts.dim, parts.rank);
  if (v && is_nan(*v))
    return domain_traits<tensor_expression>::nan_form(shape);
  if (operands.empty() || parts.zero.is_valid()) {
    auto body = g.is_valid()
                    ? make_expression<tensor_to_scalar_with_tensor_mul>(
                          shape, std::move(g))
                    : shape;
    if (v)
      return body;
    return make_expression<tensor_scalar_mul>(
        is_kept_zero<scalar_traits>(kept) ? without_zero<scalar_traits>(kept)
                                          : kept,
        std::move(body));
  }
  tensor_holder_t product;
  if (!dropped && parts.tensors.size() == 1) {
    product = parts.tensors.front();
  } else {
    for (auto const &t : operands)
      product = times(product, t);
    // a product that gives factors of its own takes them to the zero
    auto more = read_zero_parts(product);
    if (more.scalar.is_valid() || more.t2s.is_valid() || more.holds_zero ||
        &more.tensors.front().get() != &product.get()) {
      if (parts.scalar.is_valid())
        take_factor(more, parts.scalar);
      if (parts.t2s.is_valid())
        take_factor(more, parts.t2s);
      return kept_zero_tensor(std::move(more));
    }
  }
  if (g.is_valid())
    product = make_expression<tensor_to_scalar_with_tensor_mul>(
        std::move(product), std::move(g));
  // the exact zero: a double among the factors leaves no kind
  if (v) {
    kept = zero;
  } else if (auto const *mul = as<scalar_mul>(kept)) {
    if (auto const c = scalar_traits::try_numeric(mul->coeff());
        c && !is_exact(*c)) {
      auto exact = make_expression<scalar_mul>(*mul);
      exact.get<scalar_mul>().set_coeff(zero);
      kept = std::move(exact);
    }
  }
  return make_expression<tensor_scalar_mul>(std::move(kept),
                                            std::move(product));
}

std::optional<std::pair<tensor_holder_t, std::vector<tensor_holder_t>>>
split_kept_zero_tensors(tensor_holder_t const &t) {
  auto const *add = as<tensor_add>(t);
  if (!add)
    return std::nullopt;
  std::vector<tensor_holder_t> keys, zeros;
  for (auto const &[key, term] : add->symbol_map())
    if (is_kept_zero_tensor(term)) {
      keys.push_back(key);
      zeros.push_back(term);
    }
  if (zeros.empty())
    return std::nullopt;
  // the rest is the sum without the kept zeros, copied, not rebuilt
  tensor_holder_t rest;
  if (keys.size() < add->symbol_map().size() || add->coeff().is_valid()) {
    rest = make_expression<tensor_add>(*add);
    for (auto const &key : keys)
      rest.get<tensor_add>().erase_term(key);
    rest = finalize_add<domain_traits<tensor_expression>>(std::move(rest));
  }
  return std::pair{std::move(rest), std::move(zeros)};
}

std::optional<tensor_holder_t> kept_zero_in_shape(tensor_holder_t const &k,
                                                  std::size_t rank) {
  auto parts = read_zero_parts(k);
  if (!parts.tensors.empty() || parts.zero.is_valid() || !parts.terms.empty()) {
    if (k.get().rank() == rank)
      return k;
    return std::nullopt;
  }
  parts.rank = rank;
  return kept_zero_tensor(std::move(parts));
}

namespace {
template <typename Traits>
std::optional<tensor_holder_t>
kept_zeros_times(typename Traits::expr_holder_t const &s,
                 tensor_holder_t const &t) {
  if (auto split = split_kept_zeros<Traits>(s)) {
    auto out = split->first * t;
    for (auto const &z : split->second) {
      zero_parts parts;
      parts.dim = t.get().dim();
      parts.rank = t.get().rank();
      take_factor(parts, z);
      out = std::move(out) + kept_zero_tensor(std::move(parts));
    }
    return out;
  }
  // a zero s makes one kept zero of the product
  if (is_zero_number<Traits>(s) || is_kept_zero<Traits>(s))
    return std::nullopt;
  auto split = split_kept_zero_tensors(t);
  if (!split)
    return std::nullopt;
  auto out = s * (split->first.is_valid() ? split->first : zero_tensor_like(t));
  for (auto const &k : split->second)
    out = std::move(out) + k;
  return out;
}
} // namespace

std::optional<tensor_holder_t>
kept_zeros_times(expression_holder<scalar_expression> const &s,
                 tensor_holder_t const &t) {
  return kept_zeros_times<scalar_traits>(s, t);
}

std::optional<tensor_holder_t>
kept_zeros_times(expression_holder<tensor_to_scalar_expression> const &s,
                 tensor_holder_t const &t) {
  return kept_zeros_times<t2s_traits>(s, t);
}
} // namespace detail

} // namespace numsim::cas
