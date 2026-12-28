#include <numsim_cas/core/simplifier/sum_form.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/simplifier/tensor_sum_form.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

namespace numsim::cas {

namespace {

using tensor_traits = domain_traits<tensor_expression>;
using scalar_traits = domain_traits<scalar_expression>;
using tensor_holder_t = expression_holder<tensor_expression>;
using tensor_form = normal_form_traits<tensor_traits>;

// A projector contraction P:A of one of the four kinds, or its negation.
struct projector_term {
  ProjKind kind;
  tensor_holder_t argument;
  bool negated;
};

std::optional<projector_term> projector_term_of(tensor_holder_t const &t) {
  auto const *negative = detail::as<tensor_negative>(t);
  auto const info = as_projector_contraction(negative ? negative->expr() : t);
  if (!info)
    return std::nullopt;
  auto const kind = classify(*info->proj);
  if (kind == ProjKind::Other)
    return std::nullopt;
  return projector_term{kind, info->argument, negative != nullptr};
}

// c*(-T), c*(d*T) and -(0), which the operators never build, as they build
// them: -(c*T), (d*c)*T and 0.
tensor_holder_t as_built(tensor_holder_t e) {
  if (auto const *mul = detail::as<tensor_scalar_mul>(e);
      mul && (is_same<tensor_negative>(mul->expr_rhs()) ||
              is_same<tensor_scalar_mul>(mul->expr_rhs())))
    return mul->expr_lhs() * mul->expr_rhs();
  if (auto const *negative = detail::as<tensor_negative>(e);
      negative && is_same<tensor_zero>(negative->expr()))
    return negative->expr();
  return e;
}

} // namespace

namespace {
// A coefficient c*S of a number and one sum, as the product stores a sum
// with numeric content, read as the flat sum of c*t: like terms join their
// coefficients term by term, and scale takes the content out again. Only
// for terms defined everywhere: the join must not cancel a term that may
// have no value, as the scalar sum does not for c*S.
expression_holder<scalar_expression>
flat_coefficient(expression_holder<scalar_expression> c) {
  using form = normal_form_traits<scalar_traits>;
  if (auto const *negative = detail::as<scalar_negative>(c)) {
    auto flat = flat_coefficient(negative->expr());
    return flat == negative->expr() ? c : -flat;
  }
  auto const *mul = detail::as<scalar_mul>(c);
  if (!mul || mul->size() != 1 || !mul->coeff().is_valid())
    return c;
  auto const k = form::plain_number(mul->coeff());
  auto const *sum = detail::as<scalar_add>(mul->symbol_map().begin()->second);
  if (!k || is_one(*k) || !sum || !form::plain(*sum) ||
      !std::ranges::all_of(sum->symbol_map() | std::views::values,
                           scalar_traits::defined))
    return c;
  return form::with_content(*k, *sum);
}
} // namespace

tensor_form::split_term tensor_form::split(holder_t const &term) {
  if (auto const *negative = detail::as<tensor_negative>(term)) {
    auto s = split(negative->expr());
    s.negated = !s.negated;
    return s;
  }
  // a kept zero s*zero_tensor is a term of its own: it joins only itself
  if (detail::is_zero_tensor_term(term))
    return {get_scalar_one(), term};
  if (auto const *mul = detail::as<tensor_scalar_mul>(term)) {
    auto s = split(mul->expr_rhs());
    s.coeff = flat_coefficient(mul->expr_lhs() * s.coeff);
    return s;
  }
  return {get_scalar_one(), term};
}

void tensor_form::join(split_term &x, split_term const &y) {
  if (x.negated == y.negated) {
    x.coeff = x.coeff + y.coeff;
  } else {
    x.coeff = x.negated ? y.coeff - x.coeff : x.coeff - y.coeff;
    x.negated = false;
  }
}

bool tensor_form::is_zero(split_term const &s) {
  auto const v = scalar_traits::try_numeric(s.coeff);
  return v && *v == scalar_number{0};
}

tensor_holder_t tensor_form::scale(split_term const &s) {
  auto const *negative = detail::as<scalar_negative>(s.coeff);
  auto body = negative ? -(negative->expr() * s.core) : s.coeff * s.core;
  return s.negated ? -body : body;
}

tensor_holder_t tensor_form::cancelled(split_term const &s) {
  // a kept zero minus itself is itself, as 0*e - 0*e is 0*e
  if (detail::is_zero_tensor_term(s.core))
    return s.core;
  if (detail::may_drop<domain_traits<tensor_expression>>(s.core))
    return {};
  return scale(s);
}

namespace {
// Calls on_scalar and on_t2s on the scalar and tensor-to-scalar factors of a
// tensor term, read through its sign and scalings: x*s*A gives x and s,
// log(tr(A))*zero_tensor log(tr(A)).
template <typename OnScalar, typename OnT2s>
void read_factors(tensor_holder_t e, OnScalar const &on_scalar,
                  OnT2s const &on_t2s) {
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  for (;;) {
    if (auto const *n = detail::as<tensor_negative>(e)) {
      e = n->expr();
    } else if (auto const *m = detail::as<tensor_scalar_mul>(e)) {
      detail::for_each_factor<scalar_traits>(m->expr_lhs(), on_scalar);
      e = m->expr_rhs();
    } else if (auto const *g =
                   detail::as<tensor_to_scalar_with_tensor_mul>(e)) {
      detail::for_each_factor<t2s_traits>(g->expr_rhs(), on_t2s);
      e = g->expr_lhs();
    } else {
      return;
    }
  }
}

void read_factors(
    tensor_holder_t const &e,
    std::vector<expression_holder<scalar_expression>> &scalars,
    std::vector<expression_holder<tensor_to_scalar_expression>> &t2s) {
  read_factors(
      e, [&scalars](auto const &f) { scalars.push_back(f); },
      [&t2s](auto const &f) { t2s.push_back(f); });
}
} // namespace

bool tensor_form::zero_term(holder_t const &t) {
  return detail::is_zero_tensor_term(t);
}

bool tensor_form::may_hold_covered(tensor_add const &sum, holder_t const &t) {
  // s*zero_tensor is found under its core, the zero tensor
  return sum.may_hold<tensor_to_scalar_with_tensor_mul>() ||
         sum.find_like(detail::zero_tensor_like(t), zero_term) !=
             sum.symbol_map().end();
}

void tensor_form::factor_hashes(holder_t const &t,
                                std::vector<std::size_t> &out) {
  auto const take = [&out](auto const &f) {
    out.push_back(f.get().hash_value());
  };
  read_factors(t, take, take);
}

bool tensor_form::covers(holder_t const &zero, holder_t const &t) {
  std::vector<expression_holder<scalar_expression>> zs, ts;
  std::vector<expression_holder<tensor_to_scalar_expression>> zg, tg;
  read_factors(zero, zs, zg);
  read_factors(t, ts, tg);
  auto const within = [](auto const &part, auto const &whole) {
    return std::ranges::all_of(part, [&](auto const &f) {
      return std::ranges::find(whole, f) != whole.end();
    });
  };
  return within(zs, ts) && within(zg, tg);
}

namespace {
// The exact number in the coefficient of a term; nothing for a term that
// leaves the sum without content: a number times a sum, or a coefficient
// that is not exact, is 0 or keeps a number as a factor.
std::optional<scalar_number> plain_coefficient(tensor_holder_t const &term) {
  using scalar_form = normal_form_traits<scalar_traits>;
  if (auto const *negative = detail::as<tensor_negative>(term)) {
    auto c = plain_coefficient(negative->expr());
    if (c)
      c = -*c;
    return c;
  }
  if (is_same<tensor_add>(term))
    return std::nullopt;
  auto const *mul = detail::as<tensor_scalar_mul>(term);
  if (!mul)
    return scalar_number{1};
  auto const &c = mul->expr_lhs();
  auto const &body = mul->expr_rhs();
  if (is_same<tensor_negative>(body) || is_same<tensor_scalar_mul>(body))
    return std::nullopt;
  if (scalar_traits::try_numeric(c))
    return is_same<tensor_add>(body) ? std::nullopt
                                     : scalar_form::plain_number(c);
  auto const *product = detail::as<scalar_mul>(c);
  if (!product)
    return is_same<scalar_negative>(c) ? std::nullopt
                                       : std::optional{scalar_number{1}};
  if (std::ranges::any_of(product->symbol_map() | std::views::values,
                          [](auto const &f) {
                            return scalar_traits::try_numeric(f).has_value();
                          }))
    return std::nullopt;
  if (!product->coeff().is_valid())
    return scalar_number{1};
  return scalar_form::plain_number(product->coeff());
}

// The term with its coefficient times the exact number k other than 0, as
// the operators build it.
tensor_holder_t scaled_term(tensor_holder_t const &term,
                            scalar_number const &k) {
  if (auto const *negative = detail::as<tensor_negative>(term))
    return scaled_term(negative->expr(), -k);
  return scalar_traits::make_constant(k) * term;
}

// Whether the number in the coefficient of a term is a 64-bit integer, or 1.
bool integer_coefficient(tensor_holder_t const &term) {
  if (auto const *negative = detail::as<tensor_negative>(term))
    return integer_coefficient(negative->expr());
  auto const *mul = detail::as<tensor_scalar_mul>(term);
  if (!mul)
    return true;
  auto const *product = detail::as<scalar_mul>(mul->expr_lhs());
  if (product && !product->coeff().is_valid())
    return true;
  auto const c =
      scalar_traits::try_numeric(product ? product->coeff() : mul->expr_lhs());
  return !c || std::holds_alternative<std::int64_t>(c->raw());
}
} // namespace

std::optional<scalar_number>
tensor_form::content_number(tensor_add const &sum) {
  if (sum.coeff().is_valid())
    return std::nullopt;
  scalar_number g{0};
  bool whole{false};
  for (auto const &term : sum.symbol_map() | std::views::values) {
    // At a content of 1 only a fraction can lower it: the terms are then
    // only scanned for one, and the sum is read again as a whole.
    if (!whole && is_one(g)) {
      if (integer_coefficient(term))
        continue;
      whole = true;
      g = scalar_number{0};
      for (auto const &t : sum.symbol_map() | std::views::values) {
        auto const c = plain_coefficient(t);
        if (!c)
          return std::nullopt;
        detail::join_content(g, *c);
      }
      break;
    }
    auto const c = plain_coefficient(term);
    if (!c)
      return std::nullopt;
    detail::join_content(g, *c);
  }
  // S and g*S' become one form and cancel against each other: only where
  // no term can lack a value, so that no such term is dropped.
  if (is_one(g) || !std::ranges::all_of(sum.symbol_map() | std::views::values,
                                        tensor_traits::defined))
    return std::nullopt;
  return g;
}

std::optional<std::pair<scalar_number, tensor_holder_t>>
tensor_form::content(tensor_add const &sum) {
  auto const g = content_number(sum);
  if (!g)
    return std::nullopt;
  return std::pair{*g, with_content(scalar_number{1} / *g, sum)};
}

bool tensor_form::plain(tensor_add const &sum) {
  return !sum.coeff().is_valid() &&
         std::ranges::all_of(sum.symbol_map() | std::views::values,
                             [](holder_t const &t) {
                               return plain_coefficient(t).has_value();
                             });
}

// The cores stay distinct, so the sum is filled without a search.
tensor_holder_t tensor_form::with_content(scalar_number const &g,
                                          tensor_add const &sum) {
  auto scaled{detail::make_empty_like(sum)};
  auto &tree{scaled.template get<tensor_add>()};
  for (auto const &term : sum.symbol_map() | std::views::values)
    tree.push_back(scaled_term(term, g));
  tree.invalidate_hash();
  return scaled;
}

namespace tensor_rules {

bool projector_pair::classify(holder const &t) {
  return projector_term_of(t).has_value();
}

std::vector<holder> projector_pair::partners(holder const &t) {
  auto const term = projector_term_of(t);
  if (!term)
    return {};
  std::vector<holder> terms;
  for (auto const kind :
       {ProjKind::Sym, ProjKind::Skew, ProjKind::Vol, ProjKind::Dev}) {
    if (!addition_rule(term->kind, kind) && !is_identity_sum(term->kind, kind))
      continue;
    auto partner = apply_projection(kind, term->argument);
    terms.push_back(term->negated
                        ? make_expression<tensor_negative>(std::move(partner))
                        : std::move(partner));
  }
  return terms;
}

std::optional<detail::rule_match<holder>>
projector_pair::match(holder const &a, holder const &b) {
  auto const x = projector_term_of(a);
  auto const y = projector_term_of(b);
  if (!x || !y || x->negated != y->negated || x->argument != y->argument)
    return std::nullopt;
  holder sum;
  if (auto const kind = addition_rule(x->kind, y->kind))
    sum = apply_projection(*kind, x->argument);
  else if (is_identity_sum(x->kind, y->kind))
    sum = x->argument;
  else
    return std::nullopt;
  return detail::folds_to(x->negated ? -sum : std::move(sum));
}

} // namespace tensor_rules

namespace tensor_detail::simplifier {

expression_holder<tensor_expression>
add_terms(expression_holder<tensor_expression> &&lhs,
          expression_holder<tensor_expression> const &rhs) {
  auto l = as_built(std::move(lhs));
  auto r = as_built(rhs);
  if (is_same<tensor_zero>(l))
    return r;
  if (is_same<tensor_zero>(r))
    return l;
  return detail::add_terms<tensor_traits>(std::move(l), r);
}

expression_holder<tensor_expression>
sub_terms(expression_holder<tensor_expression> &&lhs,
          expression_holder<tensor_expression> const &rhs) {
  auto l = as_built(std::move(lhs));
  auto r = as_built(rhs);
  if (is_same<tensor_zero>(r))
    return l;
  if (is_same<tensor_zero>(l))
    return -r;
  return detail::sub_terms<tensor_traits>(std::move(l), r);
}

std::optional<std::pair<scalar_number, sum_holder>>
sum_factor(sum_holder const &e) {
  return detail::sum_operand<tensor_traits>(e);
}

sum_holder scaled_sum(scalar_number const &c, sum_holder const &sum) {
  bool const negative = numeric_less(c, scalar_number{0});
  auto stored = scalar_traits::make_constant(negative ? -c : c) * sum;
  return negative ? -std::move(stored) : stored;
}

sum_holder with_factor(scalar_number const &c, sum_holder t) {
  if (is_one(-c))
    return -std::move(t);
  bool const negative = numeric_less(c, scalar_number{0});
  auto const *minus = detail::as<tensor_negative>(t);
  auto const &inner = minus ? minus->expr() : t;
  auto const *mul = detail::as<tensor_scalar_mul>(inner);
  bool const number = mul && scalar_traits::try_numeric(mul->expr_lhs());
  auto const *sum = detail::as<tensor_add>(number ? mul->expr_rhs() : inner);
  if (!sum || !tensor_form::plain(*sum))
    return scalar_traits::make_constant(c) * std::move(t);
  auto flat = tensor_form::with_content(negative ? -c : c, *sum);
  if (number)
    flat = mul->expr_lhs() * std::move(flat);
  return negative != (minus != nullptr) ? -std::move(flat) : flat;
}

} // namespace tensor_detail::simplifier

} // namespace numsim::cas
