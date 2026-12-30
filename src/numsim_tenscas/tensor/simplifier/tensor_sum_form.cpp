#include <numsim_tenscas/core/simplifier/sum_form.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/projector_algebra.h>
#include <numsim_tenscas/tensor/simplifier/tensor_sum_form.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

namespace numsim::tenscas {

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

tensor_form::split_term tensor_form::split(holder_t const &term) {
  if (auto const *negative = detail::as<tensor_negative>(term)) {
    auto s = split(negative->expr());
    s.negated = !s.negated;
    return s;
  }
  if (auto const *mul = detail::as<tensor_scalar_mul>(term)) {
    auto s = split(mul->expr_rhs());
    s.coeff = mul->expr_lhs() * s.coeff;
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
  if (is_same<scalar_negative>(c))
    return std::nullopt;
  // a scalar sum gives its content, as a wrapped one does in a t2s sum:
  // (2+2*x)*A+2*B has the content 2, as 2*((1+x)*A+B) is that sum
  return scalar_form::scaling_coefficient(c);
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
  // the content of a scalar sum may be a fraction
  if (is_same<scalar_add>(mul->expr_lhs()))
    return false;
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
  if (is_one(g) || g == scalar_number{0})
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

sum_holder distributed(expression_holder<scalar_expression> const &c,
                       tensor_add const &sum) {
  detail::sum_form<tensor_traits> s{detail::make_empty_like(sum)};
  if (sum.coeff().is_valid())
    s.absorb(c * sum.coeff());
  for (auto const &term : sum.symbol_map() | std::views::values)
    s.absorb(c * term);
  return s.rebuild();
}

sum_holder with_factor(scalar_number const &c, sum_holder t) {
  if (is_one(-c))
    return -std::move(t);
  return scalar_traits::make_constant(c) * std::move(t);
}

} // namespace tensor_detail::simplifier

} // namespace numsim::tenscas
