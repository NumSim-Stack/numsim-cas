#include <numsim_cas/core/simplifier/sum_form.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/simplifier/tensor_sum_form.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <algorithm>
#include <array>
#include <ranges>
#include <utility>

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
  if (!k || *k == scalar_number{1} || !sum || !form::plain(*sum) ||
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
  if (auto const *mul = detail::as<tensor_scalar_mul>(term)) {
    auto s = split(mul->expr_rhs());
    s.coeff = flat_coefficient(mul->expr_lhs() * s.coeff);
    return s;
  }
  return {get_scalar_one(), term};
}

bool tensor_form::join(split_term &x, split_term const &y) {
  if (x.negated == y.negated) {
    x.coeff = x.coeff + y.coeff;
  } else {
    x.coeff = x.negated ? y.coeff - x.coeff : x.coeff - y.coeff;
    x.negated = false;
  }
  return true;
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

bool tensor_form::keeps_cancelled(holder_t const &core) {
  return !detail::may_drop<domain_traits<tensor_expression>>(core);
}

tensor_holder_t tensor_form::twice(holder_t const &term) {
  return scalar_traits::make_constant(scalar_number{2}) * term;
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

} // namespace tensor_detail::simplifier

} // namespace numsim::cas
