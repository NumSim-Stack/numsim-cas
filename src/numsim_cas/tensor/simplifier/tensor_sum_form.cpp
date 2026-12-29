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

bool tensor_form::is_finite(split_term const &s) {
  auto const v = scalar_traits::try_numeric(s.coeff);
  return !v || detail::is_finite_number(*v);
}

void tensor_form::spread_kind(split_term &c, split_term const &zero) {
  auto const n = scalar_traits::try_numeric(c.coeff);
  auto const z = scalar_traits::try_numeric(zero.coeff);
  if (n && z && !is_exact(*z))
    c.coeff = scalar_traits::make_constant(*n * scalar_number{1.0});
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

// The core T of a term T, c*T, -T or -(c*T), read without building a node.
holder const &unscaled(holder const &t) {
  auto const *e = &t;
  if (is_same<tensor_negative>(*e))
    e = &e->get<tensor_negative>().expr();
  if (is_same<tensor_scalar_mul>(*e))
    e = &e->get<tensor_scalar_mul>().expr_rhs();
  return *e;
}

namespace {
// The projector of each member of the family; X has none.
constexpr auto member_kinds = [] {
  std::array<ProjKind, projector_family::members.size()> kinds{};
  for (std::size_t m = 0; m < kinds.size(); ++m) {
    auto const &name = projector_family::members[m].projection;
    kinds[m] = name == "vol"    ? ProjKind::Vol
               : name == "dev"  ? ProjKind::Dev
               : name == "skew" ? ProjKind::Skew
               : name == "sym"  ? ProjKind::Sym
                                : ProjKind::Other;
  }
  return kinds;
}();
} // namespace

std::optional<std::pair<std::size_t, holder>>
projector_family::member(holder const &t) {
  auto const &core = unscaled(t);
  if (!is_same<inner_product_wrapper>(core))
    return std::nullopt;
  auto const info = as_projector_contraction(core);
  if (!info)
    return std::nullopt;
  auto const kind = classify(*info->proj);
  auto const m = std::ranges::find(member_kinds, kind);
  if (kind == ProjKind::Other || m == member_kinds.end())
    return std::nullopt;
  return std::pair{static_cast<std::size_t>(m - member_kinds.begin()),
                   info->argument};
}

std::optional<holder> projector_family::key_of(holder const &t) {
  auto const &core = unscaled(t);
  if (core.get().rank() != 2 || is_same<tensor_zero>(core) ||
      is_same<tensor_add>(core) || as_projector_contraction(core))
    return std::nullopt;
  return core;
}

holder projector_family::core(std::size_t m, holder const &x) {
  auto const kind = member_kinds[m];
  if (kind != ProjKind::Other)
    return apply_projection(kind, x);
  return is_same<tensor_add>(x) || x.get().rank() != 2 ? holder{} : x;
}

holder projector_family::make(std::size_t m, holder const &x) {
  // The projector functions take rank 2; a derivative projects the first
  // index pair of a higher rank.
  if (x.get().rank() != 2)
    return member_kinds[m] == ProjKind::Other
               ? x
               : apply_projection(member_kinds[m], x);
  switch (member_kinds[m]) {
  case ProjKind::Vol:
    return vol(x);
  case ProjKind::Dev:
    return dev(x);
  case ProjKind::Skew:
    return skew(x);
  case ProjKind::Sym:
    return sym(x);
  default:
    return x;
  }
}

} // namespace tensor_rules

std::optional<type_id> detail::implied_child_kind<tensor_add>::of(
    expression_holder<tensor_expression> const &child) noexcept {
  auto const &core = tensor_rules::unscaled(child);
  if (is_same<inner_product_wrapper>(core) && as_projector_contraction(core))
    return tensor_projector::get_id();
  return std::nullopt;
}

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

} // namespace numsim::cas
