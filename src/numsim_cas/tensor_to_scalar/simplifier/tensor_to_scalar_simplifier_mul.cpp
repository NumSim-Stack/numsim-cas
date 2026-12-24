#include <algorithm>
#include <cmath>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/simplifier/simplifier_product.h>
#include <numsim_cas/core/simplifier/wrapped_number.h>
#include <numsim_cas/scalar/scalar_mul.h>
#include <numsim_cas/scalar/scalar_negative.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_mul.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <ranges>

namespace numsim::cas {

bool domain_traits<tensor_to_scalar_expression>::nonnegative(
    expr_holder_t const &base) {
  auto const tags = positivity::read(base);
  return tags.contains(cas::nonnegative{}) || tags.contains(cas::positive{});
}

bool domain_traits<tensor_to_scalar_expression>::positive(
    expr_holder_t const &e) {
  return positivity::read(e).contains(cas::positive{});
}

bool domain_traits<tensor_to_scalar_expression>::nonzero(
    expr_holder_t const &e) {
  auto const tags = positivity::read(e);
  return tags.contains(cas::nonzero{}) || tags.contains(cas::positive{}) ||
         tags.contains(cas::negative{});
}

namespace tensor_to_scalar_detail {
namespace simplifier {

// --- constant_mul ---
using t2s_traits = domain_traits<tensor_to_scalar_expression>;

static void push_or_combine(tensor_to_scalar_mul &mul,
                            mul_base::expr_holder_t const &child);

// A coefficient of 1 is stored as no coefficient.
static void set_numeric_coeff(tensor_to_scalar_mul &mul,
                              scalar_number const &value) {
  if (value == scalar_number{1}) {
    mul.set_coeff({});
    return;
  }
  mul.set_coeff(t2s_traits::make_constant(value));
}

// Joins the number v of the factor f into the coefficient. When the product
// does not fold, the smaller of the two in term order stays the coefficient
// and the other a factor, whichever came first.
static void join_coeff(tensor_to_scalar_mul &mul, scalar_number const &v,
                       mul_base::expr_holder_t const &f) {
  auto const c = get_coefficient<t2s_traits>(mul, 1);
  if (auto const joined = detail::folded(c * v, c, v)) {
    set_numeric_coeff(mul, *joined);
  } else if (mul.coeff().is_valid() && f < mul.coeff()) {
    auto const kept = mul.coeff();
    set_numeric_coeff(mul, v);
    push_or_combine(mul, kept);
  } else {
    push_or_combine(mul, f);
  }
}

// A product without coefficient and with one child is that child; without
// children it is its coefficient.
static mul_base::expr_holder_t
collapse_unit_product(mul_base::expr_holder_t product) {
  auto const &mul{product.template get<tensor_to_scalar_mul>()};
  if (!mul.coeff().is_valid() && mul.size() == 1)
    return mul.symbol_map().begin()->second;
  if (mul.size() == 0)
    return mul.coeff().is_valid() ? mul.coeff() : t2s_traits::one();
  return product;
}

using power_group = detail::power_group<t2s_traits>;

// Numbers and wrapped scalars combine by their own rules.
static bool groups_powers(mul_base::expr_holder_t const &base) {
  return !t2s_traits::try_numeric(base) &&
         !is_same<tensor_to_scalar_scalar_wrapper>(base);
}

// The merged factors of a group whose base mul no longer holds.
static void push_group(tensor_to_scalar_mul &mul, power_group const &group,
                       mul_base::expr_holder_t const &base) {
  group.emit(
      base, [&mul](auto const &r) { mul.push_back(r); },
      [&mul](auto const &r) {
        if (auto const v = t2s_traits::try_numeric(r))
          join_coeff(mul, *v, r);
        else
          push_or_combine(mul, r);
      });
}

// Merges child with the factors of its base in mul as one power_group, so
// the result does not depend on the order; false if mul has none.
static bool merge_same_base(tensor_to_scalar_mul &mul,
                            mul_base::expr_holder_t const &child) {
  auto const &base = power_group::base_of(child);
  if (!groups_powers(base))
    return false;
  power_group group;
  if (!group.collect(mul.symbol_map(), base,
                     [&mul](auto const &key) { mul.erase_term(key); }))
    return false;
  group.add(child);
  push_group(mul, group, base);
  return true;
}

constant_mul::constant_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      lhs_val{t2s_traits::try_numeric(base::m_lhs)} {}

constant_mul::expr_holder_t
constant_mul::dispatch(tensor_to_scalar_scalar_wrapper const &) {
  auto rhs_val = t2s_traits::try_numeric(base::m_rhs);
  if (lhs_val && rhs_val)
    if (auto const v = detail::folded(*lhs_val * *rhs_val, *lhs_val, *rhs_val))
      return t2s_traits::make_constant(*v);
  // Non-numeric: unwrap both, multiply in scalar domain, re-wrap
  auto &lhs_w = base::m_lhs.template get<tensor_to_scalar_scalar_wrapper>();
  auto &rhs_w = base::m_rhs.template get<tensor_to_scalar_scalar_wrapper>();
  auto result = lhs_w.expr() * rhs_w.expr();
  return t2s_traits::from_scalar(std::move(result));
}

constant_mul::expr_holder_t
constant_mul::dispatch(tensor_to_scalar_mul const &rhs) {
  if (lhs_val && *lhs_val == scalar_number{0} &&
      !detail::holds_nonfinite(m_rhs)) {
    return t2s_traits::zero();
  }
  if (lhs_val && *lhs_val == scalar_number{1}) {
    return std::move(m_rhs);
  }
  auto mul_expr{make_expression<tensor_to_scalar_mul>(rhs)};
  auto &mul{mul_expr.template get<tensor_to_scalar_mul>()};
  if (!lhs_val) {
    // symbolic scalar_wrapper: keep it as a factor instead of silently
    // resetting the coefficient (#354)
    push_or_combine(mul, base::m_lhs);
    return mul_expr;
  }
  join_coeff(mul, *lhs_val, base::m_lhs);
  return collapse_unit_product(std::move(mul_expr));
}

// --- mul_base helpers ---

// Try to fold a pow-with-numeric-base into an existing pow in the mul.
// Returns true if folded, false if caller should push_back normally.
static bool try_fold_numeric_pow(tensor_to_scalar_mul &mul,
                                 mul_base::expr_holder_t const &child) {
  if (!is_same<tensor_to_scalar_pow>(child))
    return false;
  auto const &pow_node = child.template get<tensor_to_scalar_pow>();
  auto child_base_val = t2s_traits::try_numeric(pow_node.expr_lhs());
  auto child_exp_val = t2s_traits::try_numeric(pow_node.expr_rhs());
  if (!child_base_val || !child_exp_val)
    return false;
  for (auto it = mul.symbol_map().begin(); it != mul.symbol_map().end(); ++it) {
    if (!is_same<tensor_to_scalar_pow>(it->second))
      continue;
    auto const &existing = it->second.template get<tensor_to_scalar_pow>();
    auto existing_base_val = t2s_traits::try_numeric(existing.expr_lhs());
    auto existing_exp_val = t2s_traits::try_numeric(existing.expr_rhs());
    // (c1^e)*(c2^e) --> (c1*c2)^e: sound for integer e or nonneg bases (#345)
    auto is_int = [](scalar_number const &v) {
      if (std::get_if<std::int64_t>(&v.raw()))
        return true;
      auto const *d = std::get_if<double>(&v.raw());
      return d && *d == std::round(*d);
    };
    auto nonneg = [](scalar_number const &v) {
      return !numeric_less(v, scalar_number{0});
    };
    if (existing_base_val && existing_exp_val &&
        *existing_exp_val == *child_exp_val &&
        (is_int(*child_exp_val) ||
         (nonneg(*child_base_val) && nonneg(*existing_base_val)))) {
      auto const product = detail::folded(*existing_base_val * *child_base_val,
                                          *existing_base_val, *child_base_val);
      if (!product)
        return false;
      auto combined_base = t2s_traits::make_constant(*product);
      auto combined = make_expression<tensor_to_scalar_pow>(
          std::move(combined_base), pow_node.expr_rhs());
      mul.erase_term(it);
      mul.push_back(std::move(combined));
      return true;
    }
  }
  return false;
}

// The stored factor child combines with: an equal one or, for a wrapped
// scalar, the wrapped scalar of mul, so that a product holds one,
// w(s)*w(t) = w(s*t), whichever bracketing brought them in.
static auto combining_factor(tensor_to_scalar_mul const &mul,
                             mul_base::expr_holder_t const &child) {
  auto const &map = mul.symbol_map();
  auto const pos = map.find(child);
  if (pos != map.end() || !is_same<tensor_to_scalar_scalar_wrapper>(child))
    return pos;
  return std::ranges::find_if(map, [](auto const &factor) {
    return is_same<tensor_to_scalar_scalar_wrapper>(factor.second);
  });
}

// Push child into mul, combining with existing entry if possible.
static void push_or_combine(tensor_to_scalar_mul &mul,
                            mul_base::expr_holder_t const &child) {
  if (try_fold_numeric_pow(mul, child) || merge_same_base(mul, child))
    return;
  // Loop: the combined factor can collide with yet another existing child
  // (w(x)*w(x) -> w(x^2) meeting a stored w(x^2)); a single-shot combine
  // then threw on duplicate insertion (review on #354/#346).
  auto entry = child;
  while (true) {
    auto pos = combining_factor(mul, entry);
    if (pos == mul.symbol_map().end())
      break;
    auto combined = pos->second * entry;
    mul.erase_term(pos);
    entry = std::move(combined);
  }
  mul.push_back(std::move(entry));
}

// --- mul_base ---
mul_base::mul_base(expr_holder_t lhs, expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

// factor * product, or two factors of one base, merged by power.
std::optional<mul_base::expr_holder_t> mul_base::merge_by_base() const {
  if (is_same<tensor_to_scalar_mul>(m_rhs)) {
    auto product{make_expression<tensor_to_scalar_mul>(
        m_rhs.get<tensor_to_scalar_mul>())};
    push_or_combine(product.template get<tensor_to_scalar_mul>(), m_lhs);
    return collapse_unit_product(std::move(product));
  }
  auto const &base = power_group::base_of(m_lhs);
  if (t2s_traits::try_numeric(m_rhs) || !groups_powers(base) ||
      power_group::base_of(m_rhs) != base)
    return std::nullopt;
  power_group group;
  group.add(m_lhs);
  group.add(m_rhs);
  auto product{make_expression<tensor_to_scalar_mul>()};
  push_group(product.template get<tensor_to_scalar_mul>(), group, base);
  return collapse_unit_product(std::move(product));
}

[[nodiscard]] mul_base::expr_holder_t
mul_base::dispatch(tensor_to_scalar_mul const &lhs) {
  // mul * number: 0 absorbs, 1 is the identity, anything else joins the
  // coefficient
  if (auto const v = t2s_traits::try_numeric(m_rhs)) {
    if (*v == scalar_number{0} && !detail::holds_nonfinite(m_lhs))
      return t2s_traits::zero();
    if (*v == scalar_number{1})
      return m_lhs;
    auto mul_expr{make_expression<tensor_to_scalar_mul>(lhs)};
    auto &mul{mul_expr.template get<tensor_to_scalar_mul>()};
    join_coeff(mul, *v, m_rhs);
    return collapse_unit_product(std::move(mul_expr));
  }
  // mul * mul → merge (flatten)
  if (is_same<tensor_to_scalar_mul>(m_rhs)) {
    auto const &rhs_mul = m_rhs.template get<tensor_to_scalar_mul>();
    auto new_mul{make_expression<tensor_to_scalar_mul>(lhs)};
    auto &mul{new_mul.template get<tensor_to_scalar_mul>()};
    if (rhs_mul.coeff().is_valid()) {
      if (mul.coeff().is_valid()) {
        auto new_coeff = mul.coeff() * rhs_mul.coeff();
        mul.set_coeff({});
        if (auto const v = t2s_traits::try_numeric(new_coeff))
          set_numeric_coeff(mul, *v);
        else
          mul.set_coeff(std::move(new_coeff));
      } else {
        mul.set_coeff(rhs_mul.coeff());
      }
    }
    for (auto const &[k, v] : rhs_mul.symbol_map()) {
      push_or_combine(mul, v);
    }
    return collapse_unit_product(std::move(new_mul));
  }

  auto new_mul{make_expression<tensor_to_scalar_mul>(lhs)};
  auto &mul{new_mul.template get<tensor_to_scalar_mul>()};
  push_or_combine(mul, m_rhs);
  return collapse_unit_product(std::move(new_mul));
}

// zero * expr --> zero
[[nodiscard]] mul_base::expr_holder_t
mul_base::dispatch(tensor_to_scalar_zero const &) {
  return m_lhs;
}

// one * expr --> expr
[[nodiscard]] mul_base::expr_holder_t
mul_base::dispatch(tensor_to_scalar_one const &) {
  return m_rhs;
}

// scalar_wrapper * expr --> constant_mul visitor
[[nodiscard]] mul_base::expr_holder_t
mul_base::dispatch(tensor_to_scalar_scalar_wrapper const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  constant_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

// --- the normal form of a product ---
using holder_t = mul_base::expr_holder_t;
using scalar_traits = domain_traits<scalar_expression>;

// -(a)*b = a*(-b) = -(a*b): the sign of a product stays outside, as in the
// scalar product.
struct negated_operand {
  static std::optional<holder_t> apply(holder_t const &lhs,
                                       holder_t const &rhs) {
    auto const *l = negated(lhs);
    auto const *r = negated(rhs);
    if (!l && !r)
      return std::nullopt;
    auto product = (l ? *l : lhs) * (r ? *r : rhs);
    return l && r ? product : -product;
  }

private:
  static holder_t const *negated(holder_t const &e) {
    auto const *n = detail::as<tensor_to_scalar_negative>(e);
    return n && !t2s_traits::try_numeric(e) ? &n->expr() : nullptr;
  }
};

// A product with a zero coefficient keeps the factors that hold inf, NaN or
// a power that is not real next to an exact 0, as the scalar product does;
// with scalars alone left it is their product.
static holder_t zero_product(tensor_to_scalar_mul const &mul) {
  auto s = scalar_traits::make_constant(scalar_number{0});
  if (auto const c = t2s_traits::try_numeric(mul.coeff()))
    s = s * scalar_traits::make_constant(*c);
  auto product{make_expression<tensor_to_scalar_mul>()};
  auto &terms{product.template get<tensor_to_scalar_mul>()};
  for (auto const &f : mul.symbol_map() | std::views::values) {
    if (!detail::holds_nonfinite(f))
      continue;
    if (is_same<tensor_to_scalar_scalar_wrapper>(f))
      s = s * f.get<tensor_to_scalar_scalar_wrapper>().expr();
    else
      terms.push_back(f);
  }
  if (terms.size() == 0)
    return t2s_traits::from_scalar(std::move(s));
  if (!scalar_traits::try_numeric(s))
    terms.push_back(t2s_traits::from_scalar(
        detail::product_number<scalar_traits>::split(s).second));
  return detail::signed_product<t2s_traits>(scalar_number{0},
                                            terms.symbol_map());
}

// The one form of a product: its coefficient and wrapped scalars multiply as
// one scalar, in the scalar form whatever their grouping; its number is the
// coefficient, the rest the one wrapped factor, and the sign goes outside.
// Without other factors the product is that scalar, as a product of scalars
// entering the domain is.
static holder_t product_normal_form(holder_t result) {
  auto const *mul = detail::as<tensor_to_scalar_mul>(result);
  if (!mul ||
      (mul->coeff().is_valid() && !t2s_traits::try_numeric(mul->coeff())))
    return result;
  auto const c = get_coefficient<t2s_traits>(*mul, scalar_number{1});
  auto const wrapped = [](holder_t const &f) {
    return is_same<tensor_to_scalar_scalar_wrapper>(f);
  };
  if (std::ranges::none_of(mul->symbol_map() | std::views::values, wrapped)) {
    if (c == scalar_number{0} && detail::holds_nonfinite(result))
      return zero_product(*mul);
    if (!numeric_less(c, scalar_number{0}))
      return result;
    return detail::signed_product<t2s_traits>(c, mul->symbol_map());
  }
  auto product{make_expression<tensor_to_scalar_mul>(*mul)};
  auto &terms{product.template get<tensor_to_scalar_mul>()};
  terms.set_coeff({});
  auto number = scalar_traits::make_constant(c);
  expression_holder<scalar_expression> rest;
  for (auto const &f : get_all<tensor_to_scalar_scalar_wrapper>(*mul)) {
    auto [n, r] = detail::product_number<scalar_traits>::split(
        f.get<tensor_to_scalar_scalar_wrapper>().expr());
    number = number * scalar_traits::make_constant(n);
    if (!scalar_traits::try_numeric(r))
      rest = rest.is_valid() ? rest * r : r;
    else
      number = number * r;
    terms.erase_term(f);
  }
  // Numbers that fold to zero (an underflow) keep the factors, as a zero
  // coefficient does, unless one of them holds inf or NaN (zero_product).
  auto const z = scalar_traits::try_numeric(number);
  if (z && *z == scalar_number{0} && (terms.size() != 0 || rest.is_valid()) &&
      !(rest.is_valid() && detail::holds_nonfinite(rest)) &&
      std::ranges::none_of(
          terms.symbol_map() | std::views::values,
          [](auto const &f) { return detail::holds_nonfinite(f); })) {
    if (rest.is_valid())
      terms.push_back(t2s_traits::from_scalar(std::move(rest)));
    return detail::signed_product<t2s_traits>(*z, terms.symbol_map());
  }
  auto s = rest.is_valid() ? number * rest : number;
  if (terms.size() == 0)
    return t2s_traits::from_scalar(std::move(s));
  auto k = scalar_traits::try_numeric(s);
  if (!k) {
    auto [n, rest] = detail::product_number<scalar_traits>::split(s);
    k = n;
    terms.push_back(t2s_traits::from_scalar(std::move(rest)));
  }
  if (*k == scalar_number{0})
    return zero_product(terms);
  return detail::signed_product<t2s_traits>(*k, terms.symbol_map());
}

holder_t multiply(holder_t lhs, holder_t rhs) {
  // A zero next to an operand that holds inf, NaN or a power that is not
  // real: what is kept does not depend on the operand's sign or grouping.
  auto const zero = [](holder_t const &e) {
    auto const v = t2s_traits::try_numeric(e);
    return v && *v == scalar_number{0};
  };
  if (zero(lhs) != zero(rhs)) {
    auto other = zero(lhs) ? rhs : lhs;
    while (auto const *n = detail::as<tensor_to_scalar_negative>(other))
      other = holder_t{n->expr()};
    auto product{is_same<tensor_to_scalar_mul>(other)
                     ? make_expression<tensor_to_scalar_mul>(
                           other.get<tensor_to_scalar_mul>())
                     : make_expression<tensor_to_scalar_mul>()};
    auto &terms{product.template get<tensor_to_scalar_mul>()};
    if (!is_same<tensor_to_scalar_mul>(other))
      terms.push_back(other);
    return zero_product(terms);
  }
  // A kept zero product has no sign: a negated operand loses it.
  auto const zero_scale = [](holder_t const &e) {
    auto const *w = detail::as<tensor_to_scalar_scalar_wrapper>(e);
    auto const *s = w ? detail::as<scalar_mul>(w->expr()) : nullptr;
    auto const *m = detail::as<tensor_to_scalar_mul>(e);
    auto const c = s   ? scalar_traits::try_numeric(s->coeff())
                   : m ? t2s_traits::try_numeric(m->coeff())
                       : std::nullopt;
    return c && *c == scalar_number{0};
  };
  if (zero_scale(lhs) || zero_scale(rhs)) {
    for (auto *e : {&lhs, &rhs})
      while (auto const *n = detail::as<tensor_to_scalar_negative>(*e))
        *e = holder_t{n->expr()};
  } else if (auto r = negated_operand::apply(lhs, rhs)) {
    return std::move(*r);
  }
  auto &_lhs{lhs.template get<tensor_to_scalar_visitable_t>()};
  mul_base visitor(std::move(lhs), std::move(rhs));
  return product_normal_form(_lhs.accept(visitor));
}

std::pair<expression_holder<scalar_expression>, holder_t>
scalar_factor(holder_t const &e) {
  if (auto const *n = detail::as<tensor_to_scalar_negative>(e);
      n && !t2s_traits::try_numeric(e)) {
    auto [s, rest] = scalar_factor(n->expr());
    return {s.is_valid() ? -s : scalar_traits::make_constant(-1),
            std::move(rest)};
  }
  auto const *mul = detail::as<tensor_to_scalar_mul>(e);
  if (!mul ||
      (mul->coeff().is_valid() && !t2s_traits::try_numeric(mul->coeff())))
    return {{}, e};
  auto const wrapped =
      std::ranges::find_if(mul->symbol_map(), [](auto const &f) {
        return is_same<tensor_to_scalar_scalar_wrapper>(f.second);
      });
  bool const has_wrapped = wrapped != mul->symbol_map().end();
  if (!mul->coeff().is_valid() && !has_wrapped)
    return {{}, e};
  auto s = scalar_traits::make_constant(
      get_coefficient<t2s_traits>(*mul, scalar_number{1}));
  auto rest{make_expression<tensor_to_scalar_mul>(*mul)};
  auto &terms{rest.template get<tensor_to_scalar_mul>()};
  terms.set_coeff({});
  if (has_wrapped) {
    s = s * wrapped->second.get<tensor_to_scalar_scalar_wrapper>().expr();
    terms.erase_term(wrapped->first);
  }
  return {s, collapse_unit_product(std::move(rest))};
}

} // namespace simplifier
} // namespace tensor_to_scalar_detail
} // namespace numsim::cas
