#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/core/simplifier/wrapped_number.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_add.h>
#include <numsim_cas/scalar/scalar_negative.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_add.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>

namespace numsim::cas {
namespace tensor_to_scalar_detail {
namespace simplifier {

// --- add_default_visitor virtual function bodies ---
// Defined here so that operator+ (from tensor_to_scalar_operators.h) is visible
// during template instantiation.
#define NUMSIM_LOOP_OVER(T)                                                    \
  add_default_visitor::expr_holder_t add_default_visitor::operator()(          \
      T const &n) {                                                            \
    return this->dispatch(n);                                                  \
  }
NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_LOOP_OVER, NUMSIM_LOOP_OVER)
#undef NUMSIM_LOOP_OVER

// --- n_ary_add virtual function bodies ---
#define NUMSIM_LOOP_OVER(T)                                                    \
  n_ary_add::expr_holder_t n_ary_add::operator()(T const &n) {                 \
    return this->dispatch(n);                                                  \
  }
NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_LOOP_OVER, NUMSIM_LOOP_OVER)
#undef NUMSIM_LOOP_OVER

// --- negative_add virtual function bodies ---
#define NUMSIM_LOOP_OVER(T)                                                    \
  negative_add::expr_holder_t negative_add::operator()(T const &n) {           \
    return this->dispatch(n);                                                  \
  }
NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_LOOP_OVER, NUMSIM_LOOP_OVER)
#undef NUMSIM_LOOP_OVER

// ------------------------------------------------------------
// n_ary_add — domain-specific scalar_wrapper dispatch
// ------------------------------------------------------------
n_ary_add::expr_holder_t
n_ary_add::dispatch(tensor_to_scalar_scalar_wrapper const &rhs) {
  using Traits = domain_traits<tensor_to_scalar_expression>;
  // Numeric scalar_wrappers: use generic coefficient-based dispatch
  if (Traits::try_numeric(m_rhs)) {
    return algo::dispatch(rhs);
  }
  // Non-numeric: find any existing scalar_wrapper child and merge
  using Traits = domain_traits<tensor_to_scalar_expression>;
  auto expr_add{make_expression<tensor_to_scalar_add>(lhs)};
  auto &add{expr_add.get<tensor_to_scalar_add>()};
  auto wrappers = get_all<tensor_to_scalar_scalar_wrapper>(add);
  if (!wrappers.empty()) {
    auto &existing_w = wrappers[0].get<tensor_to_scalar_scalar_wrapper>();
    auto &rhs_w = m_rhs.get<tensor_to_scalar_scalar_wrapper>();
    auto merged = existing_w.expr() + rhs_w.expr();
    add.erase_term(wrappers[0]);
    auto wrapper = domain_traits<tensor_to_scalar_expression>::from_scalar(
        std::move(merged));
    auto val = Traits::try_numeric(wrapper);
    if (!val) {
      add.push_back(std::move(wrapper));
    } else if (*val != scalar_number{0}) {
      // numeric result belongs in the coeff (canonical form), not a child
      if (add.coeff().is_valid()) {
        auto new_coeff = add.coeff() + wrapper;
        auto cval = Traits::try_numeric(new_coeff);
        if (cval && *cval == scalar_number{0}) {
          add.set_coeff({});
        } else {
          add.set_coeff(std::move(new_coeff));
        }
      } else {
        add.set_coeff(std::move(wrapper));
      }
    }
    // round-2 review: a cancelled wrapper left an uncollapsed
    // single-child add with a stale cached hash
    return detail::finalize_add<Traits>(std::move(expr_add));
  }
  add.push_back(m_rhs);
  return expr_add;
}

// ------------------------------------------------------------
// n_ary_add — negative scalar_wrapper normalization (round-5 sweep)
// ------------------------------------------------------------
n_ary_add::expr_holder_t
n_ary_add::dispatch(tensor_to_scalar_negative const &rhs) {
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs.expr())) {
    auto &w = rhs.expr().template get<tensor_to_scalar_scalar_wrapper>();
    m_rhs = domain_traits<tensor_to_scalar_expression>::from_scalar(-w.expr());
    return m_rhs.template get<tensor_to_scalar_visitable_t>().accept(*this);
  }
  return algo::dispatch(rhs);
}

// ------------------------------------------------------------
// constant_add — domain-specific scalar_wrapper dispatch
// ------------------------------------------------------------
constant_add::expr_holder_t
constant_add::dispatch(tensor_to_scalar_scalar_wrapper const &rhs) {
  using Traits = domain_traits<tensor_to_scalar_expression>;
  auto lhs_val = Traits::try_numeric(m_lhs);
  auto rhs_val = Traits::try_numeric(m_rhs);
  if (lhs_val && rhs_val) {
    return algo::dispatch(rhs);
  }
  // Non-numeric: unwrap both scalars, add in scalar domain, re-wrap
  auto &lhs_w = m_lhs.get<tensor_to_scalar_scalar_wrapper>();
  auto &rhs_w = m_rhs.get<tensor_to_scalar_scalar_wrapper>();
  auto result = lhs_w.expr() + rhs_w.expr();
  auto wrapper = domain_traits<tensor_to_scalar_expression>::from_scalar(
      std::move(result));
  auto val = Traits::try_numeric(wrapper);
  if (val && *val == scalar_number{0})
    return Traits::zero();
  return wrapper;
}

constant_add::expr_holder_t
constant_add::dispatch(tensor_to_scalar_one const &rhs) {
  using Traits = domain_traits<tensor_to_scalar_expression>;
  if (Traits::try_numeric(m_lhs))
    return algo::dispatch(rhs);
  auto &lhs_w = m_lhs.get<tensor_to_scalar_scalar_wrapper>();
  return Traits::from_scalar(lhs_w.expr() + get_scalar_one());
}

// --- n_ary_mul_add virtual function bodies ---
#define NUMSIM_LOOP_OVER(T)                                                    \
  n_ary_mul_add::expr_holder_t n_ary_mul_add::operator()(T const &n) {         \
    return this->dispatch(n);                                                  \
  }
NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_LOOP_OVER, NUMSIM_LOOP_OVER)
#undef NUMSIM_LOOP_OVER

// ------------------------------------------------------------
// add_base
// ------------------------------------------------------------
add_base::add_base(expr_holder_t lhs, expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

add_base::expr_holder_t add_base::dispatch(tensor_to_scalar_zero const &) {
  return std::move(m_rhs);
}

add_base::expr_holder_t add_base::dispatch(tensor_to_scalar_add const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  n_ary_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

add_base::expr_holder_t add_base::dispatch(tensor_to_scalar_negative const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  negative_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

add_base::expr_holder_t
add_base::dispatch(tensor_to_scalar_scalar_wrapper const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  constant_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

add_base::expr_holder_t add_base::dispatch(tensor_to_scalar_one const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  one_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

add_base::expr_holder_t add_base::dispatch(tensor_to_scalar_mul const &) {
  auto &_rhs{m_rhs.template get<tensor_to_scalar_visitable_t>()};
  n_ary_mul_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

// --- the normal form of a sum ---
using holder_t = add_base::expr_holder_t;
using t2s_traits = domain_traits<tensor_to_scalar_expression>;
using scalar_traits = domain_traits<scalar_expression>;

// A wrapped scalar sum w(c+s) gives c to the coefficient of the sum.
using wrapped_number =
    detail::wrapped_number<t2s_traits, scalar_traits,
                           detail::sum_number<scalar_traits>>;

static void insert_term(tensor_to_scalar_add &sum, holder_t const &term) {
  detail::insert_signed<t2s_traits>(sum, term);
}

// The wrapped scalars of a sum are one wrapped scalar, w(s) + w(t) = w(s+t),
// as a sum of scalars entering the domain is; a symbolic coefficient is a
// term like any other.
struct wrapped_terms {
  static bool holds(tensor_to_scalar_add const &sum) {
    if (sum.coeff().is_valid() && !t2s_traits::try_numeric(sum.coeff()))
      return true;
    return std::ranges::count_if(sum.symbol_map() | std::views::values,
                                 is_wrapped) > 1;
  }

  static void apply(tensor_to_scalar_add &sum) {
    if (sum.coeff().is_valid() && !t2s_traits::try_numeric(sum.coeff())) {
      auto const coeff = sum.coeff();
      sum.set_coeff({});
      insert_term(sum, coeff);
    }
    expression_holder<scalar_expression> s;
    for (auto const &w : get_all<tensor_to_scalar_scalar_wrapper>(sum)) {
      if (!is_wrapped(w))
        continue;
      auto const &e = w.get<tensor_to_scalar_scalar_wrapper>().expr();
      s = s.is_valid() ? s + e : e;
      sum.erase_term(w);
    }
    if (s.is_valid())
      insert_term(sum, t2s_traits::from_scalar(std::move(s)));
  }

private:
  static bool is_wrapped(holder_t const &f) {
    return is_same<tensor_to_scalar_scalar_wrapper>(f) &&
           !t2s_traits::try_numeric(f);
  }
};

// A sum left with wrapped scalars alone is one wrapped scalar, c + w(s) =
// w(c+s), the form a sum of scalars has when it enters the domain.
struct scalar_sum {
  static bool holds(tensor_to_scalar_add const &sum) {
    return std::ranges::all_of(
        sum.symbol_map() | std::views::values, [](holder_t const &f) {
          return is_same<tensor_to_scalar_scalar_wrapper>(f);
        });
  }

  static std::optional<holder_t> apply(scalar_number const &c,
                                       tensor_to_scalar_add const &sum) {
    if (!holds(sum))
      return std::nullopt;
    auto s = scalar_traits::make_constant(c);
    for (auto const &f : sum.symbol_map() | std::views::values)
      s = s + f.template get<tensor_to_scalar_scalar_wrapper>().expr();
    return t2s_traits::from_scalar(std::move(s));
  }
};

static holder_t sum_form(tensor_to_scalar_add const &sum) {
  auto expr{make_expression<tensor_to_scalar_add>(sum)};
  auto &terms{expr.template get<tensor_to_scalar_add>()};
  wrapped_terms::apply(terms);
  auto c = get_coefficient<t2s_traits>(terms, scalar_number{0});
  terms.set_coeff({});
  c = wrapped_number::collect(terms, c, insert_term);
  if (auto s = scalar_sum::apply(c, terms))
    return std::move(*s);
  if (c != scalar_number{0})
    terms.set_coeff(t2s_traits::make_constant(c));
  return detail::finalize_add<t2s_traits>(std::move(expr));
}

holder_t sum_normal_form(holder_t result) {
  if (auto const *n = detail::as<tensor_to_scalar_negative>(result);
      n && is_same<tensor_to_scalar_add>(n->expr())) {
    auto inner = sum_normal_form(n->expr());
    return &inner.get() == &n->expr().get() ? result : -inner;
  }
  auto const *sum = detail::as<tensor_to_scalar_add>(result);
  if (!sum || !(wrapped_terms::holds(*sum) || wrapped_number::any(*sum) ||
                scalar_sum::holds(*sum)))
    return result;
  return sum_form(*sum);
}

holder_t add(holder_t lhs, holder_t rhs) {
  if (auto folded = detail::fold_numbers_add<t2s_traits>(lhs, rhs))
    return std::move(*folded);
  auto &_lhs{lhs.template get<tensor_to_scalar_visitable_t>()};
  add_base visitor(std::move(lhs), std::move(rhs));
  return detail::sign_exit<t2s_traits>(sum_normal_form(_lhs.accept(visitor)));
}

} // namespace simplifier
} // namespace tensor_to_scalar_detail
} // namespace numsim::cas
