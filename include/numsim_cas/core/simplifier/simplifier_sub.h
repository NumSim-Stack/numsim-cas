#ifndef SIMPLIFIER_SUB_H
#define SIMPLIFIER_SUB_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <ranges>
#include <set>

namespace numsim::cas {
namespace detail {

//==============================================================================
// sub_dispatch<Traits, Derived> — Base algorithm for A - B
//==============================================================================
template <typename Traits, typename Derived = void>
requires arithmetic_expression_domain<typename Traits::expression_type>
class sub_dispatch {
public:
  using expr_holder_t = typename Traits::expr_holder_t;

  sub_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  expr_holder_t get_default() {
    if (m_lhs == m_rhs && !holds_nonfinite<Traits>(m_lhs)) {
      return Traits::zero();
    }

    using add_type = typename Traits::add_type;

    const auto lhs_val{Traits::try_numeric(m_lhs)};
    const auto rhs_val{Traits::try_numeric(m_rhs)};

    // Both numeric: compute directly
    if (lhs_val && rhs_val) {
      auto result = *lhs_val - *rhs_val;
      if (result == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(result);
    }

    if (is_same<add_type>(m_lhs)) {
      // copy children — pushing the whole add would nest it (round-9)
      auto add_expr{make_expression<add_type>(m_lhs.template get<add_type>())};
      if (rhs_val) {
        return fold_constant_into_add_coeff<Traits>(std::move(add_expr),
                                                    -(*rhs_val));
      }
      auto &add{add_expr.template get<add_type>()};
      insert_signed<Traits>(add, -m_rhs);
      return finalize_add<Traits>(std::move(add_expr));
    }

    auto add_new{make_expression<add_type>()};
    auto &add{add_new.template get<add_type>()};
    if (lhs_val) {
      add.set_coeff(m_lhs);
    } else {
      add.push_back(m_lhs);
    }

    if (rhs_val) {
      add.set_coeff(negate_constant(m_rhs));
    } else {
      // -m_rhs may collapse onto m_lhs (z - (-z)); a raw push_back
      // would hit the no-duplicates assert
      insert_signed<Traits>(add, -m_rhs);
    }
    return finalize_add<Traits>(std::move(add_new));
  }

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return get_default();
  }

  // x - (c + y + z) --> (-c - y - z) + x: the sum's terms flip into a flat
  // sum, and x then collects with a like term there as in any sum
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    using add_type = typename Traits::add_type;
    auto negated{make_expression<add_type>()};
    auto &add{negated.template get<add_type>()};
    if (rhs.coeff().is_valid()) {
      add.set_coeff(-rhs.coeff());
    }
    for (auto const &child : rhs.symbol_map() | std::views::values) {
      insert_signed<Traits>(add, -child);
    }
    return finalize_add<Traits>(std::move(negated)) + m_lhs;
  }

  // expr - 0 --> expr
  expr_holder_t dispatch(typename Traits::zero_type const &) { return m_lhs; }

protected:
  static expr_holder_t negate_constant(expr_holder_t const &c) {
    auto val = Traits::try_numeric(c);
    if (val)
      return Traits::make_constant(-(*val));
    return -c;
  }

  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

//==============================================================================
// negative_sub_dispatch<Traits> — LHS is negative
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class negative_sub_dispatch
    : public sub_dispatch<Traits, negative_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, negative_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  negative_sub_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::negative_type>()} {}

  //-expr - (coeff + x) --> -(expr + coeff + x)
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    auto add_expr{make_expression<typename Traits::add_type>(rhs)};
    auto &add{add_expr.template get<typename Traits::add_type>()};
    insert_signed<Traits>(add, lhs.expr());
    return make_expression<typename Traits::negative_type>(std::move(add_expr));
  }

private:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::negative_type const &lhs;
};

//==============================================================================
// constant_sub_dispatch<Traits> — LHS is a constant
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class constant_sub_dispatch
    : public sub_dispatch<Traits, constant_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, constant_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  constant_sub_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : base(std::move(lhs), std::move(rhs)) {}

  // constant - constant
  expr_holder_t dispatch(typename Traits::constant_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (lhs_val && rhs_val) {
      const auto value{*lhs_val - *rhs_val};
      if (value == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(value);
    }
    return base::get_default();
  }

  // constant - (coeff + x) --> (constant-coeff) + (-x)
  //
  // Coefficient is guarded: if `rhs.coeff()` is invalid (the common case
  // when rhs is x+y with no constant term), `m_lhs - rhs.coeff()` would
  // call operator- on an invalid holder and throw. Mirrors the guard
  // pattern in n_ary_sub_dispatch::dispatch(add_type) from PR #98.
  //
  // Children are negated and inserted via insert_signed (not push_back)
  // so a `-child` that collides with another entry in the result is
  // combined rather than throwing duplicate-child internal_error.
  //
  // Final result goes through finalize_add for trivial-case collapse —
  // e.g. `2 - (2 + x) = -x` reaches the single-child-no-coeff path.
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::add_type const &rhs) {
    auto add_expr{make_expression<typename Traits::add_type>()};
    auto &add{add_expr.template get<typename Traits::add_type>()};
    // A symbolic lhs absorbs the coefficient and becomes a child; the
    // coefficient of the result stays a number.
    if (Traits::try_numeric(base::m_lhs)) {
      if (rhs.coeff().is_valid()) {
        auto coeff = base::m_lhs - rhs.coeff();
        if (!is_zero_number<Traits>(coeff))
          add.set_coeff(std::move(coeff));
      } else {
        add.set_coeff(base::m_lhs);
      }
    } else {
      auto lhs_child =
          rhs.coeff().is_valid() ? base::m_lhs - rhs.coeff() : base::m_lhs;
      insert_signed<Traits>(add, std::move(lhs_child));
    }
    for (auto &child : rhs.symbol_map() | std::views::values) {
      insert_signed<Traits>(add, -child);
    }
    return finalize_add<Traits>(std::move(add_expr));
  }

  // constant - 1
  expr_holder_t dispatch(typename Traits::one_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    if (lhs_val) {
      const auto value{*lhs_val - scalar_number{1}};
      if (value == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(value);
    }
    return base::get_default();
  }
};

//==============================================================================
// n_ary_sub_dispatch<Traits> — LHS is add (n-ary sum)
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class n_ary_sub_dispatch
    : public sub_dispatch<Traits, n_ary_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, n_ary_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  n_ary_sub_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::add_type>()} {}

  // (coeff + terms) - constant
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::constant_type const &) {
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (rhs_val) {
      return fold_constant_into_add_coeff<Traits>(
          make_expression<typename Traits::add_type>(lhs), -(*rhs_val));
    }
    return base::get_default();
  }

  // (coeff + terms) - (-expr) --> (coeff + terms) + expr; a negative
  // constant is a negation node too
  expr_holder_t dispatch(typename Traits::negative_type const &rhs) {
    return base::m_lhs + rhs.expr();
  }

  // (coeff + terms) - 1
  expr_holder_t dispatch([[maybe_unused]] typename Traits::one_type const &) {
    return fold_constant_into_add_coeff<Traits>(
        make_expression<typename Traits::add_type>(lhs), scalar_number{-1});
  }

  // (c_l + a + b + c) - (c_r + a + d) = (c_l - c_r) + b + c - d
  //
  // Coefficient combines via `-` and is guarded against invalid sides
  // (functions.h::merge_add carries the same guard pattern for the add side).
  // Children matching by key combine via `-`; rhs-only children negate.
  // Zero-valued children are filtered (otherwise (x+y+z)-(x+y) would leave
  // stray zeros in the result).
  //
  // The final result is passed through `finalize_add` (see
  // simplifier_common.h) which collapses trivial shapes:
  //   - empty children + invalid coeff -> Traits::zero()
  //   - empty children + valid coeff   -> the coefficient
  //   - one child + invalid coeff      -> the child
  //   - otherwise                      -> the freshly-built add unchanged
  // Callers via the visitor pattern propagate the holder, so the type-
  // broadening is transparent to them.
  //
  // Zero-detection uses `is_same<Traits::zero_type>`, which checks the type-id
  // of the canonical zero singleton (scalar_zero / tensor_zero /
  // tensor_to_scalar_zero). Today the per-domain `-` operator and constant
  // simplifiers normalise cancellations to the singleton, so this filter is
  // reliable. A mathematically-zero but non-singleton result (e.g. a stray
  // `make_constant(0)`) would pass through unfiltered if normalisation rules
  // ever drift.
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    auto expr{make_expression<typename Traits::add_type>()};
    auto &add{expr.template get<typename Traits::add_type>()};
    if (lhs.coeff().is_valid() && rhs.coeff().is_valid()) {
      auto coeff = lhs.coeff() - rhs.coeff();
      if (!is_zero_number<Traits>(coeff))
        add.set_coeff(std::move(coeff));
    } else if (lhs.coeff().is_valid()) {
      add.set_coeff(lhs.coeff());
    } else if (rhs.coeff().is_valid()) {
      add.set_coeff(-rhs.coeff());
    }
    std::set<expr_holder_t> used_expr;
    for (auto &child : lhs.symbol_map() | std::views::values) {
      auto pos{rhs.symbol_map().find(child)};
      if (pos != rhs.symbol_map().end()) {
        used_expr.insert(pos->second);
        auto combined = child - pos->second;
        if (!is_zero_number<Traits>(combined))
          insert_signed<Traits>(add, std::move(combined));
      } else {
        insert_signed<Traits>(add, child);
      }
    }
    if (used_expr.size() != rhs.size()) {
      for (auto &child : rhs.symbol_map() | std::views::values) {
        if (!used_expr.count(child)) {
          insert_signed<Traits>(add, -child);
        }
      }
    }
    return finalize_add<Traits>(std::move(expr));
  }

  // x+y+z - x --> y+z  (symbol domains only). The combined child is filtered
  // if zero (otherwise (x+y+z)-x leaves a stray 0 in the result), and the
  // final result is passed through finalize_add for trivial-case collapse.
  // The not-found branch uses merge_or_insert rather than push_back so that
  // (-x + y) - x correctly combines the new `-x` with the existing one
  // (-x + (-x) -> -2*x) instead of hitting the duplicate-child guard.
  template <typename SymbolType = typename Traits::symbol_type>
  requires(!std::is_void_v<SymbolType>)
  expr_holder_t dispatch(SymbolType const &) {
    auto expr_add{make_expression<typename Traits::add_type>(lhs)};
    auto &add{expr_add.template get<typename Traits::add_type>()};
    auto pos{add.symbol_map().find(base::m_rhs)};
    if (pos != add.symbol_map().end()) {
      auto combined{pos->second - base::m_rhs};
      add.erase_term(pos);
      if (!is_zero_number<Traits>(combined))
        insert_signed<Traits>(add, std::move(combined));
      return finalize_add<Traits>(std::move(expr_add));
    }
    insert_signed<Traits>(add, -base::m_rhs);
    return finalize_add<Traits>(std::move(expr_add));
  }

protected:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::add_type const &lhs;
};

//==============================================================================
// n_ary_mul_sub_dispatch<Traits> — LHS is mul
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class n_ary_mul_sub_dispatch
    : public sub_dispatch<Traits, n_ary_mul_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, n_ary_mul_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  n_ary_mul_sub_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::mul_type>()} {}

  // 2*x - x --> x  (symbol domains only)
  template <typename SymbolType = typename Traits::symbol_type>
  requires(!std::is_void_v<SymbolType>)
  expr_holder_t dispatch(SymbolType const &) {
    if (auto merged = merge_single_child(); merged.is_valid()) {
      return merged;
    }
    return get_default();
  }

  // 2*(x+y) - (x+y) --> x+y: a like term of the whole sum is not split
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    if (auto merged = merge_single_child(); merged.is_valid()) {
      return merged;
    }
    return base::dispatch(rhs);
  }

  /// c1*expr - c2*expr --> (c1-c2)*expr
  expr_holder_t dispatch(typename Traits::mul_type const &rhs) {
    // hashes are coefficient-blind; like_term_of confirms the children match
    if (lhs.like_term_of(rhs) && !holds_nonfinite<Traits>(m_lhs) &&
        !holds_nonfinite<Traits>(m_rhs)) {
      const auto fac_lhs{get_coefficient<Traits>(lhs, 1)};
      const auto fac_rhs{get_coefficient<Traits>(rhs, 1)};
      const auto folded_result{folded(fac_lhs - fac_rhs, fac_lhs, fac_rhs)};
      if (!folded_result)
        return get_default();
      const auto result{*folded_result};
      if (result == scalar_number{0})
        return Traits::zero();
      const auto abs_result{result.abs()};
      const bool is_negative{numeric_less(result, scalar_number{0})};
      if (abs_result == scalar_number{1} && lhs.size() == 1) {
        auto child = lhs.symbol_map().begin()->second;
        if (is_negative)
          return make_expression<typename Traits::negative_type>(
              std::move(child));
        return child;
      }
      auto expr{make_expression<typename Traits::mul_type>(lhs)};
      auto &mul{expr.template get<typename Traits::mul_type>()};
      mul.set_coeff(Traits::make_constant(abs_result));
      if (is_negative) {
        return make_expression<typename Traits::negative_type>(std::move(expr));
      }
      return expr;
    }
    return get_default();
  }

private:
  // c*e - e --> (c-1)*e, else an invalid holder
  expr_holder_t merge_single_child() {
    // deep-compare: a map find would alias e.g. child x+2 against x
    if (lhs.symbol_map().size() != 1 ||
        !(lhs.symbol_map().begin()->second == base::m_rhs) ||
        holds_nonfinite<Traits>(base::m_lhs)) {
      return expr_holder_t{};
    }
    // an invalid mul coefficient means 1, not 0 (round-2 review:
    // ((x*y)*pow(x,-1)) - y evaluated to -3 via the 0 default)
    const auto value{get_coefficient<Traits>(lhs, 1) - 1};
    if (value == 0) {
      return Traits::zero();
    }
    if (value == 1) {
      return base::m_rhs;
    }
    return Traits::make_constant(value) * base::m_rhs;
  }

  using base::m_lhs;
  using base::m_rhs;
  typename Traits::mul_type const &lhs;
};

//==============================================================================
// symbol_sub_dispatch<Traits> — LHS is a symbol (only for non-void symbol_type)
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class symbol_sub_dispatch
    : public sub_dispatch<Traits, symbol_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, symbol_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  symbol_sub_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::symbol_type>()} {}

  /// x-x --> 0
  expr_holder_t dispatch(typename Traits::symbol_type const &rhs) {
    if (&lhs == &rhs) {
      return Traits::zero();
    }
    return get_default();
  }

  // x - 3*x --> -(2*x)
  expr_holder_t dispatch(typename Traits::mul_type const &rhs) {
    // c*x is a like term of x only when its single child deep-equals x
    // (hash-based checks alias x against x+2 and never match cross-type)
    if (rhs.size() == 1 && rhs.symbol_map().begin()->second == base::m_lhs &&
        !holds_nonfinite<Traits>(base::m_rhs)) {
      const auto value{scalar_number{1} - get_coefficient<Traits>(rhs, 1)};
      if (value == scalar_number{0}) {
        return Traits::zero();
      }
      const auto abs_value{value.abs()};
      const bool is_negative{numeric_less(value, scalar_number{0})};
      if (abs_value == scalar_number{1} && rhs.size() == 1) {
        if (is_negative)
          return make_expression<typename Traits::negative_type>(base::m_lhs);
        return base::m_lhs;
      }
      auto expr{make_expression<typename Traits::mul_type>(rhs)};
      auto &mul{expr.template get<typename Traits::mul_type>()};
      mul.set_coeff(Traits::make_constant(abs_value));
      if (is_negative) {
        return make_expression<typename Traits::negative_type>(std::move(expr));
      }
      return expr;
    }
    return get_default();
  }

private:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::symbol_type const &lhs;
};

//==============================================================================
// one_sub_dispatch<Traits> — LHS is one
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class one_sub_dispatch : public sub_dispatch<Traits, one_sub_dispatch<Traits>> {
  using base = sub_dispatch<Traits, one_sub_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  one_sub_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : base(std::move(lhs), std::move(rhs)) {}

  // 1 - constant
  expr_holder_t dispatch(typename Traits::constant_type const &) {
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (rhs_val) {
      auto value = scalar_number{1} - *rhs_val;
      if (value == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(value);
    }
    return get_default();
  }

  // 1 - (coeff + x): the rule every other constant already has
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    return constant_sub_dispatch<Traits>(base::m_lhs, base::m_rhs)
        .dispatch(rhs);
  }
};

} // namespace detail
} // namespace numsim::cas

#endif // SIMPLIFIER_SUB_H
