#ifndef SIMPLIFIER_ADD_H
#define SIMPLIFIER_ADD_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/functions.h>
#include <ranges>
#include <set>
#include <utility>

namespace numsim::cas {
namespace detail {

//==============================================================================
// add_dispatch<Traits, Derived> — Base algorithm for A + B
//==============================================================================
template <typename Traits, typename Derived = void>
requires basic_expression_domain<typename Traits::expression_type>
class add_dispatch {
public:
  using expr_holder_t = typename Traits::expr_holder_t;

  add_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  expr_holder_t get_default() {
    if constexpr (!std::is_void_v<typename Traits::mul_type>) {
      using add_type = typename Traits::add_type;
      using mul_type = typename Traits::mul_type;

      const auto lhs_numeric{is_numeric_expr(m_lhs)};
      const auto rhs_numeric{is_numeric_expr(m_rhs)};

      // Both numeric: combine directly (must precede same-expression check)
      if (lhs_numeric && rhs_numeric)
        return add_numbers<Traits>(m_lhs, m_rhs);

      // Like terms first: (c1*T)+(c2*T) → (c1+c2)*T, T+(c*T) → (1+c)*T
      // (also covers c*T + c*T without nesting muls)
      if (auto merged = try_merge_like(m_lhs, m_rhs); merged.is_valid()) {
        return merged;
      }

      // x + (-(y+z)) is x - (y+z), which flips the sum's terms
      if (auto inner = negated_sum(m_rhs); inner.is_valid()) {
        return m_lhs - inner;
      }
      if (auto inner = negated_sum(m_lhs); inner.is_valid()) {
        return m_rhs - inner;
      }

      // Same expression: expr + expr → 2*expr
      if (m_lhs == m_rhs) {
        auto mul_expr{make_expression<mul_type>()};
        auto &m{mul_expr.template get<mul_type>()};
        m.set_coeff(Traits::make_constant(scalar_number(2)));
        m.push_back(m_rhs);
        return mul_expr;
      }

      auto add_new{make_expression<add_type>()};
      auto &add{add_new.template get<add_type>()};
      if (lhs_numeric) {
        add.set_coeff(m_lhs);
      } else {
        add.push_back(m_lhs);
      }
      if (rhs_numeric) {
        add.set_coeff(m_rhs);
      } else {
        add.push_back(m_rhs);
      }
      return add_new;
    } else {
      // Domains without n_ary_tree mul_type (e.g. tensor) override
      // get_default()
      return m_lhs;
    }
  }

  static bool is_numeric_expr(expr_holder_t const &expr) {
    return Traits::try_numeric(expr).has_value();
  }

  // The sum inside -(sum), else an invalid holder.
  static expr_holder_t negated_sum(expr_holder_t const &expr) {
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(expr)) {
      auto const &inner{expr.template get<negative_type>().expr()};
      if (is_same<typename Traits::add_type>(inner)) {
        return inner;
      }
    }
    return expr_holder_t{};
  }

  // (c1*T)+(c2*T) with equal children → (c1+c2)*T; also T+(c*T) → (1+c)*T.
  // Coefficients combine as expressions so symbolic (t2s) coeffs survive.
  // Returns an invalid holder when the operands are not like terms.
  expr_holder_t try_merge_like(expr_holder_t const &a, expr_holder_t const &b) {
    if constexpr (std::is_void_v<typename Traits::mul_type>) {
      return expr_holder_t{};
    } else {
      using mul_type = typename Traits::mul_type;
      using negative_type = typename Traits::negative_type;
      if (is_same<negative_type>(a) || is_same<negative_type>(b)) {
        return try_merge_negated(a, b);
      }
      const bool a_mul{is_same<mul_type>(a)};
      const bool b_mul{is_same<mul_type>(b)};
      if (!a_mul && !b_mul)
        return expr_holder_t{};
      auto coeff_or_one = [](mul_type const &m) {
        return m.coeff().is_valid() ? m.coeff()
                                    : Traits::make_constant(scalar_number{1});
      };
      if (a_mul && b_mul) {
        auto const &am{a.template get<mul_type>()};
        auto const &bm{b.template get<mul_type>()};
        if (!am.like_term_of(bm) || holds_nonfinite(a) || holds_nonfinite(b))
          return expr_holder_t{};
        return scaled_copy(am, coeff_or_one(am) + coeff_or_one(bm));
      }
      auto const &m{(a_mul ? a : b).template get<mul_type>()};
      auto const &other{a_mul ? b : a};
      if (!(m.size() == 1 && m.symbol_map().begin()->second == other) ||
          holds_nonfinite(a) || holds_nonfinite(b))
        return expr_holder_t{};
      return scaled_copy(m, coeff_or_one(m) +
                                Traits::make_constant(scalar_number{1}));
    }
  }

  // A term as factor * core: c*T -> (c, T), -(u) -> (-c_u, T_u), T -> (1, T).
  std::pair<expr_holder_t, expr_holder_t>
  split_factor(expr_holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(term)) {
      auto [factor, core] =
          split_factor(term.template get<negative_type>().expr());
      return {-factor, core};
    }
    if (is_same<mul_type>(term)) {
      auto const &m{term.template get<mul_type>()};
      if (m.coeff().is_valid()) {
        auto core{make_expression<mul_type>(m)};
        auto &core_mul{core.template get<mul_type>()};
        core_mul.set_coeff({});
        if (core_mul.size() == 1) {
          return {m.coeff(), core_mul.symbol_map().begin()->second};
        }
        return {m.coeff(), core};
      }
    }
    return {Traits::make_constant(scalar_number{1}), term};
  }

  // Like terms where one is a negation: (2*T) + (-(3*T)) -> -T. A negative
  // result is the negation of a positive product, as negation builds it.
  expr_holder_t try_merge_negated(expr_holder_t const &a,
                                  expr_holder_t const &b) {
    auto [factor_a, core_a] = split_factor(a);
    auto [factor_b, core_b] = split_factor(b);
    if (core_a != core_b || holds_nonfinite(a) || holds_nonfinite(b)) {
      return expr_holder_t{};
    }
    auto factor{factor_a + factor_b};
    auto val = Traits::try_numeric(factor);
    if (val && *val < scalar_number{0}) {
      return -scaled_core(Traits::make_constant(-*val), core_a);
    }
    return scaled_core(std::move(factor), core_a);
  }

  expr_holder_t scaled_core(expr_holder_t factor, expr_holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    if (is_same<mul_type>(core)) {
      return scaled_copy(core.template get<mul_type>(), std::move(factor));
    }
    auto mul{make_expression<mul_type>()};
    mul.template get<mul_type>().push_back(core);
    return scaled_copy(mul.template get<mul_type>(), std::move(factor));
  }

  template <typename MulT>
  expr_holder_t scaled_copy(MulT const &m, expr_holder_t coeff) {
    using mul_type = MulT;
    auto val = Traits::try_numeric(coeff);
    if (val && *val == scalar_number{0})
      return Traits::zero(m_lhs);
    auto expr{make_expression<mul_type>(m)};
    auto &mul{expr.template get<mul_type>()};
    if (val && *val == scalar_number{1}) {
      mul.set_coeff({});
      if (mul.size() == 1)
        return mul.symbol_map().begin()->second;
      return expr;
    }
    mul.set_coeff(std::move(coeff));
    return expr;
  }

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return get_default();
  }

  // expr + 0 --> expr
  expr_holder_t dispatch(typename Traits::zero_type const &) { return m_lhs; }

  // expr + (-expr) --> 0
  expr_holder_t dispatch(typename Traits::negative_type const &neg_node) {
    if (m_lhs == neg_node.expr() && !holds_nonfinite(m_lhs)) {
      return Traits::zero(m_lhs);
    }
    return get_default();
  }

  // non-add + add --> swap so add is LHS (triggers the n-ary dispatcher).
  // Unconditional: the void-mul guard sent tensor A+(B+C) to get_default,
  // which nested the rhs add as a single child (round-11 review).
  expr_holder_t dispatch(typename Traits::add_type const &) {
    return m_rhs + m_lhs;
  }

protected:
  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

//==============================================================================
// constant_add_dispatch<Traits> — LHS is constant
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class constant_add_dispatch
    : public add_dispatch<Traits, constant_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, constant_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  constant_add_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : base(std::move(lhs), std::move(rhs)) {}

  // constant + constant
  expr_holder_t dispatch(typename Traits::constant_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (lhs_val && rhs_val)
      return add_numbers<Traits>(base::m_lhs, base::m_rhs);
    return base::get_default();
  }

  // constant + (coeff + x); a symbolic constant (t2s) is a term of the sum,
  // so the sum goes left as for any other term
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::add_type const &rhs) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    if (lhs_val) {
      return fold_constant_into_add_coeff<Traits>(
          make_expression<typename Traits::add_type>(rhs), *lhs_val);
    }
    return base::m_rhs + base::m_lhs;
  }

  // constant + 1
  expr_holder_t dispatch(typename Traits::one_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    if (lhs_val)
      return add_numbers<Traits>(base::m_lhs, base::m_rhs);
    return base::get_default();
  }

  // constant + (-expr)
  expr_holder_t dispatch(typename Traits::negative_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (lhs_val && rhs_val)
      return add_numbers<Traits>(base::m_lhs, base::m_rhs);
    return base::get_default();
  }
};

//==============================================================================
// one_add_dispatch<Traits> — LHS is one
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class one_add_dispatch : public add_dispatch<Traits, one_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, one_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  one_add_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : base(std::move(lhs), std::move(rhs)) {}

  // 1 + constant
  expr_holder_t dispatch(typename Traits::constant_type const &) {
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (rhs_val) {
      const auto value{scalar_number{1} + *rhs_val};
      if (value == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(value);
    }
    return base::get_default();
  }

  // 1 + (coeff + x)
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::add_type const &rhs) {
    return fold_constant_into_add_coeff<Traits>(
        make_expression<typename Traits::add_type>(rhs), scalar_number{1});
  }

  // 1 + 1
  expr_holder_t dispatch(typename Traits::one_type const &) {
    return Traits::make_constant(scalar_number{1} + scalar_number{1});
  }

  // 1 + (-expr)
  expr_holder_t dispatch(typename Traits::negative_type const &) {
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (rhs_val) {
      auto value = scalar_number{1} + *rhs_val;
      if (value == scalar_number{0})
        return Traits::zero();
      return Traits::make_constant(value);
    }
    return base::get_default();
  }
};

//==============================================================================
// n_ary_add_dispatch<Traits> — LHS is add
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class n_ary_add_dispatch
    : public add_dispatch<Traits, n_ary_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, n_ary_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  n_ary_add_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::add_type>()} {}

  // The sum to add into: the left node itself if no other handle holds it.
  // Takes m_lhs; `lhs` then names the node being edited.
  expr_holder_t editable_lhs() {
    return editable_node<typename Traits::add_type>(std::move(base::m_lhs));
  }

  // (coeff + terms) + constant
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::constant_type const &) {
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (rhs_val) {
      return fold_constant_into_add_coeff<Traits>(editable_lhs(), *rhs_val);
    }
    return base::get_default();
  }

  // (coeff + terms) + 1
  expr_holder_t dispatch([[maybe_unused]] typename Traits::one_type const &) {
    return fold_constant_into_add_coeff<Traits>(editable_lhs(),
                                                scalar_number{1});
  }

  // Zero-filter + degenerate collapse after in-place mutation: a
  // cancellation must not leave a literal zero child, a single-child add,
  // or a stale cached hash (review findings on #339/#340).
  expr_holder_t merge_and_finish(expr_holder_t expr_add,
                                 typename Traits::add_type &add,
                                 expr_holder_t combined) {
    if (!is_zero_number<Traits>(combined)) {
      // signed insert: the combined term may exactly negate an existing
      // child; a plain insert would leave a {t,-t} pair (round-8 review)
      add_insert_signed(add, std::move(combined), [](expr_holder_t const &e) {
        return is_zero_number<Traits>(e);
      });
    }
    add.invalidate_hash();
    if (add.size() == 0) {
      return add.coeff().is_valid() ? add.coeff() : Traits::zero();
    }
    if (add.size() == 1 && !add.coeff().is_valid()) {
      return add.symbol_map().begin()->second;
    }
    return expr_add;
  }

  // x+y+z + x --> 2*x+y+z; x+y+... + c*x --> (1+c)*x+y+...
  // (symbol domains only; this template deduces every non-specialized rhs)
  template <typename SymbolType = typename Traits::symbol_type>
  requires(!std::is_void_v<SymbolType>)
  expr_holder_t dispatch(SymbolType const &) {
    auto expr_add{editable_lhs()};
    auto &add{expr_add.template get<typename Traits::add_type>()};
    auto pos{add.find_like(base::m_rhs)};
    if (pos == add.symbol_map().end()) {
      // negation pairs share no hash: (3-x)+x needs a -x probe; a like term
      // of -x merges only if + folds the pair, else adds would nest (round-7)
      auto neg_probe{-base::m_rhs};
      pos = add.find_like(neg_probe);
      if (pos != add.symbol_map().end() && !(pos->second == neg_probe)) {
        auto expr{fold_into_term(add, pos->second, base::m_rhs)};
        if (expr.is_valid()) {
          add.erase_term(pos);
          return merge_and_finish(std::move(expr_add), add, std::move(expr));
        }
        pos = add.symbol_map().end();
      }
    }
    if (pos != add.symbol_map().end()) {
      auto expr{pos->second + base::m_rhs};
      add.erase_term(pos);
      return merge_and_finish(std::move(expr_add), add, std::move(expr));
    }
    add.push_back(base::m_rhs);
    return expr_add;
  }

  // merge two add expressions; zero-filter + collapse since childwise
  // combines may fully cancel ((3+x)+(1-x) -> 4), round-7 review
  // Numbers that do not join stay apart and join again with all the numbers
  // of both sums, so the kept form does not depend on the grouping.
  expr_holder_t dispatch(typename Traits::add_type const &rhs) {
    using add_type = typename Traits::add_type;
    auto const is_zero = [](expr_holder_t const &e) {
      return is_zero_number<Traits>(e);
    };
    auto expr{make_expression<add_type>()};
    auto &add{expr.template get<add_type>()};
    if (!keeps_numbers<Traits>(lhs, rhs)) {
      merge_add(lhs, rhs, add, is_zero);
      return finalize_add<Traits>(std::move(expr));
    }
    // The numbers of the sum with more of them go first: they do not join.
    counted_numbers numbers;
    counted_numbers other;
    auto const l = numbers_apart<Traits>(lhs, numbers);
    auto const r = numbers_apart<Traits>(rhs, other);
    if (numbers.size() < other.size())
      std::swap(numbers, other);
    auto const clean = numbers.size();
    numbers.insert(numbers.end(), other.begin(), other.end());
    merge_add(l.template get<add_type>(), r.template get<add_type>(), add,
              is_zero);
    join_numbers<Traits>(add, std::move(numbers), clean);
    return finalize_add<Traits>(std::move(expr));
  }

  // (coeff + terms) + (-expr)
  expr_holder_t dispatch(typename Traits::negative_type const &rhs) {
    // map keys compare by hash; confirm deep equality before cancelling
    const auto pos{lhs.symbol_map().find(rhs.expr())};
    if (pos != lhs.symbol_map().end() && pos->second == rhs.expr() &&
        !holds_nonfinite(rhs.expr())) {
      auto expr{make_expression<typename Traits::add_type>(lhs)};
      auto &add{expr.template get<typename Traits::add_type>()};
      add.erase_term(rhs.expr());
      add.invalidate_hash();
      if (add.size() == 0) {
        return add.coeff().is_valid() ? add.coeff() : Traits::zero();
      }
      if (add.size() == 1 && !add.coeff().is_valid()) {
        return add.symbol_map().begin()->second;
      }
      return expr;
    }

    auto inner_val = Traits::try_numeric(rhs.expr());
    if (inner_val) {
      return fold_constant_into_add_coeff<Traits>(
          make_expression<typename Traits::add_type>(lhs), -(*inner_val));
    }

    // add + (-add): route through subtraction, which cancels childwise
    // with deep comparison (map keys alone alias e.g. a against 1+a)
    if (is_same<typename Traits::add_type>(rhs.expr())) {
      return base::m_lhs - rhs.expr();
    }

    // non-cancelling -t: insert into a copy — get_default would nest the
    // whole lhs add as a single child (round-9 review)
    auto add_expr{make_expression<typename Traits::add_type>(lhs)};
    auto &add{add_expr.template get<typename Traits::add_type>()};
    insert_signed<Traits>(add, base::m_rhs);
    return detail::finalize_add<Traits>(std::move(add_expr));
  }

protected:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::add_type const &lhs;
};

//==============================================================================
// n_ary_mul_add_dispatch<Traits> — LHS is mul
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class n_ary_mul_add_dispatch
    : public add_dispatch<Traits, n_ary_mul_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, n_ary_mul_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  n_ary_mul_add_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::mul_type>()} {}

  // constant*expr + expr --> (constant+1)*expr  (symbol domains only)
  template <typename SymbolType = typename Traits::symbol_type>
  requires(!std::is_void_v<SymbolType>)
  expr_holder_t dispatch(SymbolType const &) {
    // deep single-child check: a map find would alias child x+2 against x
    if (lhs.size() == 1 && lhs.symbol_map().begin()->second == base::m_rhs &&
        !holds_nonfinite(base::m_lhs)) {
      return base::scaled_copy(
          lhs, Traits::make_constant(get_coefficient<Traits>(lhs, 1) + 1));
    }
    return get_default();
  }

  /// c1*T + c2*T --> (c1+c2)*T. Like terms holding a number that is not
  /// finite do not merge: they stay a sum, and T + T is the product 2*T.
  expr_holder_t dispatch(typename Traits::mul_type const &rhs) {
    if (lhs.like_term_of(rhs))
      if (auto merged = base::try_merge_like(base::m_lhs, base::m_rhs);
          merged.is_valid())
        return merged;
    // T + T by the order that keys a sum's terms: NaN makes T == T false
    if (!(base::m_lhs < base::m_rhs) && !(base::m_rhs < base::m_lhs))
      return Traits::make_constant(scalar_number{2}) * base::m_rhs;
    return get_default();
  }

private:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::mul_type const &lhs;
};

//==============================================================================
// symbol_add_dispatch<Traits> — LHS is symbol (only for non-void symbol_type)
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class symbol_add_dispatch
    : public add_dispatch<Traits, symbol_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, symbol_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  symbol_add_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::symbol_type>()} {}

  /// x+x --> 2*x
  expr_holder_t dispatch(typename Traits::symbol_type const &rhs) {
    if (lhs == rhs) {
      auto mul{make_expression<typename Traits::mul_type>()};
      mul.template get<typename Traits::mul_type>().set_coeff(
          Traits::make_constant(scalar_number{2}));
      mul.template get<typename Traits::mul_type>().push_back(base::m_rhs);
      return mul;
    }
    return get_default();
  }

  // x + c*x --> (c+1)*x
  expr_holder_t dispatch(typename Traits::mul_type const &rhs) {
    // deep single-child check: a map find would alias child x+2 against x
    if (rhs.size() == 1 && rhs.symbol_map().begin()->second == base::m_lhs &&
        !holds_nonfinite(base::m_rhs)) {
      return base::scaled_copy(
          rhs, Traits::make_constant(get_coefficient<Traits>(rhs, 1) + 1));
    }
    return get_default();
  }

private:
  using base::m_lhs;
  using base::m_rhs;
  typename Traits::symbol_type const &lhs;
};

//==============================================================================
// negative_add_dispatch<Traits> — LHS is negative
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class negative_add_dispatch
    : public add_dispatch<Traits, negative_add_dispatch<Traits>> {
  using base = add_dispatch<Traits, negative_add_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;

  using base::get_default;

  negative_add_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::negative_type>()} {}

  // (-lhs) + (-rhs) --> -(lhs+rhs)
  expr_holder_t dispatch(typename Traits::negative_type const &rhs) {
    return -(lhs.expr() + rhs.expr());
  }

  // -expr + (coeff + terms)
  expr_holder_t dispatch([[maybe_unused]]
                         typename Traits::add_type const &rhs) {
    auto inner_val = Traits::try_numeric(lhs.expr());
    if (inner_val) {
      return fold_constant_into_add_coeff<Traits>(
          make_expression<typename Traits::add_type>(rhs), -(*inner_val));
    }
    auto add_expr{make_expression<typename Traits::add_type>(rhs)};
    auto &add{add_expr.template get<typename Traits::add_type>()};
    // (-x) + (y - x): the map may already hold -x, so merge instead of a
    // raw push_back (which asserts on duplicates)
    insert_signed<Traits>(add, base::m_lhs);
    return detail::finalize_add<Traits>(std::move(add_expr));
  }

  // -expr + c
  expr_holder_t dispatch(typename Traits::constant_type const &) {
    auto lhs_val = Traits::try_numeric(base::m_lhs);
    auto rhs_val = Traits::try_numeric(base::m_rhs);
    if (lhs_val && rhs_val)
      return add_numbers<Traits>(base::m_lhs, base::m_rhs);
    return base::get_default();
  }

  // -expr + expr --> 0 (generic fallback)
  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    if (lhs.expr() == base::m_rhs && !holds_nonfinite(base::m_rhs)) {
      return Traits::zero();
    }
    return base::get_default();
  }

private:
  typename Traits::negative_type const &lhs;
};

} // namespace detail
} // namespace numsim::cas

#endif // SIMPLIFIER_ADD_H
