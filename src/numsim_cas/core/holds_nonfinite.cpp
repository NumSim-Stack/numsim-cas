#include <numsim_cas/core/holds_nonfinite.h>

#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <type_traits>
#include <unordered_set>
#include <variant>

namespace numsim::cas::detail {
namespace {

template <typename T> struct is_holder : std::false_type {};
template <typename E>
struct is_holder<expression_holder<E>> : std::true_type {};

template <typename T>
concept holder = is_holder<std::remove_cvref_t<T>>::value;

// Calls f on every operand of e, of any domain. The node types come from the
// visitor of e's domain; every node keeps its operands in one of the shapes
// of unary_op, binary_op, ternary_op, n_ary_tree or n_ary_vector.
template <typename Visitor> struct node_operands;
template <typename R, typename... Nodes>
struct node_operands<visitor_return<R, Nodes...>> {
  template <typename Holder, typename F> static void of(Holder const &e, F &f) {
    [[maybe_unused]] bool const matched = (visit<Nodes>(e, f) || ...);
  }

private:
  template <typename Node, typename Holder, typename F>
  static bool visit(Holder const &e, F &f) {
    if (!is_same<Node>(e))
      return false;
    auto const &n = e.template get<Node>();
    if constexpr (requires(Node const &m) {
                    requires holder<decltype(m.expr())>;
                  })
      f(n.expr());
    if constexpr (requires(Node const &m) {
                    requires holder<decltype(m.expr_lhs())>;
                  }) {
      f(n.expr_lhs());
      f(n.expr_rhs());
    }
    if constexpr (requires(Node const &m) {
                    requires holder<decltype(m.expr_cond())>;
                  }) {
      f(n.expr_cond());
      f(n.expr_then());
      f(n.expr_else());
    }
    if constexpr (requires(Node const &m) {
                    requires holder<decltype(m.coeff())>;
                  })
      if (n.coeff().is_valid())
        f(n.coeff());
    if constexpr (requires(Node const &m) { m.symbol_map(); })
      for (auto const &t : n.symbol_map() | std::views::values)
        f(t);
    if constexpr (requires(Node const &m) {
                    requires holder<decltype(*m.data().begin())>;
                  })
      for (auto const &t : n.data())
        f(t);
    return true;
  }
};

double as_double(scalar_number const &v) {
  return std::visit(
      [](auto const &x) -> double {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, rational_t> ||
                      std::is_same_v<T, big_exact>)
          return x.to_double();
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return x.real();
        else
          return static_cast<double>(x);
      },
      v.raw());
}

// The value of a part built of numbers alone that does not fold, such as
// pow(2.0,0.5). It is inexact when a double takes part: only then is a value
// that is not finite a NaN or inf of C.
struct number_value {
  double value;
  bool inexact;

  [[nodiscard]] bool nonfinite() const {
    return inexact && !std::isfinite(value);
  }
  // An exact value that underflows keeps its sign as -0.0; a NaN of exact
  // parts that overflow has no known sign.
  [[nodiscard]] bool may_be_negative() const {
    return std::signbit(value) || std::isnan(value);
  }
  [[nodiscard]] bool pole() const {
    return value == 0.0 && (inexact || !std::signbit(value));
  }
};

// Walks e once and sets found. A node whose walk gave no number and found
// nothing is not walked again: expressions share their nodes.
class nonfinite_walk {
public:
  bool found = false;

  template <typename Expr>
  std::optional<number_value> operator()(expression_holder<Expr> const &e) {
    if (found || !e.is_valid() || m_clean.contains(e.data().get()))
      return std::nullopt;
    auto const v = value_of(e);
    if (!v && !found && ++m_seen > record_threshold)
      m_clean.insert(e.data().get());
    return v;
  }

private:
  static constexpr std::size_t record_threshold = 64;

  template <typename Expr>
  std::optional<number_value> value_of(expression_holder<Expr> const &e) {
    using traits = domain_traits<Expr>;
    if (auto const v = traits::try_numeric(e)) {
      found = found || !is_finite(*v);
      return number_value{as_double(*v), !is_exact(*v)};
    }
    if (auto const *n = as<typename traits::negative_type>(e)) {
      auto v = (*this)(n->expr());
      if (v)
        v->value = -v->value;
      return v;
    }
    using constant_type = typename traits::constant_type;
    if constexpr (requires(constant_type const &w) { w.expr(); })
      if (auto const *w = as<constant_type>(e))
        return (*this)(w->expr());
    if (auto const *p = as<typename traits::pow_type>(e))
      return power(*p);
    if constexpr (requires { typename traits::sqrt_type; })
      if (auto const *r = as<typename traits::sqrt_type>(e))
        return root(*r);
    if constexpr (!std::is_void_v<typename traits::mul_type>)
      if (auto const *m = as<typename traits::mul_type>(e))
        return nary(*m, 1.0, std::multiplies<>{});
    if (auto const *a = as<typename traits::add_type>(e)) {
      auto v = nary(*a, 0.0, std::plus<>{});
      // Exact parts that underflow or cancel as doubles leave the sign of
      // their sum unknown.
      if (v && !v->inexact && v->value == 0.0)
        v->value = std::numeric_limits<double>::quiet_NaN();
      return v;
    }
    node_operands<typename traits::visitor_return_expr_t>::of(e, *this);
    return std::nullopt;
  }

  // A power of 0 is a pole. An exact power is a real number unless a
  // negative base has a non-integer exponent.
  template <typename Pow> std::optional<number_value> power(Pow const &p) {
    auto const b = (*this)(p.expr_lhs());
    auto const x = (*this)(p.expr_rhs());
    if (!b || !x || b->pole())
      return std::nullopt;
    number_value const v{std::pow(b->value, x->value),
                         b->inexact || x->inexact};
    found = found || (v.inexact ? v.nonfinite()
                                : b->may_be_negative() &&
                                      x->value != std::trunc(x->value));
    return v;
  }

  // sqrt(b) is the power b^(1/2) (docs/canonical-spellings.md): not real for
  // a negative b.
  template <typename Root> std::optional<number_value> root(Root const &r) {
    auto const b = (*this)(r.expr());
    if (!b || b->pole())
      return std::nullopt;
    number_value const v{std::sqrt(b->value), b->inexact};
    found = found || (v.inexact ? v.nonfinite() : b->may_be_negative());
    return v;
  }

  // The parts built of numbers alone combine as the node does.
  template <typename Nary, typename Op>
  std::optional<number_value> nary(Nary const &n, double unit, Op op) {
    number_value part{unit, false};
    bool numbers_only = true;
    auto const take = [&](auto const &t) {
      if (auto const w = (*this)(t))
        part = {op(part.value, w->value), part.inexact || w->inexact};
      else
        numbers_only = false;
    };
    if (n.coeff().is_valid())
      take(n.coeff());
    for (auto const &t : n.symbol_map() | std::views::values)
      take(t);
    found = found || part.nonfinite();
    return numbers_only ? std::optional{part} : std::nullopt;
  }

  std::unordered_set<void const *> m_clean;
  std::size_t m_seen = 0;
};

} // namespace

template <typename Expr>
bool holds_nonfinite(expression_holder<Expr> const &e) {
  nonfinite_walk w;
  w(e);
  return w.found;
}

template bool holds_nonfinite(expression_holder<scalar_expression> const &);
template bool
holds_nonfinite(expression_holder<tensor_to_scalar_expression> const &);
template bool holds_nonfinite(expression_holder<tensor_expression> const &);

} // namespace numsim::cas::detail
