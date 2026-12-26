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
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <type_traits>
#include <unordered_set>
#include <utility>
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

// m * 2^e with |m| in [0.5, 1), or 0, inf or NaN with e = 0: the value of a
// part built of numbers alone, which an exact kept fold takes past the range
// of a double.
struct wide {
  double m;
  std::int64_t e;

  static wide normal(double m, std::int64_t e) {
    if (m == 0.0 || !std::isfinite(m))
      return {m, 0};
    int k = 0;
    double const f = std::frexp(m, &k);
    return {f, e + k};
  }
  static wide of(double v) { return normal(v, 0); }

  [[nodiscard]] double to_double() const {
    if (m == 0.0 || !std::isfinite(m))
      return m;
    if (e > 2000)
      return std::copysign(std::numeric_limits<double>::infinity(), m);
    if (e < -2000)
      return std::copysign(0.0, m);
    return std::ldexp(m, static_cast<int>(e));
  }

  friend wide operator*(wide const &a, wide const &b) {
    return normal(a.m * b.m, a.e + b.e);
  }

  friend wide operator+(wide const &a, wide const &b) {
    if (!std::isfinite(a.m) || !std::isfinite(b.m))
      return of(a.m + b.m);
    if (a.m == 0.0 || b.m == 0.0)
      return a.m == 0.0 ? b : a;
    auto const &[hi, lo] = a.e >= b.e ? std::pair{a, b} : std::pair{b, a};
    auto const d = lo.e - hi.e;
    return normal(hi.m + (d < -2000 ? 0.0 : std::ldexp(lo.m, int(d))), hi.e);
  }

  // b^x for a non-zero b; NaN for a negative b and a non-integer x.
  static wide power(wide const &b, wide const &x) {
    double const exponent = x.to_double();
    double const t =
        exponent * (std::log2(std::abs(b.m)) + static_cast<double>(b.e));
    if (!std::isfinite(b.m) || !std::isfinite(t) ||
        (b.m < 0 && exponent != std::trunc(exponent)))
      return of(std::pow(b.to_double(), exponent));
    double const sign = b.m < 0 && std::fmod(exponent, 2.0) != 0.0 ? -1.0 : 1.0;
    // Past 2^(2^40) the value is inf or 0 for any further use here.
    if (std::abs(t) > 0x1p40)
      return of(sign * (t > 0 ? std::numeric_limits<double>::infinity() : 0.0));
    double const whole = std::floor(t);
    return normal(sign * std::exp2(t - whole),
                  static_cast<std::int64_t>(whole));
  }
};

// It is inexact when a double takes part: only then is a value past the
// range of a double not finite.
struct number_value {
  wide value;
  bool inexact;

  [[nodiscard]] bool nonfinite() const {
    return inexact && !std::isfinite(value.to_double());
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
      if (auto const *big = std::get_if<big_exact>(&v->raw())) {
        std::int64_t exponent = 0;
        double const m = big->frexp(exponent);
        return number_value{wide::normal(m, exponent), false};
      }
      return number_value{wide::of(as_double(*v)), !is_exact(*v)};
    }
    if (auto const *n = as<typename traits::negative_type>(e)) {
      auto v = (*this)(n->expr());
      if (v)
        v->value.m = -v->value.m;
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
        return nary(*m, wide::of(1.0), std::multiplies<>{});
    if (auto const *a = as<typename traits::add_type>(e))
      return nary(*a, wide::of(0.0), std::plus<>{});
    node_operands<typename traits::visitor_return_expr_t>::of(e, *this);
    return std::nullopt;
  }

  // A power of 0 is a pole, not a kept fold. An exact power is a real number
  // unless a negative base has a non-integer exponent.
  template <typename Pow> std::optional<number_value> power(Pow const &p) {
    auto const b = (*this)(p.expr_lhs());
    auto const x = (*this)(p.expr_rhs());
    if (!b || !x || b->value.m == 0.0)
      return std::nullopt;
    number_value const v{wide::power(b->value, x->value),
                         b->inexact || x->inexact};
    double const exponent = x->value.to_double();
    found = found ||
            (v.inexact ? v.nonfinite()
                       : b->value.m < 0 && exponent != std::trunc(exponent));
    return v;
  }

  // sqrt(b) is the power b^(1/2) (docs/canonical-spellings.md): not real for
  // a negative b.
  template <typename Root> std::optional<number_value> root(Root const &r) {
    auto const b = (*this)(r.expr());
    if (!b || b->value.m == 0.0)
      return std::nullopt;
    number_value const v{wide::power(b->value, wide::of(0.5)), b->inexact};
    found = found || (v.inexact ? v.nonfinite() : b->value.m < 0);
    return v;
  }

  // The parts built of numbers alone combine as the kept fold of the node.
  template <typename Nary, typename Op>
  std::optional<number_value> nary(Nary const &n, wide unit, Op op) {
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

template <typename Expr>
std::optional<double> numbers_value(expression_holder<Expr> const &e) {
  nonfinite_walk w;
  auto const v = w(e);
  return v ? std::optional{v->value.to_double()} : std::nullopt;
}

template std::optional<double>
numbers_value(expression_holder<scalar_expression> const &);
template std::optional<double>
numbers_value(expression_holder<tensor_to_scalar_expression> const &);
template std::optional<double>
numbers_value(expression_holder<tensor_expression> const &);

} // namespace numsim::cas::detail
