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
// pow(2,1/3) or sqrt(2.0). It is inexact when a double takes part: only then
// is a value that is not finite a NaN or inf of C.
struct number_value {
  double value;
  bool inexact;
  // A value that is not zero, but whose double underflowed to 0.
  bool lost = false;
  // Known to be an integer from its structure, never from its double: a
  // number, or a sum, product or non-negative power of integers.
  bool integer = false;
  // Known for an exact integer number.
  std::optional<bool> odd{};
  // A rounded image of a function of a number (log(2)): its double decides
  // no zero test, so a sum of it has no known value.
  bool approx = false;

  [[nodiscard]] bool nonfinite() const {
    return inexact && !std::isfinite(value);
  }
  // An underflow keeps its sign as -0.0; a NaN of exact parts that overflow
  // or cancel has no known sign.
  [[nodiscard]] bool may_be_negative() const {
    return std::signbit(value) || std::isnan(value);
  }
  [[nodiscard]] bool pole() const { return value == 0.0 && !lost; }
};

// Walks e once and sets found. A node whose walk gave no number and found
// nothing is not walked again: expressions share their nodes.
class nonfinite_walk {
public:
  bool found = false;
  // Only an inf or NaN number counts: the facts of such an operand may be
  // wrong, sign(exp(inf*x)). A constant without a value does not count.
  bool inf_nan_only = false;

  // A part without a value of numbers alone and without inf or NaN is kept
  // on its node, whose operands are frozen: a later walk skips it.
  template <typename Expr>
  std::optional<number_value> operator()(expression_holder<Expr> const &e) {
    if (found || !e.is_valid())
      return std::nullopt;
    auto const &node = e.get();
    if (inf_nan_only ? node.cached_finite_numbers() : node.cached_finite())
      return std::nullopt;
    auto const v = value_of(e);
    if (!v && !found) {
      if (inf_nan_only)
        node.cache_finite_numbers();
      else
        node.cache_finite();
    }
    return v;
  }

private:
  template <typename Expr>
  std::optional<number_value> value_of(expression_holder<Expr> const &e) {
    using traits = domain_traits<Expr>;
    if (auto const v = traits::try_numeric(e)) {
      found = found || !is_finite(*v);
      double const d = as_double(*v);
      // An exact 0 is the int64 0: any other exact number at 0.0 underflowed.
      bool const lost = d == 0.0 && is_exact(*v) &&
                        !std::holds_alternative<std::int64_t>(v->raw());
      if (!is_exact(*v))
        return number_value{d, true, false,
                            std::isfinite(d) && d == std::trunc(d)};
      if (!is_integer(*v))
        return number_value{d, false, lost};
      return number_value{d, false, lost, true,
                          !is_integer(*v / scalar_number(std::int64_t{2}))};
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
    if constexpr (requires { typename traits::function_table; }) {
      std::optional<number_value> v;
      if (function_of(e, v, typename traits::function_table{}))
        return v;
    }
    if constexpr (!std::is_void_v<typename traits::mul_type>)
      if (auto const *m = as<typename traits::mul_type>(e))
        return nary(*m, 1.0, std::multiplies<>{});
    if (auto const *a = as<typename traits::add_type>(e)) {
      auto v = nary(*a, 0.0, std::plus<>{});
      // Exact parts, or parts that underflowed, that cancel as doubles leave
      // the sign of their sum unknown.
      if (v && v->value == 0.0 && (!v->inexact || v->lost))
        v->value = std::numeric_limits<double>::quiet_NaN();
      return v;
    }
    node_operands<typename traits::visitor_return_expr_t>::of(e, *this);
    return std::nullopt;
  }

  // A power of 0 is a pole. A power is a real number unless a base that may
  // be negative has an exponent that may not be an integer.
  template <typename Pow> std::optional<number_value> power(Pow const &p) {
    auto const b = (*this)(p.expr_lhs());
    auto const x = (*this)(p.expr_rhs());
    if (!b || !x || b->pole())
      return std::nullopt;
    // a base that may be zero has no known power where the exponent may be
    // negative: a cancelled sum (NaN mark), or a function value near 0, also
    // for an exponent that is no integer
    bool const near_zero = b->approx && std::abs(b->value) < 1e-9;
    if ((std::isnan(b->value) && x->may_be_negative()) ||
        (near_zero && (x->may_be_negative() || !x->integer)))
      return std::nullopt;
    auto v = real_power(*b, *x, std::pow(b->value, x->value));
    v.integer = b->integer && x->integer && !x->may_be_negative();
    return v;
  }

  // sqrt(b) is the power b^(1/2) (docs/canonical-spellings.md).
  template <typename Root> std::optional<number_value> root(Root const &r) {
    auto const b = (*this)(r.expr());
    if (!b || b->pole() || (b->approx && std::abs(b->value) < 1e-9))
      return std::nullopt;
    return real_power(*b, number_value{0.5, false}, std::sqrt(b->value));
  }

  // A function node of the table: true, with its value in v if its argument
  // is a number; a computed argument (tan(2*atan(1))) gives no value, as its
  // double may sit on a pole the table cannot see.
  template <typename Expr, typename... Entries>
  bool function_of(expression_holder<Expr> const &e,
                   std::optional<number_value> &v, function_table<Entries...>) {
    return (function_of<Entries>(e, v) || ...);
  }

  template <typename Entry, typename Expr>
  bool function_of(expression_holder<Expr> const &e,
                   std::optional<number_value> &v) {
    using node = typename Entry::node;
    using fn = typename Entry::function;
    if constexpr (requires(node const &n) {
                    n.expr();
                    fn::value(1.0);
                  }) {
      if (!is_same<node>(e))
        return false;
      auto const &x = e.template get<node>().expr();
      auto const u = (*this)(x);
      if (u && domain_traits<Expr>::try_numeric(x))
        v = function_value<fn>(*u);
      return true;
    } else {
      return false;
    }
  }

  // f(u) as the evaluator's table gives it: a pole or a value outside the
  // domain has no value. The double of an exact u is rounded, so it decides
  // only away from a domain edge; exactly 0 is the exact zero.
  template <typename Fn>
  std::optional<number_value> function_value(number_value const &u) {
    using properties = function_properties<Fn>;
    double const x = u.value;
    if (std::isnan(x) || u.lost || (!u.inexact && !std::isfinite(x)))
      return std::nullopt;
    auto const inside = [](double y) {
      return !properties::poles::at(y) && properties::values::admit_value(y);
    };
    double const margin = std::abs(x) * 1e-9;
    if (!u.inexact && x != 0.0 &&
        (inside(x - margin) != inside(x) || inside(x + margin) != inside(x)))
      return std::nullopt;
    if (!inside(x)) {
      found = found || !inf_nan_only;
      return std::nullopt;
    }
    number_value f{Fn::value(x), u.inexact};
    f.approx = true;
    found = found || (!inf_nan_only && f.nonfinite());
    return f;
  }

  number_value real_power(number_value const &b, number_value const &x,
                          double value) {
    number_value v{value, b.inexact || x.inexact, value == 0.0};
    v.approx = b.approx || x.approx;
    // The sign of an exact power of a negative base is that of the parity of
    // the exponent, which the double of an integer past 2^53 does not keep.
    if (!v.inexact && b.may_be_negative() && x.integer)
      v.value = !x.odd   ? std::numeric_limits<double>::quiet_NaN()
                : *x.odd ? -std::abs(v.value)
                         : std::abs(v.value);
    found = found || (!inf_nan_only &&
                      (v.nonfinite() || (b.may_be_negative() && !x.integer)));
    return v;
  }

  // The parts built of numbers alone combine as the node does. A product
  // 0.0 of parts that are not zero underflowed.
  template <typename Nary, typename Op>
  std::optional<number_value> nary(Nary const &n, double unit, Op op) {
    number_value part{unit, false, false, true};
    bool numbers_only = true;
    bool zero_part = false;
    auto const take = [&](auto const &t) {
      if (auto const w = (*this)(t)) {
        part = {op(part.value, w->value),
                part.inexact || w->inexact,
                part.lost || w->lost,
                part.integer && w->integer,
                {},
                part.approx || w->approx};
        zero_part = zero_part || w->pole();
      } else
        numbers_only = false;
    };
    if (n.coeff().is_valid())
      take(n.coeff());
    for (auto const &t : n.symbol_map() | std::views::values)
      take(t);
    found = found || (!inf_nan_only && part.nonfinite());
    constexpr bool product = std::is_same_v<Op, std::multiplies<>>;
    part.lost = part.value == 0.0 && (part.lost || (product && !zero_part));
    // a sum of a computed constant may cancel past its rounding
    return numbers_only && (product || !part.approx) ? std::optional{part}
                                                     : std::nullopt;
  }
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
bool holds_nonfinite_number(expression_holder<Expr> const &e) {
  nonfinite_walk w;
  w.inf_nan_only = true;
  w(e);
  return w.found;
}
template bool
holds_nonfinite_number(expression_holder<scalar_expression> const &);
template bool
holds_nonfinite_number(expression_holder<tensor_to_scalar_expression> const &);
template bool
holds_nonfinite_number(expression_holder<tensor_expression> const &);

template <typename Expr>
std::optional<bool> numbers_alone_real(expression_holder<Expr> const &e) {
  nonfinite_walk w;
  auto const v = w(e);
  if (w.found)
    return false;
  if (!v)
    return std::nullopt;
  return true;
}

namespace {
struct symbol_search {
  bool found = false;
  template <typename Expr> void operator()(expression_holder<Expr> const &e) {
    using traits = domain_traits<Expr>;
    if (found || !e.is_valid())
      return;
    if constexpr (requires { typename traits::symbol_type; } &&
                  !std::is_void_v<typename traits::symbol_type>)
      if (is_same<typename traits::symbol_type>(e)) {
        found = true;
        return;
      }
    node_operands<typename traits::visitor_return_expr_t>::of(e, *this);
  }
};
} // namespace

template <typename Expr> bool holds_symbol(expression_holder<Expr> const &e) {
  symbol_search s;
  s(e);
  return s.found;
}

template bool holds_symbol(expression_holder<scalar_expression> const &);
template bool
holds_symbol(expression_holder<tensor_to_scalar_expression> const &);
template bool holds_symbol(expression_holder<tensor_expression> const &);

template std::optional<bool>
numbers_alone_real(expression_holder<scalar_expression> const &);
template std::optional<bool>
numbers_alone_real(expression_holder<tensor_to_scalar_expression> const &);
template std::optional<bool>
numbers_alone_real(expression_holder<tensor_expression> const &);

} // namespace numsim::cas::detail
