#ifndef NUMSIM_TENSCAS_CORE_SIMPLIFIER_FUNCTION_RULES_H
#define NUMSIM_TENSCAS_CORE_SIMPLIFIER_FUNCTION_RULES_H

#include <numsim_tenscas/core/simplifier/function_domains.h>
#include <numsim_tenscas/core/simplifier/rule_facts.h>
#include <numsim_tenscas/core/simplifier/simplifier_common.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>
#include <numsim_tenscas/core/simplifier/simplifier_pow.h>
#include <numsim_tenscas/functions.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// The folds of the unary functions, written once against domain_traits. Each
// function has one ordered list of rules; a rule applies in every domain that
// has the node types it names, and a factory tries the list of its function
// before it builds the node.

namespace numsim::tenscas::detail {

// The product of two function nodes; fn_pow is in function_domains.h. A rule
// that names set_aside(e) has its factors kept out of the product and joined
// in rebuild with those held(factors) finds, as a rule of a sum has.
struct fn_product {
  static constexpr std::string_view name = "product";
  template <typename Traits> using node = typename Traits::mul_type;
};

// A sum, whose rules join two of its terms by match. The sum finds the pairs
// in one of two ways, by what the rule names besides classify and match:
//   partners(t)   the terms t pairs with; the sum looks them up by key.
//   set_aside(e)  the term kept out of the sum for e. In rebuild these are
//                 joined with the terms held(add) finds; whole() may give the
//                 sum as one term instead, and parts(t) are the terms a
//                 joined term gives the sum.
struct fn_sum {
  static constexpr std::string_view name = "sum";
  template <typename Traits> using node = typename Traits::add_type;
};

template <typename Traits, typename Fn>
concept has_function = requires { typename Fn::template node<Traits>; };

template <typename Traits, typename Fn>
using function_node = typename Fn::template node<Traits>;

template <typename Holder> rule_match<Holder> folds_to(Holder result) {
  return {{}, std::move(result)};
}

template <typename Holder>
rule_match<Holder> folds_to(Holder guarded, Holder result) {
  return {{{{std::move(guarded)}}}, std::move(result)};
}

// The node of type Node that e is, or null.
template <typename Node, typename Holder> Node const *as(Holder const &e) {
  return is_same<Node>(e) ? &e.template get<Node>() : nullptr;
}

// An integer exponent n of pow(b, n).
template <typename Traits>
std::optional<std::int64_t>
integer_exponent(typename Traits::expr_holder_t const &n) {
  auto const v = Traits::try_numeric(n);
  return v ? pow_integer_exponent(*v) : std::nullopt;
}

// c and e/c for a product e with a number c other than the exact 1 or -1 as
// its coefficient; e/c is e without it, a single factor standing for itself.
template <typename Traits>
std::optional<std::pair<scalar_number, typename Traits::expr_holder_t>>
split_coefficient(typename Traits::expr_holder_t const &e) {
  using mul_type = typename Traits::mul_type;
  auto const *mul = as<mul_type>(e);
  if (!mul || !mul->coeff().is_valid())
    return std::nullopt;
  auto const c = Traits::try_numeric(mul->coeff());
  if (!c || is_one(*c) || is_one(-*c))
    return std::nullopt;
  if (mul->symbol_map().size() == 1)
    return std::pair{*c, mul->symbol_map().begin()->second};
  auto rest = make_expression<mul_type>(*mul);
  rest.template get<mul_type>().set_coeff(typename Traits::expr_holder_t{});
  return std::pair{*c, std::move(rest)};
}

// ── Rules. Each has a name and, for a domain, a rule type of the contract
// of rule_facts.h; the rule type exists only where its node types do. ──────

// f(0) = Value, as a number of the argument's kind.
template <int Value> struct value_at_zero {
  static constexpr std::string_view name = "f(0)";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      if (auto r = fold_function_at_zero<Traits>(e, Value))
        return folds_to(std::move(*r));
      return std::nullopt;
    }
  };
};

// f(1) = Value at an exact 1; a double 1 is folded by fold_function_at_double.
template <int Value> struct value_at_one {
  static constexpr std::string_view name = "f(1)";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const v = Traits::try_numeric(e);
      if (!v || !is_one(*v))
        return std::nullopt;
      return folds_to(Traits::make_constant(scalar_number{Value}));
    }
  };
};

// A function the table gives an IEEE value: f(u) is Fn::value(u).
template <typename Fn>
concept numeric_function = requires(double u) {
  { Fn::value(u) } -> std::same_as<double>;
};

// f(u) for a double u where the table admits a value and f has no pole: the
// double the evaluator gives, so no domain is widened. inf gives the C result
// and NaN gives NaN; a zero of either sign folds as any double (acos(0.0)).
template <typename Traits, numeric_function Fn>
std::optional<typename Traits::expr_holder_t>
fold_function_at_double(typename Traits::expr_holder_t const &e) {
  using properties = function_properties<Fn>;
  auto const v = Traits::try_numeric(e);
  auto const *u = v ? std::get_if<double>(&v->raw()) : nullptr;
  if (!u)
    return std::nullopt;
  if (!std::isnan(*u) &&
      (properties::poles::at(*u) || !properties::values::admit_value(*u)))
    return std::nullopt;
  return Traits::make_constant(scalar_number{Fn::value(*u)});
}

// |u| and sign(u) of u = ±inf or NaN, as the evaluator's default policy gives
// them (sign(-inf) = -1, abs(nan) = nan), so 0*sign(nan) is NaN. No fact holds
// of either, so no other rule folds.
template <typename Fn> struct value_at_nonfinite {
  static constexpr std::string_view name = "f(inf), f(nan)";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const v = Traits::try_numeric(e);
      auto const *u = v ? std::get_if<double>(&v->raw()) : nullptr;
      if (!u || std::isfinite(*u))
        return std::nullopt;
      if (std::isnan(*u) || std::is_same_v<Fn, fn_abs>)
        return folds_to(Traits::make_constant(scalar_number{std::abs(*u)}));
      return folds_to(*u > 0 ? Traits::one() : -Traits::one());
    }
  };
};

// f(g(x)) = x for the inverse g of f, where the domain table makes g(x)
// defined.
template <typename Inner> struct inverse_of {
  static constexpr std::string_view name = "f(g(x)) = x";
  template <typename Traits>
  requires has_function<Traits, Inner>
  using rule = inverse_pair_rule<Traits, function_node<Traits, Inner>,
                                 argument_facts<typename Traits::function_table,
                                                function_node<Traits, Inner>>>;
};

// f(-x) = sign·f(x) for a function the table gives a parity; a sum gives
// its sign by unsigned_operand, so f(S) and f(-S) have one form.
template <typename Fn> struct parity {
  static constexpr int sign = function_properties<Fn>::parity::sign;
  static constexpr std::string_view name =
      sign < 0 ? "f(-x) = -f(x)" : "f(-x) = f(x)";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const arg = unsigned_operand<Traits>(e);
      if (!arg)
        return std::nullopt;
      auto r = Fn::call(*arg);
      return folds_to(sign < 0 ? -std::move(r) : std::move(r));
    }
  };
};

// log(sqrt(x)) = log(x)/2.
struct log_of_sqrt {
  static constexpr std::string_view name = "log(sqrt(x)) = log(x)/2";
  template <typename Traits>
  requires has_function<Traits, fn_sqrt>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *root = as<function_node<Traits, fn_sqrt>>(e);
      if (!root)
        return std::nullopt;
      return folds_to(fn_log::call(root->expr()) *
                      Traits::make_constant(scalar_number{1, 2}));
    }
  };
};

// log(b^n) = n·log(b) for b > 0.
struct log_of_power {
  static constexpr std::string_view name = "log(b^n) = n*log(b), b > 0";
  template <typename Traits> struct rule {
    using facts = needs<fact_positive>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *p = as<typename Traits::pow_type>(e);
      if (!p || !facts::template hold<Traits>(p->expr_lhs()))
        return std::nullopt;
      return folds_to(p->expr_lhs(),
                      p->expr_rhs() * fn_log::call(p->expr_lhs()));
    }
  };
};

// sqrt(b^2) = b for b >= 0.
struct sqrt_of_square {
  static constexpr std::string_view name = "sqrt(b^2) = b, b >= 0";
  template <typename Traits> struct rule {
    using facts = needs<fact_nonnegative>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *p = as<typename Traits::pow_type>(e);
      if (!p || Traits::try_numeric(p->expr_rhs()) != scalar_number{2})
        return std::nullopt;
      return folds_to(p->expr_lhs(), p->expr_lhs());
    }
  };
};

// sqrt(exp(x)) = exp(x/2).
struct sqrt_of_exp {
  static constexpr std::string_view name = "sqrt(exp(x)) = exp(x/2)";
  template <typename Traits>
  requires has_function<Traits, fn_exp>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *ex = as<function_node<Traits, fn_exp>>(e);
      if (!ex)
        return std::nullopt;
      return folds_to(fn_exp::call(ex->expr() *
                                   Traits::make_constant(scalar_number{1, 2})));
    }
  };
};

// |x| = x for x >= 0 and |x| = -x for x <= 0.
template <typename Fact, int Sign> struct abs_of_signed {
  static constexpr std::string_view name =
      Sign > 0 ? "|x| = x, x >= 0" : "|x| = -x, x <= 0";
  template <typename Traits> struct rule {
    using facts = needs<Fact>;
    using holder = typename Traits::expr_holder_t;
    // The fact is cheap and -e is not, so it is checked first.
    static std::optional<rule_match<holder>> match(holder const &e) {
      if (!facts::template hold<Traits>(e))
        return std::nullopt;
      return folds_to(e, Sign > 0 ? e : -e);
    }
  };
};

// sign(x) = Sign for an x of that sign; x is dropped, defined or not, unless
// it holds an inf or NaN number, whose facts may be wrong: sign(exp(inf*x)).
template <typename Fact, int Sign> struct sign_of_signed {
  static constexpr std::string_view name =
      Sign > 0 ? "sign(x) = 1, x > 0" : "sign(x) = -1, x < 0";
  template <typename Traits> struct rule {
    using facts = needs<Fact, fact_defined>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      return folds_to(e, Sign > 0 ? Traits::one() : -Traits::one());
    }
  };
};

// |c·x| = |c|·|x| and sign(c·x) = sign(c)·sign(x) for a number c, also the
// one a sum gives (sum_operand).
template <typename Fn> struct scaled_argument {
  static constexpr std::string_view name = "f(c*x) = f(c)*f(x)";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto split = split_coefficient<Traits>(e);
      if (!split)
        split = sum_operand<Traits>(e);
      if (!split)
        return std::nullopt;
      auto const &[c, x] = *split;
      // NaN has no sign to take out: sign(nan*x) stays, and is NaN.
      if (is_nan(c))
        return std::nullopt;
      // A zero factor has no sign to take out; construction folds 0*x first.
      if (c == scalar_number{0})
        return std::nullopt;
      bool const negative = numeric_less(c, scalar_number{0});
      auto const factor = std::is_same_v<Fn, fn_abs>
                              ? (negative ? -c : c)
                              : scalar_number{negative ? -1 : 1};
      return folds_to(Traits::make_constant(factor) * Fn::call(x));
    }
  };
};

// sign(|b|) = sign(b)^2: |b| is 0 exactly where b is.
struct sign_of_abs {
  static constexpr std::string_view name = "sign(|b|) = sign(b)^2";
  template <typename Traits>
  requires has_function<Traits, fn_abs>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *a = as<function_node<Traits, fn_abs>>(e);
      if (!a)
        return std::nullopt;
      return folds_to(pow(fn_sign::call(a->expr()),
                          Traits::make_constant(scalar_number{2})));
    }
  };
};

// sign(sign(b)) = sign(b) and |sign(b)| = sign(b)^2: sign(b) is -1, 0 or 1.
template <typename Fn> struct of_sign {
  static constexpr std::string_view name = std::is_same_v<Fn, fn_sign>
                                               ? "sign(sign(b)) = sign(b)"
                                               : "|sign(b)| = sign(b)^2";
  template <typename Traits>
  requires has_function<Traits, fn_sign>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      if (!as<function_node<Traits, fn_sign>>(e))
        return std::nullopt;
      if constexpr (std::is_same_v<Fn, fn_sign>)
        return folds_to(e);
      else
        return folds_to(pow(e, Traits::make_constant(scalar_number{2})));
    }
  };
};

// sign(b^n) = sign(b)^n for an integer n.
struct sign_of_power {
  static constexpr std::string_view name = "sign(b^n) = sign(b)^n";
  template <typename Traits> struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &e) {
      auto const *p = as<typename Traits::pow_type>(e);
      if (!p || !integer_exponent<Traits>(p->expr_rhs()))
        return std::nullopt;
      return folds_to(pow(fn_sign::call(p->expr_lhs()), p->expr_rhs()));
    }
  };
};

// |b|^n = b^n for an even n, and b^(n-1)·|b| for an odd n >= 3.
struct abs_power {
  static constexpr std::string_view name = "pow(|b|, n), integer n";
  template <typename Traits>
  requires has_function<Traits, fn_abs>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &b,
                                                   holder const &n) {
      auto const *a = as<function_node<Traits, fn_abs>>(b);
      auto const k = integer_exponent<Traits>(n);
      if (!a || !k)
        return std::nullopt;
      if (*k % 2 == 0)
        return folds_to(pow(a->expr(), n));
      if (*k < 3)
        return std::nullopt;
      return folds_to(
          pow(a->expr(), Traits::make_constant(scalar_number{*k - 1})) * b);
    }
  };
};

// hypot1(b)^(2k) = (1 + b^2)^k for an integer k >= 1; both overflow at the same
// |b|. A negative power stays: hypot1(b)^-2 keeps values (1 + b^2)^-1 loses.
// Scalar only, like the other pow rules: the tensor-to-scalar pow folds
// pow(sqrt(1 + g^2), 2) neither.
struct hypot1_even_power {
  static constexpr std::string_view name = "pow(hypot1(b), 2k), integer k >= 1";
  template <typename Traits>
  requires has_function<Traits, fn_hypot1> && has_function<Traits, fn_abs>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &b,
                                                   holder const &n) {
      auto const *h = as<function_node<Traits, fn_hypot1>>(b);
      auto const k = integer_exponent<Traits>(n);
      if (!h || !k || *k < 2 || *k % 2 != 0)
        return std::nullopt;
      auto sum = Traits::make_constant(scalar_number{1}) +
                 pow(h->expr(), Traits::make_constant(scalar_number{2}));
      if (*k == 2)
        return folds_to(std::move(sum));
      return folds_to(
          pow(std::move(sum), Traits::make_constant(scalar_number{*k / 2})));
    }
  };
};

// sign(b)^n = sign(b) for an odd n >= 3, and sign(b)^2 for an even n >= 4.
struct sign_power {
  static constexpr std::string_view name = "pow(sign(b), n), integer n";
  template <typename Traits>
  requires has_function<Traits, fn_sign>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &b,
                                                   holder const &n) {
      auto const k = integer_exponent<Traits>(n);
      if (!is_same<function_node<Traits, fn_sign>>(b) || !k || *k < 3)
        return std::nullopt;
      if (*k % 2 != 0)
        return folds_to(b);
      return folds_to(pow(b, Traits::make_constant(scalar_number{2})));
    }
  };
};

// An indicator (a value of 0 or 1) to a positive number n is itself.
struct indicator_power {
  static constexpr std::string_view name = "pow(indicator, n), n > 0";
  template <typename Traits>
  requires requires(typename Traits::expr_holder_t const &e) {
    { Traits::indicator(e) } -> std::same_as<bool>;
  }
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    static std::optional<rule_match<holder>> match(holder const &b,
                                                   holder const &n) {
      auto const v = Traits::try_numeric(n);
      if (!v || !numeric_less(scalar_number{0}, *v) || !Traits::indicator(b))
        return std::nullopt;
      return folds_to(b);
    }
  };
};

// What a product knows of the powers P of a base b next to its sign and abs
// factors |b|^n: merged is b^n·P as power_group merges it; traded is merged
// with one b taken out where that keeps the value at b = 0; nonnegative,
// whether merged is real only for b >= 0 (a number exponent that is no
// integer), where it holds the other powers |b|^r as b^r too; vanishes,
// whether merged is 0 or undefined at b = 0; inexact_sign, whether a sign
// exponent is a double, which a kept sign(b)^2 keeps.
template <typename Holder> struct sign_abs_powers {
  std::vector<Holder> merged;
  std::optional<std::vector<Holder>> traded{};
  bool nonnegative = false;
  bool vanishes = false;
  bool inexact_sign = false;
};

// sign(b)^m·|b|^n·P for the powers P of b, the sums of the sign and abs
// factors with an integer exponent >= 1: |b| = sign(b)·b makes it
// sign(b)^(m+n)·P' for P' = b^n·P. That is P' where P' is real only for
// b >= 0, and for an even m+n where P' is 0 or undefined at b = 0; for an odd
// m+n it is |b|·P'/b where P' has a b to give up. Otherwise sign(b) or
// sign(b)^2 stays next to P'. A sign or abs factor with an exponent below 1
// keeps its pole at b = 0 and stays apart, and so does a power of |b| to a
// double; a power |b|^E gives its whole part w >= 1 to n.
struct sign_abs_product {
  static constexpr std::string_view name = "sign(b)^m*|b|^n*b^k";
  template <typename Traits>
  requires has_function<Traits, fn_abs> && has_function<Traits, fn_sign>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;

    // f as sign(b)^m (is_sign) or |b|^n, with b and the exponent.
    struct part {
      holder base;
      bool is_sign;
      std::int64_t exponent;
    };
    static std::optional<part> classify(holder const &f) {
      auto const *p = as<typename Traits::pow_type>(f);
      auto const &g = p ? p->expr_lhs() : f;
      auto const k = p ? integer_exponent<Traits>(p->expr_rhs())
                       : std::optional<std::int64_t>{1};
      if (!k)
        return std::nullopt;
      if (auto const *s = as<function_node<Traits, fn_sign>>(g))
        return part{s->expr(), true, *k};
      if (auto const *a = as<function_node<Traits, fn_abs>>(g))
        return part{a->expr(), false, *k};
      return std::nullopt;
    }

    // The factors of the one form, which replace the parts and P.
    struct form : rule_guard<holder> {
      std::vector<holder> result;
    };
    static std::optional<form> match(holder const &b, std::int64_t m,
                                     std::int64_t n,
                                     sign_abs_powers<holder> p) {
      if (m == 0 && n == 0 && !p.nonnegative)
        return std::nullopt;
      auto with = [](std::vector<holder> factors, holder f) {
        if (f.is_valid())
          factors.push_back(std::move(f));
        return form{{}, std::move(factors)};
      };
      if (p.nonnegative)
        return with(std::move(p.merged), {});
      if ((m % 2 + n % 2) % 2 == 0)
        return with(std::move(p.merged),
                    p.vanishes ? holder{}
                               : pow(fn_sign::call(b),
                                     Traits::make_constant(
                                         p.inexact_sign ? scalar_number{2.0}
                                                        : scalar_number{2})));
      if (p.traded)
        return with(std::move(*p.traded), fn_abs::call(b));
      return with(std::move(p.merged), fn_sign::call(b));
    }
  };
};

// sin(x)^2 + cos(x)^2 = 1 for two terms of a sum, and -1 for the two negated,
// plus the zero times x, which is NaN for an inf in x. The one has the kind of
// the exponents: exact for two exact 2, else a double.
struct pythagorean_sum {
  static constexpr std::string_view name = "sin(x)^2+cos(x)^2";
  template <typename Traits>
  requires has_function<Traits, fn_sin> && has_function<Traits, fn_cos>
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;

    // t as sin(x)^2 (is_sin) or cos(x)^2 or the negation of one, with x and
    // whether the 2 is exact.
    struct part {
      holder argument;
      bool is_sin;
      bool exact;
      bool negated;
    };
    static std::optional<part> classify(holder const &t) {
      auto const *negative = as<typename Traits::negative_type>(t);
      auto const *p =
          as<typename Traits::pow_type>(negative ? negative->expr() : t);
      if (!p)
        return std::nullopt;
      auto const n = Traits::try_numeric(p->expr_rhs());
      if (!n || *n != scalar_number{2})
        return std::nullopt;
      bool const negated = negative != nullptr;
      if (auto const *s = as<function_node<Traits, fn_sin>>(p->expr_lhs()))
        return part{s->expr(), true, is_exact(*n), negated};
      if (auto const *c = as<function_node<Traits, fn_cos>>(p->expr_lhs()))
        return part{c->expr(), false, is_exact(*n), negated};
      return std::nullopt;
    }

    // The terms t is a pair with: the other function of its argument under
    // the sign of t, squared by a 2 of either kind. A sum finds them by key.
    static std::array<holder, 2> partners(holder const &t) {
      auto const x = classify(t);
      if (!x)
        return {};
      auto const other =
          x->is_sin
              ? make_expression<function_node<Traits, fn_cos>>(x->argument)
              : make_expression<function_node<Traits, fn_sin>>(x->argument);
      std::array<holder, 2> terms{Traits::make_constant(scalar_number{2}),
                                  Traits::make_constant(scalar_number{2.0})};
      for (auto &term : terms) {
        term =
            make_expression<typename Traits::pow_type>(other, std::move(term));
        if (x->negated)
          term =
              make_expression<typename Traits::negative_type>(std::move(term));
      }
      return terms;
    }

    static std::optional<rule_match<holder>> match(holder const &a,
                                                   holder const &b) {
      auto const x = classify(a);
      auto const y = classify(b);
      if (!x || !y || x->is_sin == y->is_sin || x->negated != y->negated ||
          x->argument != y->argument)
        return std::nullopt;
      bool const exact = x->exact && y->exact;
      auto one = exact ? scalar_number{1} : scalar_number{1.0};
      auto zero =
          Traits::make_constant(exact ? scalar_number{0} : scalar_number{0.0});
      return folds_to(
          Traits::make_constant(x->negated ? -one : std::move(one)) +
          zero_product<Traits>(zero, x->argument));
    }
  };
};

// The number a wrapped scalar gives a sum: w(c+s) gives c and w(-(c+s))
// gives -c, keeping w(s) or w(-s).
template <typename Inner> struct sum_number {
  using holder = typename Inner::expr_holder_t;
  using add_type = typename Inner::add_type;

  static bool holds(holder const &s) {
    auto const *add = as<add_type>(sum_of(s));
    return add && add->coeff().is_valid() &&
           Inner::try_numeric(add->coeff()).has_value();
  }

  // The rest is s minus the number, built by the scalar -, so it has the
  // form every scalar sum has.
  static std::pair<scalar_number, holder> split(holder const &s) {
    auto const &sum = sum_of(s).template get<add_type>();
    auto c = *Inner::try_numeric(sum.coeff());
    bool const negated = is_same<typename Inner::negative_type>(s);
    if (negated)
      c = -c;
    auto rest = s - Inner::make_constant(c);
    // A number that does not cancel (inf, NaN) is taken off the node instead.
    if (holds(rest)) {
      rest = make_expression<add_type>(sum);
      rest.template get<add_type>().set_coeff({});
      rest = finalize_add<Inner>(std::move(rest));
      if (negated)
        rest = -rest;
    }
    return {c, std::move(rest)};
  }

private:
  static holder const &sum_of(holder const &s) {
    auto const *n = as<typename Inner::negative_type>(s);
    return n ? n->expr() : s;
  }
};

// w(s) + w(t) = w(s+t) for two wrapped scalars of a sum, the form a sum of
// scalars has when it enters the domain. Next to other terms the number of
// the scalar belongs to the sum: w(c+s) is c and w(s).
struct wrapped_scalar_sum {
  static constexpr std::string_view name = "w(s)+w(t) = w(s+t)";
  template <typename Traits>
  requires requires { typename Traits::inner_traits; }
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    using inner = typename Traits::inner_traits;
    using inner_holder = typename inner::expr_holder_t;

    // The scalar of a wrapped scalar that is not a number, else null.
    static inner_holder const *classify(holder const &t) {
      auto const *w = as<typename Traits::constant_type>(t);
      return w && !Traits::try_numeric(t) ? &w->expr() : nullptr;
    }

    // A number or a wrapped scalar as a scalar.
    static inner_holder scalar_of(holder const &t) {
      if (auto const v = Traits::try_numeric(t))
        return inner::make_constant(*v);
      return t.template get<typename Traits::constant_type>().expr();
    }

    static std::optional<rule_match<holder>> match(holder const &a,
                                                   holder const &b) {
      auto const *s = classify(a);
      auto const *t = classify(b);
      if (!s || !t)
        return std::nullopt;
      return folds_to(Traits::from_scalar(*s + *t));
    }

    // c and w(s) for the wrapped scalar w(c+s) with a number c.
    static std::optional<std::pair<scalar_number, holder>>
    number(holder const &t) {
      auto const *s = classify(t);
      if (!s || !sum_number<inner>::holds(*s))
        return std::nullopt;
      auto [c, rest] = sum_number<inner>::split(*s);
      return std::pair{c, Traits::from_scalar(std::move(rest))};
    }

    // A wrapped scalar is kept out of the sum, so it meets no like term. A
    // negative node -w(s), which the operators never build, is kept as w(-s).
    static std::optional<holder> set_aside(holder const &e) {
      if (classify(e))
        return e;
      if (auto const *n = as<typename Traits::negative_type>(e);
          n && is_same<typename Traits::constant_type>(n->expr()))
        return -n->expr();
      return std::nullopt;
    }

    // The wrapped scalars a sum holds. Only a sum that ever held one is
    // searched.
    static std::vector<holder> held(typename Traits::add_type const &add) {
      std::vector<holder> stored;
      if (add.template may_hold<typename Traits::constant_type>())
        std::ranges::copy_if(add.symbol_map() | std::views::values,
                             std::back_inserter(stored), wrapped);
      return stored;
    }

    // The sum as one wrapped scalar: without another term the wrapped
    // scalars, kept here or in the sum, and the numbers are w of their sum.
    // Kept numbers alone are no wrapped scalar: they stay numbers.
    static std::optional<holder> whole(typename Traits::add_type const &add,
                                       std::vector<holder> const &numbers,
                                       std::vector<holder> const &kept) {
      using constant_type = typename Traits::constant_type;
      auto const terms = add.symbol_map() | std::views::values;
      if (kept.empty() && !add.template may_hold<constant_type>())
        return std::nullopt;
      bool const alone = std::ranges::all_of(
          terms, [](holder const &t) { return is_same<constant_type>(t); });
      if (!alone || (kept.empty() && std::ranges::none_of(terms, wrapped)))
        return std::nullopt;
      auto s = inner::make_constant(scalar_number{0});
      auto const take = [&](holder const &t) {
        s = std::move(s) + scalar_of(t);
      };
      if (add.coeff().is_valid())
        take(add.coeff());
      std::ranges::for_each(numbers, take);
      std::ranges::for_each(terms, take);
      std::ranges::for_each(kept, take);
      return Traits::from_scalar(std::move(s));
    }

    // Next to other terms the number of a joined scalar belongs to the sum:
    // w(c+s) gives c and w(s).
    static std::vector<holder> parts(holder t) {
      if (auto n = number(t))
        return {Traits::make_constant(n->first), std::move(n->second)};
      return {std::move(t)};
    }

  private:
    static bool wrapped(holder const &t) { return classify(t) != nullptr; }
  };
};

// The number a wrapped scalar gives a product: w(c*s) gives c and w(-s) gives
// -1, keeping w(s), split as the scalar sign and abs rules split.
template <typename Inner> struct product_number {
  using holder = typename Inner::expr_holder_t;

  static std::pair<scalar_number, holder> split(holder s) {
    scalar_number c{1};
    if (auto const *n = as<typename Inner::negative_type>(s)) {
      c = -c;
      s = holder{n->expr()};
    }
    if (auto const p = split_coefficient<Inner>(s)) {
      c = c * p->first;
      s = p->second;
    }
    return {c, std::move(s)};
  }
};

// w(s) * w(t) = w(s*t) for two wrapped scalars of a product, the form a
// product of scalars has when it enters the domain. Next to other factors
// the number and the sign of the scalar belong to the product: w(c*s) is c
// and w(s), and w(-S) of a sum S whose sign goes out is -1 and w(S).
struct wrapped_scalar_product {
  static constexpr std::string_view name = "w(s)*w(t) = w(s*t)";
  template <typename Traits>
  requires requires { typename Traits::inner_traits; }
  struct rule {
    using facts = needs<>;
    using holder = typename Traits::expr_holder_t;
    using inner = typename Traits::inner_traits;
    using inner_holder = typename inner::expr_holder_t;

    // The scalar of a wrapped scalar that is not a number, else null.
    static inner_holder const *classify(holder const &t) {
      auto const *w = as<typename Traits::constant_type>(t);
      return w && !Traits::try_numeric(t) ? &w->expr() : nullptr;
    }

    // The scalar product is the domain's, built out of line: the scalar
    // operators are not visible where a product of this domain is built.
    static std::optional<rule_match<holder>> match(holder const &a,
                                                   holder const &b) {
      auto const *s = classify(a);
      auto const *t = classify(b);
      if (!s || !t)
        return std::nullopt;
      return folds_to(Traits::from_scalar(Traits::inner_product(*s, *t)));
    }

    // A wrapped scalar is kept out of the factors, so it meets no factor of
    // its base: two of them join as scalars, w(x)*w(x) is w(x^2).
    static std::optional<holder> set_aside(holder const &e) {
      return classify(e) ? std::optional{e} : std::nullopt;
    }

    // The wrapped scalars among the factors of a product.
    template <typename Map> static std::vector<holder> held(Map const &map) {
      std::vector<holder> stored;
      std::ranges::copy_if(map | std::views::values, std::back_inserter(stored),
                           [](holder const &f) { return classify(f); });
      return stored;
    }

    // The product as one wrapped scalar: without another factor the number c
    // and the wrapped scalar t are w of their product. A zero stays a number
    // of the product, where it meets the numbers of s.
    static std::optional<holder> whole(scalar_number const &c,
                                       holder const &t) {
      if (c == scalar_number{0})
        return std::nullopt;
      if (is_one(c))
        return t;
      return Traits::from_scalar(
          Traits::inner_product(inner::make_constant(c), *classify(t)));
    }

    // Next to other factors the number and the sign of a joined scalar
    // belong to the product: inf*(x*f) and (inf*x)*f are one product.
    static std::vector<holder> parts(holder t) {
      auto [c, s] = product_number<inner>::split(*classify(t));
      // the content of a sum may meet the number it was stored with: c is 1
      // then, and the scalar left is still another one
      bool content{false};
      if (auto sum = sum_operand<inner>(s)) {
        c = c * sum->first;
        s = std::move(sum->second);
        content = true;
      }
      std::vector<holder> out;
      if (!is_one(c))
        out.push_back(Traits::make_constant(c));
      if (out.empty() && !content)
        return {std::move(t)};
      out.push_back(Traits::from_scalar(std::move(s)));
      return out;
    }
  };
};

// P:A + Q:A for two projectors on one argument A: the projector of the sum
// of their spaces on A, or A. The rule type is the domain's, which has the
// projectors.
struct projector_pair_sum {
  static constexpr std::string_view name = "P:A+Q:A";
  template <typename Traits>
  requires requires { typename Traits::projector_pair_rule; }
  using rule = typename Traits::projector_pair_rule;
};

// ── The rule list of each function, in the order they are tried. ─────────

template <typename... Entries> struct rule_list {};

template <typename Fn, typename List> constexpr bool listed = false;
template <typename Fn, typename... Fns>
constexpr bool listed<Fn, rule_list<Fns...>> = (std::is_same_v<Fn, Fns> || ...);

// Every function with a rule list. A list for a function missing here does
// not compile, so the coverage table sees every rule.
using all_functions =
    rule_list<fn_exp, fn_log, fn_sqrt, fn_sin, fn_cos, fn_tan, fn_asin, fn_acos,
              fn_atan, fn_sinh, fn_cosh, fn_tanh, fn_asinh, fn_acosh, fn_atanh,
              fn_hypot1, fn_abs, fn_sign, fn_pow, fn_product, fn_sum>;

template <typename Fn>
requires listed<Fn, all_functions>
struct function_rules;

template <> struct function_rules<fn_exp> {
  using type = rule_list<value_at_zero<1>, inverse_of<fn_log>>;
};
template <> struct function_rules<fn_log> {
  using type =
      rule_list<value_at_one<0>, inverse_of<fn_exp>, log_of_sqrt, log_of_power>;
};
template <> struct function_rules<fn_sqrt> {
  using type =
      rule_list<value_at_zero<0>, value_at_one<1>, sqrt_of_square, sqrt_of_exp>;
};
template <> struct function_rules<fn_sin> {
  using type = rule_list<value_at_zero<0>, inverse_of<fn_asin>, parity<fn_sin>>;
};
template <> struct function_rules<fn_cos> {
  using type = rule_list<value_at_zero<1>, inverse_of<fn_acos>, parity<fn_cos>>;
};
template <> struct function_rules<fn_tan> {
  using type = rule_list<value_at_zero<0>, inverse_of<fn_atan>, parity<fn_tan>>;
};
template <> struct function_rules<fn_asin> {
  using type = rule_list<value_at_zero<0>, parity<fn_asin>>;
};
template <> struct function_rules<fn_acos> {
  using type = rule_list<value_at_one<0>>;
};
template <> struct function_rules<fn_atan> {
  using type = rule_list<value_at_zero<0>, parity<fn_atan>>;
};
template <> struct function_rules<fn_sinh> {
  using type = rule_list<value_at_zero<0>, parity<fn_sinh>>;
};
template <> struct function_rules<fn_cosh> {
  using type = rule_list<value_at_zero<1>, parity<fn_cosh>>;
};
template <> struct function_rules<fn_tanh> {
  using type = rule_list<value_at_zero<0>, parity<fn_tanh>>;
};
template <> struct function_rules<fn_asinh> {
  using type = rule_list<value_at_zero<0>, parity<fn_asinh>>;
};
template <> struct function_rules<fn_acosh> {
  using type = rule_list<value_at_one<0>>;
};
template <> struct function_rules<fn_atanh> {
  using type = rule_list<value_at_zero<0>, parity<fn_atanh>>;
};
template <> struct function_rules<fn_hypot1> {
  using type = rule_list<value_at_zero<1>, parity<fn_hypot1>>;
};
template <> struct function_rules<fn_abs> {
  using type =
      rule_list<value_at_nonfinite<fn_abs>, abs_of_signed<fact_nonnegative, 1>,
                abs_of_signed<fact_nonpositive, -1>, parity<fn_abs>,
                scaled_argument<fn_abs>, of_sign<fn_abs>>;
};
template <> struct function_rules<fn_sign> {
  using type = rule_list<value_at_zero<0>, value_at_nonfinite<fn_sign>,
                         sign_of_signed<fact_positive, 1>,
                         sign_of_signed<fact_negative, -1>, parity<fn_sign>,
                         scaled_argument<fn_sign>, sign_of_power,
                         of_sign<fn_sign>, sign_of_abs>;
};
template <> struct function_rules<fn_pow> {
  using type =
      rule_list<abs_power, sign_power, indicator_power, hypot1_even_power>;
};
template <> struct function_rules<fn_product> {
  using type = rule_list<sign_abs_product, wrapped_scalar_product>;
};
template <> struct function_rules<fn_sum> {
  using type =
      rule_list<pythagorean_sum, wrapped_scalar_sum, projector_pair_sum>;
};

// A function's list has the parity fold exactly when the table gives it a
// parity.
template <typename Fn, typename... Entries>
constexpr bool parity_listed(rule_list<Entries...>) {
  return (std::is_same_v<Entries, parity<Fn>> || ...);
}
static_assert([]<typename... Fns>(rule_list<Fns...>) {
  return ([]<typename Fn>() {
    if constexpr (requires { typename function_properties<Fn>::parity; })
      return parity_listed<Fn>(typename function_rules<Fn>::type{}) ==
             has_parity<typename function_properties<Fn>::parity>;
    else
      return true;
  }.template operator()<Fns>() &&
          ...);
}(all_functions{}));

// Whether an entry has a rule in the domain of Traits.
template <typename Entry, typename Traits>
concept rule_applies = requires { typename Entry::template rule<Traits>; };

template <typename Entry, typename Traits>
using rule_of = typename Entry::template rule<Traits>;

// The first rule of Fn that fires on args.
template <typename Traits, typename Fn, typename... Args>
std::optional<typename Traits::expr_holder_t>
apply_function_rules(Args const &...args) {
  using holder = typename Traits::expr_holder_t;
  if constexpr (sizeof...(Args) == 1 && numeric_function<Fn>)
    if (auto r = fold_function_at_double<Traits, Fn>(args...))
      return r;
  auto const fire = [&]<typename Entry>() -> std::optional<holder> {
    if constexpr (rule_applies<Entry, Traits>)
      return apply_rule<rule_of<Entry, Traits>, Traits>(args...);
    else
      return std::nullopt;
  };
  return [&]<typename... Entries>(rule_list<Entries...>) {
    std::optional<holder> r;
    [[maybe_unused]] bool const fired =
        ((r = fire.template operator()<Entries>()).has_value() || ...);
    return r;
  }(typename function_rules<Fn>::type{});
}

// One rule of one function in one domain, for the coverage table.
struct rule_coverage {
  std::string_view function;
  std::string_view rule;
  bool has_function;
  bool applies;
};

template <typename Traits, typename Fn, typename... Entries>
void add_rule_coverage(std::vector<rule_coverage> &rows,
                       rule_list<Entries...>) {
  (rows.push_back({Fn::name, Entries::name, has_function<Traits, Fn>,
                   rule_applies<Entries, Traits>}),
   ...);
}

template <typename Traits, typename... Fns>
void add_function_coverage(std::vector<rule_coverage> &rows,
                           rule_list<Fns...>) {
  (add_rule_coverage<Traits, Fns>(rows, typename function_rules<Fns>::type{}),
   ...);
}

// The table of every rule of every function in the domain of Traits.
template <typename Traits> std::vector<rule_coverage> function_rule_coverage() {
  std::vector<rule_coverage> rows;
  add_function_coverage<Traits>(rows, all_functions{});
  return rows;
}

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_SIMPLIFIER_FUNCTION_RULES_H
