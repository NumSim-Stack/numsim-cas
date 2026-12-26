#ifndef ORDERINDEPENDENCETEST_H
#define ORDERINDEPENDENCETEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "sweep/number_policy.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace numsim::cas {
namespace order_independence {

// Every order, bracketing and spelling of a small set of operands must give
// one value; the structure should be one too (counted against a budget).
using S = expression_holder<scalar_expression>;
using T = expression_holder<tensor_to_scalar_expression>;
using V = std::variant<S, T>;

inline S num(scalar_number const &v) {
  return domain_traits<scalar_expression>::make_constant(v);
}

template <class F> V lift(F f, V const &a, V const &b) {
  return std::visit([&](auto const &l, auto const &r) -> V { return f(l, r); },
                    a, b);
}

inline std::pair<std::size_t, std::size_t> hashes(V const &v) {
  return std::visit(
      [](auto const &e) {
        return std::pair{e.get().hash_value(), e.get().value_hash()};
      },
      v);
}

inline scalar_number parse_number(std::string const &s) {
  if (s.find('.') != std::string::npos)
    return std::stod(s);
  auto const slash = s.find('/');
  if (slash == std::string::npos)
    return std::stoll(s);
  return {std::stoll(s.substr(0, slash)), std::stoll(s.substr(slash + 1))};
}

using names = std::map<std::string, V>;

// An expression in postfix: named leaves and numbers; operators + - * /,
// neg, sin, exp, log, abs, sign, pow:k (exponent as a constant), powi:k (as a
// C++ int).
inline V postfix(std::string const &src, names const &leaves) {
  std::vector<V> st;
  std::istringstream in(src);
  for (std::string t; in >> t;) {
    if (leaves.contains(t)) {
      st.push_back(leaves.at(t));
    } else if (t == "neg") {
      st.back() = std::visit([](auto const &e) -> V { return -e; }, st.back());
    } else if (t == "sin" || t == "exp" || t == "log" || t == "abs" ||
               t == "sign") {
      auto const &e = std::get<S>(st.back());
      st.back() = t == "sin"   ? sin(e)
                  : t == "exp" ? exp(e)
                  : t == "log" ? log(e)
                  : t == "abs" ? abs(e)
                               : sign(e);
    } else if (t.starts_with("pow")) {
      bool const as_int = t.starts_with("powi:");
      auto const k = t.substr(as_int ? 5 : 4);
      st.back() = std::visit(
          [&](auto const &e) -> V {
            return as_int ? pow(e, std::stoi(k)) : pow(e, num(parse_number(k)));
          },
          st.back());
    } else if (t.size() == 1 && std::string("+-*/").find(t[0]) != t.npos) {
      auto const r = st.back();
      st.pop_back();
      auto const &l = st.back();
      st.back() = t == "+"   ? lift(std::plus<>{}, l, r)
                  : t == "-" ? lift(std::minus<>{}, l, r)
                  : t == "*" ? lift(std::multiplies<>{}, l, r)
                             : lift(std::divides<>{}, l, r);
    } else {
      st.push_back(num(parse_number(t)));
    }
  }
  return st.back();
}

struct atom {
  std::string name;
  V expr;
  double value = 0;
};

// Symbols x, y and a tensor A at a sample point, and the operand pool.
struct sample {
  S x = make_expression<scalar>("x");
  S y = make_expression<scalar>("y");
  expression_holder<tensor_expression> A = make_expression<tensor>("A", 3, 2);
  std::shared_ptr<tensor_data<double, 3, 2>> A_value;
  double x_value = 0, y_value = 0;
  names leaves;
  std::vector<atom> scalars, mixed;

  sample() {
    // Fixed values, so the skipped sets and the counts match on every platform.
    x_value = 0.72733907496470684;
    y_value = 0.8189722278108631;
    double const entries[3][3] = {
        {1.6434668688642613, -0.013324527648035555, -0.057596169832768669},
        {-0.070838747764576965, 1.3760230305721834, -0.024188336771536777},
        {-0.14522689225139757, 0.0083294373820453904, 1.6106404368308767}};
    tmech::tensor<double, 3, 2> a;
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        a(i, j) = entries[i][j];
    A_value = std::make_shared<tensor_data<double, 3, 2>>(a);

    leaves = {{"x", x},
              {"y", y},
              {"tr", trace(A)},
              {"det", det(A)},
              {"norm", norm(A)}};
    for (std::string e :
         {"x",      "y",         "0",          "1",           "-1",
          "2",      "1/2",       "0.5",        "2.0",         "-0.5",
          "x neg",  "x pow:2",   "x pow:-1",   "x pow:1/2",   "x sin",
          "x exp",  "x log",     "2 x *",      "-2 x *",      "x y *",
          "x 1 +",  "x y -",     "tr",         "det",         "norm",
          "tr neg", "tr powi:2", "tr powi:-1", "det pow:1/3", "2 tr *",
          "x tr *", "tr det *",  "tr det +",   "tr 1 +"}) {
      auto const v = postfix(e, leaves);
      (std::holds_alternative<S>(v) ? scalars : mixed)
          .push_back({"(" + e + ")", v, eval(v)});
    }
  }

  double eval(V const &v) {
    if (auto const *s = std::get_if<S>(&v)) {
      scalar_evaluator<double> ev;
      ev.set(x, x_value);
      ev.set(y, y_value);
      return ev.apply(*s);
    }
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, A_value);
    ev.set_scalar(x, x_value);
    ev.set_scalar(y, y_value);
    return ev.apply(std::get<T>(v));
  }
};

inline sample &the_sample() {
  static sample s;
  return s;
}

// A postfix token with a double number replaced by its exact value: 0.5 is
// 1/2, 2.0 is 2.
inline std::string exact_token(std::string const &t) {
  bool const number =
      !t.empty() && (std::isdigit(t[0]) != 0 ||
                     (t.size() > 1 && t[0] == '-' && std::isdigit(t[1]) != 0));
  if (!number || t.find('.') == std::string::npos)
    return t;
  double const d = std::stod(t);
  long long q = 1;
  while (d * static_cast<double>(q) != std::floor(d * static_cast<double>(q)))
    q *= 2;
  auto const p =
      std::to_string(static_cast<long long>(d * static_cast<double>(q)));
  return q == 1 ? p : p + "/" + std::to_string(q);
}

inline std::string with_exact_numbers(std::string const &src) {
  std::istringstream in(src);
  std::string out;
  for (std::string t; in >> t;)
    out += (out.empty() ? "" : " ") + exact_token(t);
  return out;
}

// Hard failures (throw, wrong value, == with different hashes) are
// collected; sets whose spellings give more than one structure are counted.
// Policy of #772: a double 0 or 1 drops whatever its neighbour, so where a
// double fold lands on 0.0 or 1.0 the kind of the result depends on the
// order. A set that gives one structure once every double in its operands
// and spellings is replaced by its exact value is counted apart (kind).
struct checker {
  sample &s = the_sample();
  std::vector<std::string> hard;
  int sets = 0, not_independent = 0, kind = 0;

  // Whether the spellings give one structure with exact numbers only.
  bool one_with_exact_numbers(std::vector<atom const *> const &operands,
                              std::vector<std::string> const &spellings) {
    auto args = s.leaves;
    for (std::size_t i = 0; i < operands.size(); ++i) {
      // Only an operand with a double is a postfix name to rebuild.
      auto const &name = operands[i]->name;
      args[std::string{char('a' + i)}] =
          name.find('.') == std::string::npos
              ? operands[i]->expr
              : postfix(with_exact_numbers(name.substr(1, name.size() - 2)),
                        s.leaves);
    }
    std::optional<V> first;
    for (auto const &spelling : spellings) {
      try {
        auto const e = postfix(with_exact_numbers(spelling), args);
        if (!first)
          first = e;
        else if (!(*first == e))
          return false;
      } catch (std::exception const &) {
        return false;
      }
    }
    return true;
  }

  void check(std::vector<atom const *> const &operands,
             std::vector<std::string> const &spellings, double ref) {
    std::string set;
    auto args = s.leaves;
    for (std::size_t i = 0; i < operands.size(); ++i) {
      set += operands[i]->name + " ";
      args[std::string{char('a' + i)}] = operands[i]->expr;
    }
    ++sets;
    std::vector<V> reps;
    for (auto const &spelling : spellings) {
      V e;
      try {
        e = postfix(spelling, args);
      } catch (std::exception const &ex) {
        hard.push_back(set + ": " + spelling + " throws " + ex.what());
        continue;
      }
      double const v = s.eval(e);
      if (!(std::abs(v - ref) <=
            1e-9 * std::max({1.0, std::abs(v), std::abs(ref)})))
        hard.push_back(set + ": " + spelling + " = " + std::to_string(v) +
                       ", expected " + std::to_string(ref));
      auto const rep = std::ranges::find(reps, e);
      if (rep == reps.end())
        reps.push_back(e);
      else if (hashes(*rep) != hashes(e))
        hard.push_back(set + ": " + spelling + " is == but hashes differ");
    }
    // Only the number kind may differ: no structure keeps a double 0 or 1
    // that should have dropped.
    auto const kept_identity = [](V const &e) {
      std::ostringstream out;
      std::visit([&](auto const &x) { out << x; }, e);
      return sweep::keeps_a_double_identity(out.str());
    };
    if (reps.size() > 1)
      ++(std::ranges::none_of(reps, kept_identity) &&
                 one_with_exact_numbers(operands, spellings)
             ? kind
             : not_independent);
  }

  // Ratchet: budgets record today's counts and may only go down.
  void expect_within(char const *what, int budget, int kind_budget = 0) const {
    EXPECT_TRUE(hard.empty()) << what << ": " << hard.size()
                              << " hard failures, first: " << hard.front();
    EXPECT_LE(not_independent, budget) << what << ", of " << sets << " sets";
    EXPECT_LE(kind, kind_budget) << what << ", number kind, of " << sets;
    if (not_independent < budget || kind < kind_budget)
      std::cout << "[ order    ] " << what << ": " << not_independent << " of "
                << sets << " sets depend on the order, budget " << budget
                << "; number kind " << kind << ", budget " << kind_budget
                << "\n";
  }
};

// Sums or products of three operands, every order and both bracketings;
// with_mixed takes the triples holding at least one tensor-to-scalar operand.
inline void check_triples(checker &ck, char op, bool with_mixed) {
  std::vector<atom const *> all;
  for (auto const &a : ck.s.scalars)
    all.push_back(&a);
  if (with_mixed)
    for (auto const &a : ck.s.mixed)
      all.push_back(&a);
  std::vector<std::string> spellings;
  for (std::string p : {"abc", "acb", "bac", "bca", "cab", "cba"}) {
    std::string const a{p[0]}, b{p[1]}, c{p[2]}, o{op};
    spellings.push_back(a + " " + b + " " + o + " " + c + " " + o);
    spellings.push_back(a + " " + b + " " + c + " " + o + " " + o);
  }
  auto const n = all.size();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j)
      for (std::size_t k = j; k < n; ++k) {
        if (with_mixed && k < ck.s.scalars.size())
          continue;
        auto const v = std::vector{all[i]->value, all[j]->value, all[k]->value};
        double const ref = op == '+' ? v[0] + v[1] + v[2] : v[0] * v[1] * v[2];
        ck.check({all[i], all[j], all[k]}, spellings, ref);
      }
}

// Spellings of one value over every ordered pair (a, b) of operands, or over
// every single operand b when value ignores its first argument (NaN skips).
inline void check_spellings(checker &ck, std::vector<std::string> const &family,
                            double (*value)(double, double),
                            bool pairs = true) {
  std::vector<atom const *> all;
  for (auto const *pool : {&ck.s.scalars, &ck.s.mixed})
    for (auto const &a : *pool)
      all.push_back(&a);
  for (auto const *a : all)
    for (auto const *b : all) {
      double const ref = value(a->value, b->value);
      if ((pairs || a == b) && std::isfinite(ref))
        ck.check({a, b}, family, ref);
    }
}

// Tensor sums over A, B and C: every spelling of one value must give one
// structure. Values are compared entry by entry at a fixed point.
struct tensor_checker {
  using X = expression_holder<tensor_expression>;
  X A = make_expression<tensor>("A", 3, 2);
  X B = make_expression<tensor>("B", 3, 2);
  X C = make_expression<tensor>("C", 3, 2);
  S x = make_expression<scalar>("x");
  tensor_evaluator<double> ev;
  std::vector<std::pair<std::string, X>> pool;
  std::vector<std::string> hard;
  int sets = 0, not_independent = 0;
  // A sum against a scaled, negated or projected copy of itself: the copy is
  // one term, and whether it collects with the terms of the sum depends on
  // the order (#709). Both operands are built on A - B.
  int same_sum_sets = 0, same_sum_not_independent = 0;

  tensor_checker() {
    for (auto const &[t, offset] :
         {std::pair{A, 0.5}, std::pair{B, -1.25}, std::pair{C, 0.75}}) {
      auto data = std::make_shared<tensor_data<double, 3, 2>>();
      for (std::size_t k = 0; k < 9; ++k)
        data->raw_data()[k] = offset + 0.3 * static_cast<double>(k * k);
      ev.set(t, data);
    }
    ev.set_scalar(x, 0.7);
    // Atoms, then sums negated, scaled and wrapped as a whole.
    for (std::string e : {"A",
                          "B",
                          "A neg",
                          "2 A *",
                          "-2 A *",
                          "A B +",
                          "A B -",
                          "2 A * B -",
                          "A neg B -",
                          "B 3 A * -",
                          "A neg 2 B * +",
                          "C",
                          "A B - C +",
                          "A B C + -",
                          "A B - neg",
                          "2 A B - *",
                          "-2 A B - *",
                          "A B - x",
                          "A B - neg x",
                          "A B - sym",
                          "A B - neg skew",
                          "A B - dev",
                          "A B - trC",
                          "A B - neg trC"})
      pool.emplace_back("(" + e + ")", parse(e, {}));
  }

  // Postfix over A, B, C and named operands; a number scales the tensor after
  // it, x and trC scale the top by x and tr(C), sym, skew and dev wrap it.
  X parse(std::string const &src, std::map<std::string, X> const &args) const {
    std::vector<X> st;
    std::vector<scalar_number> factors;
    std::istringstream in(src);
    for (std::string t; in >> t;) {
      if (args.contains(t)) {
        st.push_back(args.at(t));
      } else if (t == "A" || t == "B" || t == "C") {
        st.push_back(t == "A" ? A : t == "B" ? B : C);
      } else if (t == "neg") {
        st.back() = -st.back();
      } else if (t == "x") {
        st.back() = x * st.back();
      } else if (t == "trC") {
        st.back() = st.back() * trace(C);
      } else if (t == "sym" || t == "skew" || t == "dev") {
        st.back() = t == "sym"    ? sym(st.back())
                    : t == "skew" ? skew(st.back())
                                  : dev(st.back());
      } else if (t == "*") {
        st.back() = num(factors.back()) * st.back();
        factors.pop_back();
      } else if (t == "+" || t == "-") {
        auto const r = st.back();
        st.pop_back();
        st.back() = t == "+" ? st.back() + r : st.back() - r;
      } else {
        factors.push_back(parse_number(t));
      }
    }
    return st.back();
  }

  std::array<double, 9> eval(X const &e) {
    auto const d = ev.apply(e);
    std::array<double, 9> v{};
    for (std::size_t k = 0; k < 9; ++k)
      v[k] = d->raw_data()[k];
    return v;
  }

  // Every ordered pair (a, b) of the pool under each spelling of family, or
  // every single operand a = b when pairs is false.
  void check(std::vector<std::string> const &family,
             double (*value)(double, double), bool pairs = true) {
    for (auto const &[na, a] : pool)
      for (auto const &[nb, b] : pool) {
        if (!pairs && na != nb)
          continue;
        auto const va = eval(a), vb = eval(b);
        std::string const set = na + " " + nb;
        bool const same_sum = pairs && na.find("A B -") != std::string::npos &&
                              nb.find("A B -") != std::string::npos;
        ++(same_sum ? same_sum_sets : sets);
        std::vector<X> reps;
        for (auto const &spelling : family) {
          auto const e = parse(spelling, {{"a", a}, {"b", b}});
          auto const v = eval(e);
          for (std::size_t k = 0; k < 9; ++k) {
            double const ref = value(va[k], vb[k]);
            if (!(std::abs(v[k] - ref) <=
                  1e-9 * std::max(1.0, std::abs(ref)))) {
              hard.push_back(set + ": " + spelling + " has the wrong value");
              break;
            }
          }
          auto const rep = std::ranges::find(reps, e);
          if (rep == reps.end())
            reps.push_back(e);
          else if (rep->get().hash_value() != e.get().hash_value() ||
                   rep->get().value_hash() != e.get().value_hash())
            hard.push_back(set + ": " + spelling + " is == but hashes differ");
        }
        if (reps.size() > 1)
          ++(same_sum ? same_sum_not_independent : not_independent);
      }
  }

  void expect_within(char const *what, int budget, int same_sum_budget) const {
    EXPECT_TRUE(hard.empty()) << what << ": " << hard.size()
                              << " hard failures, first: " << hard.front();
    report(what, not_independent, sets, budget);
    report("a sum against a copy of itself (#709)", same_sum_not_independent,
           same_sum_sets, same_sum_budget);
  }

  static void report(char const *what, int count, int of, int budget) {
    EXPECT_LE(count, budget) << what << ", of " << of << " sets";
    if (count < budget)
      std::cout << "[ order    ] " << what << ": " << count << " of " << of
                << " sets depend on the order, budget " << budget << "\n";
  }
};

} // namespace order_independence

using namespace order_independence;

// Products of three from abs, sign and powers of one base, every order and
// both bracketings. Each spelling is also evaluated at a negative x and at
// x = 0, where it must not be finite unless the input is.
TEST(OrderIndependence, ProductsOfAbsAndSign) {
  auto &smp = the_sample();
  std::vector<atom> pool;
  auto const add = [&](std::string const &name, S const &e) {
    pool.push_back({"(" + name + ")", e, smp.eval(e)});
  };
  for (std::string e :
       {"x", "x abs", "x sign", "x neg abs", "x neg sign", "x pow:2",
        "x sign pow:2", "-2 x * abs", "x abs y *", "y", "y sign",
        "x sign pow:-1", "x abs pow:-1", "x y * sign", "x y * abs",
        "x sign sign", "x abs sign", "x pow:1/2"})
    add(e, std::get<S>(postfix(e, smp.leaves)));
  add("sign(x^y)", sign(pow(smp.x, smp.y)));
  add("abs(x^y)", abs(pow(smp.x, smp.y)));
  add("x^y", pow(smp.x, smp.y));

  // The known gaps, each counted on its own: a factor sign(x)^-1 or
  // abs(x)^-1 (#682), and a power of x that is not a nonnegative integer
  // (#683). The rule leaves such a base, so the form depends on whether
  // sign(x)*x met first.
  auto const in = [](atom const *a, std::initializer_list<char const *> names) {
    return std::ranges::any_of(names, [a](char const *n) {
      return a->name == "(" + std::string(n) + ")";
    });
  };
  checker pole, power, rest;
  std::vector<std::string> spellings;
  for (std::string p : {"abc", "acb", "bac", "bca", "cab", "cba"}) {
    std::string const a{p[0]}, b{p[1]}, c{p[2]};
    spellings.push_back(a + " " + b + " * " + c + " *");
    spellings.push_back(a + " " + b + " " + c + " * *");
  }
  auto const value_at = [&](V const &v, double x) {
    scalar_evaluator<double> ev;
    ev.set(smp.x, x);
    ev.set(smp.y, smp.y_value);
    return ev.apply(std::get<S>(v));
  };
  std::vector<std::string> wrong;
  for (std::size_t i = 0; i < pool.size(); ++i)
    for (std::size_t j = i; j < pool.size(); ++j)
      for (std::size_t k = j; k < pool.size(); ++k) {
        std::vector<atom const *> const set{&pool[i], &pool[j], &pool[k]};
        auto const has = [&](std::initializer_list<char const *> names) {
          return std::ranges::any_of(
              set, [&](atom const *a) { return in(a, names); });
        };
        auto &ck = has({"x sign pow:-1", "x abs pow:-1"}) ? pole
                   : has({"x pow:1/2", "x^y"})            ? power
                                                          : rest;
        ck.check(set, spellings, pool[i].value * pool[j].value * pool[k].value);
        names args;
        for (std::size_t n = 0; n < 3; ++n)
          args[std::string{char('a' + n)}] = set[n]->expr;
        for (double const x : {-1.3, 0.0}) {
          double const ref = value_at(set[0]->expr, x) *
                             value_at(set[1]->expr, x) *
                             value_at(set[2]->expr, x);
          for (auto const &spelling : spellings) {
            double const got = value_at(postfix(spelling, args), x);
            bool const ok = std::isfinite(ref)
                                ? std::abs(got - ref) <=
                                      1e-9 * std::max({1.0, std::abs(ref)})
                                : !std::isfinite(got);
            if (!ok)
              wrong.push_back(set[0]->name + set[1]->name + set[2]->name +
                              ": " + spelling + " at x = " + std::to_string(x));
          }
        }
      }
  EXPECT_TRUE(wrong.empty()) << wrong.size() << ", first: " << wrong.front();
  rest.expect_within("products of abs and sign", 0);
  pole.expect_within("products of abs and sign with a pole (#682)", 64);
  power.expect_within("products of abs and sign with a power (#683)", 62);
}

TEST(OrderIndependence, SumsOfThree) {
  checker ck;
  check_triples(ck, '+', false);
  ck.expect_within("scalar sums of three", 0, 10);
}

// Sums of three from bare, scaled and negated terms and sums of them, every
// order and both bracketings: a term meets its scaled form in either sum.
TEST(OrderIndependence, SumsOfScaledLikeTerms) {
  auto &smp = the_sample();
  std::vector<atom> pool;
  for (std::string e :
       {"x", "2 x *", "x neg", "2 x * neg", "y", "3 y *", "y neg", "x y +",
        "2 x * y +", "x y -", "y 2 x * -", "x sin", "2 x sin *", "tr", "2 tr *",
        "tr neg", "tr det +", "2 tr * det +"}) {
    auto const v = postfix(e, smp.leaves);
    pool.push_back({"(" + e + ")", v, smp.eval(v)});
  }
  std::vector<std::string> spellings;
  for (std::string p : {"abc", "acb", "bac", "bca", "cab", "cba"}) {
    std::string const a{p[0]}, b{p[1]}, c{p[2]};
    spellings.push_back(a + " " + b + " + " + c + " +");
    spellings.push_back(a + " " + b + " " + c + " + +");
  }
  checker ck;
  for (std::size_t i = 0; i < pool.size(); ++i)
    for (std::size_t j = i; j < pool.size(); ++j)
      for (std::size_t k = j; k < pool.size(); ++k)
        ck.check({&pool[i], &pool[j], &pool[k]}, spellings,
                 pool[i].value + pool[j].value + pool[k].value);
  ck.expect_within("sums of scaled like terms", 0);
}

// The tensor sibling: sums of three from A and B, scaled by numbers and
// symbols and negated, every order and both bracketings.
TEST(OrderIndependence, TensorSumsOfScaledLikeTerms) {
  using E = expression_holder<tensor_expression>;
  auto &smp = the_sample();
  auto const &A = smp.A;
  auto const &x = smp.x, &y = smp.y;
  auto const B = make_expression<tensor>("B", 3, 2);
  tmech::tensor<double, 3, 2> b;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      b(i, j) = 0.3 * double(i) - 0.7 * double(j) + 0.11;
  auto const B_value = std::make_shared<tensor_data<double, 3, 2>>(b);
  auto const values = [&](E const &e) {
    tensor_evaluator<double> ev;
    ev.set(A, smp.A_value);
    ev.set(B, B_value);
    ev.set_scalar(x, smp.x_value);
    ev.set_scalar(y, smp.y_value);
    auto const data = ev.apply(e);
    return std::vector<double>(data->raw_data(), data->raw_data() + 9);
  };
  auto const two = num(2);
  std::vector<std::pair<std::string, E>> const pool{{"A", A},
                                                    {"2*A", two * A},
                                                    {"-A", -A},
                                                    {"-(2*A)", -(two * A)},
                                                    {"x*A", x * A},
                                                    {"-(x*A)", -(x * A)},
                                                    {"y*A", y * A},
                                                    {"B", B},
                                                    {"-B", -B},
                                                    {"A+B", A + B},
                                                    {"x*A+B", x * A + B},
                                                    {"A-B", A - B},
                                                    {"B-x*A", B - x * A},
                                                    {"x*(-A)", x * (-A)},
                                                    {"(-x)*A", (-x) * A}};
  std::vector<std::string> hard;
  int sets = 0, not_independent = 0;
  for (std::size_t i = 0; i < pool.size(); ++i)
    for (std::size_t j = i; j < pool.size(); ++j)
      for (std::size_t k = j; k < pool.size(); ++k) {
        std::array const set{&pool[i], &pool[j], &pool[k]};
        std::string const name{set[0]->first + " " + set[1]->first + " " +
                               set[2]->first};
        auto ref = values(set[0]->second);
        for (std::size_t n : {1u, 2u})
          for (std::size_t e = 0; e < 9; ++e)
            ref[e] += values(set[n]->second)[e];
        std::vector<E> reps;
        std::array order{0, 1, 2};
        do {
          auto const &a = set[order[0]]->second, &b_ = set[order[1]]->second,
                     &c = set[order[2]]->second;
          for (bool const left : {true, false}) {
            E const sum = left ? (a + b_) + c : a + (b_ + c);
            auto const got = values(sum);
            for (std::size_t e = 0; e < 9; ++e)
              if (std::abs(got[e] - ref[e]) >
                  1e-9 * std::max(1.0, std::abs(ref[e]))) {
                hard.push_back(name + ": wrong value");
                break;
              }
            auto const rep = std::ranges::find(reps, sum);
            if (rep == reps.end())
              reps.push_back(sum);
            else if (rep->get().hash_value() != sum.get().hash_value())
              hard.push_back(name + ": == but hashes differ");
          }
        } while (std::ranges::next_permutation(order).found);
        ++sets;
        if (reps.size() > 1)
          ++not_independent;
      }
  EXPECT_TRUE(hard.empty()) << hard.size() << ", first: " << hard.front();
  // Ratchet, as in checker::expect_within.
  int const budget = 0;
  EXPECT_LE(not_independent, budget) << "of " << sets << " sets";
  if (not_independent < budget)
    std::cout << "[ order    ] tensor sums of scaled like terms: "
              << not_independent << " of " << sets << " sets, budget " << budget
              << "\n";
}

TEST(OrderIndependence, ProductsOfThree) {
  checker ck;
  check_triples(ck, '*', false);
  ck.expect_within("scalar products of three", 0, 27);
}

TEST(OrderIndependence, TensorToScalarSumsOfThree) {
  checker ck;
  check_triples(ck, '+', true);
  ck.expect_within("tensor-to-scalar sums of three", 0, 2);
}

TEST(OrderIndependence, TensorToScalarProductsOfThree) {
  checker ck;
  check_triples(ck, '*', true);
  ck.expect_within("tensor-to-scalar products of three", 0, 12);
}

TEST(OrderIndependence, Subtraction) {
  checker ck;
  check_spellings(
      ck, {"a b -", "a b neg +", "b neg a +", "a -1 b * +", "b a - neg"},
      [](double a, double b) { return a - b; });
  ck.expect_within("subtraction spellings", 0);
}

TEST(OrderIndependence, Negation) {
  checker ck;
  check_spellings(ck, {"a b + neg", "a neg b neg +", "a neg b -"},
                  [](double a, double b) { return -(a + b); });
  check_spellings(ck, {"a b * neg", "a neg b *", "a b neg *", "-1 a b * *"},
                  [](double a, double b) { return -(a * b); });
  ck.expect_within("negation spellings", 0, 6);
}

// The sign and the numbers of a product, wherever they enter: on either
// operand, inside a wrapped scalar or as a factor of -1.
TEST(OrderIndependence, SignAndCoefficientOfProducts) {
  checker ck;
  check_spellings(ck,
                  {"a b * neg", "a neg b *", "a b neg *", "a neg b neg * neg",
                   "-1 a * b *", "a b * -1 *", "a b -1 * *"},
                  [](double a, double b) { return -(a * b); });
  check_spellings(ck,
                  {"2 a * b *", "a 2 * b *", "a b * 2 *", "a b 2 * *",
                   "2 a b * *", "a neg b * -2 *"},
                  [](double a, double b) { return 2 * a * b; });
  check_spellings(ck,
                  {"-0.5 a * b *", "a b * -0.5 *", "a -0.5 b * *",
                   "a b * 0.5 * neg", "a 0.5 * b neg *"},
                  [](double a, double b) { return -0.5 * a * b; });
  // The sets left mix an exact number with a double: where a double fold
  // lands on 1.0, the kind depends on the order (number kind).
  ck.expect_within("sign and coefficient of products", 0, 62);
}

// A negated tensor sum against its terms negated one by one.
TEST(OrderIndependence, TensorNegatedSums) {
  tensor_checker ck;
  ck.check({"a b -", "a b neg +", "b neg a +", "a -1 b * +", "b a - neg"},
           [](double a, double b) { return a - b; });
  ck.check({"a b + neg", "a neg b neg +", "a neg b -", "-1 a b + *"},
           [](double a, double b) { return -(a + b); });
  ck.check(
      {"2 a neg *", "-2 a *", "a 2 * neg", "a neg 2 *"},
      [](double a, double) { return -2 * a; }, false);
  ck.expect_within("tensor negated sums", 0, 2);
}

// An operator that moves a sign out sees a and -a as opposites: f(a) + f(-a)
// is 0 and f(-a) is -f(a), for compound a too.
TEST(OrderIndependence, TensorSignOutOfOperators) {
  tensor_checker ck;
  using X = tensor_checker::X;
  std::vector<std::pair<std::string, std::function<X(X const &)>>> const fs{
      {"2*", [](X const &a) { return num(2) * a; }},
      {"-3*", [](X const &a) { return num(-3) * a; }},
      {"x*", [&](X const &a) { return ck.x * a; }},
      {"sym", [](X const &a) { return sym(a); }},
      {"skew", [](X const &a) { return skew(a); }},
      {"dev", [](X const &a) { return dev(a); }},
      {"*tr(C)", [&](X const &a) { return a * trace(ck.C); }}};
  std::vector<std::string> wrong;
  for (auto const &[name, a] : ck.pool)
    for (auto const &[fname, f] : fs) {
      auto const pos = f(a), neg = f(-a);
      if (!is_same<tensor_zero>(pos + neg) || !(neg == -pos))
        wrong.push_back(fname + name);
    }
  EXPECT_TRUE(wrong.empty())
      << wrong.size() << " of " << ck.pool.size() * fs.size()
      << ", first: " << wrong.front();
}

// The numbers of a sum, wherever they enter: on either operand, inside a
// wrapped scalar sum or as a term of their own.
TEST(OrderIndependence, NumbersOfSums) {
  checker ck;
  check_spellings(ck,
                  {"a b + 1 +", "a 1 + b +", "1 a + b +", "a b 1 + +",
                   "b 1 + a +", "a 2 + b 1 - +", "a b -1 - +", "a b neg 1 - -"},
                  [](double a, double b) { return a + b + 1; });
  check_spellings(ck,
                  {"a b - 1 +", "a 1 + b -", "a b 1 - -", "1 b - a +",
                   "a 2 + b 1 + -", "b a - neg 1 +"},
                  [](double a, double b) { return a - b + 1; });
  ck.expect_within("numbers of sums", 0, 11);
}

TEST(OrderIndependence, Division) {
  checker ck;
  check_spellings(
      ck,
      {"a b /", "a b pow:-1 *", "a b powi:-1 *", "b pow:-1 a *", "a 1 b / *"},
      [](double a, double b) { return a / b; });
  ck.expect_within("division spellings", 240);
}

TEST(OrderIndependence, Powers) {
  checker ck;
  check_spellings(
      ck, {"b b *", "b pow:2", "b powi:2"},
      [](double, double b) { return b * b; }, false);
  check_spellings(
      ck, {"b pow:-1", "b powi:-1", "1 b /", "b b b * /"},
      [](double, double b) { return 1 / b; }, false);
  check_spellings(
      ck, {"b b /", "b b pow:-1 *", "b pow:-1 b *"},
      [](double, double b) { return b / b; }, false);
  check_spellings(
      ck, {"b b pow:2 *", "b pow:2 b *", "b pow:3"},
      [](double, double b) { return b * b * b; }, false);
  check_spellings(
      ck, {"b pow:2 b /", "b pow:2 b pow:-1 *", "b pow:-1 b pow:2 *"},
      [](double, double b) { return b * b / b; }, false);
  check_spellings(
      ck, {"b pow:1/2 b pow:1/2 *", "b pow:1/2 pow:2", "b"},
      [](double, double b) { return b > 0 ? b : std::nan(""); }, false);
  ck.expect_within("powers", 29);
}

} // namespace numsim::cas

// Temporary: removed with the pairwise tensor sum dispatchers.
#include <numsim_cas/tensor/simplifier/tensor_simplifier_add.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_sub.h>
namespace numsim::cas::tensor_migration {
using TE = expression_holder<tensor_expression>;

inline std::string shown(TE e) {
  return e.is_valid() ? to_string(e) : std::string{"<invalid>"};
}

// operator+ and operator- as the pairwise dispatchers built them.
inline TE old_add(TE lhs, TE rhs) {
  if (is_same<tensor_zero>(lhs))
    return rhs;
  if (is_same<tensor_zero>(rhs))
    return lhs;
  if (is_same<tensor_negative>(rhs) &&
      lhs == rhs.get<tensor_negative>().expr() && !detail::holds_nonfinite(lhs))
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  if (is_same<tensor_negative>(lhs) &&
      rhs == lhs.get<tensor_negative>().expr() && !detail::holds_nonfinite(rhs))
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  auto &node = lhs.get<tensor_visitable_t>();
  simplifier::tensor_detail::add_base visitor(lhs, rhs);
  return node.accept(visitor);
}

inline TE old_sub(TE lhs, TE rhs) {
  if (is_same<tensor_zero>(rhs))
    return lhs;
  if (is_same<tensor_zero>(lhs))
    return -rhs;
  if (lhs == rhs && !detail::holds_nonfinite(lhs))
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  auto &node = lhs.get<tensor_visitable_t>();
  tensor_detail::simplifier::sub_base visitor(lhs, rhs);
  return node.accept(visitor);
}
} // namespace numsim::cas::tensor_migration

// Every sum and difference of two operands of the pools, through sum_form and
// through the pairwise dispatchers: a difference must be a form that another
// spelling of the value already has.
TEST(NormalFormMigration, Tensor) {
  using namespace numsim::cas;
  using namespace numsim::cas::tensor_migration;
  order_independence::tensor_checker ck;
  auto const &A = ck.A, &B = ck.B, &C = ck.C;
  auto const &x = ck.x;
  auto const y = make_expression<scalar>("y");
  std::map<std::string, TE> pool;
  auto const keep = [&](TE const &e) { pool.emplace(shown(e), e); };
  for (auto const &[name, e] : ck.pool)
    keep(e);
  auto const num = [](auto v) { return order_independence::num(v); };
  double const inf = std::numeric_limits<double>::infinity();
  for (TE const &e : {A,
                      num(2) * A,
                      -A,
                      -(num(2) * A),
                      x * A,
                      -(x * A),
                      y * A,
                      B,
                      -B,
                      A + B,
                      x * A + B,
                      A - B,
                      B - x * A,
                      (x + y) * A,
                      (x - y) * B,
                      num(0.5) * A,
                      A * trace(C),
                      num(2) * (A * trace(C)),
                      A * B,
                      B * A,
                      trans(A),
                      A + trans(A),
                      inv(A),
                      pow(A, 2),
                      dev(A),
                      vol(A),
                      sym(A),
                      skew(A),
                      -dev(A),
                      -vol(A),
                      -sym(A),
                      -skew(A),
                      dev(B),
                      vol(B),
                      num(2) * dev(A),
                      x * vol(A),
                      dev(A) + B,
                      vol(A) - C,
                      sym(A) + C,
                      skew(A) + B + C,
                      dev(A + B),
                      vol(A + B),
                      num(inf) * A,
                      num(-inf) * A,
                      num(std::numeric_limits<double>::quiet_NaN()) * A,
                      (num(inf) * A) * B,
                      A + num(inf) * B,
                      (x + num(inf)) * A})
    keep(e);
  std::vector<TE> first;
  for (auto const &[name, e] : pool)
    first.push_back(e);
  for (auto const &a : first)
    for (auto const &b : first) {
      keep(a + b);
      keep(a - b);
    }
  std::vector<TE> second;
  for (auto const &[name, e] : pool)
    second.push_back(e);

  std::map<std::string, int> kinds;
  std::map<std::string, std::string> examples;
  std::vector<std::string> lines;
  int pairs = 0;
  auto const compare = [&](char op, TE const &a, TE const &b) {
    ++pairs;
    std::string now, before;
    try {
      now = shown(op == '+' ? a + b : a - b);
    } catch (std::exception const &ex) {
      now = std::string{"throws "} + ex.what();
    }
    try {
      before = shown(op == '+' ? old_add(a, b) : old_sub(a, b));
    } catch (std::exception const &ex) {
      before = std::string{"throws "} + ex.what();
    }
    if (now == before)
      return;
    // The forms that change, each to one another spelling has on main: a
    // projector pair joins wherever its terms stand in the sum, and a
    // coefficient with a number that is not finite is the scalar sum of the
    // two coefficients, whose sign main takes out in another order.
    auto const has = [](std::string const &s, char const *part) {
      return s.find(part) != std::string::npos;
    };
    auto const projections = [](std::string const &s) {
      std::size_t n = 0;
      for (char const *f : {"sym(", "skew(", "vol(", "dev("})
        for (auto at = s.find(f); at != std::string::npos;
             at = s.find(f, at + 1))
          ++n;
      return n;
    };
    auto const text = shown(a) + " " + shown(b);
    auto const line = "(" + shown(a) + ") " + op + " (" + shown(b) + "): new " +
                      now + " | old " + before;
    char const *kind = projections(now) < projections(before) ? "projector pair"
                       : has(text, "inf") || has(text, "nan") ? "non-finite"
                                                              : nullptr;
    if (kind) {
      ++kinds[kind];
      examples.emplace(kind, line);
    } else {
      lines.push_back(line);
    }
  };
  for (auto const &a : second)
    for (auto const &b : first) {
      compare('+', a, b);
      compare('-', a, b);
      compare('+', b, a);
      compare('-', b, a);
    }
  for (auto const &[kind, n] : kinds)
    std::cout << "[  NOTE    ] " << n << " of " << pairs
              << " pairs differ: " << kind << ", e.g. " << examples[kind]
              << "\n";
  for (std::size_t i = 0; i < lines.size() && i < 60; ++i)
    std::cout << "[  DIFF    ] " << lines[i] << "\n";
  EXPECT_TRUE(lines.empty()) << lines.size() << " of " << pairs;
}

#endif // ORDERINDEPENDENCETEST_H
