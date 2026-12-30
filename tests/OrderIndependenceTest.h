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
#include <limits>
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
  if (s.find_first_of(".e") != std::string::npos)
    return std::stod(s);
  auto const slash = s.find('/');
  // Past int64, as the exact value of 1e200.
  if (s.size() > 18)
    return slash == std::string::npos ? *scalar_number::from_decimal_integer(s)
                                      : parse_number(s.substr(0, slash)) /
                                            parse_number(s.substr(slash + 1));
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
          "x tr *", "tr det *",  "tr det +",   "tr 1 +",      "tr 2 /",
          "tr x /"}) {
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
// 1/2, 2.0 is 2, 1e-200 is one over its power of ten.
inline std::string exact_token(std::string const &t) {
  bool const number =
      !t.empty() && (std::isdigit(t[0]) != 0 ||
                     (t.size() > 1 && t[0] == '-' && std::isdigit(t[1]) != 0));
  if (number && t.find('e') != std::string::npos) {
    // The mantissas of the pools are 1.
    auto const k = std::stoi(t.substr(t.find('e') + 1));
    auto const power =
        "1" + std::string(static_cast<std::size_t>(std::abs(k)), '0');
    std::string const sign = t.front() == '-' ? "-" : "";
    return sign + (k < 0 ? "1/" + power : power);
  }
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
      // Only an operand with a double is rebuilt from its postfix name.
      auto const &name = operands[i]->name;
      auto const spelled = name.substr(1, name.size() - 2);
      auto const exact = with_exact_numbers(spelled);
      args[std::string{char('a' + i)}] =
          exact == spelled ? operands[i]->expr : postfix(exact, s.leaves);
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
    // Only the number kind may differ: no structure keeps a double 0 of a
    // sum, which drops; a double 1 stays, as doubles spread.
    auto const kept_identity = [](V const &e) {
      std::ostringstream out;
      std::visit([&](auto const &x) { out << x; }, e);
      return sweep::keeps_a_double_zero(out.str());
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

// Every order and both bracketings of a, b and c under op.
inline std::vector<std::string> orders_of_three(char op) {
  std::vector<std::string> spellings;
  for (std::string p : {"abc", "acb", "bac", "bca", "cab", "cba"}) {
    std::string const a{p[0]}, b{p[1]}, c{p[2]}, o{op};
    spellings.push_back(a + " " + b + " " + o + " " + c + " " + o);
    spellings.push_back(a + " " + b + " " + c + " " + o + " " + o);
  }
  return spellings;
}

inline std::vector<atom> atoms(std::initializer_list<char const *> srcs) {
  auto &smp = the_sample();
  std::vector<atom> pool;
  for (std::string e : srcs) {
    auto const v = postfix(e, smp.leaves);
    pool.push_back({"(" + e + ")", v, smp.eval(v)});
  }
  return pool;
}

// The scalar operands, then the mixed ones when with_mixed; extra joins the
// pool it belongs to. Returns the number of scalars in front.
inline std::size_t operands_of(checker const &ck, bool with_mixed,
                               std::vector<atom> const &extra,
                               std::vector<atom const *> &all) {
  auto const add = [&](std::vector<atom> const &pool, bool scalar) {
    for (auto const &a : pool)
      if (std::holds_alternative<S>(a.expr) == scalar)
        all.push_back(&a);
  };
  add(ck.s.scalars, true);
  add(extra, true);
  auto const scalars = all.size();
  if (with_mixed) {
    add(ck.s.mixed, false);
    add(extra, false);
  }
  return scalars;
}

// Sums or products of three operands, every order and both bracketings;
// with_mixed takes the triples holding at least one tensor-to-scalar operand.
inline void check_triples(checker &ck, char op, bool with_mixed,
                          std::vector<atom> const &extra = {}) {
  std::vector<atom const *> all;
  auto const scalars = operands_of(ck, with_mixed, extra, all);
  auto const spellings = orders_of_three(op);
  auto const n = all.size();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j)
      for (std::size_t k = j; k < n; ++k) {
        if (with_mixed && k < scalars)
          continue;
        auto const v = std::vector{all[i]->value, all[j]->value, all[k]->value};
        double const ref = op == '+' ? v[0] + v[1] + v[2] : v[0] * v[1] * v[2];
        ck.check({all[i], all[j], all[k]}, spellings, ref);
      }
}

// Spellings of one value over every ordered pair (a, b) of operands, or over
// every single operand b when value ignores its first argument (NaN skips).
inline void check_spellings(checker &ck, std::vector<std::string> const &family,
                            double (*value)(double, double), bool pairs = true,
                            std::vector<atom> const &extra = {}) {
  std::vector<atom const *> all;
  operands_of(ck, true, extra, all);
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
  // it, x and trC scale the top by x and tr(C), sym, skew, vol and dev wrap
  // it.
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
      } else if (t == "sym" || t == "skew" || t == "dev" || t == "vol") {
        st.back() = t == "sym"    ? sym(st.back())
                    : t == "skew" ? skew(st.back())
                    : t == "vol"  ? vol(st.back())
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

  // Whether the spellings of one set give more than one structure. A value
  // that differs from ref, or == with another hash, is a hard failure.
  bool depends(std::string const &set, std::vector<std::string> const &family,
               std::map<std::string, X> const &args,
               std::array<double, 9> const &ref) {
    std::vector<X> reps;
    for (auto const &spelling : family) {
      auto const e = parse(spelling, args);
      auto const v = eval(e);
      for (std::size_t k = 0; k < 9; ++k)
        if (!(std::abs(v[k] - ref[k]) <=
              1e-9 * std::max(1.0, std::abs(ref[k])))) {
          hard.push_back(set + ": " + spelling + " has the wrong value");
          break;
        }
      auto const rep = std::ranges::find(reps, e);
      if (rep == reps.end())
        reps.push_back(e);
      else if (rep->get().hash_value() != e.get().hash_value() ||
               rep->get().value_hash() != e.get().value_hash())
        hard.push_back(set + ": " + spelling + " is == but hashes differ");
    }
    return reps.size() > 1;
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
        std::array<double, 9> ref{};
        for (std::size_t k = 0; k < 9; ++k)
          ref[k] = value(va[k], vb[k]);
        bool const same_sum = pairs && na.find("A B -") != std::string::npos &&
                              nb.find("A B -") != std::string::npos;
        ++(same_sum ? same_sum_sets : sets);
        if (depends(na + " " + nb, family, {{"a", a}, {"b", b}}, ref))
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

// A sum in factor position gives its numeric content to the product, as it
// gives its sign: (2*x+2*y)*z, (2*(x+y))*z and 2*((x+y)*z) are one product.
inline V content_build(std::string const &src) {
  return postfix(src, the_sample().leaves);
}

inline std::string content_text(V const &v) {
  std::ostringstream out;
  std::visit([&](auto const &e) { out << e; }, v);
  return out.str();
}

// The value of a postfix expression in doubles, without the library: x and y
// at the point given, tr, det and norm as the sample evaluates the leaves.
inline double number_value(std::string const &src, double x, double y) {
  auto &smp = the_sample();
  std::vector<double> st;
  std::istringstream in(src);
  for (std::string t; in >> t;) {
    auto const top = [&]() -> double & { return st.back(); };
    if (t == "x" || t == "y") {
      st.push_back(t == "x" ? x : y);
    } else if (smp.leaves.contains(t)) {
      st.push_back(smp.eval(smp.leaves.at(t)));
    } else if (t == "neg") {
      top() = -top();
    } else if (t == "sin") {
      top() = std::sin(top());
    } else if (t == "exp") {
      top() = std::exp(top());
    } else if (t == "log") {
      top() = std::log(top());
    } else if (t == "abs") {
      top() = std::abs(top());
    } else if (t == "sign") {
      top() = top() > 0 ? 1 : top() < 0 ? -1 : 0;
    } else if (t.starts_with("pow:")) {
      auto const k = t.substr(4);
      auto const slash = k.find('/');
      top() =
          std::pow(top(), slash == k.npos ? std::stod(k)
                                          : std::stod(k.substr(0, slash)) /
                                                std::stod(k.substr(slash + 1)));
    } else if (t.size() == 1 && std::string("+-*/").find(t[0]) != t.npos) {
      double const r = top();
      st.pop_back();
      top() = t == "+"   ? top() + r
              : t == "-" ? top() - r
              : t == "*" ? top() * r
                         : top() / r;
    } else {
      auto const slash = t.find('/');
      st.push_back(slash == t.npos ? std::stod(t)
                                   : std::stod(t.substr(0, slash)) /
                                         std::stod(t.substr(slash + 1)));
    }
  }
  return st.back();
}

// Every spelling gives the structure of the first, and the value its own
// postfix has in doubles.
inline void expect_one_form(std::initializer_list<std::string> spellings) {
  auto &smp = the_sample();
  auto const first = content_build(*spellings.begin());
  for (auto const &spelling : spellings) {
    auto const e = content_build(spelling);
    EXPECT_TRUE(e == first) << spelling << " is " << content_text(e) << ", not "
                            << content_text(first);
    double const ref = number_value(spelling, smp.x_value, smp.y_value);
    EXPECT_NEAR(smp.eval(e), ref, 1e-12 * std::max(1.0, std::abs(ref)))
        << spelling;
  }
}

// c*S as a product, and as the sum of c*t over the terms t of S.
struct scaled_sum {
  std::string whole, by_term;
};

inline scaled_sum scaled(std::string const &c,
                         std::vector<std::string> const &terms) {
  std::string sum, by_term;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    sum += terms[i] + (i == 0 ? " " : " + ");
    by_term += c + " " + terms[i] + " * " + (i == 0 ? "" : "+ ");
  }
  return {c + " " + sum + "*", by_term};
}

inline std::vector<std::vector<std::string>> const &content_sums() {
  static std::vector<std::vector<std::string>> const pool{
      {"x", "y"},
      {"x", "y neg"},
      {"x", "2 y *"},
      {"1", "x"},
      {"x", "x sin", "x y * neg"},
      {"2 x *", "3 y *", "5"},
      {"tr", "det"},
      {"tr", "2 det * neg"},
      {"tr", "norm", "tr det *"}};
  return pool;
}

inline std::vector<std::string> const &content_numbers() {
  static std::vector<std::string> const pool{"2",   "-2",   "3",
                                             "1/2", "-3/4", "12"};
  return pool;
}

TEST(SumContent, ExactGcd) {
  using n = scalar_number;
  EXPECT_EQ(*exact_gcd(n{4}, n{6}), n{2});
  EXPECT_EQ(*exact_gcd(n{-4}, n{6}), n{2});
  EXPECT_EQ(*exact_gcd(n{0}, n{-5}), n{5});
  EXPECT_EQ(*exact_gcd(n(1, 2), n(1, 2)), n(1, 2));
  EXPECT_EQ(*exact_gcd(n(2, 3), n(4, 9)), n(2, 9));
  EXPECT_EQ(*exact_gcd(n(1, 2), n{3}), n(1, 2));
  auto const big = *n::from_decimal_integer("36000000000000000000");
  EXPECT_EQ(*exact_gcd(big, big / n{2}), big / n{2});
  EXPECT_FALSE(exact_gcd(n{2.0}, n{4}));
  EXPECT_FALSE(exact_gcd(n{4}, n{0.5}));
}

TEST(SumContent, ProductTakesTheContentOfASumFactor) {
  expect_one_form({"2 x y + * x sin *", "2 x * 2 y * + x sin *",
                   "x sin 2 x * 2 y * + *", "2 x y + x sin * *"});
  expect_one_form({"2 x 2 y * + * x sin *", "2 x * 4 y * + x sin *"});
  expect_one_form({"1/2 x y + * x sin *", "x 2 / y 2 / + x sin *"});
  expect_one_form({"2/9 3 x * 2 y * - * x sin *", "2/3 x * 4/9 y * - x sin *"});
  expect_one_form({"-2 x y - * x sin *", "2 y * 2 x * - x sin *"});
  expect_one_form({"2 1 x + * y *", "2 2 x * + y *"});
  expect_one_form({"2 tr det + * norm *", "2 tr * 2 det * + norm *"});
  // a scalar sum wrapped into a tensor-to-scalar product
  expect_one_form({"2 x y + * tr *", "2 x * 2 y * + tr *", "2 x y + tr * *"});
}

TEST(SumContent, ScaledSumTimesFactorIsOneProduct) {
  for (auto const &terms : content_sums())
    for (auto const &c : content_numbers())
      for (std::string z : {"x sin", "x", "x y *", "tr", "norm", "x tr *"}) {
        auto const s = scaled(c, terms);
        std::string sum = terms[0];
        for (std::size_t i = 1; i < terms.size(); ++i)
          sum += " " + terms[i] + " +";
        expect_one_form({s.whole + " " + z + " *", s.by_term + " " + z + " *",
                         z + " " + s.by_term + " *",
                         c + " " + sum + " " + z + " * *",
                         z + " " + sum + " * " + c + " *"});
      }
}

TEST(SumContent, IntegerPowerTakesTheContentOfItsBase) {
  expect_one_form({"4 x y - pow:2 *", "2 x * 2 y * - pow:2"});
  expect_one_form({"1/2 x sin * x y + /", "x sin 2 x * 2 y * + /"});
  for (auto const &terms : content_sums())
    for (auto const &c : content_numbers())
      for (std::string n : {"2", "-1", "3"}) {
        auto const s = scaled(c, terms);
        expect_one_form({s.whole + " pow:" + n, s.by_term + " pow:" + n});
      }
}

TEST(SumContent, AbsAndSignTakeTheContentOfTheirArgument) {
  expect_one_form({"2 x y - abs *", "2 x * 2 y * - abs", "2 y * 2 x * - abs"});
  expect_one_form({"x y - sign", "2 x * 2 y * - sign", "x 2 / y 2 / - sign"});
  expect_one_form({"x y - sign neg", "2 y * 2 x * - sign"});
}

// Where the sum left is 0 the product is 0 and the reciprocal has a pole, in
// each spelling.
TEST(SumContent, ValuesAtAZeroOfTheSum) {
  auto &smp = the_sample();
  scalar_evaluator<double> ev;
  ev.set(smp.x, 0.75);
  ev.set(smp.y, 0.75);
  for (std::string e : {"2 x * 2 y * - x sin *", "2 x y - * x sin *"})
    EXPECT_EQ(ev.apply(std::get<S>(content_build(e))), 0.0) << e;
  for (std::string e : {"x sin 2 x * 2 y * - /", "x sin 2 x y - * /"})
    EXPECT_FALSE(std::isfinite(ev.apply(std::get<S>(content_build(e))))) << e;
}

// Content is that of exact numbers: coprime coefficients or a double
// coefficient leave the sum as it is.
TEST(SumContent, SumsWithoutContentStayWhole) {
  for (std::string sum :
       {"2 x * 3 y * +", "0.5 x * 0.5 y * +", "2.0 x * 4 y * +"}) {
    auto const s = content_build(sum);
    auto const product =
        postfix("a x sin *", {{"a", s}, {"x", the_sample().x}});
    auto const &mul = std::get<S>(product).template get<scalar_mul>();
    EXPECT_FALSE(mul.coeff().is_valid()) << content_text(product);
    EXPECT_TRUE(mul.symbol_map().contains(std::get<S>(s)))
        << content_text(product);
  }
  // log(y) cancels on the way, so y = -1 gives the value of the rest
  auto &smp = the_sample();
  scalar_evaluator<double> ev;
  ev.set(smp.x, 0.75);
  ev.set(smp.y, -1.0);
  for (auto const &[e, want] :
       {std::pair{"2 x y log + * 2 y log * - x sin *",
                  2 * 0.75 * std::sin(0.75)},
        std::pair{"2 x * 2 y log * + x sin * 2 x y log + * x sin * -", 0.0}})
    EXPECT_NEAR(ev.apply(std::get<S>(content_build(e))), want, 1e-14) << e;
}

// A number times one sum is that sum scaled, whatever the grouping of the
// numbers and of factors that cancel.
TEST(SumContent, NumberTimesOneSumIsOneFormInEveryGrouping) {
  for (std::string a : {"2 x * 2 y * +", "2 tr * 2 det * +"}) {
    auto const s = " " + a + " ";
    expect_one_form({a, s + "2 * 1/2 *", s + "2 1/2 * *", "2" + s + "* 1/2 *",
                     s + "2 / 2 *", s + "3 * 3 /", s + "2 * -1/2 * neg"});
    expect_one_form({"3" + s + "*", s + "3 *", s + "6 * 1/2 *", s + "6 1/2 * *",
                     "1/2" + s + "6 * *"});
    expect_one_form({s + "x sin *", s + "2 * 1/2 * x sin *",
                     s + "2 * x sin 1/2 * *", "x sin 2 *" + s + "1/2 * *"});
  }
  expect_one_form({"2 x * 2 y * + abs 2 x * 2 y * + sign * x sin *",
                   "2 x * 2 y * + abs 2 x * 2 y * + sign x sin * *",
                   "x sin 2 x * 2 y * + abs * 2 x * 2 y * + sign *"});
}

// A stored c*S, with the content of S inside, is read as c*g*S' wherever it
// becomes a factor: in a wrapped scalar of a tensor-to-scalar product and as
// the coefficient of a tensor.
TEST(SumContent, StoredNumberTimesSumIsReadAsAFactor) {
  expect_one_form({"2 x y + * tr *", "2 1/2 x * 1/2 y * + * 2 tr * *",
                   "1/2 2 x * 2 y * + * 2 tr * *",
                   "2 tr * 1/2 2 x * 2 y * + * *",
                   "2 1/2 x * 1/2 y * + * 2 * tr *"});
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const &A = smp.A;
  auto const n = [](std::int64_t a, std::int64_t b = 1) {
    return num(scalar_number{a, b});
  };
  auto const s = n(2) * x + n(2) * y;
  for (auto const &c : {n(3), n(1, 2), n(-3), n(-1, 2)}) {
    auto const first = (c * s) * A;
    EXPECT_EQ(c * (s * A), first) << first;
    EXPECT_EQ(s * (c * A), first) << first;
    EXPECT_EQ((c * (n(2) * (x + y))) * A, first) << first;
    EXPECT_EQ((-(c * s)) * A, -first) << first;
  }
  auto const g = n(2) * trace(A) + n(2) * det(A);
  auto const t = domain_traits<tensor_to_scalar_expression>::from_scalar(n(3));
  EXPECT_EQ((t * g) * A, t * (g * A));
  EXPECT_EQ(A * (t * g), g * (n(3) * A));
}

// A factor that cancels leaves a number times one sum, which is the flat sum
// in every grouping. norm(A)/norm(A) does not cancel, as norm(A) may be 0, so
// its pair stays two forms. The count may only go down.
TEST(SumContent, CancellingFactorsLeaveTheContentOutside) {
  int two_forms = 0;
  for (auto const &[a, b] :
       {std::pair{"2 x * 2 y * + x exp * x neg exp *",
                  "2 x * 2 y * + x exp x neg exp * *"},
        std::pair{"2 x * 2 y * + abs 2 x * 2 y * + sign *", "2 x * 2 y * +"},
        std::pair{"2 tr * 2 det * + norm * norm /", "2 tr * 2 det * +"}})
    two_forms += !(content_build(a) == content_build(b));
  int const budget = 1;
  EXPECT_LE(two_forms, budget);
  if (two_forms < budget)
    std::cout << "[ order    ] content left outside by a cancelled factor: "
              << two_forms << " of 3 pairs, budget " << budget << "\n";
}

// The content leaves an integer power whatever the size of its power, as it
// leaves the written product.
TEST(SumContent, PowerTakesOutAContentOfAnySize) {
  auto &smp = the_sample();
  auto const plain = smp.x + smp.y;
  for (auto const &[base, g, n] :
       {std::tuple{"1000000 x * 1000000 y * +", 1000000, 52},
        std::tuple{"2 x * 2 y * +", 2, 1100},
        std::tuple{"2 x * 2 y * +", 2, 100000000}}) {
    auto const b = std::get<S>(content_build(base));
    auto const k = num(scalar_number{n});
    EXPECT_EQ(pow(b, k), pow(num(scalar_number{g}), k) * pow(plain, k))
        << pow(b, k);
  }
  // the written product has the same form
  auto const b = std::get<S>(content_build("1000000 x * 1000000 y * +"));
  auto written = b;
  for (int k = 1; k < 52; ++k)
    written = written * b;
  EXPECT_EQ(pow(b, num(scalar_number{52})), written);
}

// Like terms of a tensor sum join their coefficients term by term, and a
// cancelled term goes, defined or not.
TEST(SumContent, TensorLikeTermsJoinWithoutWidening) {
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const &A = smp.A;
  auto const two = num(scalar_number{2}), three = num(scalar_number{3});
  EXPECT_EQ((two * (x + y)) * A + x * A, (three * x + two * y) * A);
  EXPECT_EQ(x * A + (two * x + two * y) * A, (three * x + two * y) * A);
  EXPECT_EQ((two * x + two * y) * A - (two * (x + y)) * A,
            make_expression<tensor_zero>(3, 2));
  auto const kept = two * (x + log(y)) * A - two * log(y) * A;
  EXPECT_EQ(kept, two * x * A);
  std::ostringstream printed;
  printed << kept;
  EXPECT_EQ(printed.str().find("log(y)"), std::string::npos) << kept;
  auto const whole = (two * x + two * log(y)) * A - two * (x + log(y)) * A;
  EXPECT_TRUE(is_same<tensor_zero>(whole)) << whole;
}

// The scalar and the tensor-to-scalar coefficient of a tensor are factors
// too; the coefficient of joined like terms comes out as the product has it.
TEST(SumContent, TensorCoefficientTakesTheContentOfASum) {
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const &A = smp.A;
  auto const two = num(scalar_number{2});
  EXPECT_EQ((two * x + two * y) * A, two * ((x + y) * A));
  EXPECT_EQ((two * x + two * y) * A, (two * (x + y)) * A);
  EXPECT_EQ((two * trace(A) + two * det(A)) * A,
            two * ((trace(A) + det(A)) * A));
  EXPECT_EQ(A * (two * trace(A) + two * det(A)),
            (two * (trace(A) + det(A))) * A);
  EXPECT_EQ(two * x * A + two * y * A, (two * x + two * y) * A);
  EXPECT_EQ(A - x / two * A, (num(scalar_number{1}) - x / two) * A);
}

// Tensors A, B, C with invertible sums, and a tensor D that stands for a sum:
// f(D) at the value of the sum is the reference for f(sum).
struct tensor_content_sample {
  using X = tensor_checker::X;
  tensor_checker ck;
  X D = make_expression<tensor>("D", 3, 2);
  tensor_to_scalar_evaluator<double> t2s;

  tensor_content_sample() {
    double const entries[3][9] = {
        {1.64, -0.013, -0.057, -0.07, 1.37, -0.024, -0.145, 0.008, 1.61},
        {0.31, 0.22, -0.11, 0.05, -0.47, 0.19, 0.27, -0.09, 0.83},
        {-0.52, 0.14, 0.33, 0.21, 0.92, -0.18, 0.07, 0.26, -0.71}};
    std::size_t i = 0;
    for (auto const &t : {ck.A, ck.B, ck.C})
      bind(t, entries[i++]);
    t2s.set_scalar(ck.x, 0.7);
  }

  void bind(X const &t, double const *entries) {
    auto data = std::make_shared<tensor_data<double, 3, 2>>();
    std::copy_n(entries, 9, data->raw_data());
    ck.ev.set(t, data);
    t2s.set(t, data);
  }

  // The entries of a tensor, or the one value of a tensor-to-scalar.
  std::vector<double> value(std::variant<X, T> const &e) {
    if (auto const *g = std::get_if<T>(&e))
      return {t2s.apply(*g)};
    auto const v = ck.eval(std::get<X>(e));
    return {v.begin(), v.end()};
  }
};

using tensor_site =
    std::pair<std::string, std::function<std::variant<tensor_checker::X, T>(
                               tensor_checker::X const &)>>;

// The places where a scaled tensor gives its coefficient and a sum its sign.
inline std::vector<tensor_site> tensor_content_sites(tensor_checker const &ck) {
  using X = tensor_checker::X;
  auto const x = ck.x;
  auto const C = ck.C;
  return {{"x*", [x](X const &a) { return x * a; }},
          {"*tr(C)", [C](X const &a) { return a * trace(C); }},
          {"sym", [](X const &a) { return sym(a); }},
          {"skew", [](X const &a) { return skew(a); }},
          {"dev", [](X const &a) { return dev(a); }},
          {"vol", [](X const &a) { return vol(a); }},
          {"inv", [](X const &a) { return inv(a); }},
          {"pow 2", [](X const &a) { return pow(a, 2); }},
          {"pow 3", [](X const &a) { return pow(a, 3); }},
          {"pow -1", [](X const &a) { return pow(a, -1); }},
          {"*C", [C](X const &a) { return a * C; }},
          {"C*", [C](X const &a) { return C * a; }},
          {"square", [](X const &a) { return a * a; }},
          {"det", [](X const &a) { return det(a); }},
          {"norm", [](X const &a) { return norm(a); }}};
}

// A tensor sum gives its numeric content where a scaled tensor gives its
// coefficient: f(S term by term) is f(g*S'), with the value of f at the sum.
// A number times one sum is the flat sum, so both spellings are one tree.
TEST(SumContent, TensorSitesTakeTheContentOfASum) {
  tensor_content_sample smp;
  for (auto const &[flat, factored] :
       {std::pair{"2 A * 2 B * -", "2 A B - *"},
        std::pair{"2 B * 2 A * -", "-2 A B - *"},
        std::pair{"1/2 A * 1/2 B * +", "1/2 A B + *"},
        std::pair{"2/3 A * 4/9 B * -", "2/9 3 A * 2 B * - *"},
        std::pair{"2 A * 4 B * + 6 C * +", "2 A 2 B * + 3 C * + *"},
        std::pair{"A B - A B - +", "2 A B - *"}}) {
    auto const a = smp.ck.parse(flat, {});
    auto const b = smp.ck.parse(factored, {});
    EXPECT_EQ(a, b) << flat;
    auto const at = smp.ck.eval(a);
    smp.bind(smp.D, at.data());
    for (auto const &[name, f] : tensor_content_sites(smp.ck)) {
      auto const fa = f(a);
      EXPECT_TRUE(fa == f(b)) << name << " of " << flat;
      auto const got = smp.value(fa), ref = smp.value(f(smp.D));
      for (std::size_t k = 0; k < ref.size(); ++k)
        EXPECT_NEAR(got[k], ref[k], 1e-9 * std::max(1.0, std::abs(ref[k])))
            << name << " of " << flat;
    }
  }
}

// A number times one tensor sum is the flat sum, as a scalar sum is, and a
// coefficient that is no number takes the content in every grouping.
TEST(SumContent, NumberTimesOneTensorSumIsTheFlatSum) {
  tensor_checker ck;
  auto const flat = ck.parse("2 A * 2 B * -", {});
  auto const rest = ck.parse("A B -", {});
  auto const three = num(scalar_number{3});
  for (auto const &e : {three * flat, flat * three})
    EXPECT_EQ(e, ck.parse("6 A * 6 B * -", {})) << e;
  EXPECT_EQ(flat * make_expression<identity_tensor>(3, 2), flat);
  EXPECT_EQ(make_expression<identity_tensor>(3, 2) * flat, flat);
  EXPECT_EQ(-flat, ck.parse("2 B * 2 A * -", {}));
  auto const one_form = num(scalar_number{6}) * (ck.x * rest);
  EXPECT_EQ(ck.x * (three * flat), one_form);
  EXPECT_EQ((ck.x * flat) * three, one_form);
  EXPECT_EQ((three * ck.x) * flat, one_form);
  EXPECT_EQ(three * (flat * trace(ck.C)),
            num(scalar_number{6}) * (rest * trace(ck.C)));
}

// A number joins a scalar sum coefficient term by term, and that sum gives
// its content as a wrapped one does in a tensor-to-scalar sum: n*(2*S) and
// 2*(n*S) are one product for S = (1+x)*A+B.
TEST(SumContent, ScalarSumCoefficientGivesItsContent) {
  tensor_checker ck;
  auto const &A = ck.A, &B = ck.B;
  auto const &x = ck.x;
  auto const n = make_expression<scalar>("n");
  auto const k = make_expression<scalar>("k");
  auto const two = num(scalar_number{2}), half = num(scalar_number{1, 2});
  for (auto const &s : {(1 + x) * A + B, (1 + x) * A - B, (2 + x) * A + x * B,
                        (half + x) * A + B}) {
    EXPECT_EQ(n * (two * s), two * (n * s)) << s;
    EXPECT_EQ(n * (s * two), (n * two) * s) << s;
    EXPECT_EQ(n * (two * s), (n * two) * s) << s;
    EXPECT_EQ((two * s) * n, two * (s * n)) << s;
    EXPECT_EQ(n * (half * s), half * (n * s)) << s;
    EXPECT_EQ(n * (k * s), (n * k) * s) << s;
    EXPECT_EQ(det(B) * (two * s), two * (det(B) * s)) << s;
    EXPECT_EQ((s * two) * det(B), s * (two * det(B))) << s;
    EXPECT_EQ(trace(A) * (two * s), (trace(A) * two) * s) << s;
    EXPECT_EQ(A * (two * s), two * (A * s)) << s;
    EXPECT_EQ(-(n * (two * s)), n * (-two * s)) << s;
  }
  EXPECT_EQ(n * (two * ((1 + x) * A + B)), two * n * ((1 + x) * A + B));
  // a fraction as the content of a scalar sum coefficient
  EXPECT_EQ(n * (B + (half + half * x) * A),
            half * n * ((1 + x) * A + two * B));
  ck.ev.set_scalar(n, -1.3);
  auto const lhs = ck.ev.apply(n * (two * ((1 + x) * A - B)));
  auto const rhs = ck.ev.apply(two * n * ((1 + x) * A - B));
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_NEAR(lhs->raw_data()[i], rhs->raw_data()[i], 1e-12);
}

// No content: coprime or double coefficients.
TEST(SumContent, TensorSumsWithoutContentStayWhole) {
  tensor_checker ck;
  auto const two = num(scalar_number{2});
  auto const &A = ck.A, &B = ck.B;
  for (auto const &s :
       {two * A + num(scalar_number{3}) * B, num(0.5) * A - num(0.5) * B}) {
    for (auto const &[name, f] : tensor_content_sites(ck)) {
      if (name == "det" || name == "norm")
        continue;
      auto const e = std::get<tensor_checker::X>(f(s));
      EXPECT_FALSE(is_same<tensor_scalar_mul>(e) &&
                   domain_traits<scalar_expression>::try_numeric(
                       e.template get<tensor_scalar_mul>().expr_lhs()))
          << name << " of " << s << ": " << e;
    }
    EXPECT_TRUE(is_same<tensor_norm>(norm(s))) << norm(s);
    EXPECT_TRUE(is_same<tensor_det>(det(s))) << det(s);
  }
  auto const kept = sym(two * A + two * inv(B)) - two * sym(A + inv(B));
  EXPECT_TRUE(is_same<tensor_zero>(kept)) << kept;
}

// A term that may have no value does not stop the content: the sum gives it
// to each site, and S and g*S' cancel.
TEST(SumContent, SumsWithAnUndefinedTermTakeTheirContent) {
  auto &sc = the_sample();
  auto const two = num(scalar_number{2});
  auto const product = postfix(
      "a x sin *", {{"a", content_build("2 x * 2 y log * +")}, {"x", sc.x}});
  EXPECT_EQ(std::get<S>(product), two * (sin(sc.x) * (sc.x + log(sc.y))))
      << content_text(product);
  scalar_evaluator<double> ev;
  ev.set(sc.x, 0.75);
  ev.set(sc.y, -1.0);
  EXPECT_TRUE(std::isnan(ev.apply(std::get<S>(product))));
  // a cancelled term leaves no content of its own: 2*x+0*log(y) gives 2
  auto const with_zero =
      postfix("a x sin *",
              {{"a", content_build("2 x y log + * 2 y log * -")}, {"x", sc.x}});
  EXPECT_EQ(std::get<S>(with_zero),
            two * (sin(sc.x) * (sc.x + num(scalar_number{0}) * log(sc.y))))
      << content_text(with_zero);
  EXPECT_NEAR(ev.apply(std::get<S>(with_zero)), 2 * 0.75 * std::sin(0.75),
              1e-14);
  auto const cancelled = std::get<S>(
      content_build("2 x * 2 y log * + x sin * 2 x y log + * x sin * -"));
  EXPECT_TRUE(is_same<scalar_zero>(cancelled)) << cancelled;

  using X = tensor_checker::X;
  tensor_content_sample smp;
  auto &ck = smp.ck;
  auto const &A = ck.A, &B = ck.B;
  // the number a site takes out of g*S': g to the degree of the site
  std::map<std::string, scalar_number> const of_two{
      {"inv", scalar_number{1, 2}}, {"pow -1", scalar_number{1, 2}},
      {"pow 2", scalar_number{4}},  {"square", scalar_number{4}},
      {"pow 3", scalar_number{8}},  {"det", scalar_number{8}}};
  auto const scaled = [](scalar_number const &k,
                         std::variant<X, T> const &v) -> std::variant<X, T> {
    return std::visit(
        [&k](auto const &e) -> std::variant<X, T> { return num(k) * e; }, v);
  };
  auto const is_zero = [](std::variant<X, T> const &v) {
    if (auto const *g = std::get_if<T>(&v))
      return domain_traits<tensor_to_scalar_expression>::try_numeric(*g)
          .has_value();
    return is_same<tensor_zero>(std::get<X>(v));
  };
  for (auto const &[flat, rest] :
       {std::pair{two * A + two * inv(B), A + inv(B)},
        std::pair{two * A + two * log(ck.x) * B, A + log(ck.x) * B},
        std::pair{two * A + two / ck.x * B, A + B / ck.x}}) {
    EXPECT_EQ(flat, two * rest) << flat;
    EXPECT_TRUE(is_same<tensor_zero>(flat - two * rest)) << flat - two * rest;
    auto const at = ck.eval(flat);
    smp.bind(smp.D, at.data());
    for (auto const &[name, f] : tensor_content_sites(ck)) {
      auto const k = of_two.contains(name) ? of_two.at(name) : scalar_number{2};
      auto const fa = f(flat);
      auto const factored = scaled(k, f(rest));
      EXPECT_TRUE(fa == factored) << name << " of " << flat;
      std::visit(
          [&](auto const &a, auto const &b) {
            if constexpr (std::is_same_v<decltype(a), decltype(b)>) {
              EXPECT_TRUE(is_zero(std::variant<X, T>{a - b}))
                  << name << " of " << flat << ": " << (a - b);
            }
          },
          fa, factored);
      auto const got = smp.value(fa), ref = smp.value(f(smp.D));
      for (std::size_t i = 0; i < ref.size(); ++i)
        EXPECT_NEAR(got[i], ref[i], 1e-9 * std::max(1.0, std::abs(ref[i])))
            << name << " of " << flat;
    }
  }
}

// A number other than 0 times one sum is the flat sum in every domain: a sum
// and its scaled copies meet term by term, and a content left in one sum is
// one form with its distributed spelling (#851).
TEST(Distribution, NumberTimesOneSumIsTheFlatSum) {
  expect_one_form({"1/2 x -", "1/2 1 2 x * - *", "1 2 x * - 1/2 *"});
  expect_one_form({"0.5 1/2 1/3 sin - *", "0.25 1 2 1/3 sin * - *"});
  expect_one_form({"2 x y + *", "2 x * 2 y * +", "x y + 2 *"});
  expect_one_form({"2 tr det - *", "2 tr * 2 det * -"});
  expect_one_form({"1/2 2 x * 2 y * + *", "x y +"});
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const &A = smp.A;
  auto const n = [](std::int64_t a) { return num(scalar_number{a}); };
  tensor_checker ck;
  auto const S = ck.A - ck.B;
  EXPECT_EQ((x * (n(2) * ck.A - n(2) * ck.B)) / x, (n(2) * x * S) / x);
  EXPECT_EQ(n(2) * S, n(2) * ck.A - n(2) * ck.B);
  EXPECT_EQ((n(2) + x) * S - x * S, n(2) * ck.A - n(2) * ck.B);
  // a double distributes too: 1.0 stays the coefficient of each term
  EXPECT_EQ(num(1.0) * (x + y), num(1.0) * x + num(1.0) * y);
  EXPECT_EQ((x + y) + num(1.0) * (x + y), num(2.0) * x + num(2.0) * y);
  // a number goes into a wrapped scalar term, and the content reads it
  using t2s = domain_traits<tensor_to_scalar_expression>;
  auto const w = t2s::from_scalar(x + y);
  EXPECT_EQ(n(2) * (trace(A) + w),
            n(2) * trace(A) + t2s::from_scalar(n(2) * x + n(2) * y));
  EXPECT_EQ((n(2) * trace(A) + t2s::from_scalar(n(2) * x + n(2) * y)) * det(A),
            n(2) * ((trace(A) + w) * det(A)));
}

// What distributing a number keeps: a term whose coefficient underflows to
// 0.0 is a zero product, kept where its factor may have no value; an inf
// distributes like every number; a cancelled term that may have no value
// stays as a kept zero.
TEST(Distribution, TermsKeepTheirDomain) {
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const n = [](std::int64_t a) { return num(scalar_number{a}); };
  auto const tiny = num(1e-200);
  EXPECT_EQ(tiny * (tiny * log(x) + y), tiny * y + num(0.0) * log(x));
  EXPECT_EQ(tiny * (tiny * x + y), tiny * y);
  auto const inf = num(std::numeric_limits<double>::infinity());
  EXPECT_EQ(inf * (x + y), inf * x + inf * y);
  EXPECT_EQ(n(2) * (x + log(y)) - n(2) * log(y), n(2) * x + n(0) * log(y));
  for (auto const &c : {n(3), n(-3), num(scalar_number{1, 2}), num(0.5)})
    EXPECT_EQ(c * (x + n(0) * log(y)), c * x + n(0) * log(y)) << c;
}

// A kept zero term, which a number leaves as it is, does not stop the
// content of the other terms, so a number spread into such a sum and one
// kept beside it give one form in every domain.
TEST(Distribution, KeptZeroTermsLeaveTheContent) {
  for (auto const &[a, b] :
       {std::pair{"4 2 x * 0 y log * + * x sin *",
                  "2 x * 0 y log * + 4 x sin * *"},
        std::pair{"4 2 0 0 / + * 2 0 / *", "2 0 0 / + 4 2 0 / * *"},
        std::pair{"4 2 tr * 0 y log * + * det *",
                  "2 tr * 0 y log * + 4 det * *"}})
    EXPECT_TRUE(content_build(a) == content_build(b))
        << content_text(content_build(a)) << " against "
        << content_text(content_build(b));
  tensor_checker ck;
  auto const n = [](std::int64_t v) { return num(scalar_number{v}); };
  auto const S = n(2) * ck.A + n(0) * log(ck.x) * ck.B;
  EXPECT_EQ((n(4) * S) * ck.x, S * (n(4) * ck.x));
  EXPECT_EQ(n(4) * S, n(8) * ck.A + n(0) * log(ck.x) * ck.B);
  // a kept zero 0*T or (0*K)*T, whose tensor may not be dropped
  auto const tr_c = trace(ck.C);
  for (auto const &s : {n(2) * (ck.A + inv(ck.B)) - n(2) * inv(ck.B),
                        n(2) * ck.A + n(0) * log(ck.x) * inv(ck.B)}) {
    EXPECT_EQ((n(4) * s) * ck.x, s * (n(4) * ck.x)) << s;
    EXPECT_EQ((n(4) * s) * tr_c, s * (n(4) * tr_c)) << s;
  }
}

// A double has no content: (0.5*(x+y))*z is z*(0.5*x+0.5*y), and 0.5*((x+y)*z)
// is 0.5*z*(x+y), as in SymPy and SymEngine (#772 policy, double fold). With
// exact numbers the two are one form.
TEST(Distribution, DoubleCoefficientsHaveNoContent) {
  auto &smp = the_sample();
  auto const &x = smp.x, &y = smp.y;
  auto const z = make_expression<scalar>("z");
  auto const half = num(0.5), exact = num(scalar_number{1, 2});
  EXPECT_NE((half * (x + y)) * z, half * ((x + y) * z));
  EXPECT_EQ((exact * (x + y)) * z, exact * ((x + y) * z));
}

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
  power.expect_within("products of abs and sign with a power (#683)", 60);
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

// A sum next to negated, scaled and wrapped copies of itself: a scaled copy is
// one term, so whether it meets the terms of the sum depends on the order.
inline void check_sums_against_copies(char const *domain,
                                      std::vector<atom> const &pool,
                                      int pair_budget, int triple_budget,
                                      int triple_kind_budget) {
  std::vector<std::string> const two{"a b +",         "b a +",
                                     "a b neg -",     "b a neg -",
                                     "a neg b - neg", "b neg a - neg"};
  auto const three = orders_of_three('+');
  checker pairs, triples;
  auto const n = pool.size();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) {
      pairs.check({&pool[i], &pool[j]}, two, pool[i].value + pool[j].value);
      for (std::size_t k = j; k < n; ++k)
        triples.check({&pool[i], &pool[j], &pool[k]}, three,
                      pool[i].value + pool[j].value + pool[k].value);
    }
  std::string const name{domain};
  pairs.expect_within((name + " sum and copy, pairs").c_str(), pair_budget);
  triples.expect_within((name + " sum and copy, sums of three").c_str(),
                        triple_budget, triple_kind_budget);
}

TEST(OrderIndependence, ScalarSumsAgainstScaledCopies) {
  check_sums_against_copies(
      "scalar",
      atoms({"x", "y", "x sin", "y neg", "2 x *", "x y -", "x y - neg",
             "2 x y - *", "-2 x y - *", "1/2 x y - *", "0.5 x y - *",
             "3 x y - *", "x sin x y - *", "x sin x y - * neg",
             "x y - x sin +"}),
      0, 0, 0);
}

TEST(OrderIndependence, TensorToScalarSumsAgainstScaledCopies) {
  check_sums_against_copies(
      "tensor-to-scalar",
      atoms({"tr", "det", "norm", "det neg", "2 tr *", "tr det -",
             "tr det - neg", "2 tr det - *", "-2 tr det - *", "1/2 tr det - *",
             "0.5 tr det - *", "3 tr det - *", "x tr det - *",
             "x tr det - * neg", "tr det - norm +", "tr x -", "2 tr x - *"}),
      0, 0, 0);
}

TEST(OrderIndependence, TensorSumsAgainstScaledCopies) {
  tensor_checker ck;
  using X = tensor_checker::X;
  std::vector<std::pair<std::string, X>> pool;
  for (std::string e :
       {"A", "B", "C", "B neg", "2 A *", "A B -", "A B - neg", "2 A B - *",
        "-2 A B - *", "1/2 A B - *", "0.5 A B - *", "3 A B - *", "A B - x",
        "A B - x neg", "A B - C +", "A B - trC", "A B - sym", "A B - skew"})
    pool.emplace_back("(" + e + ")", ck.parse(e, {}));
  std::vector<std::string> const two{"a b +",         "b a +",
                                     "a b neg -",     "b a neg -",
                                     "a neg b - neg", "b neg a - neg"};
  auto const three = orders_of_three('+');
  int pairs = 0, pair_sets = 0, triples = 0, triple_sets = 0;
  auto const n = pool.size();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) {
      auto const &[na, a] = pool[i];
      auto const &[nb, b] = pool[j];
      auto ref = ck.eval(a);
      auto const vb = ck.eval(b);
      for (std::size_t e = 0; e < 9; ++e)
        ref[e] += vb[e];
      ++pair_sets;
      pairs += ck.depends(na + " " + nb, two, {{"a", a}, {"b", b}}, ref);
      for (std::size_t k = j; k < n; ++k) {
        auto const &[nc, c] = pool[k];
        auto sum = ref;
        auto const vc = ck.eval(c);
        for (std::size_t e = 0; e < 9; ++e)
          sum[e] += vc[e];
        ++triple_sets;
        triples += ck.depends(na + " " + nb + " " + nc, three,
                              {{"a", a}, {"b", b}, {"c", c}}, sum);
      }
    }
  EXPECT_TRUE(ck.hard.empty())
      << ck.hard.size() << " hard failures, first: " << ck.hard.front();
  tensor_checker::report("tensor sum and copy, pairs", pairs, pair_sets, 0);
  // sym(S)+sym(S)+skew(S): a projector pair is joined in one order (#771)
  tensor_checker::report("tensor sum and copy, sums of three", triples,
                         triple_sets, 2);
}

// The projections of one argument and the argument itself, each scaled by
// 1, -1, 2, x, 0.5, 1.0 and 1/2: a sum of two or three of them has one form.
// A set whose forms differ only in the kind of a number, one form with exact
// numbers, is counted apart: a double 0 drops, as from like terms (#772
// policy, double fold).
TEST(OrderIndependence, ProjectorFamilies) {
  tensor_checker ck;
  struct operand {
    std::string name;
    tensor_checker::X expr, exact;
  };
  std::vector<operand> pool;
  for (std::string const member : {"A", "A sym", "A skew", "A vol", "A dev"})
    for (std::string const &e :
         {member, member + " neg", "2 " + member + " *", member + " x",
          "0.5 " + member + " *", "1.0 " + member + " *",
          "1/2 " + member + " *"})
      pool.push_back({"(" + e + ")", ck.parse(e, {}),
                      ck.parse(with_exact_numbers(e), {})});
  std::vector<std::string> const two{"a b +", "b a +", "a b neg -",
                                     "b a neg -"};
  auto const three = orders_of_three('+');
  // structure and number kind, of pairs and of sums of three
  std::array<int, 4> counts{};
  auto const check = [&](std::vector<operand const *> const &operands,
                         std::vector<std::string> const &family,
                         std::array<double, 9> const &ref, std::size_t at) {
    std::string set;
    std::map<std::string, tensor_checker::X> args, exact;
    for (std::size_t i = 0; i < operands.size(); ++i) {
      set += operands[i]->name + " ";
      args[std::string{char('a' + i)}] = operands[i]->expr;
      exact[std::string{char('a' + i)}] = operands[i]->exact;
    }
    if (ck.depends(set, family, args, ref))
      ++counts[at + (ck.depends(set, family, exact, ref) ? 0 : 1)];
  };
  int pair_sets = 0, triple_sets = 0;
  auto const n = pool.size();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) {
      auto ref = ck.eval(pool[i].expr);
      auto const vb = ck.eval(pool[j].expr);
      for (std::size_t e = 0; e < 9; ++e)
        ref[e] += vb[e];
      ++pair_sets;
      check({&pool[i], &pool[j]}, two, ref, 0);
      for (std::size_t k = j; k < n; ++k) {
        auto sum = ref;
        auto const vc = ck.eval(pool[k].expr);
        for (std::size_t e = 0; e < 9; ++e)
          sum[e] += vc[e];
        ++triple_sets;
        check({&pool[i], &pool[j], &pool[k]}, three, sum, 2);
      }
    }
  EXPECT_TRUE(ck.hard.empty())
      << ck.hard.size() << " hard failures, first: " << ck.hard.front();
  tensor_checker::report("projector families, pairs", counts[0], pair_sets, 0);
  tensor_checker::report("projector families, pairs, number kind", counts[1],
                         pair_sets, 0);
  tensor_checker::report("projector families, sums of three", counts[2],
                         triple_sets, 0);
  // number kind: a coordinate of 1.0-1 drops as a like term of a double 0
  // does, so (A-A)+1.0*dev(A) and (1.0*dev(A)-A)+A are 1.0*dev(A) and dev(A)
  // (#772 policy, double fold)
  tensor_checker::report("projector families, sums of three, number kind",
                         counts[3], triple_sets, 340);
}

TEST(OrderIndependence, ProductsOfThree) {
  checker ck;
  check_triples(ck, '*', false, atoms({"2 x y + *"}));
  // number kind: a double has no content, so (0.5*(x+y))*z and 0.5*((x+y)*z)
  // are two forms, one with exact numbers (#772 policy, double fold)
  ck.expect_within("scalar products of three", 0, 126);
}

TEST(OrderIndependence, ExactTokensKeepTheSign) {
  auto const zeros = std::string(200, '0');
  EXPECT_EQ(exact_token("-1e200"), "-1" + zeros);
  EXPECT_EQ(exact_token("-1e-200"), "-1/1" + zeros);
  EXPECT_EQ(exact_token("1e200"), "1" + zeros);
}

// Sums and products with a double out of the double range have no accurate
// value: every order and bracketing builds without a throw, and == ones hash
// alike. The sets whose forms depend on the order are counted by cause; the
// budgets only go down.
TEST(OrderIndependence, DoublesOutOfTheDoubleRange) {
  checker ck;
  auto const pool = atoms({"1e200", "1e-200", "1e300", "1e-300", "2", "-1",
                           "1/3", "0.5", "x", "tr"});
  std::size_t const out_of_range = 4;
  // Whether a fold of the numbers among the operands is inf or 0.
  auto const leaves_range = [](std::vector<atom const *> const &operands,
                               char op) {
    std::vector<double> numbers;
    for (auto const *a : operands)
      if (a->name != "(x)" && a->name != "(tr)")
        numbers.push_back(a->value);
    auto const fold = [op](double a, double b) {
      return op == '+' ? a + b : a * b;
    };
    auto const lost = [&](double a, double b) {
      double const r = fold(a, b);
      return !std::isfinite(r) || (op == '*' && r == 0);
    };
    auto const n = numbers.size();
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j)
          continue;
        if (lost(numbers[i], numbers[j]))
          return true;
        for (std::size_t k = 0; k < n; ++k)
          if (k != i && k != j &&
              lost(fold(numbers[i], numbers[j]), numbers[k]))
            return true;
      }
    return false;
  };
  struct budgets {
    char op;
    int range, identity, rounding;
  };
  for (auto const &budget : {budgets{'+', 0, 0, 2}, budgets{'*', 13, 0, 5}}) {
    int sets = 0, range = 0, identity = 0, rounding = 0;
    auto const spellings = orders_of_three(budget.op);
    for (std::size_t i = 0; i < out_of_range; ++i)
      for (std::size_t j = i; j < pool.size(); ++j)
        for (std::size_t k = j; k < pool.size(); ++k) {
          std::vector<atom const *> const operands{&pool[i], &pool[j],
                                                   &pool[k]};
          names const args{
              {"a", pool[i].expr}, {"b", pool[j].expr}, {"c", pool[k].expr}};
          std::vector<V> reps;
          for (auto const &spelling : spellings) {
            V e;
            ASSERT_NO_THROW(e = postfix(spelling, args)) << spelling;
            auto const rep = std::ranges::find(reps, e);
            if (rep == reps.end())
              reps.push_back(e);
            else
              EXPECT_EQ(hashes(*rep), hashes(e)) << spelling;
          }
          ++sets;
          if (reps.size() == 1)
            continue;
          auto const keeps_identity = [](V const &e) {
            std::ostringstream out;
            std::visit([&](auto const &x) { out << x; }, e);
            return sweep::keeps_a_double_identity(out.str());
          };
          if (std::ranges::any_of(reps, keeps_identity))
            ++identity;
          else if (leaves_range(operands, budget.op))
            ++range;
          else if (ck.one_with_exact_numbers(operands, spellings))
            ++rounding;
          else
            ADD_FAILURE() << "order-dependent without a cause: " << pool[i].name
                          << budget.op << pool[j].name << budget.op
                          << pool[k].name;
        }
    for (auto const &[cause, count, allowed] :
         {std::tuple{"out of range", range, budget.range},
          std::tuple{"double identity", identity, budget.identity},
          std::tuple{"rounding", rounding, budget.rounding}}) {
      EXPECT_LE(count, allowed)
          << budget.op << " " << cause << ", of " << sets << " sets";
      if (count < allowed)
        std::cout << "[ order    ] " << budget.op << " " << cause << ": "
                  << count << " of " << sets << " sets, budget " << allowed
                  << "\n";
    }
  }
}

TEST(OrderIndependence, TensorToScalarSumsOfThree) {
  checker ck;
  check_triples(ck, '+', true);
  ck.expect_within("tensor-to-scalar sums of three", 0, 2);
}

TEST(OrderIndependence, TensorToScalarProductsOfThree) {
  checker ck;
  check_triples(ck, '*', true, atoms({"2 x y + *", "2 tr det + *"}));
  // number kind: a double has no content (#772 policy, double fold)
  ck.expect_within("tensor-to-scalar products of three", 0, 369);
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
  ck.expect_within("negation spellings", 0, 0);
}

// The sign and the numbers of a product, wherever they enter: on either
// operand, inside a wrapped scalar or as a factor of -1.
TEST(OrderIndependence, SignAndCoefficientOfProducts) {
  checker ck;
  // A scaled sum as a factor: its number belongs to the product.
  auto const sums = atoms({"2 x y + *", "2 tr det + *"});
  check_spellings(
      ck,
      {"a b * neg", "a neg b *", "a b neg *", "a neg b neg * neg", "-1 a * b *",
       "a b * -1 *", "a b -1 * *"},
      [](double a, double b) { return -(a * b); }, true, sums);
  check_spellings(
      ck,
      {"2 a * b *", "a 2 * b *", "a b * 2 *", "a b 2 * *", "2 a b * *",
       "a neg b * -2 *"},
      [](double a, double b) { return 2 * a * b; }, true, sums);
  check_spellings(
      ck,
      {"-0.5 a * b *", "a b * -0.5 *", "a -0.5 b * *", "a b * 0.5 * neg",
       "a 0.5 * b neg *"},
      [](double a, double b) { return -0.5 * a * b; }, true, sums);
  // A double fold that lands on 1.0 keeps its kind, so no set depends on
  // the order, in kind either.
  // number kind: a double has no content (#772 policy, double fold)
  ck.expect_within("sign and coefficient of products", 0, 324);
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
  ck.expect_within("tensor negated sums", 0, 0);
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
  ck.expect_within("division spellings", 0);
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
  // the root of a double folds and rounds: pow(pow(2.0,1/2),2) is
  // 2.0000000000000004, b is 2.0 (#772 policy, double fold)
  ck.expect_within("powers", 23, 2);
}

// Every bracketing of a product of tensors, scalars and tensor-to-scalars
// with one zero among them gives one expression: the kept zero has one form
// and one tree for one print.
TEST(OrderIndependence, TensorProductsWithAZero) {
  using S = expression_holder<scalar_expression>;
  using G = expression_holder<tensor_to_scalar_expression>;
  using T = expression_holder<tensor_expression>;
  using V = std::variant<S, G, T>;
  using t2s = domain_traits<tensor_to_scalar_expression>;
  auto const times = [](V const &a, V const &b) {
    return std::visit(
        [](auto const &l, auto const &r) -> V {
          using L = std::decay_t<decltype(l)>;
          using R = std::decay_t<decltype(r)>;
          if constexpr (std::is_same_v<L, S> && std::is_same_v<R, G>)
            return t2s::from_scalar(l) * r;
          else if constexpr (std::is_same_v<L, G> && std::is_same_v<R, S>)
            return l * t2s::from_scalar(r);
          else
            return l * r;
        },
        a, b);
  };
  // every bracketing of ops[i..j), in order
  std::function<std::vector<V>(std::vector<V> const &, std::size_t,
                               std::size_t)>
      all = [&](auto const &ops, std::size_t i, std::size_t j) {
        if (j - i == 1)
          return std::vector<V>{ops[i]};
        std::vector<V> out;
        for (std::size_t k = i + 1; k < j; ++k)
          for (auto const &l : all(ops, i, k))
            for (auto const &r : all(ops, k, j))
              out.push_back(times(l, r));
        return out;
      };
  auto const x = make_expression<scalar>("x");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const c = [](auto v) { return make_scalar_constant(v); };
  std::map<std::string, V> const pool{
      {"0", c(0)},
      {"Z", make_expression<tensor_zero>(3, 2)},
      {"A", A},
      {"B", B},
      {"iA", inv(A)},
      {"iB", inv(B)},
      {"x", x},
      {"lx", log(x)},
      {"trA", trace(A)},
      {"ltr", log(trace(A))},
      {"ptr", pow(trace(B), c(rational_t{1, 3}))},
      {"nr", pow(c(-2), c(rational_t{1, 3}))},
      {"S", sqrt(B) - A},
      {"nS", A - sqrt(B)},
      {"m1", c(-1)},
      {"Z4", make_expression<tensor_zero>(3, 4)},
      {"iC", inv(make_expression<tensor>("C", 3, 4))}};
  std::vector<std::vector<std::string>> const lists{
      {"B", "0", "iA"},
      {"iA", "0", "B"},
      {"B", "Z", "iA"},
      {"iA", "Z", "iB"},
      {"lx", "0", "iA"},
      {"lx", "Z", "iA"},
      {"iA", "lx", "Z"},
      {"ltr", "0", "iA"},
      {"iA", "Z", "ltr"},
      {"0", "B", "ltr"},
      {"lx", "Z", "ptr"},
      {"ptr", "lx", "Z"},
      {"0", "S", "iA"},
      {"nS", "0", "iA"},
      {"B", "0", "iA", "A"},
      {"B", "iA", "Z", "iB"},
      {"lx", "B", "0", "iA"},
      {"ltr", "B", "0", "iA"},
      {"lx", "0", "ltr", "iA"},
      {"B", "0", "A", "nr"},
      {"x", "B", "0", "iA"},
      {"trA", "0", "B", "iA"},
      {"iA", "0", "iA", "B"},
      {"Z", "iA", "ptr", "lx"},
      {"B", "0", "iA", "lx", "ltr"},
      {"ltr", "B", "Z", "iA", "lx"},
      {"x", "Z4", "iA"},
      {"Z4", "m1", "iA"},
      {"Z4", "B", "iA"},
      {"Z4", "iA", "B"},
      {"Z4", "iA", "iB"},
      {"lx", "Z4", "iA", "ltr"},
      {"Z4", "x", "iA", "m1"},
      {"iC", "Z", "B"},
      {"iC", "B", "Z"},
      {"iC", "Z", "iB"},
      {"iC", "Z", "x", "B"}};
  for (auto const &names : lists) {
    std::vector<V> ops;
    std::string label;
    for (auto const &n : names) {
      ops.push_back(pool.at(n));
      label += n + " ";
    }
    auto const forms = all(ops, 0, ops.size());
    for (auto const &f : forms)
      EXPECT_TRUE(f == forms.front())
          << label << ": " << std::visit([](auto e) { return to_string(e); }, f)
          << " against "
          << std::visit([](auto e) { return to_string(e); }, forms.front());
  }
  // an outer product that holds the zero tensor takes a factor of either
  // operand as a product does: one form wherever the factor stands
  auto const Z = make_expression<tensor_zero>(3, 2);
  auto const iA = inv(A);
  for (auto const &name : {"x", "m1", "nr", "lx", "ltr"}) {
    auto const f = pool.at(name);
    auto const scale = [&f, &times](T const &t) {
      return std::get<T>(times(f, t));
    };
    auto const outer = scale(otimes(Z, iA));
    for (auto e : {otimes(scale(Z), iA), otimes(Z, scale(iA)),
                   std::get<T>(times(otimes(Z, iA), f))})
      EXPECT_EQ(e, outer) << name << ": " << to_string(e);
  }
  // an inner or outer product with a zero drops a rank-2 factor of the other
  // operand that may be dropped, as A*B does
  auto const Z4 = std::get<T>(pool.at("Z4"));
  std::vector<std::pair<T, T>> const pairs{
      {inner_product(Z4, sequence{4}, B * iA, sequence{1}), Z4 * (B * iA)},
      {inner_product(Z4, sequence{4}, iA, sequence{1}), Z4 * iA},
      {inner_product(Z4, sequence{3, 4}, iA * B, sequence{1, 2}),
       inner_product(Z4, sequence{3, 4}, iA, sequence{1, 2})},
      {inner_product(B * iA, sequence{1, 2}, Z4, sequence{1, 2}),
       inner_product(iA, sequence{1, 2}, Z4, sequence{1, 2})},
      {otimes(Z, iA * B), otimes(Z, iA) * B},
      {otimes(Z, B * iA), otimes(Z, iA)},
      {otimes(B * iA, Z), otimes(iA, Z)},
      {otimesu(Z, B * iA), otimesu(Z, iA)},
      {otimesl(B * iA, Z), otimesl(iA, Z)},
      {otimes(Z4 * iA, B * iA), otimes(Z4 * iA, iA)}};
  for (auto [a, b] : pairs)
    EXPECT_EQ(a, b) << to_string(a) << " against " << to_string(b);
}

} // namespace numsim::cas

#endif // ORDERINDEPENDENCETEST_H
