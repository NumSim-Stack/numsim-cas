#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/functions.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas {

namespace detail {
// One more coefficient c of a sum whose content so far is g (0 at first):
// g becomes the largest number of which g and c are integer multiples.
inline void join_content(scalar_number &g, scalar_number const &c) {
  auto const *a = std::get_if<std::int64_t>(&g.raw());
  auto const *b = std::get_if<std::int64_t>(&c.raw());
  if (a && b && *b != std::numeric_limits<std::int64_t>::min())
    g = scalar_number{std::gcd(*a, *b)};
  else
    g = *exact_gcd(g, c);
}

// The spellings of a linear family of terms (see fn_sum). A spelling is a set
// of members with independent rows: member members[j] takes the coefficient
// coefficients[j]·v of a vector v of coordinates, and the set spells v iff
// conditions[k]·v is zero for every k below Basis - size.
template <std::size_t Basis> struct family_spelling {
  using combination = std::array<int, Basis>;
  std::array<std::size_t, Basis> members{};
  std::size_t size{};
  std::array<combination, Basis> coefficients{};
  std::array<combination, Basis> conditions{};
};

// Every spelling of a family, fewest members first, then by the last member
// in the order they are listed, then the one before it: a set of earlier
// members goes first. A coordinate whose bit is not in `live` is zero on the
// key, so it is left out of every row.
template <std::size_t Basis, std::size_t Members> struct family_spellings {
  std::array<family_spelling<Basis>, (std::size_t{1} << Members)> entries{};
  std::size_t size{};
};

template <std::size_t Basis, std::size_t Members>
constexpr family_spellings<Basis, Members>
spell_family(std::array<std::array<int, Basis>, Members> const &rows,
             unsigned live) {
  family_spellings<Basis, Members> out;
  // the sets of k members as bit masks: ascending masks are in the order
  // of their last member
  for (std::size_t k = 1; k <= std::min(Basis, Members); ++k)
    for (unsigned set = 1; set < (1u << Members); ++set) {
      if (static_cast<std::size_t>(std::popcount(set)) != k)
        continue;
      family_spelling<Basis> e{};
      for (std::size_t m = 0; m < Members; ++m)
        if ((set >> m) & 1u)
          e.members[e.size++] = m;
      // integer Gauss-Jordan on the rows of the set; t records the row
      // operations, so t[i]·v is row i of the eliminated system for v
      std::array<std::array<std::int64_t, Basis>, Basis> a{}, t{};
      for (std::size_t i = 0; i < Basis; ++i) {
        t[i][i] = 1;
        for (std::size_t j = 0; j < k; ++j)
          a[i][j] = (live >> i) & 1u ? rows[e.members[j]][i] : 0;
      }
      bool independent = true;
      for (std::size_t j = 0; j < k && independent; ++j) {
        std::size_t p = j;
        while (p < Basis && a[p][j] == 0)
          ++p;
        independent = p < Basis;
        if (!independent)
          break;
        std::swap(a[p], a[j]);
        std::swap(t[p], t[j]);
        for (std::size_t i = 0; i < Basis; ++i) {
          auto const f = a[i][j], d = a[j][j];
          if (i == j || f == 0)
            continue;
          for (std::size_t c = 0; c < Basis; ++c) {
            a[i][c] = d * a[i][c] - f * a[j][c];
            t[i][c] = d * t[i][c] - f * t[j][c];
          }
        }
      }
      if (!independent)
        continue;
      for (std::size_t j = 0; j < k; ++j)
        for (std::size_t c = 0; c < Basis; ++c) {
          if (t[j][c] % a[j][j] != 0)
            throw "a family coefficient is no integer combination";
          e.coefficients[j][c] = static_cast<int>(t[j][c] / a[j][j]);
        }
      for (std::size_t i = k; i < Basis; ++i) {
        std::int64_t g = 0;
        for (auto const w : t[i])
          g = std::gcd(g, w);
        for (std::size_t c = 0; c < Basis; ++c)
          e.conditions[i - k][c] = static_cast<int>(t[i][c] / g);
      }
      out.entries[out.size++] = e;
    }
  return out;
}

// The spellings of the family of Rule for each set of live coordinates.
template <typename Rule>
inline constexpr auto family_spelling_table = [] {
  constexpr auto basis = Rule::rows[0].size();
  constexpr auto members = Rule::rows.size();
  std::array<family_spellings<basis, members>, (std::size_t{1} << basis)> t{};
  for (unsigned live = 0; live < t.size(); ++live)
    t[live] = spell_family(Rule::rows, live);
  return t;
}();

// The member whose row is coordinate i of the basis.
template <typename Rule> consteval std::size_t basis_member(std::size_t i) {
  for (std::size_t j = 0; j < Rule::rows.size(); ++j) {
    bool unit = true;
    for (std::size_t c = 0; c < Rule::rows[j].size(); ++c)
      unit = unit && Rule::rows[j][c] == (c == i ? 1 : 0);
    if (unit)
      return j;
  }
  throw "a family lists each vector of its basis as a member";
}

template <typename Rule>
inline constexpr auto basis_members =
    []<std::size_t... I>(std::index_sequence<I...>) {
      return std::array{basis_member<Rule>(I)...};
    }(std::make_index_sequence<Rule::rows[0].size()>{});

} // namespace detail

// What the normal form of a sum asks of a domain. The primary serves a domain
// whose scaled term is its n-ary product with a number as the coefficient; a
// domain with another scaled term or a finish step specializes it.
template <typename Traits> struct normal_form_traits {
  using holder_t = typename Traits::expr_holder_t;
  using coeff_t = scalar_number;

  // A term as coeff * core.
  struct split_term {
    coeff_t coeff;
    holder_t core;
  };

  // c*T is (c, T), -(u) is (-c_u, T_u), T is (1, T). A product whose
  // coefficient is not a number is a core as a whole.
  static split_term split(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if (auto const inner = detail::negated_core<Traits>(term)) {
      auto s = split(*inner);
      s.coeff = -s.coeff;
      return s;
    }
    if (is_same<mul_type>(term)) {
      auto const &mul = term.template get<mul_type>();
      if (auto const c = mul.coeff().is_valid()
                             ? Traits::try_numeric(mul.coeff())
                             : std::nullopt) {
        holder_t core;
        if (mul.size() == 1) {
          core = mul.symbol_map().begin()->second;
        } else {
          core = make_expression<mul_type>(mul);
          core.template get<mul_type>().set_coeff({});
        }
        return {*c, std::move(core)};
      }
    }
    return {scalar_number{1}, term};
  }

  // Joins the like term y into x: their coefficients add as numbers do, inf
  // and NaN included.
  static void join(split_term &x, split_term const &y) {
    x.coeff = x.coeff + y.coeff;
  }

  static bool is_zero(coeff_t const &c) { return c == scalar_number{0}; }

  // Whether the coefficient of a joined term is zero: the term is dropped,
  // as the core holds no number of its own.
  static bool is_zero(split_term const &s) { return is_zero(s.coeff); }

  // A sum without terms, of the shape of `like`.
  static holder_t empty_sum(holder_t const &) {
    return make_expression<typename Traits::add_type>();
  }

  static bool is_negative(coeff_t const &c) {
    return numeric_less(c, scalar_number{0});
  }

  // coeff * core, the only builder of a scaled term: the sign is outside,
  // a magnitude of exact 1 is no coefficient, and a NaN takes the core with
  // it.
  static holder_t scale(coeff_t const &coeff, holder_t const &core) {
    if (detail::is_nan(coeff))
      return Traits::make_constant(coeff);
    bool const negative = is_negative(coeff);
    auto const magnitude = negative ? -coeff : coeff;
    auto body = is_one(magnitude)
                    ? core
                    : with_coefficient(Traits::make_constant(magnitude), core);
    return negative ? -body : body;
  }

  // The term a split one stands for.
  static holder_t scale(split_term const &s) { return scale(s.coeff, s.core); }

  // The numeric content of a sum: the largest number of which every
  // coefficient, the number of the sum included, is an integer multiple.
  // Nothing if it is 1 or the sum is not plain. It builds no node.
  static std::optional<coeff_t>
  content_number(typename Traits::add_type const &sum, bool whole = false) {
    coeff_t g{0};
    auto const take = [&g](std::optional<coeff_t> const &c) {
      if (c)
        detail::join_content(g, *c);
      return c.has_value();
    };
    if (sum.coeff().is_valid() && !take(plain_number(sum.coeff())))
      return std::nullopt;
    for (auto const &term : sum.symbol_map() | std::views::values) {
      // At a content of 1 only a fraction can lower it: the terms are then
      // only scanned for one, and the sum is read as a whole if one is there.
      if (!whole && is_one(g)) {
        if (!integer_coefficient(term))
          return content_number(sum, true);
      } else if (!take(plain_coefficient(term))) {
        return std::nullopt;
      }
    }
    if (is_one(g) || is_zero(g))
      return std::nullopt;
    return g;
  }

  // Whether the coefficient of a term is a 64-bit integer, or 1.
  static bool integer_coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(term))
      return integer_coefficient(term.template get<negative_type>().expr());
    if (wrapped(term))
      return false;
    if (!is_same<mul_type>(term) ||
        !term.template get<mul_type>().coeff().is_valid())
      return true;
    auto const c = Traits::try_numeric(term.template get<mul_type>().coeff());
    return c && std::holds_alternative<std::int64_t>(c->raw());
  }

  // Whether every coefficient of the sum is an exact number other than 0 on
  // a core that takes one: no scaled sum, no number or
  // wrapped scalar, and no product that keeps a coefficient or a number as a
  // factor.
  static bool plain(typename Traits::add_type const &sum) {
    return (!sum.coeff().is_valid() || plain_number(sum.coeff())) &&
           std::ranges::all_of(sum.symbol_map() | std::views::values,
                               [](holder_t const &t) {
                                 return plain_coefficient(t).has_value();
                               });
  }

  // The number e is, if it is exact and not 0.
  static std::optional<coeff_t> plain_number(holder_t const &e) {
    auto c = Traits::try_numeric(e);
    if (c && (!is_exact(*c) || is_zero(*c)))
      c.reset();
    return c;
  }

  // The coefficient of a term of a plain sum, read without building its
  // core; nothing for a term that makes the sum not plain.
  static std::optional<coeff_t> plain_coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if constexpr (requires { typename Traits::inner_traits; })
      if (wrapped(term))
        return wrapped_coefficient(
            term.template get<typename Traits::constant_type>().expr());
    auto const single = [](holder_t const &f) {
      return !is_same<typename Traits::add_type>(f) &&
             !is_same<typename Traits::constant_type>(f) &&
             !Traits::try_numeric(f);
    };
    if (!is_same<mul_type>(term)) {
      // a negated node only: another negated form is a wrapped scalar
      if (is_same<typename Traits::negative_type>(term)) {
        auto c = plain_coefficient(
            term.template get<typename Traits::negative_type>().expr());
        if (c)
          c = -*c;
        return c;
      }
      return single(term) ? std::optional{coeff_t{1}} : std::nullopt;
    }
    auto const &mul = term.template get<mul_type>();
    auto const factors = mul.symbol_map() | std::views::values;
    if (std::ranges::any_of(factors, [](holder_t const &f) {
          return Traits::try_numeric(f).has_value();
        }))
      return std::nullopt;
    if (!mul.coeff().is_valid())
      return coeff_t{1};
    if (mul.size() == 1 && !single(*factors.begin()))
      return std::nullopt;
    return plain_number(mul.coeff());
  }

  // Whether t is a wrapped scalar that is no number.
  static bool wrapped(holder_t const &t) {
    if constexpr (requires { typename Traits::inner_traits; })
      return is_same<typename Traits::constant_type>(t) &&
             !Traits::try_numeric(t);
    else
      return false;
  }

  // The coefficient of a wrapped scalar s as a term.
  template <typename Inner>
  static std::optional<coeff_t> wrapped_coefficient(Inner const &s) {
    return normal_form_traits<
        typename Traits::inner_traits>::scaling_coefficient(s);
  }

  // The number a scalar e gives the term it scales, as a wrapped scalar or a
  // tensor coefficient: its coefficient as a term, the content of a plain sum.
  static std::optional<coeff_t> scaling_coefficient(holder_t const &e) {
    using add_type = typename Traits::add_type;
    if (!is_same<add_type>(e))
      return plain_coefficient(e);
    auto const &sum = e.template get<add_type>();
    if (!plain(sum))
      return std::nullopt;
    return content_number(sum).value_or(coeff_t{1});
  }

  // A sum as g*S for its content g: S holds each term with its coefficient
  // divided by g.
  static std::optional<std::pair<coeff_t, holder_t>>
  content(typename Traits::add_type const &sum) {
    auto const g = content_number(sum);
    if (!g)
      return std::nullopt;
    return std::pair{*g, rescaled(sum, scalar_number{1} / *g)};
  }

  // The plain sum with each coefficient times the exact number k other than
  // 0. The cores stay distinct, so it is filled without a search, and
  // without an operator of the domain.
  static holder_t rescaled(typename Traits::add_type const &sum,
                           coeff_t const &k) {
    auto scaled{detail::make_empty_like(sum)};
    auto &tree{scaled.template get<typename Traits::add_type>()};
    if (sum.coeff().is_valid())
      tree.set_coeff(
          Traits::make_constant(*Traits::try_numeric(sum.coeff()) * k));
    for (auto const &term : sum.symbol_map() | std::views::values) {
      // a number goes into a wrapped scalar: w(k*s)
      if constexpr (requires { typename Traits::inner_traits; })
        if (wrapped(term)) {
          tree.push_back(Traits::from_scalar(Traits::inner_product(
              Traits::inner_traits::make_constant(k),
              term.template get<typename Traits::constant_type>().expr())));
          continue;
        }
      auto const s = split(term);
      auto const q = s.coeff * k;
      auto const magnitude = is_negative(q) ? -q : q;
      auto body =
          is_one(magnitude)
              ? s.core
              : bare_with_coefficient(Traits::make_constant(magnitude), s.core);
      tree.push_back(is_negative(q) ? -body : body);
    }
    tree.invalidate_hash();
    return scaled;
  }

  // The product core with coeff as its coefficient. A core that has a
  // coefficient of its own keeps it: coeff is then one more factor.
  static holder_t with_coefficient(holder_t coeff, holder_t const &core) {
    if (has_coefficient(core))
      return coeff * core;
    return bare_with_coefficient(std::move(coeff), core);
  }

  static bool has_coefficient(holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    return is_same<mul_type>(core) &&
           core.template get<mul_type>().coeff().is_valid();
  }

  // with_coefficient for a core without a coefficient, built without an
  // operator of the domain.
  static holder_t bare_with_coefficient(holder_t coeff, holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    holder_t body;
    if (is_same<mul_type>(core)) {
      body = make_expression<mul_type>(core.template get<mul_type>());
    } else {
      body = make_expression<mul_type>();
      body.template get<mul_type>().push_back(core);
    }
    body.template get<mul_type>().set_coeff(std::move(coeff));
    return body;
  }

  // Runs on the sum node after its terms are in normal form.
  static void finish(typename Traits::add_type &) {}
};

namespace detail {

// A sum in normal form: operands are collected into one add node, like terms
// joined as they come; rebuild() applies the sum rules, joins the numbers and
// returns a number, a single term or the node.
template <typename Traits> class sum_form {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using add_type = typename Traits::add_type;

  // A sum first is the node collected into: itself if no other handle holds
  // it, else a copy.
  explicit sum_form(expr_holder_t first) {
    if (is_same<add_type>(first)) {
      m_sum = editable_node<add_type>(std::move(first));
      // a coefficient that is not a number is a term like any other
      if (auto coeff = node().coeff();
          coeff.is_valid() && !Traits::try_numeric(coeff)) {
        node().set_coeff({});
        absorb(coeff);
      }
    } else {
      m_sum = form::empty_sum(first);
      absorb(first);
    }
  }

  void absorb(expr_holder_t const &e) {
    if (detail::is_nan_form<Traits>(e)) {
      m_nan = e;
      return;
    }
    if (set_aside(e))
      return;
    if (is_number(e)) {
      if constexpr (has_numbers)
        m_numbers.push_back(e);
    } else if (is_same<add_type>(e)) {
      absorb_sum(e.template get<add_type>(), false);
    } else {
      insert(e);
    }
  }

  // Absorbs -e; a sum flips term by term.
  void absorb_negated(expr_holder_t const &e) {
    if (is_number(e)) {
      if constexpr (has_numbers)
        m_numbers.push_back(Traits::make_constant(-*Traits::try_numeric(e)));
    } else if (is_same<add_type>(e)) {
      absorb_sum(e.template get<add_type>(), true);
    } else {
      absorb(-e);
    }
  }

  // Zero, a number, a single term or the sum.
  [[nodiscard]] expr_holder_t rebuild() {
    // a NaN takes the whole sum with it: nan+x is nan
    if (m_nan.is_valid())
      return std::move(m_nan);
    join_by_key();
    if (auto whole = join_set_aside())
      return std::move(*whole);
    join_numbers();
    if (auto const c = node().coeff();
        c.is_valid() && detail::is_nan_form<Traits>(c))
      return c;
    form::finish(node());
    return finalize_add<Traits>(std::move(m_sum));
  }

private:
  using form = normal_form_traits<Traits>;
  using sum_rules = typename function_rules<fn_sum>::type;

  // A domain without a constant node has no numbers.
  static constexpr bool has_numbers =
      !std::is_void_v<typename Traits::constant_type>;

  // The ways a sum rule finds its terms; see fn_sum.
  template <typename Entry>
  static constexpr bool pairs_by_key =
      requires(expr_holder_t const &t) { rule_of<Entry, Traits>::partners(t); };
  template <typename Entry>
  static constexpr bool joins_family =
      requires(expr_holder_t const &t) { rule_of<Entry, Traits>::member(t); };
  template <typename Entry>
  static constexpr bool sets_aside = requires(expr_holder_t const &t) {
    rule_of<Entry, Traits>::set_aside(t);
  };
  static_assert(
      []<typename... Entries>(rule_list<Entries...>) {
        return ((!rule_applies<Entries, Traits> || pairs_by_key<Entries> ||
                 joins_family<Entries> || sets_aside<Entries>) &&
                ...);
      }(sum_rules{}),
      "a sum rule names partners, member or set_aside");
  // What the rules set aside give is absorbed after the pairs by key are
  // found, so a domain has rules of one of the two ways only.
  static_assert(
      []<typename... Entries>(rule_list<Entries...>) {
        return !((rule_applies<Entries, Traits> &&
                  (pairs_by_key<Entries> || joins_family<Entries>)) ||
                 ...) ||
               !((rule_applies<Entries, Traits> && sets_aside<Entries>) || ...);
      }(sum_rules{}),
      "a domain with both kinds of sum rule must pair again after the join");

  add_type &node() { return m_sum.template get<add_type>(); }

  // Whether e is no term of the sum: a number, or the zero of a domain
  // without numbers.
  static bool is_number(expr_holder_t const &e) {
    if constexpr (has_numbers)
      return Traits::try_numeric(e).has_value();
    else
      return is_same<typename Traits::zero_type>(e);
  }

  // The numbers absorbed, joined into the sum.
  void join_numbers() {
    if constexpr (has_numbers) {
      auto &add = node();
      if (lone_number(add)) {
        add.set_coeff(std::move(m_numbers.front()));
      } else {
        for (auto const &n : m_numbers)
          number_policy<Traits>::join_sum(add, *Traits::try_numeric(n));
      }
      m_numbers.clear();
    }
  }

  void absorb_sum(add_type const &sum, bool negated) {
    auto const take = [&](expr_holder_t const &e) {
      negated ? absorb_negated(e) : absorb(e);
    };
    if (sum.coeff().is_valid())
      take(sum.coeff());
    for (auto const &term : sum.symbol_map() | std::views::values)
      take(term);
  }

  // Whether the one number absorbed is the coefficient as it came: a sum
  // without a number takes one that is not zero.
  bool lone_number(add_type const &add) const {
    return m_numbers.size() == 1 && !add.coeff().is_valid() &&
           *Traits::try_numeric(m_numbers.front()) != scalar_number{0};
  }

  // Stores a term that is no number, no sum and not set aside, joined with a
  // like term the sum already has. A joined term is absorbed again: it has
  // another key than the two it came from.
  void insert(expr_holder_t const &entry) {
    auto &add = node();
    std::optional<expr_holder_t> joined;
    auto const joins = [&](expr_holder_t const &stored) {
      joined = join(stored, entry);
      return joined.has_value();
    };
    auto pos = add.find_like(entry, joins);
    // a negation and its like terms have another key: 2*x for -(3*x); a
    // term that is its own negation, as nan*x, is looked up as one too
    if (pos == add.symbol_map().end()) {
      pos = add.find_like(
          detail::has_no_sign<Traits>(entry)
              ? make_expression<typename Traits::negative_type>(entry)
              : -entry,
          joins);
    }
    if (pos == add.symbol_map().end()) {
      note_rule_term(entry);
      add.push_back(entry);
      return;
    }
    add.erase_term(pos);
    if (joined->is_valid())
      absorb(*joined);
  }

  // The like terms a and b as one term, an invalid holder if they cancel,
  // nothing if they are not like terms.
  static std::optional<expr_holder_t> join(expr_holder_t const &a,
                                           expr_holder_t const &b) {
    auto x = form::split(a);
    auto const y = form::split(b);
    if (x.core != y.core)
      return std::nullopt;
    form::join(x, y);
    return form::is_zero(x) ? expr_holder_t{} : form::scale(x);
  }

  // A stored term that a rule with partners takes is noted, so a sum that
  // takes no such term is not searched in rebuild.
  void note_rule_term(expr_holder_t const &term) {
    auto const taken = [&]<typename... Entries>(rule_list<Entries...>) {
      return (takes<Entries>(term) || ...);
    }(sum_rules{});
    if (taken)
      m_rule_terms.push_back(term);
  }

  // A term that may be the by-key member of a family is noted only in a sum
  // that may hold another member.
  template <typename Entry> bool takes(expr_holder_t const &term) {
    if constexpr (pairs_by_key<Entry>) {
      return static_cast<bool>(rule_of<Entry, Traits>::classify(term));
    } else if constexpr (joins_family<Entry>) {
      using rule = rule_of<Entry, Traits>;
      return family_key(rule{}, term).has_value();
    } else {
      return false;
    }
  }

  // The member a term is of a family of rule, and its key.
  template <typename Rule>
  std::optional<std::pair<std::size_t, expr_holder_t>>
  family_key(Rule, expr_holder_t const &term) {
    if (auto m = Rule::member(term))
      return m;
    if (!node().template may_hold<typename Rule::marker>())
      return std::nullopt;
    if (auto k = Rule::key_of(term))
      return std::pair{Rule::by_key, std::move(*k)};
    return std::nullopt;
  }

  using split_t = typename form::split_term;
  static constexpr bool has_family =
      []<typename... Entries>(rule_list<Entries...>) {
        return (joins_family<Entries> || ...);
      }(sum_rules{});
  // The keys of the families joined; a domain without a family keeps none.
  using key_set =
      std::conditional_t<has_family, std::unordered_set<expr_holder_t>,
                         std::monostate>;

  // Each noted term the sum still holds is joined with the first partner of
  // its rule the sum holds too, or with its family. What a pair gives is a
  // term like any other.
  void join_by_key() {
    while (!m_rule_terms.empty()) {
      key_set keys;
      for (auto const &term : std::exchange(m_rule_terms, {}))
        [&]<typename... Entries>(rule_list<Entries...>) {
          [[maybe_unused]] bool const joined =
              ((pair_by_key<Entries>(term) ||
                join_family<Entries>(term, keys)) ||
               ...);
        }(sum_rules{});
    }
  }

  template <typename Entry> bool pair_by_key(expr_holder_t const &term) {
    if constexpr (pairs_by_key<Entry>) {
      using rule = rule_of<Entry, Traits>;
      auto &add = node();
      if (!add.symbol_map().contains(term) || !rule::classify(term))
        return false;
      for (auto const &partner : rule::partners(term)) {
        auto const it = add.symbol_map().find(partner);
        if (it == add.symbol_map().end())
          continue;
        auto const sum = apply_rule<rule, Traits>(term, it->second);
        if (!sum)
          continue;
        add.erase_term(it);
        add.erase_term(term);
        absorb(*sum);
        return true;
      }
    }
    return false;
  }

  // The terms of the family of a noted term on its key, once per key: the
  // coordinates of the members the sum holds add up to one vector, spelled
  // by the first set of family_spellings whose members are read back. The
  // result depends on the vector only, so every grouping gives one form.
  template <typename Entry>
  bool join_family(expr_holder_t const &term, key_set &keys) {
    if constexpr (joins_family<Entry>) {
      using rule = rule_of<Entry, Traits>;
      constexpr auto basis = rule::rows[0].size();
      constexpr auto members = rule::rows.size();
      auto const noted = family_key(rule{}, term);
      if (!noted)
        return false;
      auto &add = node();
      auto const &key = noted->second;
      if (!add.symbol_map().contains(term) || keys.contains(key))
        return true;
      std::array<expr_holder_t, members> held;
      held[noted->first] = term;
      // a member whose core is not read back is not spelled either
      unsigned readable = 1u << noted->first;
      std::size_t count = 1;
      for (std::size_t j = 0; j < members; ++j) {
        if (j == noted->first)
          continue;
        auto const core = rule::core(j, key);
        if (!core.is_valid())
          continue;
        readable |= 1u << j;
        held[j] = find_term(core);
        count += held[j].is_valid();
      }
      // a key of one term is not looked up again: another noted term on it
      // would find this one
      if (count < 2)
        return true;
      keys.insert(key);
      // a coordinate the key has no part in is left out
      unsigned live = 0;
      for (std::size_t i = 0; i < basis; ++i)
        if (!is_zero_term(rule::make(basis_members<rule>[i], key)))
          live |= 1u << i;
      auto const &table = family_spelling_table<rule>[live];
      std::array<std::optional<split_t>, members> parts;
      std::array<std::optional<split_t>, basis> v;
      unsigned finite = 0, absorbing = 0;
      for (std::size_t j = 0; j < members; ++j) {
        if (!held[j].is_valid())
          continue;
        parts[j] = form::split(held[j]);
        if (!form::is_finite(*parts[j])) {
          absorbing |= 1u << j;
          continue;
        }
        finite |= 1u << j;
        for (std::size_t i = 0; i < basis; ++i)
          if ((live >> i) & 1u)
            add_to(v[i], *parts[j], rule::rows[j][i]);
      }
      // a coordinate that overflows keeps the group as it came
      if (!finite || !all_finite(v))
        return true;
      // a member whose coefficient holds an inf or NaN takes the part of v
      // along its row, as it takes a like term: the independent ones are in
      // every spelling, so a like term taken in another grouping gives one
      // form
      unsigned taking = 0;
      for (std::size_t j = 0; j < members; ++j)
        if ((absorbing >> j) & 1u && has_set(table, taking | 1u << j))
          taking |= 1u << j;
      auto spelled = spell(table, readable, taking, v);
      unsigned spelled_set = 0, taken = 0;
      if (!spelled)
        return true;
      for (auto const &[m, c] : *spelled) {
        if (!form::is_finite(c))
          return true;
        ((taking >> m) & 1u ? taken : spelled_set) |= 1u << m;
      }
      // the same members keep their coefficients as they came
      if (!taken && spelled_set == finite)
        return true;
      for (std::size_t j = 0; j < members; ++j)
        if (((finite | taken) >> j) & 1u)
          add.erase_term(held[j]);
      for (auto &[m, c] : *spelled) {
        if ((taken >> m) & 1u) {
          form::join(*parts[m], c);
          absorb(form::scale(*parts[m]));
          continue;
        }
        c.core = rule::make(m, key);
        if (!is_zero_term(c.core))
          absorb(form::scale(c));
      }
      // what the family gave is spelled already
      std::erase_if(m_rule_terms, [&](expr_holder_t const &t) {
        auto const m = family_key(rule{}, t);
        return m && m->second == key;
      });
      return true;
    } else {
      return false;
    }
  }

  template <typename Spelling> static unsigned members_of(Spelling const &s) {
    unsigned set = 0;
    for (std::size_t j = 0; j < s.size; ++j)
      set |= 1u << s.members[j];
    return set;
  }

  // Whether the members of `set` are independent.
  template <typename Table>
  static bool has_set(Table const &table, unsigned set) {
    return std::ranges::any_of(
        std::span{table.entries}.first(table.size),
        [set](auto const &s) { return members_of(s) == set; });
  }

  // x + w*s for an integer w; an empty x is zero.
  static void add_to(std::optional<split_t> &x, split_t const &s, int w) {
    if (w == 0)
      return;
    auto const signed_s = w < 0 ? form::negated(s) : s;
    for (int n = w < 0 ? -w : w; n > 0; --n) {
      if (x)
        form::join(*x, signed_s);
      else
        x = signed_s;
    }
  }

  // w·v for integer weights w.
  template <typename Combination, typename Vector>
  static std::optional<split_t> combine(Combination const &w, Vector const &v) {
    std::optional<split_t> x;
    for (std::size_t i = 0; i < w.size(); ++i)
      if (v[i])
        add_to(x, *v[i], w[i]);
    return x;
  }

  static bool is_zero(std::optional<split_t> const &x) {
    return !x || form::is_zero(*x);
  }

  template <typename Vector> static bool all_finite(Vector const &v) {
    return std::ranges::all_of(v, [](std::optional<split_t> const &x) {
      return !x || form::is_finite(*x);
    });
  }

  // The members and coefficients of the first spelling of v in `table`
  // that holds the members `taking` and else only members in `readable`.
  // A number meets the kind of a zero its coefficient is spelled across.
  template <typename Table, typename Vector>
  static std::optional<std::vector<std::pair<std::size_t, split_t>>>
  spell(Table const &table, unsigned readable, unsigned taking,
        Vector const &v) {
    using combination =
        typename decltype(table.entries)::value_type::combination;
    std::vector<std::pair<combination, std::optional<split_t>>> known;
    auto const value = [&](combination const &w) {
      for (auto const &[c, x] : known)
        if (c == w)
          return x;
      return known.emplace_back(w, combine(w, v)).second;
    };
    auto const meet = [](combination const &a, combination const &b) {
      for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != 0 && b[i] != 0)
          return true;
      return false;
    };
    for (std::size_t e = 0; e < table.size; ++e) {
      auto const &s = table.entries[e];
      auto const conditions = std::span{s.conditions}.first(v.size() - s.size);
      if ((members_of(s) & taking) != taking ||
          (members_of(s) & ~readable) != 0 ||
          !std::ranges::all_of(conditions, [&](combination const &c) {
            return is_zero(value(c));
          }))
        continue;
      std::vector<std::pair<std::size_t, split_t>> terms;
      for (std::size_t j = 0; j < s.size; ++j) {
        auto c = value(s.coefficients[j]);
        if (is_zero(c))
          continue;
        for (auto const &condition : conditions)
          if (auto const zero = value(condition);
              zero && meet(condition, s.coefficients[j]))
            form::spread_kind(*c, *zero);
        terms.emplace_back(s.members[j], *c);
      }
      return terms;
    }
    return std::nullopt;
  }

  // The term of the sum whose core is `core`, with any coefficient and
  // sign; an invalid holder if there is none. The negation is looked up as a
  // node, the operator distributes over a core that is a sum, and only in a
  // sum that may hold one.
  expr_holder_t find_term(expr_holder_t const &core) {
    auto &add = node();
    auto const like = [&core](expr_holder_t const &stored) {
      return form::split(stored).core == core;
    };
    using negative_type = typename Traits::negative_type;
    auto pos = add.find_like(core, like);
    if (pos == add.symbol_map().end() && add.template may_hold<negative_type>())
      pos = add.find_like(make_expression<negative_type>(core), like);
    return pos == add.symbol_map().end() ? expr_holder_t{} : pos->second;
  }

  // Whether e is the zero of the domain.
  static bool is_zero_term(expr_holder_t const &e) {
    if constexpr (has_numbers) {
      auto const v = Traits::try_numeric(e);
      return v && *v == scalar_number{0};
    } else {
      return is_same<typename Traits::zero_type>(e);
    }
  }

  // Keeps the term a rule sets aside for e out of the sum; false if no rule
  // does. A term set aside that the rule does not take is absorbed.
  bool set_aside(expr_holder_t const &e) {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      return (set_aside<Entries>(e) || ...);
    }(sum_rules{});
  }

  template <typename Entry> bool set_aside(expr_holder_t const &e) {
    if constexpr (sets_aside<Entry>) {
      using rule = rule_of<Entry, Traits>;
      auto term = rule::set_aside(e);
      if (!term)
        return false;
      if (rule::classify(*term))
        m_set_aside.push_back(std::move(*term));
      else
        absorb(*term);
      return true;
    } else {
      return false;
    }
  }

  // The terms set aside go back to the sum, joined by their rule; a rule may
  // give the whole sum as one term, which is returned.
  std::optional<expr_holder_t> join_set_aside() {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      std::optional<expr_holder_t> whole;
      [[maybe_unused]] bool const done =
          ((whole = join_set_aside<Entries>()).has_value() || ...);
      return whole;
    }(sum_rules{});
  }

  template <typename Entry> std::optional<expr_holder_t> join_set_aside() {
    if constexpr (sets_aside<Entry>) {
      using rule = rule_of<Entry, Traits>;
      static_assert(
          []<typename... Entries>(rule_list<Entries...>) {
            return (int{sets_aside<Entries>} + ...) == 1;
          }(sum_rules{}),
          "m_set_aside holds the terms of one rule");
      auto &add = node();
      if (auto whole = rule::whole(std::as_const(add), m_numbers, m_set_aside))
        return whole;
      if (m_set_aside.empty())
        return std::nullopt;
      auto terms = std::exchange(m_set_aside, {});
      for (auto &stored : rule::held(std::as_const(add))) {
        add.erase_term(stored);
        terms.push_back(std::move(stored));
      }
      // Each term joins the first one before it that the rule pairs it with.
      // What a pair gives is joined on if the rule takes it, else absorbed.
      std::vector<expr_holder_t> joined;
      for (auto &term : terms) {
        while (true) {
          std::optional<expr_holder_t> pair;
          auto const partner =
              std::ranges::find_if(joined, [&](expr_holder_t const &j) {
                return (pair = apply_rule<rule, Traits>(j, term)).has_value();
              });
          if (partner == joined.end()) {
            joined.push_back(std::move(term));
            break;
          }
          joined.erase(partner);
          if (!rule::classify(*pair)) {
            absorb(*pair);
            break;
          }
          term = std::move(*pair);
        }
      }
      for (auto &term : joined)
        for (auto &part : rule::parts(std::move(term))) {
          if (rule::classify(part))
            add.push_back(std::move(part));
          else
            absorb(part);
        }
    }
    return std::nullopt;
  }

  expr_holder_t m_sum;
  expr_holder_t m_nan;
  std::vector<expr_holder_t> m_numbers;
  std::vector<expr_holder_t> m_rule_terms;
  std::vector<expr_holder_t> m_set_aside;
};

template <typename Traits>
std::size_t sum_size(typename Traits::expr_holder_t const &e) {
  using add_type = typename Traits::add_type;
  return is_same<add_type>(e) ? e.template get<add_type>().size() + 1 : 0;
}

// lhs + rhs in normal form. The larger sum is the node collected into; lhs is
// edited in place when it is that sum and no other handle holds it. rhs must
// not be lhs. The operands are in normal form: a sum node built by hand is
// adopted as it is and not normalised.
template <typename Traits>
typename Traits::expr_holder_t
add_terms(typename Traits::expr_holder_t &&lhs,
          typename Traits::expr_holder_t const &rhs) {
  if (sum_size<Traits>(rhs) > sum_size<Traits>(lhs)) {
    sum_form<Traits> s{rhs};
    s.absorb(lhs);
    return s.rebuild();
  }
  sum_form<Traits> s{std::move(lhs)};
  s.absorb(rhs);
  return s.rebuild();
}

// c*S for a number c other than 0 and a sum S: the sum of c*t over the
// terms t of S and c times its number, each built as the product builds it.
// A plain sum and an exact c are rescaled without a search.
template <typename Traits>
typename Traits::expr_holder_t
distributed(scalar_number const &c, typename Traits::add_type const &sum) {
  using form = normal_form_traits<Traits>;
  if (is_exact(c) && form::plain(sum))
    return form::rescaled(sum, c);
  // through the operators of the domain, whose sum may be built out of line;
  // the sum collected into is edited in place
  auto const k = Traits::make_constant(c);
  typename Traits::expr_holder_t out;
  auto const take = [&out](typename Traits::expr_holder_t t) {
    out = out.is_valid() ? std::move(out) + std::move(t) : std::move(t);
  };
  if (sum.coeff().is_valid())
    take(k * sum.coeff());
  for (auto const &term : sum.symbol_map() | std::views::values)
    take(k * term);
  return out;
}

// lhs - rhs in normal form; see add_terms. A larger sum rhs is flipped term
// by term and collects lhs.
template <typename Traits>
typename Traits::expr_holder_t
sub_terms(typename Traits::expr_holder_t &&lhs,
          typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  if (is_same<add_type>(rhs) && sum_size<Traits>(rhs) > sum_size<Traits>(lhs)) {
    sum_form<Traits> s{negate_terms(rhs.template get<add_type>())};
    s.absorb(lhs);
    return s.rebuild();
  }
  sum_form<Traits> s{std::move(lhs)};
  s.absorb_negated(rhs);
  return s.rebuild();
}

} // namespace detail
} // namespace numsim::cas

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
