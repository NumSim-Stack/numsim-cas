#ifndef SWEEP_RECIPE_GENERATOR_H
#define SWEEP_RECIPE_GENERATOR_H

#include "expression_recipe.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace numsim::tenscas::sweep {

// Sorts name the kind of value a recipe stands for.
namespace sorts {
inline const std::string scalar = "scalar";
inline const std::string t2s = "t2s";
inline const std::string tensor = "tensor";
} // namespace sorts

struct leaf_signature {
  std::string id;
  std::string sort;
  unsigned weight = 1;
};

// commutative: swapping the two operands must not change the result.
struct operation_signature {
  std::string op;
  std::string result;
  std::vector<std::string> args;
  unsigned weight = 1;
  bool commutative = false;
};

using leaf_pool = std::vector<leaf_signature>;
using operation_pool = std::vector<operation_signature>;

// The sort of a recipe under a pool; throws when no signature fits.
class sort_inference final : public recipe_interpreter<std::string> {
public:
  sort_inference(leaf_pool const &leaves, operation_pool const &operations)
      : m_operations(operations) {
    for (auto const &l : leaves)
      m_leaves[l.id] = l.sort;
  }

  [[nodiscard]] std::string
  interpret(expression_recipe const &recipe) const override {
    if (recipe.is_leaf())
      return m_leaves.at(recipe.op);
    return signature(recipe).result;
  }

  [[nodiscard]] operation_signature const &
  signature(expression_recipe const &recipe) const {
    std::vector<std::string> args;
    for (auto const &a : recipe.args)
      args.push_back(interpret(a));
    for (auto const &s : m_operations)
      if (s.op == recipe.op && s.args == args)
        return s;
    throw std::invalid_argument("no signature for " + recipe.to_string());
  }

private:
  std::map<std::string, std::string> m_leaves;
  operation_pool m_operations;
};

// The same recipe with the operands of every commutative operation swapped.
inline expression_recipe mirrored(expression_recipe const &recipe,
                                  sort_inference const &sorts) {
  if (recipe.is_leaf())
    return recipe;
  expression_recipe out{recipe.op, {}};
  for (auto const &a : recipe.args)
    out.args.push_back(mirrored(a, sorts));
  if (sorts.signature(recipe).commutative)
    std::swap(out.args.front(), out.args.back());
  return out;
}

// Same sequence on every platform, unlike the standard distributions.
class portable_random {
public:
  explicit portable_random(std::uint64_t seed) : m_state(seed) {}

  std::uint64_t next() {
    std::uint64_t z = (m_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  // Uniform enough for test generation; n must be positive.
  std::uint64_t below(std::uint64_t n) { return next() % n; }

private:
  std::uint64_t m_state;
};

class recipe_generator {
public:
  virtual ~recipe_generator() = default;
  [[nodiscard]] virtual expression_recipe next() = 0;
};

// Random recipes of one sort up to a depth, drawn from data pools: a new
// function or leaf is a new pool row.
class random_recipe_generator final : public recipe_generator {
public:
  random_recipe_generator(std::uint64_t seed, unsigned depth, std::string sort,
                          leaf_pool leaves, operation_pool operations)
      : m_random(seed), m_depth(depth), m_sort(std::move(sort)),
        m_leaves(std::move(leaves)), m_operations(std::move(operations)) {
    find_minimal_depths();
    if (!m_min_depth.contains(m_sort) || m_min_depth[m_sort] > m_depth)
      throw std::invalid_argument("no recipe of sort " + m_sort +
                                  " within the depth");
  }

  [[nodiscard]] expression_recipe next() override {
    return generate(m_sort, m_depth);
  }

private:
  // Smallest depth at which each sort has a recipe (fixed point).
  void find_minimal_depths() {
    for (auto const &l : m_leaves)
      m_min_depth[l.sort] = 0;
    for (bool changed = true; changed;) {
      changed = false;
      for (auto const &o : m_operations) {
        unsigned need = 0;
        bool known = true;
        for (auto const &a : o.args) {
          known = known && m_min_depth.contains(a);
          if (known)
            need = std::max(need, m_min_depth[a] + 1);
        }
        if (known &&
            (!m_min_depth.contains(o.result) || need < m_min_depth[o.result])) {
          m_min_depth[o.result] = need;
          changed = true;
        }
      }
    }
  }

  [[nodiscard]] bool fits(operation_signature const &o, std::string const &sort,
                          unsigned depth) const {
    if (o.result != sort || depth == 0)
      return false;
    for (auto const &a : o.args)
      if (!m_min_depth.contains(a) || m_min_depth.at(a) > depth - 1)
        return false;
    return true;
  }

  template <class Row, class Accept>
  Row const *pick(std::vector<Row> const &rows, Accept accept) {
    std::uint64_t total = 0;
    for (auto const &r : rows)
      if (accept(r))
        total += r.weight;
    if (total == 0)
      return nullptr;
    auto at = m_random.below(total);
    for (auto const &r : rows)
      if (accept(r)) {
        if (at < r.weight)
          return &r;
        at -= r.weight;
      }
    return nullptr;
  }

  expression_recipe generate(std::string const &sort, unsigned depth) {
    auto const is_leaf = [&](leaf_signature const &l) {
      return l.sort == sort;
    };
    auto const is_op = [&](operation_signature const &o) {
      return fits(o, sort, depth);
    };
    bool const want_leaf = depth == 0 || m_random.below(10) < 2;
    auto const *leaf = pick(m_leaves, is_leaf);
    auto const *op = (want_leaf && leaf) ? nullptr : pick(m_operations, is_op);
    if (!op) {
      if (!leaf)
        throw std::logic_error("no recipe of sort " + sort);
      return {leaf->id, {}};
    }
    expression_recipe out{op->op, {}};
    for (auto const &a : op->args)
      out.args.push_back(generate(a, depth - 1));
    return out;
  }

  portable_random m_random;
  unsigned m_depth;
  std::string m_sort;
  leaf_pool m_leaves;
  operation_pool m_operations;
  std::map<std::string, unsigned> m_min_depth;
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_RECIPE_GENERATOR_H
