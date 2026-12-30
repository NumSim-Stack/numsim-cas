#ifndef MATCH_STRATEGY_H
#define MATCH_STRATEGY_H

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/core/scalar_number.h>

namespace numsim::tenscas {

// What is left of a node once one occurrence of a pattern is taken out:
// node == rebuild(pattern, multiplicity, rest).
template <class Traits> struct match_residual {
  using holder_t = typename Traits::expr_holder_t;
  using rebuild_fn = holder_t (*)(holder_t const &replacement,
                                  scalar_number const &multiplicity,
                                  holder_t const &rest);

  holder_t rest; // unset when nothing is left
  scalar_number multiplicity{std::int64_t{1}};
  rebuild_fn rebuild;
};

// Decides whether `pattern` occurs in `node` and what is left if it does.
template <class Traits> class match_strategy {
public:
  using holder_t = typename Traits::expr_holder_t;
  using residual_t = match_residual<Traits>;

  virtual ~match_strategy() = default;

  [[nodiscard]] virtual std::optional<residual_t>
  match(holder_t const &node, holder_t const &pattern) const = 0;
};

// The node is the pattern.
template <class Traits>
class exact_node_match final : public match_strategy<Traits> {
public:
  using typename match_strategy<Traits>::holder_t;
  using typename match_strategy<Traits>::residual_t;

  [[nodiscard]] std::optional<residual_t>
  match(holder_t const &node, holder_t const &pattern) const override {
    if (node.is_valid() && node == pattern)
      return residual_t{holder_t{}, scalar_number{std::int64_t{1}}, &whole};
    return std::nullopt;
  }

private:
  static holder_t whole(holder_t const &replacement, scalar_number const &,
                        holder_t const &) {
    return replacement;
  }
};

// Ordered registry: the first strategy that matches decides.
template <class Traits>
class match_chain final : public match_strategy<Traits> {
public:
  using typename match_strategy<Traits>::holder_t;
  using typename match_strategy<Traits>::residual_t;

  match_chain(std::initializer_list<match_strategy<Traits> const *> strategies)
      : m_strategies(strategies) {}

  [[nodiscard]] std::optional<residual_t>
  match(holder_t const &node, holder_t const &pattern) const override {
    for (auto const *strategy : m_strategies) {
      if (auto residual = strategy->match(node, pattern))
        return residual;
    }
    return std::nullopt;
  }

private:
  std::vector<match_strategy<Traits> const *> m_strategies;
};

// Whole nodes only.
template <class Traits> match_strategy<Traits> const &exact_match_strategy() {
  static exact_node_match<Traits> const strategy;
  return strategy;
}

// One substitution pass: the pattern, its replacement, how occurrences are
// found, and how many were replaced.
template <class Base> class substitution_context {
public:
  using holder_t = expression_holder<Base>;
  using strategy_t = match_strategy<domain_traits<Base>>;

  substitution_context(holder_t old_val, holder_t new_val,
                       strategy_t const &strategy)
      : m_old(std::move(old_val)), m_new(std::move(new_val)),
        m_strategy(&strategy) {}

  [[nodiscard]] holder_t const &old_value() const noexcept { return m_old; }
  [[nodiscard]] holder_t const &new_value() const noexcept { return m_new; }
  [[nodiscard]] std::size_t count() const noexcept { return m_count; }

  // `node` with the pattern replaced, if it occurs in it; `rewrite`
  // substitutes into what is left over.
  template <class Rewrite>
  [[nodiscard]] std::optional<holder_t> replace(holder_t const &node,
                                                Rewrite &&rewrite) {
    auto residual = m_strategy->match(node, m_old);
    if (!residual)
      return std::nullopt;
    ++m_count;
    auto rest = residual->rest.is_valid()
                    ? std::forward<Rewrite>(rewrite)(residual->rest)
                    : residual->rest;
    return residual->rebuild(m_new, residual->multiplicity, rest);
  }

  // The substitute of `node`, of any domain: from `substitute`, or from an
  // earlier visit of the node in this pass, whose replacements count again.
  template <class NodeBase, class Substitute>
  [[nodiscard]] expression_holder<NodeBase>
  once(expression_holder<NodeBase> const &node, Substitute &&substitute) {
    auto const pass = m_finished.enter();
    if (auto const *known = m_finished.find(node)) {
      m_count += known->count;
      return expression_holder<NodeBase>(
          std::static_pointer_cast<NodeBase>(known->expr));
    }
    auto const before = m_count;
    expression_holder<NodeBase> result{std::forward<Substitute>(substitute)()};
    if (pass.descended())
      m_finished.store(
          node, finished{std::static_pointer_cast<expression>(result.data()),
                         m_count - before});
    return result;
  }

private:
  struct finished {
    std::shared_ptr<expression> expr;
    std::size_t count;
  };

  holder_t m_old;
  holder_t m_new;
  strategy_t const *m_strategy;
  std::size_t m_count{0};
  detail::node_memo<finished> m_finished;
};

} // namespace numsim::tenscas

#endif // MATCH_STRATEGY_H
