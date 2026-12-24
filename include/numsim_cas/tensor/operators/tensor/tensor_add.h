#ifndef TENSOR_ADD_H
#define TENSOR_ADD_H

#include <numsim_cas/core/n_ary_tree.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <optional>

namespace numsim::cas {

template <> inline constexpr bool is_sum_node_v<tensor_add> = true;

class tensor_add final : public n_ary_tree<tensor_node_base_t<tensor_add>> {
public:
  using base = n_ary_tree<tensor_node_base_t<tensor_add>>;
  using expr_holder_t = expression_holder<tensor_expression>;

  tensor_add(std::size_t dim, std::size_t rank) : base(dim, rank) {}
  tensor_add(tensor_add const &add)
      : base(static_cast<const base &>(add), add.dim(), add.rank()) {
    if (auto const &sp = add.space())
      this->set_space(*sp);
  }
  tensor_add(tensor_add &&add) noexcept
      : base(static_cast<base &&>(add), add.dim(), add.rank()) {
    this->m_tensor_space = detail::take_unless_operand(add, add.m_tensor_space);
  }
  ~tensor_add() override = default;
  const tensor_add &operator=(tensor_add &&) = delete;

  /// Override push_back to maintain a running space join. Inserting resets
  /// derived facts, so the join is carried over from before the insert.
  inline void push_back(expr_holder_t const &expr) {
    auto const next = joined_with(expr.get());
    base::push_back(expr);
    restore_space(next);
  }

  inline void push_back(expr_holder_t &&expr) {
    auto const next = joined_with(expr.get());
    base::push_back(std::move(expr));
    restore_space(next);
  }

  /// Removing a term can only tighten the join, so rebuild it from the rest.
  template <typename Key> void erase_term(Key const &key) {
    base::erase_term(key);
    recompute_space();
  }

  /// Recompute the space join from the current children (for merge-based
  /// construction paths that bypass push_back, e.g. merge_or_insert).
  inline void recompute_space() {
    this->clear_space();
    bool first{true};
    for (auto const &child : this->symbol_map() | std::views::values) {
      if (first) {
        if (auto const &sp = child.get().space())
          this->set_space(*sp);
        first = false;
        continue;
      }
      join_child_space(child.get());
    }
  }

private:
  std::optional<tensor_space>
  joined_with(tensor_expression const &child) const {
    auto const &child_sp = child.space();
    if (this->size() == 0)
      return child_sp;
    if (this->space() && child_sp)
      return join_tensor_space(*this->space(), *child_sp);
    return std::nullopt;
  }
  void restore_space(std::optional<tensor_space> const &next) {
    if (next)
      this->set_space(*next);
    else
      this->clear_space();
  }
  void join_child_space(tensor_expression const &child) {
    auto const &child_sp = child.space();
    if (this->size() == 0) {
      if (child_sp)
        this->set_space(*child_sp);
    } else if (this->space()) {
      if (child_sp) {
        if (auto joined = join_tensor_space(*this->space(), *child_sp))
          this->set_space(*joined);
        else
          this->clear_space();
      } else {
        this->clear_space();
      }
    }
  }
};

} // NAMESPACE numsim::cas

#endif // TENSOR_ADD_H
