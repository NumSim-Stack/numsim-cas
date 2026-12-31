#ifndef EVALUATOR_BASE_H
#define EVALUATOR_BASE_H

#include <any>
#include <map>
#include <memory>
#include <numsim_tenscas/core/expression.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/core/tenscas_error.h>

namespace numsim::tenscas {

template <typename ValueType> class tensor_data_base;

namespace detail {

// The tables of an evaluation call, shared by its evaluators of all domains:
// the values of scalar and tensor_to_scalar nodes, and those of tensor nodes.
// Every evaluator enters `values`, so its scope tells a node with operands.
template <typename ValueType> class evaluation_memo {
public:
  using tensor_value = std::shared_ptr<tensor_data_base<ValueType> const>;

  struct scope {
    typename node_memo<ValueType>::scope values;
    typename node_memo<tensor_value>::scope tensors;
  };

  [[nodiscard]] scope enter() noexcept {
    return {values.enter(), tensors.enter()};
  }

  node_memo<ValueType> values;
  node_memo<tensor_value> tensors;
};

} // namespace detail

template <typename ValueType> class evaluator_base {
public:
  using value_type = ValueType;

  virtual ~evaluator_base() = default;

  template <typename ExprBase>
  void set(expression_holder<ExprBase> const &symbol, value_type val) {
    m_symbols_to_value[to_base_holder(symbol)] = val;
  }

protected:
  void dispatch() {
    auto it = m_symbols_to_value.find(m_current_expr);
    if (it == m_symbols_to_value.end()) {
      throw evaluation_error("evaluator_base: symbol not found");
    }
    m_result = std::any_cast<value_type>(it->second);
  }

  template <typename ExprBase>
  static expression_holder<expression>
  to_base_holder(expression_holder<ExprBase> const &h) {
    return expression_holder<expression>(
        std::static_pointer_cast<expression>(h.data()));
  }

  std::map<expression_holder<expression>, std::any> m_symbols_to_value;
  value_type m_result{};
  expression_holder<expression> m_current_expr;
};

} // namespace numsim::tenscas

#endif // EVALUATOR_BASE_H
