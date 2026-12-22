#ifndef PIECEWISE_KERNEL_H
#define PIECEWISE_KERNEL_H

#include <cmath>
#include <string_view>
#include <type_traits>
#include <utility>

#include <numsim_cas/core/undefined_policy.h>

namespace numsim::cas {

/// The one place that compares values during evaluation. Every operation
/// first asks whether an operand it depends on is NaN and, if so, returns
/// what the undefined_policy decides; all evaluation paths share it, so they
/// agree on undefined points. Holds the policy by reference: it must outlive
/// the kernel.
template <typename ValueType> class piecewise_kernel {
public:
  using policy_t = undefined_policy<ValueType>;

  explicit piecewise_kernel(
      policy_t const &policy = default_undefined_policy<ValueType>()) noexcept
      : m_policy(&policy) {}

  [[nodiscard]] policy_t const &policy() const noexcept { return *m_policy; }

  [[nodiscard]] ValueType sign(ValueType const &u) const {
    if (unordered(u))
      return m_policy->on_unordered("sign");
    if (u > ValueType{0})
      return ValueType{1};
    return u < ValueType{0} ? ValueType{-1} : ValueType{0};
  }

  [[nodiscard]] ValueType abs(ValueType const &u) const {
    using std::abs;
    return unordered(u) ? m_policy->on_unordered("abs") : abs(u);
  }

  /// Indicator of `relation(a, b)`: 1 if it holds, 0 if not. `node` names the
  /// comparison for the policy.
  template <typename Relation>
  [[nodiscard]] ValueType compare(std::string_view node, ValueType const &a,
                                  ValueType const &b,
                                  Relation &&relation) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered(node);
    return std::forward<Relation>(relation)(a, b) ? ValueType{1} : ValueType{0};
  }

  [[nodiscard]] ValueType max(ValueType const &a, ValueType const &b) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered("max");
    return a < b ? b : a;
  }

  [[nodiscard]] ValueType min(ValueType const &a, ValueType const &b) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered("min");
    return b < a ? b : a;
  }

  /// if_then_else: calls only the arm the condition selects, so an undefined
  /// unselected arm does not matter. An undefined condition gives
  /// `undefined(policy value)`, which builds the result type from it.
  template <typename Then, typename Else, typename Undefined>
  [[nodiscard]] auto
  select(ValueType const &cond, Then &&then_arm, Else &&else_arm,
         Undefined &&undefined) const -> std::invoke_result_t<Then> {
    if (unordered(cond))
      return std::forward<Undefined>(undefined)(
          m_policy->on_unordered("if_then_else"));
    if (cond != ValueType{0})
      return std::forward<Then>(then_arm)();
    return std::forward<Else>(else_arm)();
  }

  /// if_then_else with arms of the value type.
  template <typename Then, typename Else>
  [[nodiscard]] ValueType select(ValueType const &cond, Then &&then_arm,
                                 Else &&else_arm) const {
    return select(cond, std::forward<Then>(then_arm),
                  std::forward<Else>(else_arm),
                  [](ValueType value) { return value; });
  }

private:
  [[nodiscard]] static bool unordered(ValueType const &u) {
    using std::isnan;
    return isnan(u);
  }

  policy_t const *m_policy;
};

} // namespace numsim::cas

#endif // PIECEWISE_KERNEL_H
