#ifndef UNDEFINED_POLICY_H
#define UNDEFINED_POLICY_H

#include <limits>
#include <string>
#include <string_view>

#include <numsim_cas/core/cas_error.h>

namespace numsim::cas {

/// What a piecewise node (sign, abs, a comparison, max, min, if_then_else)
/// evaluates to when an operand it depends on is undefined (NaN).
template <typename ValueType> class undefined_policy {
public:
  virtual ~undefined_policy() = default;

  /// Value of the node named `node`; may throw instead of returning.
  [[nodiscard]] virtual ValueType on_unordered(std::string_view node) const = 0;
};

/// The undefined operand makes the node undefined: NaN reaches the result.
template <typename ValueType>
class propagate_undefined final : public undefined_policy<ValueType> {
public:
  [[nodiscard]] ValueType
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return std::numeric_limits<ValueType>::quiet_NaN();
  }
};

/// The undefined operand is an error: throws evaluation_error naming the node.
template <typename ValueType>
class throw_on_undefined final : public undefined_policy<ValueType> {
public:
  [[nodiscard]] ValueType on_unordered(std::string_view node) const override {
    throw evaluation_error("undefined (NaN) operand in " + std::string(node));
  }
};

/// The policy of an evaluator that is given none: propagate_undefined.
template <typename ValueType>
[[nodiscard]] undefined_policy<ValueType> const &default_undefined_policy() {
  static const propagate_undefined<ValueType> policy;
  return policy;
}

} // namespace numsim::cas

#endif // UNDEFINED_POLICY_H
