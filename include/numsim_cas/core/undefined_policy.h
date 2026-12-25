#ifndef UNDEFINED_POLICY_H
#define UNDEFINED_POLICY_H

#include <limits>
#include <string>
#include <string_view>

#include <numsim_cas/core/cas_error.h>

namespace numsim::cas {

/// What a node evaluates to where it has no value: a piecewise node (sign,
/// abs, a comparison, max, min, if_then_else) with an undefined (NaN) operand
/// it depends on, an inverse of a singular operand, or a function (log, sqrt,
/// ...) of an operand outside its real domain.
template <typename ValueType> class undefined_policy {
public:
  virtual ~undefined_policy() = default;

  /// Value of the node named `node`; may throw instead of returning.
  [[nodiscard]] virtual ValueType on_unordered(std::string_view node) const = 0;

  /// Value of each entry of the node named `node` (an inverse) at a singular
  /// operand; may throw. By default the same as an undefined operand.
  [[nodiscard]] virtual ValueType on_singular(std::string_view node) const {
    return on_unordered(node);
  }

  /// Value of the function named `node` at an operand outside its real
  /// domain, such as log(-1); may throw. By default the same as an undefined
  /// operand.
  [[nodiscard]] virtual ValueType on_domain_error(std::string_view node) const {
    return on_unordered(node);
  }
};

/// The undefined operand makes the node undefined: NaN reaches the result.
/// A singular inverse is NaN in every entry, a function outside its domain NaN.
template <typename ValueType>
class propagate_undefined final : public undefined_policy<ValueType> {
public:
  [[nodiscard]] ValueType
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return std::numeric_limits<ValueType>::quiet_NaN();
  }
};

/// The undefined operand, the singular one or one outside the domain is an
/// error: throws evaluation_error naming the node.
template <typename ValueType>
class throw_on_undefined final : public undefined_policy<ValueType> {
public:
  [[nodiscard]] ValueType on_unordered(std::string_view node) const override {
    throw evaluation_error("undefined (NaN) operand in " + std::string(node));
  }
  [[nodiscard]] ValueType on_singular(std::string_view node) const override {
    throw evaluation_error("singular operand in " + std::string(node));
  }
  [[nodiscard]] ValueType
  on_domain_error(std::string_view node) const override {
    throw evaluation_error("operand outside the domain of " +
                           std::string(node));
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
