#ifndef PIECEWISE_KERNEL_H
#define PIECEWISE_KERNEL_H

#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <numsim_tenscas/core/simplifier/function_domains.h>
#include <numsim_tenscas/core/undefined_policy.h>

namespace numsim::tenscas {

/// The one place that compares values during evaluation. Every operation
/// first asks whether an operand it depends on is NaN and, if so, returns
/// what the undefined_policy decides; all evaluation paths share it, so they
/// agree on undefined points. It also gives the policy's value for a singular
/// inverse, and for a function at a pole or outside its real domain, as the
/// function table states them. The node names given to the policy are spelled
/// here, in the table, or by callers of outside_domain(). Holds the policy by
/// reference: it must outlive the kernel, so a temporary policy is rejected.
template <typename ValueType> class piecewise_kernel {
public:
  using policy_t = undefined_policy<ValueType>;

  explicit piecewise_kernel(
      policy_t const &policy = default_undefined_policy<ValueType>()) noexcept
      : m_policy(&policy) {}
  explicit piecewise_kernel(policy_t const &&) = delete;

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

  /// Value of each entry of an inverse whose operand is singular.
  [[nodiscard]] ValueType singular_inverse() const {
    return m_policy->on_singular("inv");
  }

  /// The real functions with a restricted domain, through checked_apply.
  [[nodiscard]] ValueType log(ValueType const &u) const {
    return checked_apply<detail::fn_log>(u);
  }
  [[nodiscard]] ValueType sqrt(ValueType const &u) const {
    return checked_apply<detail::fn_sqrt>(u);
  }
  /// The value of a sqrt node: sqrt(u), but +0 at u = -0. The node is the
  /// power u^(1/2), and a power of -0 with a non-integer exponent is +0 or
  /// +inf, so all spellings of u^(k/2) agree there
  /// (docs/canonical-spellings.md).
  [[nodiscard]] ValueType principal_sqrt(ValueType const &u) const {
    auto const root = sqrt(u);
    return root == ValueType{0} ? ValueType{0} : root;
  }
  [[nodiscard]] ValueType asin(ValueType const &u) const {
    return checked_apply<detail::fn_asin>(u);
  }
  [[nodiscard]] ValueType acos(ValueType const &u) const {
    return checked_apply<detail::fn_acos>(u);
  }
  [[nodiscard]] ValueType acosh(ValueType const &u) const {
    return checked_apply<detail::fn_acosh>(u);
  }
  [[nodiscard]] ValueType atanh(ValueType const &u) const {
    return checked_apply<detail::fn_atanh>(u);
  }
  [[nodiscard]] ValueType pow(ValueType const &a, ValueType const &b) const {
    return checked_apply<detail::fn_pow>(a, b);
  }

  /// The function Fn of the function table (detail::fn_log, ...) at
  /// `operands`: its IEEE value, except at a pole the table names, where the
  /// policy's on_pole decides given that value, and outside the values the
  /// table admits, where its on_domain_error decides. A NaN operand gives NaN
  /// without asking the policy, also where C gives a number (pow(1, NaN) and
  /// pow(NaN, 0) are 1 there); pow(inf, 0) is 1.
  template <typename Fn, typename... Operands>
  [[nodiscard]] ValueType checked_apply(Operands const &...operands) const {
    if (auto const value = apply_inside_domain<Fn>(operands...))
      return *value;
    return outside_domain(Fn::name);
  }

  /// checked_apply<Fn>, except that it returns nullopt where checked_apply
  /// asks on_domain_error, so the caller decides what is undefined.
  template <typename Fn, typename... Operands>
  [[nodiscard]] std::optional<ValueType>
  apply_inside_domain(Operands const &...operands) const {
    using properties = detail::function_properties<Fn>;
    if ((unordered(operands) || ...)) {
      auto const value = Fn::value(operands...);
      return unordered(value) ? value
                              : std::numeric_limits<ValueType>::quiet_NaN();
    }
    if (properties::poles::at(operands...))
      return m_policy->on_pole(Fn::name, Fn::value(operands...));
    if (!properties::values::admit_value(operands...))
      return std::nullopt;
    return Fn::value(operands...);
  }

  /// A divided difference [Fn; points] of the unary function Fn, whose IEEE
  /// value `value()` gives, checked as checked_apply<Fn> checks each point:
  /// on_domain_error where a point is outside the domain, else on_pole (given
  /// that value) where a point is a pole. A NaN point skips the checks, as in
  /// checked_apply.
  template <typename Fn, typename Points, typename Value>
  [[nodiscard]] ValueType checked_divided_difference(Points const &points,
                                                     Value &&value) const {
    using properties = detail::function_properties<Fn>;
    bool pole = false;
    bool outside = false;
    for (auto const &point : points) {
      if (unordered(point))
        return std::forward<Value>(value)();
      if (properties::poles::at(point))
        pole = true;
      else if (!properties::values::admit_value(point))
        outside = true;
    }
    if (outside)
      return outside_domain(Fn::name);
    if (pole)
      return m_policy->on_pole(Fn::name, std::forward<Value>(value)());
    return std::forward<Value>(value)();
  }

  /// The value of every entry of a spectral derivative of the unary Fn at the
  /// eigenvalues `points`, or nullopt where it has a value. A NaN point gives
  /// NaN without asking the policy, also beside a point outside dom Fn. Else
  /// a point outside dom Fn asks on_domain_error, else a pole of Fn or an edge
  /// of dom Fn, where Fn' is unbounded (sqrt at 0), asks on_pole given NaN:
  /// the derivative has no IEEE value there as a whole.
  template <typename Fn, typename Points>
  [[nodiscard]] std::optional<ValueType>
  spectral_derivative_undefined(Points const &points) const {
    using properties = detail::function_properties<Fn>;
    auto const inf = std::numeric_limits<ValueType>::infinity();
    bool pole = false;
    bool outside = false;
    for (auto const &point : points) {
      if (unordered(point))
        return std::numeric_limits<ValueType>::quiet_NaN();
      // outside dom Fn; else a pole, or an edge of dom Fn (a neighbouring
      // value is outside it)
      bool const at_pole = properties::poles::at(point);
      if (!at_pole && !properties::values::admit_value(point))
        outside = true;
      else if (at_pole ||
               !properties::values::admit_value(std::nextafter(point, -inf)) ||
               !properties::values::admit_value(std::nextafter(point, inf)))
        pole = true;
    }
    if (outside)
      return outside_domain(Fn::name);
    if (pole)
      return m_policy->on_pole(Fn::name,
                               std::numeric_limits<ValueType>::quiet_NaN());
    return std::nullopt;
  }

  /// Whether checked_apply<Fn> asks on_domain_error at `operands`.
  template <typename Fn, typename... Operands>
  [[nodiscard]] static bool outside_domain_of(Operands const &...operands) {
    using properties = detail::function_properties<Fn>;
    return !(unordered(operands) || ...) &&
           !properties::poles::at(operands...) &&
           !properties::values::admit_value(operands...);
  }

  /// The policy's value of the function named `node` at an operand outside its
  /// real domain.
  [[nodiscard]] ValueType outside_domain(std::string_view node) const {
    return m_policy->on_domain_error(node);
  }

  /// Indicators of the six comparisons: 1 if the relation holds, 0 if not.
  [[nodiscard]] ValueType lt(ValueType const &a, ValueType const &b) const {
    return compare("lt", a, b, std::less<>{});
  }
  [[nodiscard]] ValueType gt(ValueType const &a, ValueType const &b) const {
    return compare("gt", a, b, std::greater<>{});
  }
  [[nodiscard]] ValueType le(ValueType const &a, ValueType const &b) const {
    return compare("le", a, b, std::less_equal<>{});
  }
  [[nodiscard]] ValueType ge(ValueType const &a, ValueType const &b) const {
    return compare("ge", a, b, std::greater_equal<>{});
  }
  [[nodiscard]] ValueType eq(ValueType const &a, ValueType const &b) const {
    return compare("eq", a, b, std::equal_to<>{});
  }
  [[nodiscard]] ValueType ne(ValueType const &a, ValueType const &b) const {
    return compare("ne", a, b, std::not_equal_to<>{});
  }

  /// max and min: a tie of +0 and -0 gives +0 for max and -0 for min, so the
  /// result does not depend on the order of the operands.
  [[nodiscard]] ValueType max(ValueType const &a, ValueType const &b) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered("max");
    using std::signbit;
    return (a < b || (a == b && signbit(a))) ? b : a;
  }

  [[nodiscard]] ValueType min(ValueType const &a, ValueType const &b) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered("min");
    using std::signbit;
    return (b < a || (a == b && signbit(b))) ? b : a;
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
  template <typename Relation>
  [[nodiscard]] ValueType compare(std::string_view node, ValueType const &a,
                                  ValueType const &b, Relation relation) const {
    if (unordered(a) || unordered(b))
      return m_policy->on_unordered(node);
    return relation(a, b) ? ValueType{1} : ValueType{0};
  }

  [[nodiscard]] static bool unordered(ValueType const &u) {
    using std::isnan;
    return isnan(u);
  }

  policy_t const *m_policy;
};

} // namespace numsim::tenscas

#endif // PIECEWISE_KERNEL_H
