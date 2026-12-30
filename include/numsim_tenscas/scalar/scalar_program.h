#ifndef SCALAR_PROGRAM_H
#define SCALAR_PROGRAM_H

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/piecewise_kernel.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

/// Scalar expressions compiled once into a flat program and evaluated at many
/// points per call. Equal subexpressions, also across outputs, are computed
/// once. Results equal those of scalar_evaluator<double> under the same
/// undefined_policy point by point. Both arms of if_then_else are computed;
/// a block in which the policy throws is evaluated again point by point with
/// the selected arms only, so the program throws exactly where the evaluator
/// does.
/// Immutable after construction: evaluate() may run concurrently.
class scalar_program {
public:
  using expr_t = expression_holder<scalar_expression>;

  /// `inputs` and `parameters` are distinct scalar symbols. An input has a
  /// value per point, a parameter one value for all points of a call.
  /// Throws evaluation_error if an output uses a symbol that is neither.
  /// Piecewise nodes are evaluated under `policy`, which must outlive the
  /// program (a temporary is rejected); the default propagates an undefined
  /// (NaN) operand.
  scalar_program(std::vector<expr_t> const &outputs,
                 std::vector<expr_t> const &inputs,
                 std::vector<expr_t> const &parameters = {},
                 undefined_policy<double> const &policy =
                     default_undefined_policy<double>());
  scalar_program(std::vector<expr_t> const &outputs,
                 std::vector<expr_t> const &inputs,
                 std::vector<expr_t> const &parameters,
                 undefined_policy<double> const &&policy) = delete;

  /// Column-major: in[k * n + i] is input k at point i, out[j * n + i] output
  /// j at point i. Throws evaluation_error if a span has the wrong size.
  void evaluate(std::span<double const> in, std::size_t n,
                std::span<double> out,
                std::span<double const> parameters = {}) const;

  /// All outputs at one point.
  [[nodiscard]] std::vector<double>
  operator()(std::span<double const> point,
             std::span<double const> parameters = {}) const;

  [[nodiscard]] std::size_t inputs() const noexcept { return m_inputs; }
  [[nodiscard]] std::size_t parameters() const noexcept {
    return m_parameters.size();
  }
  [[nodiscard]] std::size_t outputs() const noexcept {
    return m_outputs.size();
  }
  /// Number of instructions, after sharing equal subexpressions.
  [[nodiscard]] std::size_t size() const noexcept { return m_code.size(); }

  enum class op : std::uint8_t {
    add,
    mul,
    neg,
    pow,
    sin,
    cos,
    tan,
    asin,
    acos,
    atan,
    sqrt,
    log,
    exp,
    sinh,
    cosh,
    tanh,
    asinh,
    acosh,
    atanh,
    hypot1,
    sign,
    abs,
    lt,
    gt,
    le,
    ge,
    eq,
    ne,
    max,
    min,
    select
  };
  struct instruction {
    op code;
    std::uint32_t dst, a, b, c;
  };

private:
  friend class scalar_program_compiler;

  std::size_t m_inputs{0};
  std::vector<std::uint32_t> m_parameters;
  std::size_t m_slots{0};
  std::vector<std::pair<std::uint32_t, double>> m_constants;
  std::vector<instruction> m_code;
  std::vector<std::uint32_t> m_outputs;
  piecewise_kernel<double> m_kernel;
};

} // namespace numsim::tenscas

#endif // SCALAR_PROGRAM_H
