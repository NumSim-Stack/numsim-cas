#include <numsim_cas/scalar/scalar_program.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <variant>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/scalar/scalar_all.h>

namespace numsim::cas {

/// Emits the instructions of an expression tree, one slot per distinct node.
class scalar_program_compiler final : public scalar_visitor_const_t {
  // Each node caches its hash, so a lookup costs one hash and few comparisons.
  struct expr_hash {
    std::size_t
    operator()(expression_holder<scalar_expression> const &e) const {
      return static_cast<std::size_t>(e.get().hash_value());
    }
  };

public:
  using expr_t = scalar_program::expr_t;
  using op = scalar_program::op;

  explicit scalar_program_compiler(scalar_program &p) : m_p(p) {}

  std::uint32_t add_input(expr_t const &symbol) {
    if (!symbol.is_valid() || !is_same<scalar>(symbol))
      throw evaluation_error("scalar_program: an input is not a scalar symbol");
    const auto s = new_slot();
    if (!m_slot.emplace(symbol, s).second)
      throw evaluation_error("scalar_program: an input is given twice");
    return s;
  }

  std::uint32_t slot(expr_t const &expr) {
    if (!expr.is_valid())
      throw invalid_expression_error("scalar_program: invalid expression");
    if (auto it = m_slot.find(expr); it != m_slot.end())
      return it->second;
    expr.template get<scalar_visitable_t>().accept(*this);
    m_slot.emplace(expr, m_result);
    return m_result;
  }

  void operator()(scalar const &) override {
    throw evaluation_error("scalar_program: symbol not among the inputs");
  }
  void operator()(scalar_zero const &) override { m_result = constant(0.0); }
  void operator()(scalar_one const &) override { m_result = constant(1.0); }
  void operator()(scalar_constant const &v) override {
    m_result = constant(std::visit(
        [](auto const &x) -> double {
          using V = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<V, std::complex<double>>)
            return x.real();
          else if constexpr (std::is_same_v<V, rational_t>)
            return static_cast<double>(x.num) / static_cast<double>(x.den);
          else
            return static_cast<double>(x);
        },
        v.value().raw()));
  }

  // Same operations as scalar_evaluator: a sum starts at 0 (0 + -0.0 is +0.0),
  // a product at its coefficient; then the children in their stored order.
  void operator()(scalar_add const &v) override {
    auto acc = constant(0.0);
    if (v.coeff().is_valid())
      acc = emit(op::add, acc, slot(v.coeff()));
    for (auto const &child : v.symbol_map() | std::views::values)
      acc = emit(op::add, acc, slot(child));
    m_result = acc;
  }
  void operator()(scalar_mul const &v) override {
    std::optional<std::uint32_t> acc;
    if (v.coeff().is_valid())
      acc = slot(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      const auto c = slot(child);
      acc = acc ? emit(op::mul, *acc, c) : c;
    }
    m_result = acc ? *acc : constant(1.0);
  }

  // A negated sum has the value of its flat form, as in scalar_evaluator.
  void operator()(scalar_negative const &v) override {
    unary(op::neg, v.expr());
    if (is_same<scalar_add>(v.expr()))
      m_result = emit(op::add, constant(0.0), m_result);
  }
  void operator()(scalar_named_expression const &v) override {
    m_result = slot(v.expr());
  }
  void operator()(scalar_sin const &v) override { unary(op::sin, v.expr()); }
  void operator()(scalar_cos const &v) override { unary(op::cos, v.expr()); }
  void operator()(scalar_tan const &v) override { unary(op::tan, v.expr()); }
  void operator()(scalar_asin const &v) override { unary(op::asin, v.expr()); }
  void operator()(scalar_acos const &v) override { unary(op::acos, v.expr()); }
  void operator()(scalar_atan const &v) override { unary(op::atan, v.expr()); }
  void operator()(scalar_sqrt const &v) override { unary(op::sqrt, v.expr()); }
  void operator()(scalar_log const &v) override { unary(op::log, v.expr()); }
  void operator()(scalar_exp const &v) override { unary(op::exp, v.expr()); }
  void operator()(scalar_sinh const &v) override { unary(op::sinh, v.expr()); }
  void operator()(scalar_cosh const &v) override { unary(op::cosh, v.expr()); }
  void operator()(scalar_tanh const &v) override { unary(op::tanh, v.expr()); }
  void operator()(scalar_asinh const &v) override {
    unary(op::asinh, v.expr());
  }
  void operator()(scalar_acosh const &v) override {
    unary(op::acosh, v.expr());
  }
  void operator()(scalar_atanh const &v) override {
    unary(op::atanh, v.expr());
  }
  void operator()(scalar_hypot1 const &v) override {
    unary(op::hypot1, v.expr());
  }
  void operator()(scalar_sign const &v) override { unary(op::sign, v.expr()); }
  void operator()(scalar_abs const &v) override { unary(op::abs, v.expr()); }

  void operator()(scalar_pow const &v) override { binary(op::pow, v); }
  void operator()(scalar_lt const &v) override { binary(op::lt, v); }
  void operator()(scalar_gt const &v) override { binary(op::gt, v); }
  void operator()(scalar_le const &v) override { binary(op::le, v); }
  void operator()(scalar_ge const &v) override { binary(op::ge, v); }
  void operator()(scalar_eq const &v) override { binary(op::eq, v); }
  void operator()(scalar_ne const &v) override { binary(op::ne, v); }
  void operator()(scalar_max const &v) override { binary(op::max, v); }
  void operator()(scalar_min const &v) override { binary(op::min, v); }

  void operator()(scalar_if_then_else const &v) override {
    const auto c = slot(v.expr_cond());
    const auto t = slot(v.expr_then());
    const auto e = slot(v.expr_else());
    m_result = emit(op::select, c, t, e);
  }

  template <class T> void operator()(T const &) noexcept {
    static_assert(sizeof(T) == 0,
                  "scalar_program: missing overload for this node type");
  }

private:
  std::uint32_t new_slot() { return static_cast<std::uint32_t>(m_p.m_slots++); }

  std::uint32_t emit(op code, std::uint32_t a, std::uint32_t b = 0,
                     std::uint32_t c = 0) {
    const auto dst = new_slot();
    m_p.m_code.push_back({code, dst, a, b, c});
    return dst;
  }

  std::uint32_t constant(double value) {
    // Keyed by bits so that -0.0 and NaN constants stay what they are.
    const auto bits = std::bit_cast<std::uint64_t>(value);
    if (auto it = m_constant.find(bits); it != m_constant.end())
      return it->second;
    const auto s = new_slot();
    m_p.m_constants.emplace_back(s, value);
    m_constant.emplace(bits, s);
    return s;
  }

  void unary(op code, expr_t const &child) {
    m_result = emit(code, slot(child));
  }

  template <class Node> void binary(op code, Node const &v) {
    const auto a = slot(v.expr_lhs());
    const auto b = slot(v.expr_rhs());
    m_result = emit(code, a, b);
  }

  scalar_program &m_p;
  std::unordered_map<expr_t, std::uint32_t, expr_hash> m_slot;
  std::unordered_map<std::uint64_t, std::uint32_t> m_constant;
  std::uint32_t m_result{0};
};

scalar_program::scalar_program(std::vector<expr_t> const &outputs,
                               std::vector<expr_t> const &inputs,
                               std::vector<expr_t> const &parameters,
                               undefined_policy<double> const &policy)
    : m_kernel(policy) {
  scalar_program_compiler compiler(*this);
  for (auto const &symbol : inputs)
    compiler.add_input(symbol);
  m_inputs = inputs.size();
  for (auto const &symbol : parameters)
    m_parameters.push_back(compiler.add_input(symbol));
  for (auto const &expr : outputs)
    m_outputs.push_back(compiler.slot(expr));
}

namespace {

constexpr std::size_t block = 256;

// Piecewise instructions and the functions with a restricted domain go
// through the kernel, as in scalar_evaluator.
void run(scalar_program::instruction const &in, double *w, std::size_t stride,
         std::size_t m, piecewise_kernel<double> const &kernel) {
  using op = scalar_program::op;
  double *d = w + in.dst * stride;
  double const *a = w + in.a * stride;
  double const *b = w + in.b * stride;
  double const *c = w + in.c * stride;
  switch (in.code) {
  case op::add:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = a[i] + b[i];
    break;
  case op::mul:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = a[i] * b[i];
    break;
  case op::neg:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = -a[i];
    break;
  case op::pow:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.pow(a[i], b[i]);
    break;
  case op::sin:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::sin(a[i]);
    break;
  case op::cos:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::cos(a[i]);
    break;
  case op::tan:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::tan(a[i]);
    break;
  case op::asin:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.asin(a[i]);
    break;
  case op::acos:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.acos(a[i]);
    break;
  case op::atan:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::atan(a[i]);
    break;
  case op::sqrt:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.sqrt(a[i]);
    break;
  case op::log:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.log(a[i]);
    break;
  case op::exp:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::exp(a[i]);
    break;
  case op::sinh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::sinh(a[i]);
    break;
  case op::cosh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::cosh(a[i]);
    break;
  case op::tanh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::tanh(a[i]);
    break;
  case op::asinh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::asinh(a[i]);
    break;
  case op::acosh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.acosh(a[i]);
    break;
  case op::atanh:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.atanh(a[i]);
    break;
  case op::hypot1:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = std::hypot(a[i], 1.0);
    break;
  case op::sign:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.sign(a[i]);
    break;
  case op::abs:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.abs(a[i]);
    break;
  case op::lt:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.lt(a[i], b[i]);
    break;
  case op::gt:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.gt(a[i], b[i]);
    break;
  case op::le:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.le(a[i], b[i]);
    break;
  case op::ge:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.ge(a[i], b[i]);
    break;
  case op::eq:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.eq(a[i], b[i]);
    break;
  case op::ne:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.ne(a[i], b[i]);
    break;
  case op::max:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.max(a[i], b[i]);
    break;
  case op::min:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.min(a[i], b[i]);
    break;
  case op::select:
    for (std::size_t i = 0; i < m; ++i)
      d[i] = kernel.select(a[i], [&] { return b[i]; }, [&] { return c[i]; });
    break;
  }
}

// All instructions on m points of the block in `w`; false if one threw. Only
// the policy throws in run(), and it may have been asked about an arm that no
// point selects: the caller then evaluates the block lazily.
bool run_eagerly(std::span<scalar_program::instruction const> code, double *w,
                 std::size_t stride, std::size_t m,
                 piecewise_kernel<double> const &kernel) {
  try {
    for (auto const &instr : code)
      run(instr, w, stride, m, kernel);
  } catch (...) {
    return false;
  }
  return true;
}

// Number of operands an instruction reads, in the order a, b, c.
constexpr int operand_count(scalar_program::op code) noexcept {
  using op = scalar_program::op;
  switch (code) {
  case op::neg:
  case op::sin:
  case op::cos:
  case op::tan:
  case op::asin:
  case op::acos:
  case op::atan:
  case op::sqrt:
  case op::log:
  case op::exp:
  case op::sinh:
  case op::cosh:
  case op::tanh:
  case op::asinh:
  case op::acosh:
  case op::atanh:
  case op::hypot1:
  case op::sign:
  case op::abs:
    return 1;
  case op::select:
    return 3;
  default:
    return 2;
  }
}

/// Evaluates a program at single points of a block the way scalar_evaluator
/// evaluates the expressions: a select reads its condition and then only the
/// arm the kernel selects. Used for a block whose eager pass threw, since that
/// pass computes both arms and asks the policy about the unselected one too.
class lazy_point_evaluator {
public:
  using instruction = scalar_program::instruction;

  lazy_point_evaluator(std::span<instruction const> code, std::size_t slots,
                       piecewise_kernel<double> const &kernel)
      : m_code(code), m_kernel(kernel), m_producer(slots, none),
        m_known(slots) {
    for (std::size_t k = 0; k < code.size(); ++k)
      m_producer[code[k].dst] = static_cast<std::uint32_t>(k);
  }

  /// Computes the `outputs` slots at point i of the workspace `w`, in which
  /// slot s of point i is w[s * stride + i] and only slots that no instruction
  /// writes (inputs, parameters, constants) are set.
  void evaluate(std::span<std::uint32_t const> outputs, double *w,
                std::size_t stride, std::size_t i) {
    m_point = w + i;
    m_stride = stride;
    for (std::size_t s = 0; s < m_known.size(); ++s)
      m_known[s] = static_cast<char>(m_producer[s] == none);
    for (const auto s : outputs)
      demand(s);
  }

private:
  static constexpr std::uint32_t none = ~std::uint32_t{0};

  // Without recursion: long chains of sums would otherwise be deep.
  void demand(std::uint32_t slot) {
    m_pending.assign(1, slot);
    while (!m_pending.empty()) {
      const auto s = m_pending.back();
      if (m_known[s]) {
        m_pending.pop_back();
      } else if (const auto missing = compute(m_code[m_producer[s]])) {
        m_pending.push_back(*missing);
      } else {
        m_known[s] = 1;
        m_pending.pop_back();
      }
    }
  }

  // Computes the instruction's slot, or returns an operand it still needs.
  std::optional<std::uint32_t> compute(instruction const &in) {
    if (in.code == scalar_program::op::select)
      return compute_select(in);
    const std::uint32_t operands[] = {in.a, in.b, in.c};
    for (int k = 0; k < operand_count(in.code); ++k)
      if (!m_known[operands[k]])
        return operands[k];
    run(in, m_point, m_stride, 1, m_kernel);
    return std::nullopt;
  }

  std::optional<std::uint32_t> compute_select(instruction const &in) {
    if (!m_known[in.a])
      return in.a;
    std::optional<std::uint32_t> missing;
    auto arm = [&](std::uint32_t s) {
      if (!m_known[s])
        missing = s;
      return value(s);
    };
    const double result = m_kernel.select(
        value(in.a), [&] { return arm(in.b); }, [&] { return arm(in.c); });
    if (!missing)
      m_point[in.dst * m_stride] = result;
    return missing;
  }

  [[nodiscard]] double value(std::uint32_t s) const {
    return m_point[s * m_stride];
  }

  std::span<instruction const> m_code;
  piecewise_kernel<double> const &m_kernel;
  std::vector<std::uint32_t> m_producer;
  std::vector<char> m_known;
  std::vector<std::uint32_t> m_pending;
  double *m_point{nullptr};
  std::size_t m_stride{0};
};

} // namespace

void scalar_program::evaluate(std::span<double const> in, std::size_t n,
                              std::span<double> out,
                              std::span<double const> parameters) const {
  if (in.size() != m_inputs * n || out.size() != m_outputs.size() * n ||
      parameters.size() != m_parameters.size())
    throw std::invalid_argument("scalar_program::evaluate: span sizes do not "
                                "match the inputs, outputs, parameters and "
                                "points");
  if (n == 0)
    return;
  // One slot holds the points of a block; few points need a small workspace.
  const std::size_t stride = std::min(block, n);
  std::vector<double> w(m_slots * stride);
  for (auto const &[s, value] : m_constants)
    std::fill_n(w.begin() + static_cast<std::ptrdiff_t>(s * stride), stride,
                value);
  for (std::size_t k = 0; k < m_parameters.size(); ++k)
    std::fill_n(w.begin() +
                    static_cast<std::ptrdiff_t>(m_parameters[k] * stride),
                stride, parameters[k]);
  std::optional<lazy_point_evaluator> lazy;
  for (std::size_t first = 0; first < n; first += stride) {
    const std::size_t m = std::min(stride, n - first);
    for (std::size_t k = 0; k < m_inputs; ++k)
      std::copy_n(in.begin() + static_cast<std::ptrdiff_t>(k * n + first), m,
                  w.begin() + static_cast<std::ptrdiff_t>(k * stride));
    if (!run_eagerly(m_code, w.data(), stride, m, m_kernel)) {
      if (!lazy)
        lazy.emplace(m_code, m_slots, m_kernel);
      for (std::size_t i = 0; i < m; ++i)
        lazy->evaluate(m_outputs, w.data(), stride, i);
    }
    for (std::size_t j = 0; j < m_outputs.size(); ++j)
      std::copy_n(w.begin() +
                      static_cast<std::ptrdiff_t>(m_outputs[j] * stride),
                  m, out.begin() + static_cast<std::ptrdiff_t>(j * n + first));
  }
}

std::vector<double>
scalar_program::operator()(std::span<double const> point,
                           std::span<double const> parameters) const {
  std::vector<double> out(m_outputs.size());
  evaluate(point, 1, out, parameters);
  return out;
}

} // namespace numsim::cas
