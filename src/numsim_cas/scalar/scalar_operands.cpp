#include <numsim_cas/scalar/scalar_operands.h>

#include <ranges>
#include <string>
#include <type_traits>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

namespace numsim::cas {

namespace {

using expr_t = expression_holder<scalar_expression>;

class operand_collector final : public scalar_visitor_const_t {
public:
  std::vector<expr_t> result;

  void operator()(scalar const &) override {}
  void operator()(scalar_zero const &) override {}
  void operator()(scalar_one const &) override {}
  void operator()(scalar_constant const &) override {}
  void operator()(scalar_add const &v) override { n_ary(v); }
  void operator()(scalar_mul const &v) override { n_ary(v); }
  void operator()(scalar_negative const &v) override { unary(v); }
  void operator()(scalar_named_expression const &v) override { unary(v); }
  void operator()(scalar_sin const &v) override { unary(v); }
  void operator()(scalar_cos const &v) override { unary(v); }
  void operator()(scalar_tan const &v) override { unary(v); }
  void operator()(scalar_asin const &v) override { unary(v); }
  void operator()(scalar_acos const &v) override { unary(v); }
  void operator()(scalar_atan const &v) override { unary(v); }
  void operator()(scalar_sqrt const &v) override { unary(v); }
  void operator()(scalar_log const &v) override { unary(v); }
  void operator()(scalar_exp const &v) override { unary(v); }
  void operator()(scalar_sign const &v) override { unary(v); }
  void operator()(scalar_abs const &v) override { unary(v); }
  void operator()(scalar_sinh const &v) override { unary(v); }
  void operator()(scalar_cosh const &v) override { unary(v); }
  void operator()(scalar_tanh const &v) override { unary(v); }
  void operator()(scalar_pow const &v) override { binary(v); }
  void operator()(scalar_lt const &v) override { binary(v); }
  void operator()(scalar_gt const &v) override { binary(v); }
  void operator()(scalar_le const &v) override { binary(v); }
  void operator()(scalar_ge const &v) override { binary(v); }
  void operator()(scalar_eq const &v) override { binary(v); }
  void operator()(scalar_ne const &v) override { binary(v); }
  void operator()(scalar_max const &v) override { binary(v); }
  void operator()(scalar_min const &v) override { binary(v); }
  void operator()(scalar_if_then_else const &v) override {
    result = {v.expr_cond(), v.expr_then(), v.expr_else()};
  }

private:
  // The order of scalar_rebuild_visitor, which with_operands relies on.
  template <class Node> void n_ary(Node const &v) {
    if (v.coeff().is_valid())
      result.push_back(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values)
      result.push_back(child);
  }
  template <class Node> void unary(Node const &v) { result = {v.expr()}; }
  template <class Node> void binary(Node const &v) {
    result = {v.expr_lhs(), v.expr_rhs()};
  }
};

// Rebuilds a node from new operands, in the positions operand_collector gives.
class operand_replacer final : public scalar_visitor_const_t {
public:
  explicit operand_replacer(std::span<expr_t const> ops) : m_ops(ops) {}
  expr_t result;

  void operator()(scalar const &) override {}
  void operator()(scalar_zero const &) override {}
  void operator()(scalar_one const &) override {}
  void operator()(scalar_constant const &) override {}
  void operator()(scalar_add const &) override {
    for (auto const &op : m_ops)
      result += op;
  }
  void operator()(scalar_mul const &) override {
    for (auto const &op : m_ops)
      result *= op;
  }
  void operator()(scalar_negative const &) override { result = -m_ops[0]; }
  void operator()(scalar_named_expression const &v) override {
    result = make_expression<scalar_named_expression>(std::string(v.name()),
                                                      m_ops[0]);
  }
  void operator()(scalar_sin const &) override { result = sin(m_ops[0]); }
  void operator()(scalar_cos const &) override { result = cos(m_ops[0]); }
  void operator()(scalar_tan const &) override { result = tan(m_ops[0]); }
  void operator()(scalar_asin const &) override { result = asin(m_ops[0]); }
  void operator()(scalar_acos const &) override { result = acos(m_ops[0]); }
  void operator()(scalar_atan const &) override { result = atan(m_ops[0]); }
  void operator()(scalar_sqrt const &) override { result = sqrt(m_ops[0]); }
  void operator()(scalar_log const &) override { result = log(m_ops[0]); }
  void operator()(scalar_exp const &) override { result = exp(m_ops[0]); }
  void operator()(scalar_sign const &) override { result = sign(m_ops[0]); }
  void operator()(scalar_abs const &) override { result = abs(m_ops[0]); }
  void operator()(scalar_sinh const &) override { result = sinh(m_ops[0]); }
  void operator()(scalar_cosh const &) override { result = cosh(m_ops[0]); }
  void operator()(scalar_tanh const &) override { result = tanh(m_ops[0]); }
  void operator()(scalar_pow const &) override {
    result = pow(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_lt const &) override {
    result = lt(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_gt const &) override {
    result = gt(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_le const &) override {
    result = le(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_ge const &) override {
    result = ge(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_eq const &) override {
    result = eq(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_ne const &) override {
    result = ne(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_max const &) override {
    result = max(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_min const &) override {
    result = min(m_ops[0], m_ops[1]);
  }
  void operator()(scalar_if_then_else const &) override {
    result = if_then_else(m_ops[0], m_ops[1], m_ops[2]);
  }

private:
  std::span<expr_t const> m_ops;
};

// Copy-constructs each node, keeping its assumptions, payload and cached hash,
// and replaces its operands by their copies.
class node_copier final : public scalar_visitor_const_t {
public:
  expr_t result;

#define NUMSIM_CAS_COPY_NODE(T)                                                \
  void operator()(T const &v) override { copy(v); }
  NUMSIM_CAS_SCALAR_NODE_LIST(NUMSIM_CAS_COPY_NODE, NUMSIM_CAS_COPY_NODE)
#undef NUMSIM_CAS_COPY_NODE

private:
  template <class Node> void copy(Node const &v) {
    if constexpr (std::is_same_v<Node, scalar_zero>) {
      result = get_scalar_zero();
      return;
    } else if constexpr (std::is_same_v<Node, scalar_one>) {
      result = get_scalar_one();
      return;
    } else if constexpr (std::is_same_v<Node, scalar>) {
      // Symbols are not copyable; a new one with the same name is equal.
      auto e{make_expression<scalar>(v.name())};
      e.data()->assumptions() = v.assumptions();
      result = std::move(e);
    } else {
      auto e{make_expression<Node>(v)};
      auto &n{e.template get<Node>()};
      if constexpr (requires { n.symbol_map(); }) {
        if (n.coeff().is_valid())
          n.coeff() = deep_copy(n.coeff());
        auto old{std::move(n.symbol_map())};
        n.symbol_map().clear();
        for (auto const &child : old | std::views::values) {
          auto c{deep_copy(child)};
          n.symbol_map().emplace(c, c);
        }
      } else if constexpr (requires { n.expr_cond(); }) {
        n.expr_cond() = deep_copy(n.expr_cond());
        n.expr_then() = deep_copy(n.expr_then());
        n.expr_else() = deep_copy(n.expr_else());
      } else if constexpr (requires { n.expr_lhs(); }) {
        n.expr_lhs() = deep_copy(n.expr_lhs());
        n.expr_rhs() = deep_copy(n.expr_rhs());
      } else if constexpr (requires { n.expr(); }) {
        n.expr() = deep_copy(n.expr());
      }
      result = std::move(e);
    }
  }
};

} // namespace

expr_t deep_copy(expr_t const &expr) {
  if (!expr.is_valid())
    throw invalid_expression_error("deep_copy: invalid expression");
  node_copier c;
  expr.get<scalar_visitable_t>().accept(c);
  return std::move(c.result);
}

std::vector<expr_t> operands(expr_t const &expr) {
  if (!expr.is_valid())
    throw invalid_expression_error("operands: invalid expression");
  operand_collector c;
  expr.get<scalar_visitable_t>().accept(c);
  return std::move(c.result);
}

expr_t with_operands(expr_t const &expr, std::span<expr_t const> ops) {
  if (!expr.is_valid())
    throw invalid_expression_error("with_operands: invalid expression");
  const bool n_ary = is_same<scalar_add>(expr) || is_same<scalar_mul>(expr);
  if (n_ary && ops.empty())
    throw invalid_expression_error("with_operands: a sum or product needs "
                                   "an operand");
  if (!n_ary && ops.size() != operands(expr).size())
    throw invalid_expression_error("with_operands: wrong number of operands");
  if (ops.empty())
    return expr;
  operand_replacer r(ops);
  expr.get<scalar_visitable_t>().accept(r);
  return std::move(r.result);
}

} // namespace numsim::cas
