#include <numsim_cas/core/any_number.h>

#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_cas/tensor/visitors/tensor_rebuild_visitor.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_rebuild_visitor.h>

#include <cmath>
#include <variant>

namespace numsim::cas {

namespace {

class scalar_number_search final : public scalar_rebuild_visitor {
public:
  explicit scalar_number_search(number_predicate pred) : m_pred(pred) {}

  expr_holder_t apply(expr_holder_t const &expr) override {
    if (auto value = domain_traits<scalar_expression>::try_numeric(expr)) {
      found |= m_pred(*value);
      return expr;
    }
    return scalar_rebuild_visitor::apply(expr);
  }

  bool found = false;

private:
  number_predicate m_pred;
};

class tensor_number_search final : public tensor_rebuild_visitor {
public:
  explicit tensor_number_search(number_predicate pred) : m_pred(pred) {}

  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    found |= any_number(expr, m_pred);
    return expr;
  }
  t2s_holder_t apply_t2s(t2s_holder_t const &expr) override {
    found |= any_number(expr, m_pred);
    return expr;
  }

  bool found = false;

private:
  number_predicate m_pred;
};

class t2s_number_search final : public tensor_to_scalar_rebuild_visitor {
public:
  explicit t2s_number_search(number_predicate pred) : m_pred(pred) {}

  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    found |= any_number(expr, m_pred);
    return expr;
  }
  tensor_holder_t apply_tensor(tensor_holder_t const &expr) override {
    found |= any_number(expr, m_pred);
    return expr;
  }

  bool found = false;

private:
  number_predicate m_pred;
};

template <class Search, class Holder>
bool search(Holder const &expr, number_predicate pred) {
  Search visitor(pred);
  visitor.apply(expr);
  return visitor.found;
}

} // namespace

template <>
bool any_number(expression_holder<scalar_expression> const &expr,
                number_predicate pred) {
  return search<scalar_number_search>(expr, pred);
}

template <>
bool any_number(expression_holder<tensor_expression> const &expr,
                number_predicate pred) {
  return search<tensor_number_search>(expr, pred);
}

template <>
bool any_number(expression_holder<tensor_to_scalar_expression> const &expr,
                number_predicate pred) {
  return search<t2s_number_search>(expr, pred);
}

bool is_non_finite(scalar_number const &value) {
  auto const *d = std::get_if<double>(&value.raw());
  return d != nullptr && !std::isfinite(*d);
}

} // namespace numsim::cas
