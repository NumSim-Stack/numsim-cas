#ifndef SWEEP_LIBRARY_BUILDER_H
#define SWEEP_LIBRARY_BUILDER_H

#include "expression_recipe.h"
#include "shadow_evaluator.h"

#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::tenscas::sweep {

using scalar_holder = expression_holder<scalar_expression>;
using t2s_holder = expression_holder<tensor_to_scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;
using library_value = std::variant<scalar_holder, t2s_holder, tensor_holder>;

inline std::string print(library_value const &v) {
  // By value: the tensor overload takes a non-const holder.
  return std::visit([](auto e) { return to_string(e); }, v);
}

// The leaves of the library side: symbols and constants by leaf id.
class library_leaves {
public:
  using assumption = std::function<void(scalar_holder &)>;

  // assume states the symbol's facts; kept so a re-declared symbol can get
  // the same ones.
  void scalar_symbol(std::string const &id, assumption assume = {}) {
    auto s = make_expression<scalar>(id);
    if (assume)
      assume(s);
    m_leaves[id] = s;
    m_scalars[id] = {s, std::move(assume)};
  }

  void tensor_symbol(std::string const &id) {
    auto t = make_expression<tensor>(id, 3, 2);
    m_leaves[id] = t;
    m_tensors[id] = t;
  }

  void constant(std::string const &id, scalar_holder value) {
    m_leaves[id] = std::move(value);
  }

  [[nodiscard]] library_value const &at(std::string const &id) const {
    auto const it = m_leaves.find(id);
    if (it == m_leaves.end())
      throw std::invalid_argument("library: unknown leaf " + id);
    return it->second;
  }

  struct scalar_entry {
    scalar_holder symbol;
    assumption assume;
  };
  [[nodiscard]] auto const &scalars() const { return m_scalars; }
  [[nodiscard]] auto const &tensors() const { return m_tensors; }

private:
  std::map<std::string, library_value> m_leaves;
  std::map<std::string, scalar_entry> m_scalars;
  std::map<std::string, tensor_holder> m_tensors;
};

// The public operators and functions per operation tag and operand domains.
class library_operations {
public:
  using function = std::function<library_value(std::span<const library_value>)>;

  // Registers f for operands of the holder types Args, in that order.
  template <class... Args, class F> void define(std::string const &op, F f) {
    m_functions[op + key_of<Args...>()] =
        [f](std::span<const library_value> a) -> library_value {
      return call<F, Args...>(f, a, std::index_sequence_for<Args...>{});
    };
  }

  [[nodiscard]] function const *
  find(std::string const &op, std::span<const library_value> args) const {
    std::string k = op;
    for (auto const &a : args)
      k += "/" + std::to_string(a.index());
    auto const it = m_functions.find(k);
    return it == m_functions.end() ? nullptr : &it->second;
  }

private:
  template <class... Args> static std::string key_of() {
    return (std::string{} + ... +
            ("/" + std::to_string(library_value{Args{}}.index())));
  }

  template <class F, class... Args, std::size_t... I>
  static library_value call(F const &f, std::span<const library_value> a,
                            std::index_sequence<I...>) {
    return f(std::get<Args>(a[I])...);
  }

  std::map<std::string, function> m_functions;
};

// Builds the expression a recipe asks for through the public interface.
class library_builder final : public recipe_interpreter<library_value> {
public:
  library_builder(library_leaves const &leaves,
                  library_operations const &operations)
      : m_leaves(leaves), m_operations(operations) {}

  [[nodiscard]] library_value
  interpret(expression_recipe const &recipe) const override {
    if (recipe.is_leaf())
      return m_leaves.at(recipe.op);
    std::vector<library_value> args;
    for (auto const &a : recipe.args)
      args.push_back(interpret(a));
    auto const *f = m_operations.find(recipe.op, args);
    if (!f)
      throw std::invalid_argument("library: no operation for " +
                                  recipe.to_string());
    return (*f)(args);
  }

  [[nodiscard]] library_leaves const &leaves() const { return m_leaves; }

private:
  library_leaves const &m_leaves;
  library_operations const &m_operations;
};

// The value of a built expression at a sample point, through the library's
// evaluators.
class library_evaluator {
public:
  explicit library_evaluator(library_leaves const &leaves) : m_leaves(leaves) {}

  [[nodiscard]] components evaluate(library_value const &value,
                                    sample_point const &point) const {
    return std::visit([&](auto const &e) { return evaluate(e, point); }, value);
  }

  [[nodiscard]] components evaluate(scalar_holder const &e,
                                    sample_point const &point) const {
    scalar_evaluator<double> ev;
    for (auto const &[id, entry] : m_leaves.scalars())
      ev.set(entry.symbol, point.symbols.at(id).front());
    return {ev.apply(e)};
  }

  [[nodiscard]] components evaluate(t2s_holder const &e,
                                    sample_point const &point) const {
    tensor_to_scalar_evaluator<double> ev;
    bind(ev, point);
    return {ev.apply(e)};
  }

  [[nodiscard]] components evaluate(tensor_holder const &e,
                                    sample_point const &point) const {
    tensor_evaluator<double> ev;
    bind(ev, point);
    auto const data = ev.apply(e);
    std::size_t n = 1;
    for (std::size_t r = 0; r < data->rank(); ++r)
      n *= data->dim();
    return {data->raw_data(), data->raw_data() + n};
  }

private:
  template <class Evaluator>
  void bind(Evaluator &ev, sample_point const &point) const {
    for (auto const &[id, entry] : m_leaves.scalars())
      ev.set_scalar(entry.symbol, point.symbols.at(id).front());
    for (auto const &[id, symbol] : m_leaves.tensors()) {
      auto data = std::make_shared<tensor_data<double, 3, 2>>();
      auto const &c = point.symbols.at(id);
      std::copy(c.begin(), c.end(), data->raw_data());
      ev.set(symbol, std::move(data));
    }
  }

  library_leaves const &m_leaves;
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_LIBRARY_BUILDER_H
