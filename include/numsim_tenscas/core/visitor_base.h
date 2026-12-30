#ifndef VISITOR_BASE_H
#define VISITOR_BASE_H

#include <cassert>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/node_fields.h>
#include <numsim_tenscas/numsim_tenscas_type_traits.h>
#include <numsim_tenscas/type_list.h>

namespace numsim::tenscas {

// ---------------- returning visitor ----------------
// ReturnT is something like expression_holder<scalar_expression>
template <typename ReturnT, typename... Types> class visitor_return;

template <typename ReturnT, typename T> class visitor_return<ReturnT, T> {
public:
  using return_type = ReturnT;
  virtual ~visitor_return() = default;
  virtual return_type operator()(T const &visitable) = 0;
};

template <typename ReturnT, typename T, typename... Types>
class visitor_return<ReturnT, T, Types...>
    : public visitor_return<ReturnT, Types...> {
public:
  using return_type = ReturnT;
  using visitor_return<ReturnT, Types...>::operator();
  ~visitor_return() override = default;
  virtual return_type operator()(T const &visitable) = 0;
};

// ---------------- mutating visitor ----------------
template <typename... Types> class visitor;

template <typename T> class visitor<T> {
public:
  virtual ~visitor() = default;
  virtual void operator()(T &visitable) = 0;
};

template <typename T, typename... Types>
class visitor<T, Types...> : public visitor<Types...> {
public:
  using visitor<Types...>::operator();
  ~visitor() override = default;
  virtual void operator()(T &visitable) = 0;
};

// ---------------- const-node visitor (stateful visitor) ----------------
template <typename... Types> class visitor_const;

template <typename T> class visitor_const<T> {
public:
  virtual ~visitor_const() = default;
  virtual void operator()(T const &visitable) = 0;
};

template <typename T, typename... Types>
class visitor_const<T, Types...> : public visitor_const<Types...> {
public:
  using visitor_const<Types...>::operator();
  ~visitor_const() override = default;
  virtual void operator()(T const &visitable) = 0;
};

// ---------------- visitable / visitable_impl ----------------
template <typename Base, typename... Types> class visitable : public Base {
public:
  using return_type = expression_holder<Base>;
  using expr_holder_t = expression_holder<Base>;
  using node_interface_t = visitable;

  using Base::Base;
  template <typename... Args>
  visitable(Args &&...args) : Base(std::forward<Args>(args)...) {}
  visitable() {}
  ~visitable() override = default;

  virtual void accept(visitor<Types...> &v) = 0;
  virtual void accept(visitor_const<Types...> &v) const = 0;

  // NOTE: visitor_return now needs ReturnT explicitly
  virtual return_type
  accept(visitor_return<return_type, Types...> &v) const = 0;

  // T for a scaled term c*T, which a sum pairs with T; null for every other
  // node.
  [[nodiscard]] virtual expr_holder_t const *scaled_term_core() const noexcept {
    return nullptr;
  }

  // u for a negation -(u); null for every other node.
  [[nodiscard]] virtual expr_holder_t const *negated_term() const noexcept {
    return nullptr;
  }
};

template <typename Base, typename Derived, typename... Types>
class visitable_impl : public visitable<Base, Types...> {
public:
  using return_type = typename visitable<Base, Types...>::return_type;
  using expr_holder_t = expression_holder<Base>;
  using concrete_node_t = Derived;

  template <typename... Args>
  visitable_impl(Args &&...args)
      : visitable<Base, Types...>(std::forward<Args>(args)...) {}
  visitable_impl() = default;
  using visitable<Base, Types...>::visitable;
  ~visitable_impl() override = default;

  void accept(visitor<Types...> &v) override {
    v(static_cast<Derived &>(*this));
  }

  void accept(visitor_const<Types...> &v) const override {
    v(static_cast<Derived const &>(*this));
  }

  return_type accept(visitor_return<return_type, Types...> &v) const override {
    return v(static_cast<Derived const &>(*this));
  }

  [[nodiscard]] static type_id get_id() noexcept {
    return get_index<typename get_derived<Derived>::derived_type, Base>::index;
  }

  [[nodiscard]] type_id id() const noexcept override { return get_id(); }

protected:
  // The node's own == and < compare its operands; its declared fields
  // (node_fields.h) are compared here, so no node compares only operands.
  bool equals_same_type(expression const &rhs) const override {
    assert(dynamic_cast<Derived const *>(&rhs) != nullptr);
    auto const &l = static_cast<Derived const &>(*this);
    auto const &r = static_cast<Derived const &>(rhs);
    return detail::fields_equal(l, r) && l == r;
  }

  bool less_than_same_type(expression const &rhs) const override {
    assert(dynamic_cast<Derived const *>(&rhs) != nullptr);
    auto const &l = static_cast<Derived const &>(*this);
    auto const &r = static_cast<Derived const &>(rhs);
    // Fields first, then operands: one pass compares each operand once, so
    // a nested term costs linear time, not one doubling per level.
    if (!detail::fields_equal(l, r))
      return detail::fields_less(l, r);
    return l < r;
  }

  // Folds the declared fields into a hash, after the id and operands.
  void hash_fields(hash_t &seed) const {
    detail::hash_fields(seed, static_cast<Derived const &>(*this));
  }
};

} // namespace numsim::tenscas

#endif // VISITOR_BASE_H
