#ifndef SCALAR_EXPRESSION_H
#define SCALAR_EXPRESSION_H

#include <numsim_tenscas/core/expression.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/scalar/scalar_visitor_typedef.h>

namespace numsim::tenscas {

class scalar_expression : public expression {
public:
  using expr_t = scalar_expression;
  using visitor_t = scalar_visitor_t;
  using visitor_const_t = scalar_visitor_const_t;

  template <typename... Args>
  requires(sizeof...(Args) != 1 ||
           !std::is_same_v<std::remove_cvref_t<Args>..., scalar_expression>)
  scalar_expression(Args &&...args) : expression(std::forward<Args>(args)...) {}
  scalar_expression(scalar_expression const &data)
      : expression(static_cast<expression const &>(data)) {}
  scalar_expression(scalar_expression &&data) noexcept(false)
      : expression(std::move(static_cast<expression &&>(data))) {}
  ~scalar_expression() override = default;

protected:
  [[nodiscard]] std::size_t domain_tag() const noexcept final { return 0; }

public:
  const scalar_expression &operator=(scalar_expression const &) = delete;
};

template <class T>
concept scalar_expr_holder =
    requires { typename std::remove_cvref_t<T>::expr_type; } &&
    std::is_base_of_v<scalar_expression,
                      typename std::remove_cvref_t<T>::expr_type>;

expression_holder<scalar_expression>
tag_invoke(detail::neg_fn, std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &e);

} // namespace numsim::tenscas

#endif // SCALAR_EXPRESSION_H
