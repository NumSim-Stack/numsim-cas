#ifndef SCALAR_LATEX_PRINTER_H
#define SCALAR_LATEX_PRINTER_H

#include <numsim_tenscas/latex_printer_base.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_functions.h>

namespace numsim::tenscas {

template <typename StreamType>
class scalar_latex_printer final
    : public scalar_visitor_const_t,
      public latex_printer_base<scalar_latex_printer<StreamType>, StreamType> {
public:
  using base = latex_printer_base<scalar_latex_printer<StreamType>, StreamType>;
  using expr_t = expression_holder<scalar_expression>;
  using base_visitor = scalar_visitor_const_t;
  using base::begin;
  using base::end;
  using base::print_unary;

  explicit scalar_latex_printer(
      StreamType &out, latex_config const &cfg = latex_config::default_config(),
      print_order const &order = default_print_order())
      : base(out, cfg, order) {}

  scalar_latex_printer(scalar_latex_printer const &) = delete;
  scalar_latex_printer(scalar_latex_printer &&) = delete;
  const scalar_latex_printer &operator=(scalar_latex_printer const &) = delete;

  void apply(expression_holder<scalar_expression> const &expr,
             Precedence parent_precedence = Precedence::None);

  void operator()(scalar const &visitable) override;
  void operator()(scalar_named_expression const &visitable) override;
  void operator()(scalar_constant const &visitable) override;
  void operator()(scalar_one const &visitable) override;
  void operator()(scalar_zero const &visitable) override;
  void operator()(scalar_mul const &visitable) override;
  void operator()(scalar_add const &visitable) override;
  void operator()(scalar_negative const &visitable) override;
  void operator()(scalar_log const &visitable) override;
  void operator()(scalar_sqrt const &visitable) override;
  void operator()(scalar_exp const &visitable) override;
  void operator()(scalar_sinh const &visitable) override;
  void operator()(scalar_cosh const &visitable) override;
  void operator()(scalar_tanh const &visitable) override;
  void operator()(scalar_asinh const &visitable) override;
  void operator()(scalar_acosh const &visitable) override;
  void operator()(scalar_atanh const &visitable) override;
  void operator()(scalar_hypot1 const &visitable) override;
  void operator()(scalar_sign const &visitable) override;
  void operator()(scalar_abs const &visitable) override;
  void operator()(scalar_pow const &visitable) override;
  void operator()(scalar_tan const &visitable) override;
  void operator()(scalar_sin const &visitable) override;
  void operator()(scalar_cos const &visitable) override;
  void operator()(scalar_atan const &visitable) override;
  void operator()(scalar_asin const &visitable) override;
  void operator()(scalar_acos const &visitable) override;

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  void operator()(scalar_lt const &visitable) override;
  void operator()(scalar_gt const &visitable) override;
  void operator()(scalar_le const &visitable) override;
  void operator()(scalar_ge const &visitable) override;
  void operator()(scalar_eq const &visitable) override;
  void operator()(scalar_ne const &visitable) override;

  // ─── Min / max (#137) ────────────────────────────────────────────
  void operator()(scalar_max const &visitable) override;
  void operator()(scalar_min const &visitable) override;

  // ─── if_then_else (#135) ─────────────────────────────────────────
  void operator()(scalar_if_then_else const &visitable) override;

  template <class T> void operator()([[maybe_unused]] T const &visitable) {
    static_assert(sizeof(T) == 0,
                  "scalar_latex_printer: missing overload for this node type");
  }

private:
  Precedence m_parent_precedence{Precedence::None};
  using base::m_config;
  using base::m_first_term;
  using base::m_out;
};

} // namespace numsim::tenscas

#endif // SCALAR_LATEX_PRINTER_H
