#ifndef TENSOR_PRINTER_H
#define TENSOR_PRINTER_H

#include <numsim_cas/core/print_mul_fractions.h>
#include <numsim_cas/printer_base.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/visitors/scalar_printer.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_io.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

#include <algorithm>
#include <string>
#include <vector>

namespace numsim::cas {

/**
 * @brief Class for printing scalar expressions with correct precedence and
 * formatting.
 *
 * @tparam ValueType The type of the scalar values.
 * @tparam StreamType The type of the output stream.
 */
template <typename StreamType>
class tensor_printer final
    : public tensor_visitor_const_t,
      public printer_base<tensor_printer<StreamType>, StreamType> {
public:
  using base = printer_base<tensor_printer<StreamType>, StreamType>;
  using expr_t = expression_holder<tensor_expression>;
  using base_visitor = tensor_visitor_const_t;
  using base::begin;
  using base::end;
  using base::print_unary;

  /**
   * @brief Constructor for tensor_printer.
   *
   * @param out The output stream to which expressions will be printed.
   */
  explicit tensor_printer(StreamType &out,
                          print_order const &order = default_print_order())
      : base(out, order) {}

  // Disable copy and move operations
  tensor_printer(tensor_printer const &) = delete;
  tensor_printer(tensor_printer &&) = delete;
  const tensor_printer &operator=(tensor_printer const &) = delete;

  /**
   * @brief Applies the printer to an expression.
   *
   * @param expr The tensor expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  auto apply(expression_holder<tensor_expression> const &expr,
             [[maybe_unused]] Precedence parent_precedence = Precedence::None) {
    if (!expr.is_valid()) {
      m_out << "<invalid>";
      return;
    }
    m_parent_precedence = parent_precedence;
    static_cast<const tensor_visitable_t &>(expr.get())
        .accept(static_cast<base_visitor &>(*this));
  }

  /**
   * @brief Prints a tensor value.
   *
   * @param visitable The tensor value to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(tensor const &visitable) override {
    m_out << visitable.name();
  }

  /**
   * @brief Prints a identity tensor.
   *
   * @param visitable The idenity tensor to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()([[maybe_unused]] identity_tensor const &visitable) override {
    // Rank-2 identity is the Kronecker delta — print without the rank
    // suffix for the common case. Higher even ranks (rank-4 minor
    // identity etc.) carry the suffix to disambiguate from
    // δ_ij ⊗ δ_kl-style outer products.
    if (visitable.rank() == 2)
      m_out << "I";
    else
      m_out << "I{" << visitable.rank() << "}";
  }

  /**
   * @brief Prints the Levi-Civita symbol.
   *
   * Prints as `eps{N}` where N is the dimension (and rank). The dim
   * suffix is always shown because ε's rank is fixed by dim — so the
   * suffix uniquely identifies the symbol.
   */
  void
  operator()([[maybe_unused]] levi_civita_tensor const &visitable) override {
    m_out << "eps{" << visitable.dim() << "}";
  }

  /**
   * @brief Prints a projection tensor.
   *
   * @param visitable The projection tensor to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()([[maybe_unused]] tensor_projector const &visitable) override {
    tensor_trace_print_visitor perm_trace_printer(visitable);
    auto to_print{perm_trace_printer.apply()};
    m_out << to_print << "{" << visitable.rank() << "}";
  }

  /**
   * @brief Prints a tensor addition expression.
   *
   * @param visitable The tensor addition expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(tensor_add const &visitable) override {
    constexpr auto precedence{Precedence::Addition};
    const auto parent_precedence{m_parent_precedence};

    begin(precedence, parent_precedence);
    bool first{false};
    if (visitable.coeff().is_valid()) {
      apply(visitable.coeff(), precedence);
      first = true;
    }

    for (auto &child :
         this->ordered_terms(visitable.symbol_map() | std::views::values)) {
      if (first && !is_same<tensor_negative>(child)) {
        m_out << "+";
      }
      apply(child, precedence);
      first = true;
    }

    end(precedence, parent_precedence);
  }

  void operator()(tensor_mul const &visitable) override {
    constexpr auto precedence{Precedence::Multiplication};
    const auto parent_precedence{m_parent_precedence};

    begin(precedence, parent_precedence);
    bool first = true;
    if (visitable.coeff().is_valid()) {
      apply(visitable.coeff(), precedence);
      m_out << "*";
    }
    // The stored grouping is printed: a factor that is a product keeps its
    // brackets, P*(b*C) is not (P*b)*C.
    for (auto &child : visitable.data()) {
      if (!first)
        m_out << "*";
      apply(child, nested_factor_precedence);
      first = false;
    }
    end(precedence, parent_precedence);
  }

  /**
   * @brief Prints a tensor negative expression.
   *
   * @param visitable The tensor negative expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(tensor_negative const &visitable) override {
    constexpr auto precedence{Precedence::Negative};
    const auto parent_precedence{m_parent_precedence};

    m_out << "-";
    begin(precedence, parent_precedence);
    apply(visitable.expr(), precedence);
    end(precedence, parent_precedence);
  }

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  void operator()(tensor_if_then_else_scalar const &v) override {
    m_out << "if_then_else(";
    apply(v.expr_cond(), Precedence::None);
    m_out << ",";
    apply(v.expr_then(), Precedence::None);
    m_out << ",";
    apply(v.expr_else(), Precedence::None);
    m_out << ")";
  }

  // ─── if_then_else_t2s (#241) ────────────────────────────────────
  // Sibling of the scalar-cond version; the cond is a t2s expression.
  void operator()(tensor_if_then_else_t2s const &v) override {
    m_out << "if_then_else(";
    apply(v.expr_cond(), Precedence::None);
    m_out << ",";
    apply(v.expr_then(), Precedence::None);
    m_out << ",";
    apply(v.expr_else(), Precedence::None);
    m_out << ")";
  }

  /**
   * @brief Prints an inner product.
   *
   * @param visitable The inner product expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(inner_product_wrapper const &visitable) override {
    constexpr auto precedence{Precedence::Multiplication};
    const auto parent_precedence{m_parent_precedence};

    const auto &indices_lhs{visitable.indices_lhs()};
    const auto &indices_rhs{visitable.indices_rhs()};

    // Projector function notation: P:A → dev(A), sym(A), vol(A), skew(A)
    if (indices_lhs == sequence{3, 4} && indices_rhs == sequence{1, 2} &&
        is_same<tensor_projector>(visitable.expr_lhs())) {
      auto const &proj = visitable.expr_lhs().template get<tensor_projector>();
      if (proj.acts_on_rank() == 2) {
        auto const &sp = proj.space();
        const char *fn = nullptr;
        if (std::holds_alternative<Symmetric>(sp.perm) &&
            std::holds_alternative<DeviatoricTag>(sp.trace))
          fn = "dev";
        else if (std::holds_alternative<Symmetric>(sp.perm) &&
                 std::holds_alternative<AnyTraceTag>(sp.trace))
          fn = "sym";
        else if (std::holds_alternative<Symmetric>(sp.perm) &&
                 std::holds_alternative<VolumetricTag>(sp.trace))
          fn = "vol";
        else if (std::holds_alternative<Skew>(sp.perm) &&
                 std::holds_alternative<AnyTraceTag>(sp.trace))
          fn = "skew";
        if (fn) {
          m_out << fn << "(";
          apply(visitable.expr_rhs(), Precedence::None);
          m_out << ")";
          return;
        }
      }
    }

    // single / double / fourth contraction notation. Each sugar
    // form has a minimum rank requirement on the LHS — without the
    // rank guards the `sequence{...}` initializer-list constructor
    // throws when any computed 1-based index equals 0 (e.g.
    // sequence{rank_lhs - 1, rank_lhs} with rank_lhs == 1 is
    // sequence{0, 1} → out_of_range), masking the actual
    // expression with a print error.
    const auto rank_lhs{call_tensor::rank(visitable.expr_lhs())};

    // single contraction (LHS · RHS): requires rank_lhs >= 1.
    if (rank_lhs >= 1 && indices_lhs == sequence{rank_lhs} &&
        indices_rhs == sequence{1}) {
      begin(precedence, parent_precedence);
      apply(visitable.expr_lhs(), precedence);
      m_out << "*";
      apply(visitable.expr_rhs(), nested_factor_precedence);
      end(precedence, parent_precedence);
      return;
    }

    // double contraction (LHS : RHS): requires rank_lhs >= 2.
    if (rank_lhs >= 2 && indices_lhs == sequence{rank_lhs - 1, rank_lhs} &&
        indices_rhs == sequence{1, 2}) {
      begin(precedence, parent_precedence);
      apply(visitable.expr_lhs(), precedence);
      m_out << ":";
      apply(visitable.expr_rhs(), nested_factor_precedence);
      end(precedence, parent_precedence);
      return;
    }

    // fourth contraction (LHS :: RHS): requires rank_lhs >= 4.
    if (rank_lhs >= 4 &&
        indices_lhs ==
            sequence{rank_lhs - 3, rank_lhs - 2, rank_lhs - 1, rank_lhs} &&
        indices_rhs == sequence{1, 2, 3, 4}) {
      begin(precedence, parent_precedence);
      apply(visitable.expr_lhs(), precedence);
      m_out << "::";
      apply(visitable.expr_rhs(), nested_factor_precedence);
      end(precedence, parent_precedence);
      return;
    }

    m_out << "inner(";
    apply(visitable.expr_lhs(), precedence);
    m_out << indices_lhs;
    m_out << ", ";
    apply(visitable.expr_rhs(), precedence);
    m_out << ", ";
    m_out << indices_rhs;
    m_out << ")";
  }

  /**
   * @brief Prints a permute_indices expression.
   *
   * @param visitable The permute_indices expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(permute_indices_wrapper const &visitable) override {
    auto const &indices_temp = visitable.indices();
    if (indices_temp == sequence{2, 1}) {
      m_out << "trans(";
      apply(visitable.expr());
      m_out << ")";
    } else {
      m_out << "permute_indices(";
      apply(visitable.expr());
      m_out << ", ";
      m_out << visitable.indices();
      m_out << ")";
    }
  }

  /**
   * @brief Prints an outer product.
   *
   * @param visitable The outer product expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(outer_product_wrapper const &visitable) override {
    auto const &indices_temp_lhs = visitable.indices_lhs();
    auto const &indices_temp_rhs = visitable.indices_rhs();

    if (indices_temp_lhs == sequence{1, 4} &&
        indices_temp_rhs == sequence{2, 3}) {
      m_out << "otimesl(";
      apply(visitable.expr_lhs(), Precedence::None);
      m_out << ",";
      apply(visitable.expr_rhs(), Precedence::None);
      m_out << ")";
    } else if (indices_temp_lhs == sequence{1, 3} &&
               indices_temp_rhs == sequence{2, 4}) {
      m_out << "otimesu(";
      apply(visitable.expr_lhs(), Precedence::None);
      m_out << ",";
      apply(visitable.expr_rhs(), Precedence::None);
      m_out << ")";
    } else {
      m_out << "outer(";
      apply(visitable.expr_lhs(), Precedence::None);
      m_out << ", ";
      m_out << indices_temp_lhs;
      // m_out << ", [";
      // base::print_sequence(m_out, indices_temp_lhs, ',');
      // m_out << "]";
      m_out << ", ";
      apply(visitable.expr_rhs(), Precedence::None);
      m_out << ", ";
      m_out << indices_temp_rhs;
      // m_out << ", [";
      // base::print_sequence(m_out, indices_temp_rhs, ',');
      // m_out << "]";
      m_out << ")";
    }
  }

  void
  operator()([[maybe_unused]] simple_outer_product const &visitable) override {
    constexpr auto precedence{Precedence::Multiplication};
    const auto parent_precedence{m_parent_precedence};

    // Only a coefficient makes it a product; outer(...) alone is a call.
    bool const product{visitable.coeff().is_valid()};
    if (product) {
      begin(precedence, parent_precedence);
      apply(visitable.coeff(), precedence);
      m_out << "*";
    }
    bool first = true;
    m_out << "outer(";
    for (auto &child : visitable.data()) {
      if (!first)
        m_out << ",";
      apply(child, precedence);
      first = false;
    }
    m_out << ")";
    if (product)
      end(precedence, parent_precedence);
  }

  //  /**
  //   * @brief Prints a simple outer product expression.
  //   *
  //   * @param visitable The simple outer product expression to be printed.
  //   * @param parent_precedence The precedence of the parent expression.
  //   */

  /**
   * @brief Prints a tensor scalar multiplication expression.
   *
   * @param visitable The tensor scalar multiplication expression to be printed.
   * @param parent_precedence The precedence of the parent expression.
   */
  void operator()(tensor_scalar_mul const &visitable) override {
    constexpr auto precedence{Precedence::Multiplication};
    const auto parent_precedence{m_parent_precedence};

    begin(precedence, parent_precedence);

    using scalar_expr_t = expression_holder<scalar_expression>;
    scalar_printer<StreamType> sp(m_out, m_order);

    // Special case: tensor * pow(base, -exp)  ->  tensor / pow(base, exp)
    if (auto pow_e = is_same_r<scalar_pow>(visitable.expr_lhs())) {
      const auto &p = pow_e->get();

      auto const neg_e = is_same_r<scalar_negative>(p.expr_rhs());
      // A zero base reads back as the divisor only to an exact first power:
      // A/pow(0,2) reads back as A/0, so such a power stays as it is.
      auto const exact_one = [](auto const &n) {
        return n && is_exact(*n) && *n == scalar_number{1};
      };
      bool const zero_stays =
          neg_e && get_scalar_number(p.expr_lhs()) == scalar_number{0} &&
          !exact_one(get_scalar_number(neg_e->get().expr()));
      if (neg_e && !zero_stays) {
        const auto &neg = neg_e->get();
        const scalar_expr_t &exp_pos = neg.expr();
        // positive exponent expression

        // numerator: tensor
        apply(visitable.expr_rhs(), precedence);
        m_out << "/";

        // denominator
        if (const auto number = get_scalar_number(exp_pos)) {
          if (*number == 1) {
            // pow(base,1) -> base
            sp.apply(p.expr_lhs(), Precedence::Division_RHS);
          } else {
            m_out << "pow(";
            sp.apply(p.expr_lhs());
            m_out << ",";
            m_out << *number;
            m_out << ")";
          }
        } else {
          m_out << "pow(";
          sp.apply(p.expr_lhs());
          m_out << ",";
          sp.apply(exp_pos);
          m_out << ")";
        }

        end(precedence, parent_precedence);
        return;
      }
    }

    // tensor * (product of negative powers)  ->  tensor / product
    if (auto denom = reciprocal_factors(visitable.expr_lhs()); !denom.empty()) {
      apply(visitable.expr_rhs(), precedence);
      m_out << "/";
      print_denominator(m_out, denom,
                        [&sp](auto const &e, Precedence p) { sp.apply(e, p); });
      end(precedence, parent_precedence);
      return;
    }

    // scalar
    apply(visitable.expr_lhs(), precedence);
    m_out << "*";
    // tensor
    apply(visitable.expr_rhs(), precedence);

    end(precedence, parent_precedence);
  }

  // The denominator of a product of negative powers only, in print order;
  // empty for anything else.
  std::vector<fraction_entry<expression_holder<scalar_expression>>>
  reciprocal_factors(expression_holder<scalar_expression> const &s) const {
    auto const mul = is_same_r<scalar_mul>(s);
    if (!mul || mul->get().coeff().is_valid())
      return {};
    auto [num, denom] =
        partition_mul_fractions<domain_traits<scalar_expression>>(
            this->ordered_factors(mul->get().symbol_map() |
                                  std::views::values));
    if (!num.empty())
      return {};
    return denom;
  }

  // void
  // operator()([[maybe_unused]] tensor_scalar_mul const &visitable) {
  //   constexpr auto precedence{Precedence::Multiplication};
  //   const auto parent_precedence{m_parent_precedence};

  //   begin(precedence, parent_precedence);
  //   if(auto expr_pow{is_same_r<scalar_pow>(visitable.expr_lhs())}){
  //     if(auto
  //     expr_neg{is_same_r<scalar_negative>(expr_pow->get().expr_rhs())}){
  //       apply(visitable.expr_rhs(), precedence);
  //       m_out<<"/";
  //       if (const auto number{get_scalar_number(expr_neg->get().expr())}) {
  //         if ((*number) != 1) {
  //           m_out<<"pow(";
  //           apply(expr_pow->get().expr_lhs());
  //           m_out<<", " << (*number) << ")";
  //         }
  //       }else{
  //         scalar_printer<StreamType> scalar_printer(m_out);
  //         scalar_printer.apply(expr_pow->get().expr_lhs(),
  //         Precedence::Division_RHS);
  //       }
  //       end(precedence, parent_precedence);
  //       return;
  //     }
  //   }

  //   scalar_printer<StreamType> scalar_printer(m_out);
  //   scalar_printer.apply(visitable.expr_lhs(), precedence);
  //   m_out << "*";
  //   apply(visitable.expr_rhs(), precedence);
  //   end(precedence, parent_precedence);
  // }

  void operator()([[maybe_unused]] tensor_to_scalar_with_tensor_mul const
                      &visitable) override {
    constexpr auto precedence{Precedence::Multiplication};
    const auto parent_precedence{m_parent_precedence};

    begin(precedence, parent_precedence);
    apply(visitable.expr_rhs(), precedence);
    m_out << "*";
    apply(visitable.expr_lhs(), precedence);
    end(precedence, parent_precedence);
  }

  void operator()(tensor_inv const &visitable) override {
    print_unary("inv", visitable);
  }

  void operator()(tensor_cof const &visitable) override {
    print_unary("cof", visitable);
  }

  void operator()(tensor_eigenprojection const &visitable) override {
    m_out << "E_" << visitable.index() << "(";
    apply(visitable.expr(), Precedence::None);
    m_out << ")";
  }

  void operator()(tensor_eigenvector const &visitable) override {
    m_out << "n_" << visitable.index() << "(";
    apply(visitable.expr(), Precedence::None);
    m_out << ")";
  }

  void operator()(tensor_isotropic_function const &visitable) override {
    m_out << name(visitable.kind()) << "(";
    apply(visitable.expr(), Precedence::None);
    m_out << ")";
  }

  // A spectral guard prints as the derivative it guards.
  void operator()(tensor_spectral_guard const &visitable) override {
    apply(visitable.expr_lhs(), m_parent_precedence);
  }

  /**
   * @brief Prints a zero tensor as the parser's `zero_tensor(dim, rank)`.
   *
   * The dimension is printed too, so the print reads back as the same node.
   */
  void operator()(tensor_zero const &visitable) override {
    m_out << "zero_tensor(" << visitable.dim() << "," << visitable.rank()
          << ")";
  }

  void operator()(tensor_pow const &visitable) override {
    m_out << "pow(";
    apply(visitable.expr_lhs());
    m_out << ",";
    apply(visitable.expr_rhs());
    m_out << ")";
  }

  /**
   * @brief Default overload for safty reasons.
   */
  template <class T> void operator()([[maybe_unused]] T const &visitable) {
    static_assert(sizeof(T) == 0,
                  "tensor_printer: missing overload for this node type");
  }

private:
  auto apply(expression_holder<scalar_expression> const &expr,
             [[maybe_unused]] Precedence parent_precedence = Precedence::None) {
    scalar_printer<StreamType> printer(m_out, m_order);
    printer.apply(expr, parent_precedence);
  }

  // The t2s factor of a product keeps the product's precedence, so a sum
  // there is bracketed.
  auto apply(expression_holder<tensor_to_scalar_expression> const &expr,
             Precedence parent_precedence = Precedence::None) {
    tensor_to_scalar_printer<StreamType> printer(m_out, m_order);
    printer.apply(expr, parent_precedence);
  }

  using base::m_order;
  using base::m_out; ///< The output stream used for printing.
  Precedence m_parent_precedence;
};

} // namespace numsim::cas
#endif // TENSOR_PRINTER_H
