#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_function_rules.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_mul.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <cstdint>
#include <limits>

namespace numsim::cas {
namespace tensor_detail {
namespace simplifier {

namespace {
// Whether pow(base,a)*pow(base,b) may become pow(base,a+b): both exponents
// are integer constants and the merge drops no singular base.
bool exponents_add(tensor_rules::holder const &base,
                   std::optional<std::int64_t> a,
                   std::optional<std::int64_t> b) {
  return a && b &&
         detail::rule_permits<tensor_rules::merge_negative_power,
                              tensor_rules::traits>(base, *a, *b) &&
         detail::rule_permits<tensor_rules::cancel_negative_power,
                              tensor_rules::traits>(base, *a, *b);
}

// A copy of the factors of mul as a product of the given rank.
tensor_rules::holder with_rank(tensor_mul const &mul, std::size_t rank) {
  return rank == mul.rank() ? make_expression<tensor_mul>(mul)
                            : make_expression<tensor_mul>(mul, rank);
}

// The base of a power, or e itself.
tensor_rules::holder const &power_base(tensor_rules::holder const &e) {
  auto const *p = detail::as<tensor_pow>(e);
  return p ? p->expr_lhs() : e;
}
} // namespace

tensor_pow_mul::tensor_pow_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<tensor_pow>()} {}

tensor_pow_mul::expr_holder_t
tensor_pow_mul::dispatch([[maybe_unused]] tensor const &rhs) {
  // CONTRACT NOTE (#576): like nested powers in tensor_std.h, exponent
  // addition must not hide a symbolic exponent from tensor_evaluator's
  // integer gate. Assumptions alone do not validate runtime bindings.
  // hash(c*T)==hash(T) by design, so compare the base expression deeply
  if (m_lhs_node.expr_lhs() == m_rhs &&
      exponents_add(m_rhs, try_int_constant(m_lhs_node.expr_rhs()), 1)) {
    const auto rhs_expr{m_lhs_node.expr_rhs() + get_scalar_one()};
    return pow(m_lhs_node.expr_lhs(), rhs_expr);
  }
  return get_default();
}

tensor_pow_mul::expr_holder_t
tensor_pow_mul::dispatch([[maybe_unused]] tensor_pow const &rhs) {
  // pow hashes alias their base's hash; deep-compare the bases
  if (m_lhs_node.expr_lhs() == rhs.expr_lhs() &&
      exponents_add(rhs.expr_lhs(), try_int_constant(m_lhs_node.expr_rhs()),
                    try_int_constant(rhs.expr_rhs()))) {
    const auto rhs_expr{m_lhs_node.expr_rhs() + rhs.expr_rhs()};
    return pow(m_lhs_node.expr_lhs(), rhs_expr);
  }
  return get_default();
}

identity_tensor_mul::identity_tensor_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<identity_tensor>()} {}

// I_ij*expr_jkmnop.... --> expr_ikmnop.... (rank-2 identity only;
// higher-rank identity_tensors fall through to the default since
// tensor_mul is a rank-2 contraction).
template <typename Expr>
identity_tensor_mul::expr_holder_t
identity_tensor_mul::dispatch([[maybe_unused]] Expr const &rhs) {
  if (m_lhs_node.rank() != 2)
    return get_default();
  return std::move(m_rhs);
}

symbol_mul::symbol_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<tensor>()} {}

/// X*X --> pow(X,2); pow takes rank 2 only, so X*X stays a product otherwise.
symbol_mul::expr_holder_t symbol_mul::dispatch(tensor const &rhs) {
  if (&m_lhs_node == &rhs && m_lhs_node.rank() == 2) {
    return pow(std::move(m_lhs), 2);
  }
  return get_default();
}

/// X * pow(X,expr) --> pow(X,expr+1)
symbol_mul::expr_holder_t symbol_mul::dispatch(tensor_pow const &rhs) {
  // hash(pow(c*X,e))==hash(X) can alias; deep-compare the pow base
  if (m_lhs == rhs.expr_lhs() &&
      exponents_add(m_lhs, 1, try_int_constant(rhs.expr_rhs()))) {
    return pow(m_lhs, rhs.expr_rhs() + get_scalar_one());
  }
  return get_default();
}

n_ary_mul::n_ary_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<tensor_mul>()} {}

// rhs merges with the last factor if both are powers of one base, as
// A*pow(A,2) is pow(A,3), and the last factor has rank 2, the rank of a power
// (it then re-associates); otherwise it is appended.
template <typename Expr>
n_ary_mul::expr_holder_t n_ary_mul::dispatch([[maybe_unused]] Expr const &rhs) {
  auto const &factors = m_lhs_node.data();
  if (!factors.empty() && factors.back().get().rank() == 2 &&
      power_base(factors.back()) == power_base(m_rhs)) {
    auto merged{factors.back() * m_rhs};
    if (!is_same<tensor_mul>(merged)) {
      auto rest{with_rank(m_lhs_node,
                          m_lhs_node.rank() + 2 - factors.back().get().rank())};
      auto &mul{rest.template get<tensor_mul>()};
      mul.erase_factor(mul.data().size() - 1);
      return std::move(rest) * std::move(merged);
    }
  }
  auto expr_mul{
      with_rank(m_lhs_node, m_lhs_node.rank() + m_rhs.get().rank() - 2)};
  expr_mul.template get<tensor_mul>().push_back(m_rhs);
  return expr_mul;
}

// operator* joins the factors of a product operand that re-associate before
// it gets here, so rhs is appended as one factor.
n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] tensor_mul const &rhs) {
  auto expr_mul{
      with_rank(m_lhs_node, m_lhs_node.rank() + m_rhs.get().rank() - 2)};
  expr_mul.template get<tensor_mul>().push_back(m_rhs);
  return expr_mul;
}

mul_base::mul_base(mul_base::expr_holder_t lhs, mul_base::expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

mul_base::expr_holder_t mul_base::dispatch(tensor const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  symbol_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(tensor_pow const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  tensor_pow_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(identity_tensor const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  identity_tensor_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(tensor_mul const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  n_ary_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

namespace {
using tensor_holder_t = expression_holder<tensor_expression>;

// An operand of a tensor product as its sign, scalar factor, tensor-to-scalar
// factor and the tensor left; an invalid factor stands for 1. A sum gives its
// sign and its numeric content.
struct product_operand {
  explicit product_operand(tensor_holder_t e, bool content_as_scalar = false)
      : bare(std::move(e)) {
    read();
    if (content_as_scalar && !is_one(content)) {
      scalar = times(domain_traits<scalar_expression>::make_constant(content),
                     scalar);
      content = scalar_number{1};
    }
  }

  void read() {
    for (;;) {
      tensor_holder_t next;
      if (auto const *n = detail::as<tensor_negative>(bare)) {
        negative = !negative;
        next = n->expr();
      } else if (auto const sum = sum_factor(bare)) {
        bool const minus = numeric_less(sum->first, scalar_number{0});
        negative = negative != minus;
        content = content * (minus ? -sum->first : sum->first);
        next = sum->second;
      } else if (auto const *m = detail::as<tensor_scalar_mul>(bare)) {
        scalar = times(scalar, m->expr_lhs());
        next = m->expr_rhs();
      } else if (auto const *g =
                     detail::as<tensor_to_scalar_with_tensor_mul>(bare)) {
        t2s = times(t2s, g->expr_rhs());
        next = g->expr_lhs();
      } else {
        return;
      }
      bare = std::move(next);
    }
  }

  [[nodiscard]] bool has_factor() const {
    return negative || scalar.is_valid() || t2s.is_valid() || !is_one(content);
  }

  template <typename Holder>
  static Holder times(Holder const &a, Holder const &b) {
    if (!a.is_valid())
      return b;
    return b.is_valid() ? a * b : a;
  }

  bool negative{false};
  scalar_number content{1};
  expression_holder<scalar_expression> scalar;
  expression_holder<tensor_to_scalar_expression> t2s;
  tensor_holder_t bare;
};

// Whether the scalar factor of a product or power is NaN, which takes the
// tensor with it.
bool is_nan_factor(expression_holder<scalar_expression> const &s) {
  auto const v = s.is_valid() ? domain_traits<scalar_expression>::try_numeric(s)
                              : std::nullopt;
  return v && detail::is_nan(*v);
}

// Whether a factor folded of the operands may move out of a product or power:
// a zero would leave the tensor factors in a zero product that drops them, as
// 1e-200^2 = 0.0 does in pow(1e-200*A,2). An invalid factor is 1.
template <typename Expr> bool movable_factor(expression_holder<Expr> const &f) {
  return !f.is_valid() || !detail::is_zero_number<domain_traits<Expr>>(f);
}

// Whether the factor joined of a and b overflows, inf or NaN of finite a and
// b: moved out, it would turn a zero entry of the product into NaN.
template <typename Expr>
bool overflows(expression_holder<Expr> const &joined,
               expression_holder<Expr> const &a,
               expression_holder<Expr> const &b) {
  auto const nonfinite = [](auto const &f) {
    return f.is_valid() && detail::holds_nonfinite(f);
  };
  return nonfinite(joined) && !nonfinite(a) && !nonfinite(b);
}
} // namespace

std::size_t nested_prefix(tensor_mul const &product) {
  auto const &factors = product.data();
  if (factors.empty())
    return 0;
  // The rank of f0*...*fk; a prefix below rank 2 keeps it and all earlier
  // factors in the nested part.
  std::size_t rank{0};
  std::size_t lead{1};
  for (std::size_t k = 0; k + 1 < factors.size(); ++k) {
    rank =
        k == 0 ? factors[0].get().rank() : rank + factors[k].get().rank() - 2;
    if (rank < 2)
      lead = k + 2;
  }
  return lead;
}

tensor_holder_t leading_factors(tensor_mul const &product, std::size_t count) {
  auto const &factors = product.data();
  if (count == 1)
    return factors.front();
  std::size_t rank{factors.front().get().rank()};
  for (std::size_t k = 1; k < count; ++k)
    rank = rank + factors[k].get().rank() - 2;
  auto lead{make_expression<tensor_mul>(product.dim(), rank)};
  auto &mul{lead.template get<tensor_mul>()};
  for (std::size_t k = 0; k < count; ++k)
    mul.push_back(factors[k]);
  return lead;
}

std::optional<tensor_holder_t>
kept_zero_terms_out(tensor_holder_t const &lhs, tensor_holder_t const &rhs,
                    bilinear_product const &make) {
  for (bool const left : {true, false}) {
    auto const &sum = left ? lhs : rhs;
    auto const &other = left ? rhs : lhs;
    // a zero operand makes one kept zero of the product
    if (!detail::as<tensor_add>(sum) || detail::is_kept_zero_tensor(other))
      continue;
    auto split = detail::split_kept_zero_tensors(sum);
    if (!split)
      continue;
    auto const times = [&](tensor_holder_t const &s) {
      return left ? make(s, other) : make(other, s);
    };
    auto out = times(split->first.is_valid() ? split->first
                                             : detail::zero_tensor_like(sum));
    for (auto const &k : split->second) {
      auto z = detail::kept_zero_in_shape(k, out.get().rank());
      out = std::move(out) + (z ? *z : times(k));
    }
    return out;
  }
  return std::nullopt;
}

std::optional<tensor_holder_t> factor_out_scalars(tensor_holder_t const &lhs,
                                                  tensor_holder_t const &rhs,
                                                  bilinear_product const &make,
                                                  bool moves_overflow) {
  if (auto out = kept_zero_terms_out(lhs, rhs, make))
    return out;
  product_operand const l{lhs};
  product_operand const r{rhs};
  if (!l.has_factor() && !r.has_factor())
    return std::nullopt;
  auto const g = product_operand::times(l.t2s, r.t2s);
  auto const s = product_operand::times(l.scalar, r.scalar);
  // the zero of an operand moves out, so B*(0*T) is 0*(B*T); a zero that
  // two numbers underflow to does not
  auto const zero_of = [](auto const &f) {
    return f.is_valid() &&
           detail::is_zero_number<domain_traits<scalar_expression>>(f);
  };
  if (!movable_factor(g) ||
      (!movable_factor(s) && !zero_of(l.scalar) && !zero_of(r.scalar)))
    return std::nullopt;
  if (!moves_overflow &&
      (overflows(g, l.t2s, r.t2s) || overflows(s, l.scalar, r.scalar)))
    return std::nullopt;
  auto product = make(l.bare, r.bare);
  if (is_nan_factor(s))
    return domain_traits<tensor_expression>::nan_form(product);
  if (g.is_valid())
    product = std::move(product) * g;
  if (s.is_valid())
    product = s * std::move(product);
  if (l.negative != r.negative)
    product = -std::move(product);
  auto const content = l.content * r.content;
  return is_one(content) ? product : with_factor(content, std::move(product));
}

tensor_holder_t zero_power(tensor_holder_t const &base,
                           expression_holder<scalar_expression> const &zero) {
  auto const one =
      one_of_kind(*domain_traits<scalar_expression>::try_numeric(zero));
  tensor_holder_t identity =
      make_expression<identity_tensor>(base.get().dim(), std::size_t{2});
  if (!is_one(one))
    identity = domain_traits<scalar_expression>::make_constant(one) *
               std::move(identity);
  return std::move(identity) + zero * base;
}

std::optional<tensor_holder_t>
kept_zero_terms_of_power(tensor_holder_t const &base,
                         expression_holder<scalar_expression> const &exponent) {
  auto const n = try_int_constant(exponent);
  if (!n)
    return std::nullopt;
  auto split = detail::split_kept_zero_tensors(base);
  // only kept zeros: a negative power of the zero has no value
  if (!split || (!split->first.is_valid() && *n < 0))
    return std::nullopt;
  auto out = pow(split->first.is_valid() ? split->first
                                         : detail::zero_tensor_like(base),
                 exponent);
  for (auto const &k : split->second)
    out = std::move(out) + k;
  return out;
}

std::optional<tensor_holder_t>
factor_out_of_power(tensor_holder_t const &base,
                    expression_holder<scalar_expression> const &exponent) {
  // An integer constant n of either sign: pow(s*A,-n) = pow(s,-n)*pow(A,-n)
  // needs s and A invertible, as pow(s*A,-n) does. The most negative n keeps
  // the base whole: the derivative rules negate n and refuse that one.
  auto const n = try_int_constant(exponent);
  if (!n || *n == std::numeric_limits<std::int64_t>::min())
    return std::nullopt;
  // the content of a sum is one more scalar factor of the base
  product_operand const b{base, true};
  if (!b.has_factor())
    return std::nullopt;
  expression_holder<tensor_to_scalar_expression> g;
  expression_holder<scalar_expression> s;
  if (b.t2s.is_valid())
    g = pow(b.t2s, exponent);
  if (b.scalar.is_valid())
    s = pow(b.scalar, exponent);
  if (!movable_factor(g) || !movable_factor(s))
    return std::nullopt;
  auto power = pow(b.bare, exponent);
  if (is_nan_factor(s))
    return domain_traits<tensor_expression>::nan_form(power);
  // As in a product, a zero power would drop factors undefined somewhere.
  if (is_same<tensor_zero>(power))
    return std::nullopt;
  if (g.is_valid())
    power = std::move(power) * g;
  if (s.is_valid())
    power = s * std::move(power);
  return b.negative && *n % 2 != 0 ? -std::move(power) : power;
}

} // namespace simplifier
} // namespace tensor_detail
} // namespace numsim::cas
