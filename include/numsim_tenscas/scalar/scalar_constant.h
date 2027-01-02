#ifndef SCALAR_CONSTANT_H
#define SCALAR_CONSTANT_H

#include <cmath>
#include <complex>
#include <variant>

#include <numsim_tenscas/core/assumptions.h>
#include <numsim_tenscas/core/hash_functions.h>
#include <numsim_tenscas/core/scalar_number.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_constant final : public scalar_node_base_t<scalar_constant> {
public:
  using base = scalar_node_base_t<scalar_constant>;
  scalar_constant() = delete;
  template <typename T>
  explicit scalar_constant(T const &v) : base(), m_value(v) {
    // TensCAS is a real-valued CAS: reject complex at this single
    // boundary so every constant downstream is real. Structural variant
    // check, so a zero-imaginary complex{5.0, 0.0} is rejected too —
    // spell real constants as real (#267).
    if (std::holds_alternative<std::complex<double>>(m_value.raw()))
      throw invalid_expression_error(
          "scalar_constant: complex values are not supported");
    // SymPy-style closed-form constant: derive numeric assumptions from
    // the value at construction time (same pattern as
    // tensor_to_scalar_zero/one). The user can no longer call
    // c.assumption(positive{}) on a literal (step 4 rejects non-Symbols),
    // and they shouldn't need to — a literal 5 IS positive by value.
    annotate_from_value();
    update_hash_value();
    this->m_value_hash = this->compute_value_hash();
  }
  scalar_constant(scalar_constant const &) = default;
  scalar_constant(scalar_constant &&) noexcept(false) = default;
  scalar_constant &operator=(scalar_constant const &) = delete;
  scalar_constant &operator=(scalar_constant &&) noexcept = delete;
  ~scalar_constant() override = default;

  auto const &value() const noexcept { return m_value; }

  // Exact numbers and doubles are never equal: 2 != 2.0, 1/2 != 0.5.
  friend inline bool operator==(scalar_constant const &a,
                                scalar_constant const &b) {
    return is_exact(a.value()) == is_exact(b.value()) && a.value() == b.value();
  }
  friend inline bool operator!=(scalar_constant const &a,
                                scalar_constant const &b) {
    return !(a == b);
  }
  // By value; equal values by kind, exact first, so < agrees with ==.
  friend inline bool operator<(scalar_constant const &a,
                               scalar_constant const &b) {
    if (a.value() < b.value())
      return true;
    if (b.value() < a.value())
      return false;
    return is_exact(a.value()) && !is_exact(b.value());
  }
  friend inline bool operator>(scalar_constant const &a,
                               scalar_constant const &b) {
    return b < a;
  }

protected:
  void update_hash_value() const noexcept override {
    this->m_hash_value = 0;
    hash_combine(this->m_hash_value, this->id());
    hash_combine(this->m_hash_value, m_value);
  }

private:
  scalar_number m_value;

  // Derive numeric assumptions from the value. int64, double, rational
  // get sign + real classification; complex gets no sign predicates
  // (not orderable) and no real_tag. NaN, of either sign bit, is no real
  // number and gets no fact either (docs/definedness.md).
  //
  // Zero handling: 0, 0.0, rational_t{0,1} all carry the same fact set,
  // including integer + rational. Zero is mathematically an integer
  // regardless of storage representation.
  //
  // Non-zero doubles deliberately do NOT claim integer — this is an
  // intent rule, not a representability rule. Many double literals
  // (1.0, 2.0, 1024.0, ...) are exact in IEEE 754, but a user who
  // writes `5.0` is signaling floating-point intent. Auto-promoting
  // representable integer-valued doubles to integer-domain would
  // invert that intent and surprise users who deliberately chose a
  // float spelling to avoid integer-only rewrites (e.g. `pow(x, 5.0)`
  // vs `pow(x, 5)`). SymPy follows the same convention.
  //
  // Note: NOT noexcept. std::set::insert can throw std::bad_alloc.
  // Callers (the ctor) propagate to the heap-exhaustion handler.
  void annotate_from_value() {
    auto &a = this->assumptions();
    std::visit(
        [&a](auto const &v) {
          using T = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<T, std::int64_t>) {
            a.insert_derived(integer{});
            a.insert_derived(rational{});
            a.insert_derived(real_tag{});
            if (v > 0) {
              a.insert_derived(positive{});
              a.insert_derived(nonnegative{});
              a.insert_derived(nonzero{});
            } else if (v < 0) {
              a.insert_derived(negative{});
              a.insert_derived(nonpositive{});
              a.insert_derived(nonzero{});
            } else {
              a.insert_derived(nonnegative{});
              a.insert_derived(nonpositive{});
            }
          } else if constexpr (std::is_same_v<T, double>) {
            if (std::isnan(v))
              return;
            a.insert_derived(real_tag{});
            if (v > 0.0) {
              a.insert_derived(positive{});
              a.insert_derived(nonnegative{});
              a.insert_derived(nonzero{});
            } else if (v < 0.0) {
              a.insert_derived(negative{});
              a.insert_derived(nonpositive{});
              a.insert_derived(nonzero{});
            } else {
              // 0.0 case: align with int 0 — zero is integer + rational
              // regardless of spelling.
              a.insert_derived(integer{});
              a.insert_derived(rational{});
              a.insert_derived(nonnegative{});
              a.insert_derived(nonpositive{});
            }
          } else if constexpr (std::is_same_v<T, rational_t>) {
            // scalar_number's normalize_rational collapses rational_t{N,1}
            // to int64{N} in the variant, so a rational_t alternative here
            // is guaranteed den != 1. No integer-emission branch needed —
            // if that invariant ever breaks, the bug should surface in
            // scalar_number, not be silently masked by defensive code here.
            a.insert_derived(rational{});
            a.insert_derived(real_tag{});
            // num/den signs: den > 0 invariant per scalar_number ctor.
            if (v.num > 0) {
              a.insert_derived(positive{});
              a.insert_derived(nonnegative{});
              a.insert_derived(nonzero{});
            } else if (v.num < 0) {
              a.insert_derived(negative{});
              a.insert_derived(nonpositive{});
              a.insert_derived(nonzero{});
            } else {
              a.insert_derived(nonnegative{});
              a.insert_derived(nonpositive{});
            }
          } else if constexpr (std::is_same_v<T, big_exact>) {
            // never zero: zero is the int64 0
            if (v.is_integer())
              a.insert_derived(integer{});
            a.insert_derived(rational{});
            a.insert_derived(real_tag{});
            a.insert_derived(nonzero{});
            if (v.sign() > 0) {
              a.insert_derived(positive{});
              a.insert_derived(nonnegative{});
            } else {
              a.insert_derived(negative{});
              a.insert_derived(nonpositive{});
            }
          }
          // complex: unreachable (ctor rejects complex first); kept so
          // the visit stays total. No predicates would apply anyway.
        },
        m_value.raw());
    a.set_inferred();
  }
};

} // namespace numsim::tenscas

#endif // SCALAR_CONSTANT_H
