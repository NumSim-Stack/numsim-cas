#ifndef FUZZYTENSORDIFFTEST_H
#define FUZZYTENSORDIFFTEST_H

// FuzzyTensorMachine — seeded random tensor expression tree generator.
// Derives from FuzzyDiffBase via CRTP.

#include "FuzzyDiffBase.h"
#include <limits>

#include <numsim_tenscas/eigen_decomposition.h>
#include <numsim_tenscas/tensor/tensor_isotropic_functions.h>

namespace numsim::tenscas {
namespace fuzzy_detail {

// ===========================================================================
// Tensor-specific types
// ===========================================================================
struct TensorExprInfo {
  expression_holder<tensor_expression> expr;
  std::size_t rank;
  std::set<std::string> used_vars;
};

using TensorVarProjection = std::function<void(tensor_data_base<double> &)>;

struct TensorVarEntry {
  std::string name;
  std::size_t rank;
  expression_holder<tensor_expression> expr;
  TensorVarProjection project = nullptr;
};

// Rank-4 Reynolds projectors onto the Minor / MinorMajor / Major
// symmetric sub-manifolds, expressed via tmech::basis_change instead
// of raw index loops. basis_change<seq<p_1,…,p_N>>(T)[k_1,…,k_N] =
// T[k_{p_1},…,k_{p_N}] (1-based, see tmech_utility.h's tuple_call).
// Each closure stores into a temporary first to avoid aliasing with
// the in-place assignment back into t.

// P_minor(C)_{ijkl} = (1/4)(C_{ijkl} + C_{jikl} + C_{ijlk} + C_{jilk})
// — 4-term Z_2×Z_2 symmetrizer over the (i,j) and (k,l) pair swaps.
inline TensorVarProjection make_minor4_projection() {
  return [](tensor_data_base<double> &base) {
    using ::operator+;
    using ::operator*;
    auto &t = static_cast<tensor_data<double, FDIM, 4> &>(base).data();
    tmech::tensor<double, FDIM, 4> result =
        0.25 * (t + tmech::basis_change<tmech::sequence<2, 1, 3, 4>>(t) +
                tmech::basis_change<tmech::sequence<1, 2, 4, 3>>(t) +
                tmech::basis_change<tmech::sequence<2, 1, 4, 3>>(t));
    t = result;
  };
}

// P_mm(C)_{ijkl} = (1/8) Σ_σ C_{σ(ijkl)} where σ ranges over the D_4
// group (4 Minor elements + their major-swap counterparts).
inline TensorVarProjection make_minor_major4_projection() {
  return [](tensor_data_base<double> &base) {
    using ::operator+;
    using ::operator*;
    auto &t = static_cast<tensor_data<double, FDIM, 4> &>(base).data();
    tmech::tensor<double, FDIM, 4> result =
        0.125 * (t + tmech::basis_change<tmech::sequence<2, 1, 3, 4>>(t) +
                 tmech::basis_change<tmech::sequence<1, 2, 4, 3>>(t) +
                 tmech::basis_change<tmech::sequence<2, 1, 4, 3>>(t) +
                 tmech::basis_change<tmech::sequence<3, 4, 1, 2>>(t) +
                 tmech::basis_change<tmech::sequence<4, 3, 1, 2>>(t) +
                 tmech::basis_change<tmech::sequence<3, 4, 2, 1>>(t) +
                 tmech::basis_change<tmech::sequence<4, 3, 2, 1>>(t));
    t = result;
  };
}

// P_major(C)_{ijkl} = (1/2)(C_{ijkl} + C_{klij}) — Z_2 group with just
// the major-pair swap (i,j) ↔ (k,l). Distinct from MinorMajor (D_4):
// no minor swaps, so off-diagonal pairs are NOT symmetrized.
// #299 follow-up.
inline TensorVarProjection make_major4_projection() {
  return [](tensor_data_base<double> &base) {
    using ::operator+;
    using ::operator*;
    auto &t = static_cast<tensor_data<double, FDIM, 4> &>(base).data();
    tmech::tensor<double, FDIM, 4> result =
        0.5 * (t + tmech::basis_change<tmech::sequence<3, 4, 1, 2>>(t));
    t = result;
  };
}

// Condition-only scalar for the scalar-condition if_then_else. It is never
// a differentiation target; the verifier binds it so the branch evaluates.
inline expression_holder<scalar_expression> const &fuzz_condition_scalar() {
  static auto const s = make_expression<scalar>("fuzz_cond");
  return s;
}

// ===========================================================================
// Tensor verification (free function template)
// ===========================================================================
template <std::size_t VarRank, std::size_t ExprRank, std::size_t DiffRank>
VerifyResult
tensor_verify_impl(unsigned seed, std::vector<TensorVarEntry> const &vars,
                   TensorExprInfo const &info, TensorVarEntry const &var,
                   expression_holder<tensor_expression> const &d) {
  std::mt19937 data_rng(seed + 0x9e3779b9u);

  tensor_evaluator<double> ev;
  struct VarData {
    std::string name;
    std::size_t rank;
    std::shared_ptr<tensor_data_base<double>> ptr;
  };
  std::vector<VarData> var_data;

  for (auto const &v : vars) {
    auto ptr = dispatch_rank(
        v.rank,
        [&data_rng](auto R) -> std::shared_ptr<tensor_data_base<double>> {
          constexpr std::size_t r = decltype(R)::value;
          tmech::tensor<double, FDIM, r> t;
          fill_random(t, data_rng);
          return std::make_shared<tensor_data<double, FDIM, r>>(t);
        });
    if (v.project)
      v.project(*ptr);
    ev.set(v.expr, ptr);
    var_data.push_back({v.name, v.rank, ptr});
  }

  // Bound so the scalar-condition if_then_else stays evaluable; the value
  // is irrelevant because the condition is built to keep a fixed sign.
  ev.set_scalar(fuzz_condition_scalar(), 1.5);

  auto result = ev.apply(d);
  if (!result)
    return {false, "evaluator returned nullptr for derivative"};
  if (result->rank() != DiffRank) {
    std::ostringstream oss;
    oss << "expected rank " << DiffRank << " got " << result->rank();
    return {false, oss.str()};
  }

  std::shared_ptr<tensor_data_base<double>> diff_var_ptr;
  for (auto const &vd : var_data) {
    if (vd.name == var.name) {
      diff_var_ptr = vd.ptr;
      break;
    }
  }
  if (!diff_var_ptr)
    return {false, "diff variable data not found"};

  auto &var_tmech =
      static_cast<tensor_data<double, FDIM, VarRank> &>(*diff_var_ptr).data();
  auto var_original = var_tmech;

  // Track how large the differentiated function gets: a central difference
  // of f = C + g loses precision to cancellation in proportion to |C|, so a
  // term that does not depend on the variable still sets a noise floor.
  double max_fval = 0;
  auto [numdiff, fd_gap] = fuzzy_num_diff_ho_checked<DiffRank>(
      [&](auto const &x) {
        var_tmech = x;
        if (var.project)
          var.project(*diff_var_ptr);
        auto const holder = ev.apply(info.expr);
        auto fval = fuzzy_as_tmech<FDIM, ExprRank>(*holder);
        auto const *fptr = fval.raw_data();
        std::size_t n_f = 1;
        for (std::size_t i = 0; i < ExprRank; ++i)
          n_f *= FDIM;
        for (std::size_t i = 0; i < n_f; ++i)
          max_fval = std::max(max_fval, std::abs(fptr[i]));
        return fval;
      },
      var_original);

  var_tmech = var_original;

  auto const &sym_result = fuzzy_as_tmech<FDIM, DiffRank>(*result);

  auto const *sym_ptr = sym_result.raw_data();
  auto const *num_ptr = numdiff.raw_data();
  std::size_t n = 1;
  for (std::size_t i = 0; i < DiffRank; ++i)
    n *= FDIM;

  // The smaller Richardson step sets the worst cancellation floor.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  double const cancellation_noise = eps * max_fval / (1e-4 * 0.5);

  if (noise_dominates(cancellation_noise, sym_ptr, num_ptr, n, 1e-4) ||
      fd_inconsistent(fd_gap.raw_data(), sym_ptr, num_ptr, n, 1e-4,
                      cancellation_noise)) {
    ++global_unverified();
    return {true, {}};
  }

  auto cmp =
      compare_arrays(sym_ptr, num_ptr, n, 5e-6, 1e-4, cancellation_noise);
  if (!cmp.ok) {
    double rel_err = cmp.max_abs > 0 ? cmp.max_err / cmp.max_abs : cmp.max_err;
    std::ostringstream oss;
    oss << "symbolic vs numerical mismatch: max_err=" << cmp.max_err
        << " rel_err=" << rel_err << " (expr_rank=" << ExprRank
        << " var_rank=" << VarRank << " diff_rank=" << DiffRank << ")";
    return {false, oss.str()};
  }
  return {true, {}};
}

// ===========================================================================
// FuzzyTensorMachine
// ===========================================================================
class FuzzyTensorMachine
    : public FuzzyDiffBase<FuzzyTensorMachine, TensorExprInfo> {
  using Base = FuzzyDiffBase<FuzzyTensorMachine, TensorExprInfo>;
  friend Base;

public:
  explicit FuzzyTensorMachine(unsigned seed, std::size_t depth = 3)
      : Base(seed, depth) {
    create_variable_pool();
    register_default_ops();
  }

  // --- CRTP hooks ---

  TensorExprInfo generate_leaf() {
    fuzzy_detail::uniform_int<std::size_t> dist(0, m_vars.size() - 1);
    auto idx = dist(this->m_rng);
    return {m_vars[idx].expr, m_vars[idx].rank, {m_vars[idx].name}};
  }

  TensorExprInfo negation_fallback(std::size_t depth) {
    auto sub = this->generate(depth - 1);
    return {-sub.expr, sub.rank, sub.used_vars};
  }

  std::vector<TensorVarEntry> const &get_diff_vars() const { return m_vars; }

  static std::string get_var_name(TensorVarEntry const &v) { return v.name; }

  bool can_diff_wrt(TensorExprInfo const &info, TensorVarEntry const &v) const {
    return info.rank + v.rank <= FMAX_RANK;
  }

  std::optional<expression_holder<tensor_expression>>
  do_diff(TensorExprInfo const &info, TensorVarEntry const &var) {
    auto d = diff(info.expr, var.expr);
    if (!d.is_valid())
      return std::nullopt;
    return d;
  }

  VerifyResult verify(TensorExprInfo const &info, TensorVarEntry const &var,
                      expression_holder<tensor_expression> const &d) {
    std::size_t expr_rank = info.rank;
    std::size_t var_rank = var.rank;
    std::size_t diff_rank = expr_rank + var_rank;
    return verify_ranked(info, var, d, expr_rank, var_rank, diff_rank);
  }

  // --- Public generation helpers for OpGenerator lambdas ---

  std::optional<TensorExprInfo> generate_at_rank(std::size_t target_rank,
                                                 std::size_t depth) {
    if (target_rank == 0)
      return std::nullopt;
    if (depth == 0)
      return generate_leaf_at_rank(target_rank);

    std::vector<int> strategies = {0, 1, 3, 4};
    if (target_rank >= 2)
      strategies.push_back(2);
    fuzzy_detail::portable_shuffle(strategies.begin(), strategies.end(),
                                   this->m_rng);

    for (int s : strategies) {
      auto result = try_rank_strategy(s, target_rank, depth);
      if (result)
        return result;
    }
    return std::nullopt;
  }

  std::vector<TensorVarEntry> const &vars() const { return m_vars; }

  std::vector<std::size_t> sample_positions(std::size_t total,
                                            std::size_t n_pick) {
    std::vector<std::size_t> pool(total);
    std::iota(pool.begin(), pool.end(), std::size_t{0});
    fuzzy_detail::portable_shuffle(pool.begin(), pool.end(), this->m_rng);
    pool.resize(n_pick);
    std::sort(pool.begin(), pool.end());
    return pool;
  }

  sequence random_permutation(std::size_t rank) {
    std::vector<std::size_t> perm(rank);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    fuzzy_detail::portable_shuffle(perm.begin(), perm.end(), this->m_rng);
    sequence s(rank);
    for (std::size_t i = 0; i < rank; ++i)
      s[i] = perm[i];
    return s;
  }

  sequence random_nontrivial_permutation(std::size_t rank) {
    if (rank == 2) {
      sequence s(2);
      s[0] = 1;
      s[1] = 0;
      return s;
    }
    return random_permutation(rank);
  }

private:
  std::vector<TensorVarEntry> m_vars;

  void create_variable_pool() {
    auto add_var = [&](std::string name, std::size_t rank,
                       TensorVarProjection proj = nullptr) {
      auto expr = make_expression<tensor>(name, FDIM, rank);
      m_vars.push_back({std::move(name), rank, expr, std::move(proj)});
    };
    auto add_var_minor4 = [&](std::string name) {
      auto expr = make_expression<tensor>(name, FDIM, 4);
      expr.assumption(Minor{});
      m_vars.push_back({std::move(name), 4, expr, make_minor4_projection()});
    };
    auto add_var_minor_major4 = [&](std::string name) {
      auto expr = make_expression<tensor>(name, FDIM, 4);
      expr.assumption(MinorMajor{});
      m_vars.push_back(
          {std::move(name), 4, expr, make_minor_major4_projection()});
    };
    auto add_var_major4 = [&](std::string name) {
      auto expr = make_expression<tensor>(name, FDIM, 4);
      expr.assumption(Major{});
      m_vars.push_back({std::move(name), 4, expr, make_major4_projection()});
    };

    add_var("a", 1);
    add_var("b", 1);
    add_var("C", 2);
    add_var("D", 2);
    add_var("E", 3);
    add_var("F", 4); // unannotated → general / Magnus rank-4 inv-diff (#250).
    add_var("G", 2);
    // Annotated rank-4 leaves — exercises Minor (#250) and MinorMajor
    // (#250) kernels with symmetry-projecting FD. Pre-#299 these
    // produced ~40 fuzz failures with 3/4 and 7/8 ratios; #299 fixed
    // the leaf rule to return the projected rank-8 identity instead of
    // the unconstrained one.
    add_var_minor4("M_min");
    add_var_minor_major4("M_mm");
    // Major-only (Z_2) rank-4 leaf — exercises the 2-term Major
    // symmetrizer kernel against symmetry-projecting FD. The rank-4
    // inv evaluator routes Major-only inputs to `tmech::invf` (9×9
    // symmetric, 45 components, full-rank) which aligns with the
    // visitor's 9D Magnus kernel.
    add_var_major4("M_maj");
  }

  void register_default_ops() {
    this->add_op(
        "inner_product", 25,
        [](FuzzyTensorMachine &m,
           std::size_t depth) -> std::optional<TensorExprInfo> {
          auto lhs = m.generate(depth - 1);
          auto rhs = m.generate(depth - 1);
          if (lhs.rank == 0 || rhs.rank == 0)
            return std::nullopt;
          std::size_t max_contract = std::min(lhs.rank, rhs.rank);
          fuzzy_detail::uniform_int<std::size_t> nc_dist(1, max_contract);
          std::size_t n_contract = nc_dist(m.rng());
          std::size_t result_rank = lhs.rank + rhs.rank - 2 * n_contract;
          if (result_rank > FMAX_RANK || result_rank == 0)
            return std::nullopt;
          auto lhs_pos = m.sample_positions(lhs.rank, n_contract);
          auto rhs_pos = m.sample_positions(rhs.rank, n_contract);
          sequence lhs_seq(n_contract), rhs_seq(n_contract);
          for (std::size_t i = 0; i < n_contract; ++i) {
            lhs_seq[i] = lhs_pos[i];
            rhs_seq[i] = rhs_pos[i];
          }
          auto expr = inner_product(lhs.expr, std::move(lhs_seq), rhs.expr,
                                    std::move(rhs_seq));
          return TensorExprInfo{expr, result_rank,
                                Base::merge_vars(lhs.used_vars, rhs.used_vars)};
        });

    this->add_op(
        "otimes", 15,
        [](FuzzyTensorMachine &m,
           std::size_t depth) -> std::optional<TensorExprInfo> {
          auto lhs = m.generate(depth - 1);
          auto rhs = m.generate(depth - 1);
          std::size_t result_rank = lhs.rank + rhs.rank;
          if (result_rank > FMAX_RANK || result_rank == 0)
            return std::nullopt;
          sequence lhs_seq(lhs.rank), rhs_seq(rhs.rank);
          std::iota(lhs_seq.begin(), lhs_seq.end(), std::size_t{0});
          std::iota(rhs_seq.begin(), rhs_seq.end(), lhs.rank);
          fuzzy_detail::uniform_int<int> coin(0, 1);
          if (coin(m.rng())) {
            std::vector<std::size_t> combined(result_rank);
            std::iota(combined.begin(), combined.end(), std::size_t{0});
            fuzzy_detail::portable_shuffle(combined.begin(), combined.end(),
                                           m.rng());
            for (std::size_t i = 0; i < lhs.rank; ++i)
              lhs_seq[i] = combined[i];
            for (std::size_t i = 0; i < rhs.rank; ++i)
              rhs_seq[i] = combined[lhs.rank + i];
          }
          auto expr = otimes(lhs.expr, std::move(lhs_seq), rhs.expr,
                             std::move(rhs_seq));
          return TensorExprInfo{expr, result_rank,
                                Base::merge_vars(lhs.used_vars, rhs.used_vars)};
        });

    this->add_op("otimesu_l", 8,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto lhsr = m.generate_at_rank(2, depth - 1);
                   auto rhsr = m.generate_at_rank(2, depth - 1);
                   if (!lhsr || !rhsr)
                     return std::nullopt;
                   auto &lhs = *lhsr;
                   auto &rhs = *rhsr;
                   fuzzy_detail::uniform_int<int> coin(0, 1);
                   expression_holder<tensor_expression> expr;
                   if (coin(m.rng()))
                     expr = otimesu(lhs.expr, rhs.expr);
                   else
                     expr = otimesl(lhs.expr, rhs.expr);
                   return TensorExprInfo{
                       expr, 4, Base::merge_vars(lhs.used_vars, rhs.used_vars)};
                 });

    this->add_op("permute", 12,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto sub = m.generate(depth - 1);
                   if (sub.rank < 2)
                     return std::nullopt;
                   auto perm = m.random_nontrivial_permutation(sub.rank);
                   auto expr = permute_indices(sub.expr, std::move(perm));
                   return TensorExprInfo{expr, sub.rank, sub.used_vars};
                 });

    this->add_op("trans", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto subr = m.generate_at_rank(2, depth - 1);
                   if (!subr)
                     return std::nullopt;
                   auto &sub = *subr;
                   auto expr = trans(sub.expr);
                   return TensorExprInfo{expr, 2, sub.used_vars};
                 });

    this->add_op("negation", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto sub = m.generate(depth - 1);
                   return TensorExprInfo{-sub.expr, sub.rank, sub.used_vars};
                 });

    this->add_op("scalar_mul", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto sub = m.generate(depth - 1);
                   int sv = m.pick_nonzero_scalar();
                   auto sc = make_scalar_constant(sv);
                   return TensorExprInfo{sc * sub.expr, sub.rank,
                                         sub.used_vars};
                 });

    this->add_op("addition", 10,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto lhs = m.generate(depth - 1);
                   auto rhs = m.generate_at_rank(lhs.rank, depth - 1);
                   if (!rhs || rhs->rank != lhs.rank)
                     return std::nullopt;
                   auto expr = lhs.expr + rhs->expr;
                   return TensorExprInfo{
                       expr, lhs.rank,
                       Base::merge_vars(lhs.used_vars, rhs->used_vars)};
                 });

    this->add_op("tensor_mul", 10,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto lhsr = m.generate_at_rank(2, depth - 1);
                   auto rhsr = m.generate_at_rank(2, depth - 1);
                   if (!lhsr || !rhsr)
                     return std::nullopt;
                   auto &lhs = *lhsr;
                   auto &rhs = *rhsr;
                   auto expr = lhs.expr * rhs.expr;
                   return TensorExprInfo{
                       expr, 2, Base::merge_vars(lhs.used_vars, rhs.used_vars)};
                 });

    this->add_op("pow", 8,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto subr = m.generate_at_rank(2, depth - 1);
                   if (!subr)
                     return std::nullopt;
                   auto &sub = *subr;
                   fuzzy_detail::uniform_int<int> exp_dist(2, 3);
                   int exponent = exp_dist(m.rng());
                   auto expr = pow(sub.expr, exponent);
                   return TensorExprInfo{expr, 2, sub.used_vars};
                 });

    // Negative integer powers, on leaves only: like inv they need the
    // diagonal boost of the leaf fill to stay well-conditioned.
    this->add_op("negative_pow", 3,
                 [](FuzzyTensorMachine &m,
                    std::size_t) -> std::optional<TensorExprInfo> {
                   auto leaf = m.generate_leaf_at_rank(2);
                   if (!leaf || !is_same<tensor>(leaf->expr))
                     return std::nullopt;
                   fuzzy_detail::uniform_int<int> exp_dist(-3, -1);
                   int exponent = exp_dist(m.rng());
                   auto &sub = *leaf;
                   try {
                     auto expr = pow(sub.expr, exponent);
                     return TensorExprInfo{expr, 2, sub.used_vars};
                   } catch (invalid_expression_error const &) {
                     return std::nullopt;
                   }
                 });

    this->add_op("inv", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t) -> std::optional<TensorExprInfo> {
                   // Rank-2 and rank-4 only (#192 / #248). Rank-4 exercises
                   // the rank-4 Magnus / Minor / MinorMajor paths added in
                   // #250 + #299. The operand is drawn as a leaf of that
                   // rank directly, since composite operands are excluded
                   // below.
                   fuzzy_detail::uniform_int<int> rank_pick(0, 1);
                   auto subr =
                       m.generate_leaf_at_rank(rank_pick(m.rng()) ? 4 : 2);
                   if (!subr)
                     return std::nullopt;
                   auto &sub = *subr;
                   // Conditioning: the random fill in fill_random adds a
                   // diagonal boost specifically for rank-2 / rank-4 leaf
                   // inputs so the inversion is well-conditioned. Composite
                   // inputs can collapse to rank-deficient matrices
                   // regardless of leaf conditioning:
                   //   rank-4: `outer(X, Y)` for rank-2 X, Y is a rank-1
                   //     9×9 matrix → `inv(outer(X, Y))` blows up to
                   //     ~1e25.
                   //   rank-2: `outer(v, w)` for rank-1 v, w is a rank-1
                   //     N×N matrix → singular. The same form can hide
                   //     inside an `inner` contraction, e.g.
                   //     `inner(rank1, outer(rank1, rank2), {n})` reduces
                   //     to `outer(rank1, rank1)` and is also singular.
                   //     Caught by seeds 10 / 10009 (Depth3 macOS, Depth4)
                   //     before this restriction landed.
                   // Restricting inv to leaf inputs at BOTH ranks keeps the
                   // diagonal boost load-bearing.
                   if (!is_same<tensor>(sub.expr))
                     return std::nullopt;
                   try {
                     auto expr = inv(sub.expr);
                     return TensorExprInfo{expr, sub.rank, sub.used_vars};
                   } catch (invalid_expression_error const &) {
                     return std::nullopt;
                   }
                 });

    this->add_op("simple_outer_product", 7,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   fuzzy_detail::uniform_int<int> nf_dist(2, 3);
                   int n_factors = nf_dist(m.rng());
                   std::vector<TensorExprInfo> factors;
                   factors.reserve(n_factors);
                   std::size_t total_rank = 0;
                   fuzzy_detail::uniform_int<std::size_t> rk_dist(1, 2);
                   for (int i = 0; i < n_factors; ++i) {
                     auto f = m.generate_at_rank(rk_dist(m.rng()), depth - 1);
                     if (!f)
                       return std::nullopt;
                     total_rank += f->rank;
                     if (total_rank > FMAX_RANK)
                       return std::nullopt;
                     factors.push_back(std::move(*f));
                   }
                   if (total_rank == 0)
                     return std::nullopt;
                   auto sop =
                       make_expression<simple_outer_product>(FDIM, total_rank);
                   std::set<std::string> all_vars;
                   for (auto &f : factors) {
                     sop.template get<simple_outer_product>().push_back(f.expr);
                     all_vars.insert(f.used_vars.begin(), f.used_vars.end());
                   }
                   return TensorExprInfo{sop, total_rank, all_vars};
                 });

    this->add_op("projector", 8,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto subr = m.generate_at_rank(2, depth - 1);
                   if (!subr)
                     return std::nullopt;
                   auto &sub = *subr;
                   fuzzy_detail::uniform_int<int> proj_pick(0, 3);
                   expression_holder<tensor_expression> proj;
                   switch (proj_pick(m.rng())) {
                   case 0:
                     proj = P_devi(FDIM);
                     break;
                   case 1:
                     proj = P_sym(FDIM);
                     break;
                   case 2:
                     proj = P_vol(FDIM);
                     break;
                   case 3:
                     proj = P_skew(FDIM);
                     break;
                   }
                   auto expr = inner_product(proj, sequence{3, 4}, sub.expr,
                                             sequence{1, 2});
                   return TensorExprInfo{expr, 2, sub.used_vars};
                 });

    register_spectral_ops();
    register_branching_ops();
    register_constant_ops();
  }

  // Isotropic functions and eigenprojections need a symmetric rank-2
  // argument, and log/sqrt additionally need it positive definite. A leaf
  // variable is used directly: its data carries a diagonal boost, so
  // sym(var) is diagonally dominant, whereas an arbitrary subexpression
  // would routinely be indefinite and evaluate to NaN.
  void register_spectral_ops() {
    this->add_op("isotropic", 6,
                 [](FuzzyTensorMachine &m,
                    std::size_t) -> std::optional<TensorExprInfo> {
                   auto var = m.pick_rank2_var();
                   if (!var)
                     return std::nullopt;
                   auto arg = sym(var->expr);
                   fuzzy_detail::uniform_int<int> which(0, 2);
                   expression_holder<tensor_expression> expr;
                   switch (which(m.rng())) {
                   case 0:
                     expr = exp(arg);
                     break;
                   case 1:
                     expr = log(arg);
                     break;
                   default:
                     expr = sqrt(arg);
                     break;
                   }
                   return TensorExprInfo{expr, 2, {var->name}};
                 });

    // basis(i) only: normal(i)'s derivative is not implemented, and the
    // eigenvector sign is arbitrary.
    this->add_op("eigenbasis", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t) -> std::optional<TensorExprInfo> {
                   auto var = m.pick_rank2_var();
                   if (!var)
                     return std::nullopt;
                   fuzzy_detail::uniform_int<std::size_t> idx(0, FDIM - 1);
                   auto expr =
                       eigen_decomposition(sym(var->expr)).basis(idx(m.rng()));
                   return TensorExprInfo{expr, 2, {var->name}};
                 });
  }

  // The condition is built to keep a fixed sign (dot(V) + 1 >= 1, x^2 + 1 >=
  // 1), so the branch cannot switch under the finite-difference
  // perturbation while both branches still go through the diff visitor.
  void register_branching_ops() {
    this->add_op("if_then_else_t2s", 5,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto var = m.pick_rank2_var();
                   if (!var)
                     return std::nullopt;
                   auto then_br = m.generate(depth - 1);
                   auto else_br = m.generate_at_rank(then_br.rank, depth - 1);
                   if (!else_br)
                     return std::nullopt;
                   auto cond =
                       dot(var->expr) + make_expression<tensor_to_scalar_one>();
                   auto expr = if_then_else(cond, then_br.expr, else_br->expr);
                   auto vars =
                       Base::merge_vars(then_br.used_vars, else_br->used_vars);
                   vars.insert(var->name);
                   return TensorExprInfo{expr, then_br.rank, vars};
                 });

    this->add_op("if_then_else_scalar", 4,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto then_br = m.generate(depth - 1);
                   auto else_br = m.generate_at_rank(then_br.rank, depth - 1);
                   if (!else_br)
                     return std::nullopt;
                   auto const &s = fuzz_condition_scalar();
                   auto cond = s * s + make_scalar_constant(1);
                   auto expr = if_then_else(cond, then_br.expr, else_br->expr);
                   return TensorExprInfo{
                       expr, then_br.rank,
                       Base::merge_vars(then_br.used_vars, else_br->used_vars)};
                 });
  }

  // Constant leaves: their derivative is zero, which is worth pinning
  // because it travels through the same product and chain rules.
  void register_constant_ops() {
    this->add_op("identity_tensor", 3,
                 [](FuzzyTensorMachine &m,
                    std::size_t depth) -> std::optional<TensorExprInfo> {
                   auto subr = m.generate_at_rank(2, depth - 1);
                   if (!subr)
                     return std::nullopt;
                   auto &sub = *subr;
                   // I * X folds to X, so the identity is added instead.
                   auto I =
                       make_expression<identity_tensor>(FDIM, std::size_t{2});
                   return TensorExprInfo{I + sub.expr, 2, sub.used_vars};
                 });

    this->add_op("levi_civita", 2,
                 [](FuzzyTensorMachine &m,
                    std::size_t) -> std::optional<TensorExprInfo> {
                   auto var = m.pick_rank2_var();
                   if (!var)
                     return std::nullopt;
                   auto lc = levi_civita(FDIM);
                   // rank 3 x rank 2 contracted on one index pair -> rank 3
                   auto expr =
                       inner_product(lc, sequence{3}, var->expr, sequence{1});
                   return TensorExprInfo{expr, 3, {var->name}};
                 });
  }

  std::optional<TensorVarEntry> pick_rank2_var() {
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < m_vars.size(); ++i) {
      if (m_vars[i].rank == 2 && m_vars[i].project == nullptr)
        candidates.push_back(i);
    }
    if (candidates.empty())
      return std::nullopt;
    fuzzy_detail::uniform_int<std::size_t> dist(0, candidates.size() - 1);
    return m_vars[candidates[dist(this->m_rng)]];
  }

  // -----------------------------------------------------------------------
  // Leaf at specific rank
  // -----------------------------------------------------------------------
  std::optional<TensorExprInfo> generate_leaf_at_rank(std::size_t target_rank) {
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < m_vars.size(); ++i) {
      if (m_vars[i].rank == target_rank)
        candidates.push_back(i);
    }
    if (candidates.empty())
      return std::nullopt;
    auto idx = candidates[fuzzy_detail::uniform_int<std::size_t>(
        0, candidates.size() - 1)(this->m_rng)];
    return TensorExprInfo{
        m_vars[idx].expr, m_vars[idx].rank, {m_vars[idx].name}};
  }

  // -----------------------------------------------------------------------
  // Rank-targeting strategies
  // -----------------------------------------------------------------------
  std::optional<TensorExprInfo>
  try_rank_strategy(int strategy, std::size_t target_rank, std::size_t depth) {
    switch (strategy) {
    case 0: {
      auto sub = generate_at_rank(target_rank, depth - 1);
      if (!sub)
        return std::nullopt;
      return TensorExprInfo{-sub->expr, target_rank, sub->used_vars};
    }
    case 1: {
      auto sub = generate_at_rank(target_rank, depth - 1);
      if (!sub)
        return std::nullopt;
      int sv = this->pick_nonzero_scalar();
      auto sc = make_scalar_constant(sv);
      return TensorExprInfo{sc * sub->expr, target_rank, sub->used_vars};
    }
    case 2: {
      if (target_rank < 2)
        return std::nullopt;
      auto sub = generate_at_rank(target_rank, depth - 1);
      if (!sub)
        return std::nullopt;
      auto perm = random_nontrivial_permutation(target_rank);
      return TensorExprInfo{permute_indices(sub->expr, std::move(perm)),
                            target_rank, sub->used_vars};
    }
    case 3: {
      std::size_t total = target_rank + 2;
      std::size_t max_ra = std::min(total - 1, FMAX_RANK);
      if (max_ra < 1)
        return std::nullopt;
      fuzzy_detail::uniform_int<std::size_t> ra_dist(1, max_ra);
      std::size_t ra = ra_dist(this->m_rng);
      std::size_t rb = total - ra;
      if (rb > FMAX_RANK || rb == 0)
        return std::nullopt;
      auto lhs = generate_at_rank(ra, depth - 1);
      if (!lhs)
        return std::nullopt;
      auto rhs = generate_at_rank(rb, depth - 1);
      if (!rhs)
        return std::nullopt;
      auto lhs_pos = sample_positions(ra, 1);
      auto rhs_pos = sample_positions(rb, 1);
      sequence lhs_seq(1), rhs_seq(1);
      lhs_seq[0] = lhs_pos[0];
      rhs_seq[0] = rhs_pos[0];
      auto expr = inner_product(lhs->expr, std::move(lhs_seq), rhs->expr,
                                std::move(rhs_seq));
      return TensorExprInfo{expr, target_rank,
                            Base::merge_vars(lhs->used_vars, rhs->used_vars)};
    }
    case 4: {
      if (target_rank < 2)
        return std::nullopt;
      std::size_t max_ra = std::min(target_rank - 1, FMAX_RANK);
      if (max_ra < 1)
        return std::nullopt;
      fuzzy_detail::uniform_int<std::size_t> ra_dist(1, max_ra);
      std::size_t ra = ra_dist(this->m_rng);
      std::size_t rb = target_rank - ra;
      if (rb > FMAX_RANK || rb == 0)
        return std::nullopt;
      auto lhs = generate_at_rank(ra, depth - 1);
      if (!lhs)
        return std::nullopt;
      auto rhs = generate_at_rank(rb, depth - 1);
      if (!rhs)
        return std::nullopt;
      sequence lhs_seq(ra), rhs_seq(rb);
      std::iota(lhs_seq.begin(), lhs_seq.end(), std::size_t{0});
      std::iota(rhs_seq.begin(), rhs_seq.end(), ra);
      auto expr =
          otimes(lhs->expr, std::move(lhs_seq), rhs->expr, std::move(rhs_seq));
      return TensorExprInfo{expr, target_rank,
                            Base::merge_vars(lhs->used_vars, rhs->used_vars)};
    }
    default:
      return std::nullopt;
    }
  }

  // -----------------------------------------------------------------------
  // Verification via double dispatch
  // -----------------------------------------------------------------------
  VerifyResult verify_ranked(TensorExprInfo const &info,
                             TensorVarEntry const &var,
                             expression_holder<tensor_expression> const &d,
                             std::size_t expr_rank, std::size_t var_rank,
                             std::size_t diff_rank) {
    return dispatch_rank(var_rank, [&](auto VR) -> VerifyResult {
      return dispatch_rank(expr_rank, [&](auto ER) -> VerifyResult {
        constexpr std::size_t vr = decltype(VR)::value;
        constexpr std::size_t er = decltype(ER)::value;
        constexpr std::size_t dr = vr + er;
        if constexpr (dr > FMAX_RANK) {
          return {true, {}};
        } else {
          if (dr != diff_rank)
            return {true, {}};
          return tensor_verify_impl<vr, er, dr>(this->m_seed, m_vars, info, var,
                                                d);
        }
      });
    });
  }

  // -----------------------------------------------------------------------
  // Failure reporting
  // -----------------------------------------------------------------------
  void
  report_failure(std::string const &diagnostic, TensorExprInfo const &info,
                 TensorVarEntry const *var = nullptr,
                 expression_holder<tensor_expression> const *deriv = nullptr) {
    std::ostringstream oss;
    oss << "seed=" << this->m_seed << " depth=" << this->m_depth;
    oss << "\n  " << diagnostic;
    oss << "\n  expr: " << tensor_expr_string(info.expr);
    if (var)
      oss << "\n  var: " << var->name;
    if (deriv)
      oss << "\n  d/d" << (var ? var->name : "?") << ": "
          << tensor_expr_string(*deriv);
    if (!this->op_trace().empty())
      oss << "\n  ops: " << join(this->op_trace(), " -> ");
    oss << "\n  " << reproduction_command();
    ADD_FAILURE() << oss.str();
  }

  std::string reproduction_command() const {
    if (auto forced = this->forced_reproduction_command())
      return *forced;
    unsigned param =
        (this->m_depth == 4) ? this->m_seed - 10000u : this->m_seed;
    return "To reproduce: ./numsim_tenscas_fuzz_test "
           "--gtest_filter='FuzzyTensorSeeds/FuzzyTensorDiffTest.Depth" +
           std::to_string(this->m_depth) + "/" + std::to_string(param) + "'";
  }
};

} // namespace fuzzy_detail

namespace {

// ===========================================================================
// Value-parameterized test suite
// ===========================================================================
class FuzzyTensorDiffTest : public ::testing::TestWithParam<unsigned> {};

// No flaky-seed skip list: seed 10034 (the last entry, an FD-precision
// artifact) is resolved by the 4th-order fuzzy_num_diff_ho (#303). The
// earlier singular-inv seeds (10, 10009) were fixed at the generator.

#define FUZZY_TENSOR_DIFF_TEST_P(TestClass, TestName, SeedOffset, Depth)       \
  TEST_P(TestClass, TestName) {                                                \
    unsigned const seed = GetParam() + SeedOffset##u;                          \
    try {                                                                      \
      numsim::tenscas::fuzzy_detail::FuzzyTensorMachine machine(seed, Depth);  \
      auto result = machine.run_one_test();                                    \
      if (result == numsim::tenscas::fuzzy_detail::TestResult::Skip) {         \
        GTEST_SKIP() << "seed " << GetParam() << ": "                          \
                     << machine.skip_reason();                                 \
      }                                                                        \
      EXPECT_EQ(                                                               \
          static_cast<int>(result),                                            \
          static_cast<int>(numsim::tenscas::fuzzy_detail::TestResult::Pass));  \
    } catch (std::exception const &e) {                                        \
      FAIL() << "Uncaught exception for seed " << GetParam() << ": "           \
             << e.what();                                                      \
    }                                                                          \
  }

FUZZY_TENSOR_DIFF_TEST_P(FuzzyTensorDiffTest, Depth3, 0, 3)
FUZZY_TENSOR_DIFF_TEST_P(FuzzyTensorDiffTest, Depth4, 10000, 4)

INSTANTIATE_TEST_SUITE_P(FuzzyTensorSeeds, FuzzyTensorDiffTest,
                         ::testing::Range(1u, 101u));

} // namespace
} // namespace numsim::tenscas

#endif // FUZZYTENSORDIFFTEST_H
