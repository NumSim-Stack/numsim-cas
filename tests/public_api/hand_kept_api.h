#ifndef NUMSIM_TENSCAS_HAND_KEPT_API_H
#define NUMSIM_TENSCAS_HAND_KEPT_API_H

// The public API that the library's type lists do not enumerate. A row is
// kind, name, domain and a use over `api_samples`; the PublicApi test runs
// every use, so a stale row fails the suite. CALL rows (functions, queries,
// factories) give only the arguments and are used as `name args`, so the
// listed name is the one compiled; USE rows (members, operators, types) give
// the whole use.

#include <algorithm>
#include <numsim_tenscas/core/undefined_policy.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/tensor/tensor_isotropic_functions.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>

namespace numsim::tenscas::public_api {
// Fresh symbols for each use, so facts declared in one row stay there.
struct api_samples {
  expression_holder<scalar_expression> x, y;
  expression_holder<tensor_expression> A, R;
  api_samples()
      : x{std::get<0>(make_scalar_variable("x", positive{}))},
        y{std::get<0>(make_scalar_variable("y"))},
        A{std::get<0>(
            make_tensor_variable(std::tuple{"A", 3, 2}, positive_definite{}))},
        R{std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}))} {}
};

// The closed lists of row kinds and domains; the test checks every row.
inline constexpr std::string_view call_kinds[] = {"factory", "function",
                                                  "query"};
inline constexpr std::string_view use_kinds[] = {"member", "operator", "type"};
inline constexpr std::string_view domains[] = {
    "scalar", "tensor", "tensor_to_scalar", "any", "parser"};
constexpr bool is_one_of(auto const &list, std::string_view value) {
  return std::ranges::find(list, value) != std::ranges::end(list);
}

// Calls f(Tag{}) for each alternative Tag of the fact variant.
template <typename Variant, typename F> void for_each_tag(F &&f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (f(std::variant_alternative_t<I, Variant>{}), ...);
  }(std::make_index_sequence<std::variant_size_v<Variant>>{});
}
} // namespace numsim::tenscas::public_api

// clang-format off
#define NUMSIM_TENSCAS_HAND_KEPT_API(CALL, USE)                                    \
  CALL(factory, make_scalar_variable, scalar, ("a", "b", integer{})) \
  CALL(factory, make_tensor_variable, tensor, (std::tuple{"B", 3, 2}, Symmetric{})) \
  CALL(factory, make_scalar_constant, scalar, (2)) \
  CALL(factory, make_scalar_named_expression, scalar, ("f", s.x * s.y)) \
  CALL(factory, make_expression, any, <identity_tensor>(3, 2)) \
  CALL(factory, make_projector, tensor, (3, 2, Symmetric{}, DeviatoricTag{})) \
  CALL(factory, P_sym, tensor, (3)) \
  CALL(factory, P_skew, tensor, (3)) \
  CALL(factory, P_vol, tensor, (3)) \
  CALL(factory, P_devi, tensor, (3)) \
  CALL(factory, P_harm, tensor, (3, 2)) \
  CALL(factory, P_minor4, tensor, (3)) \
  CALL(factory, P_major4, tensor, (3)) \
  CALL(factory, P_minor_major4, tensor, (3)) \
  USE(member, assumption, scalar, s.y.assumption(positive{}, integer{})) \
  USE(member, assumption, tensor, s.R.assumption(Symmetric{}, positive_definite{})) \
  CALL(function, remove_assumption, scalar, (s.x * s.y, positive{})) \
  CALL(function, assume_proper_rotation, tensor, (s.R)) \
  CALL(function, assume_improper_rotation, tensor, (s.R)) \
  USE(operator, arithmetic, scalar, s.x + s.y - s.x * s.y / s.x) \
  USE(operator, arithmetic, tensor, s.A + s.A - s.A * s.A) \
  USE(operator, arithmetic, tensor_to_scalar, trace(s.A) + det(s.A) * trace(s.A) / det(s.A)) \
  CALL(function, diff, scalar, (s.x * s.y, s.x)) \
  CALL(function, diff, tensor, (trans(s.A), s.A)) \
  CALL(function, diff, tensor_to_scalar, (trace(s.A * s.A), s.A)) \
  CALL(function, substitute, scalar, (s.x + s.y, s.y, s.x)) \
  CALL(function, substitute, tensor, (s.x * s.A + s.R, s.R, s.A)) \
  CALL(function, substitute, tensor_to_scalar, (trace(s.R), s.R, s.A)) \
  CALL(function, substitute_counted, scalar, (s.x + s.y, s.y, s.x)) \
  CALL(function, substitute_counted, tensor, (s.x * s.A + s.R, s.R, s.A)) \
  CALL(function, substitute_counted, tensor_to_scalar, (trace(s.R), s.R, s.A)) \
  CALL(function, contains_symbol, scalar, (s.x * s.y)) \
  CALL(function, contains_expression, scalar, (s.x * s.y, s.x)) \
  CALL(function, contains_expression, tensor, (s.A * s.R, s.R)) \
  CALL(function, isotropic_tangent, tensor, (s.A, isotropic_kind::log)) \
  CALL(function, isotropic_derivative, tensor, (s.A, isotropic_kind::log, s.A)) \
  CALL(function, spectral_guard, tensor, (s.A, s.A, isotropic_kind::log)) \
  CALL(function, default_undefined_policy, any, <double>().on_unordered("x")) \
  CALL(function, solve, scalar, (s.y - make_scalar_constant(3), s.y)) \
  CALL(function, solve, tensor, (s.R - s.A, s.R)) \
  USE(type, solve_result, any, solve(s.y * s.y + s.x, s.y).no_solution()) \
  CALL(function, deep_copy, scalar, (s.x * s.y)) \
  CALL(function, version, any, ()) \
  CALL(function, version_major, any, ()) \
  CALL(function, version_minor, any, ()) \
  CALL(function, version_patch, any, ()) \
  CALL(function, max_expression_depth, any, ()) \
  CALL(function, set_max_expression_depth, any, (max_expression_depth())) \
  CALL(function, to_string, scalar, (s.x)) \
  CALL(function, to_string, tensor, (s.A)) \
  CALL(function, to_string, tensor_to_scalar, (trace(s.A))) \
  CALL(function, to_latex, scalar, (s.x)) \
  CALL(function, to_latex, tensor, (s.A)) \
  CALL(function, to_latex, tensor_to_scalar, (trace(s.A))) \
  CALL(function, eigen_decomposition, tensor, (s.A)) \
  USE(type, scalar_evaluator, scalar, [&] { scalar_evaluator<double> ev; ev.set(s.x, 2.0); return ev.apply(s.x * s.x); }()) \
  USE(type, tensor_evaluator, tensor, [&] { tensor_evaluator<double> ev; return ev.apply(make_expression<identity_tensor>(3, 2)); }()) \
  USE(type, tensor_to_scalar_evaluator, tensor_to_scalar, [&] { tensor_to_scalar_evaluator<double> ev; return ev.apply(trace(make_expression<identity_tensor>(3, 2))); }()) \
  USE(type, scalar_limit_visitor, scalar, scalar_limit_visitor(s.x, {limit_target::point::zero_plus}).apply(s.x)) \
  USE(type, tensor_to_scalar_limit_visitor, tensor_to_scalar, tensor_to_scalar_limit_visitor(s.A, {limit_target::point::zero_plus}).apply(det(s.A))) \
  USE(type, undefined_policy, any, [&] { throw_on_undefined<double> const policy; undefined_policy<double> const &base = policy; scalar_evaluator<double> ev(base); ev.set(s.x, 2.0); return ev.apply(s.x); }()) \
  USE(type, scalar_program, scalar, scalar_program({s.x * s.x}, {s.x})) \
  CALL(query, is_positive, scalar, (s.x)) \
  CALL(query, is_negative, scalar, (s.x)) \
  CALL(query, is_nonnegative, scalar, (s.x)) \
  CALL(query, is_nonpositive, scalar, (s.x)) \
  CALL(query, is_nonzero, scalar, (s.x)) \
  CALL(query, is_integer, scalar, (s.x)) \
  CALL(query, is_even, scalar, (s.x)) \
  CALL(query, is_rational, scalar, (s.x)) \
  CALL(query, is_real, scalar, (s.x)) \
  CALL(query, is_symmetric, tensor, (s.A)) \
  CALL(query, is_skew, tensor, (s.A)) \
  CALL(query, is_volumetric, tensor, (s.A)) \
  CALL(query, is_deviatoric, tensor, (s.A)) \
  CALL(query, is_minor, tensor, (s.A)) \
  CALL(query, is_major, tensor, (s.A)) \
  CALL(query, is_minor_major, tensor, (s.A)) \
  CALL(query, is_orthogonal, tensor, (s.A)) \
  CALL(query, is_proper_rotation, tensor, (s.A)) \
  CALL(query, is_improper_rotation, tensor, (s.A)) \
  CALL(query, is_positive_definite, tensor, (s.A)) \
  CALL(query, is_positive_semidefinite, tensor, (s.A))

// Parser entry points, built and tested only with the parser library; their
// uses run in namespace parser with a symbol table `t` that declares `A`.
#define NUMSIM_TENSCAS_HAND_KEPT_PARSER_API(CALL, USE)                             \
  USE(type, symbol_table, parser, symbol_table{}) \
  CALL(function, parse, parser, ("x + 1", t)) \
  CALL(function, parse_scalar, parser, ("sin(x)", t)) \
  CALL(function, parse_tensor, parser, ("trans(A)", t)) \
  CALL(function, parse_t2s, parser, ("tr(A)", t))
// clang-format on

#endif // NUMSIM_TENSCAS_HAND_KEPT_API_H
