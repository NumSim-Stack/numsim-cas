#ifndef NUMSIM_CAS_HAND_KEPT_API_H
#define NUMSIM_CAS_HAND_KEPT_API_H

// The public API that the library's type lists do not enumerate. A row is
// kind, name, domain and a use of the entry over `api_samples`; the
// PublicApi test evaluates every use, so a stale row fails the suite.

#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>
#include <tuple>

namespace numsim::cas::public_api {
// Fresh symbols for each use, so facts declared in one row stay there.
struct api_samples {
  expression_holder<scalar_expression> x, y;
  expression_holder<tensor_expression> A;
  api_samples()
      : x{std::get<0>(make_scalar_variable("x", positive{}))},
        y{std::get<0>(make_scalar_variable("y"))},
        A{std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2},
                                           positive_definite{}))} {}
};
} // namespace numsim::cas::public_api

// clang-format off
#define NUMSIM_CAS_HAND_KEPT_API(X)                                            \
  X(factory, make_scalar_variable, scalar, make_scalar_variable("a", "b", integer{})) \
  X(factory, make_tensor_variable, tensor, make_tensor_variable(std::tuple{"B", 3, 2}, Symmetric{})) \
  X(factory, make_scalar_constant, scalar, make_scalar_constant(2)) \
  X(factory, identity_tensor, tensor, make_expression<identity_tensor>(3, 2)) \
  X(member, assumption, scalar, std::get<0>(make_scalar_variable("c")).assumption(positive{}, integer{})) \
  X(member, assumption, tensor, std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2})).assumption(Symmetric{}, positive_definite{})) \
  X(operator, arithmetic, scalar, s.x + s.y - s.x * s.y / s.x) \
  X(operator, arithmetic, tensor, s.A + s.A - s.A * s.A) \
  X(operator, arithmetic, tensor_to_scalar, trace(s.A) + det(s.A) * trace(s.A) / det(s.A)) \
  X(function, diff, scalar, diff(s.x * s.y, s.x)) \
  X(function, diff, tensor, diff(trans(s.A), s.A)) \
  X(function, diff, tensor_to_scalar, diff(trace(s.A * s.A), s.A)) \
  X(function, substitute, scalar, substitute(s.x + s.y, s.y, s.x)) \
  X(function, solve, scalar, solve(s.y - make_scalar_constant(3), s.y)) \
  X(function, to_string, any, to_string(s.x) + to_string(s.A) + to_string(trace(s.A))) \
  X(function, to_latex, any, to_latex(s.x) + to_latex(s.A) + to_latex(trace(s.A))) \
  X(function, eigen_decomposition, tensor, eigen_decomposition(s.A).value(0)) \
  X(type, scalar_evaluator, scalar, [&] { scalar_evaluator<double> ev; ev.set(s.x, 2.0); return ev.apply(s.x * s.x); }()) \
  X(type, tensor_evaluator, tensor, [&] { tensor_evaluator<double> ev; return ev.apply(make_expression<identity_tensor>(3, 2)); }()) \
  X(type, tensor_to_scalar_evaluator, tensor_to_scalar, [&] { tensor_to_scalar_evaluator<double> ev; return ev.apply(trace(make_expression<identity_tensor>(3, 2))); }()) \
  X(type, scalar_limit_visitor, scalar, scalar_limit_visitor(s.x, {limit_target::point::zero_plus}).apply(s.x)) \
  X(type, scalar_program, scalar, scalar_program({s.x * s.x}, {s.x})) \
  X(query, is_positive, scalar, is_positive(s.x)) \
  X(query, is_negative, scalar, is_negative(s.x)) \
  X(query, is_nonnegative, scalar, is_nonnegative(s.x)) \
  X(query, is_nonpositive, scalar, is_nonpositive(s.x)) \
  X(query, is_nonzero, scalar, is_nonzero(s.x)) \
  X(query, is_integer, scalar, is_integer(s.x)) \
  X(query, is_even, scalar, is_even(s.x)) \
  X(query, is_rational, scalar, is_rational(s.x)) \
  X(query, is_real, scalar, is_real(s.x)) \
  X(query, is_symmetric, tensor, is_symmetric(s.A)) \
  X(query, is_skew, tensor, is_skew(s.A)) \
  X(query, is_volumetric, tensor, is_volumetric(s.A)) \
  X(query, is_deviatoric, tensor, is_deviatoric(s.A)) \
  X(query, is_minor, tensor, is_minor(s.A)) \
  X(query, is_major, tensor, is_major(s.A)) \
  X(query, is_minor_major, tensor, is_minor_major(s.A)) \
  X(query, is_orthogonal, tensor, is_orthogonal(s.A)) \
  X(query, is_positive_definite, tensor, is_positive_definite(s.A)) \
  X(query, is_positive_semidefinite, tensor, is_positive_semidefinite(s.A))

// Parser entry points; built and tested only with the parser library.
#define NUMSIM_CAS_HAND_KEPT_PARSER_API(X)                                     \
  X(type, symbol_table, parser, parser::symbol_table{}) \
  X(function, parse, parser, [] { parser::symbol_table t; return parser::parse("x + 1", t); }()) \
  X(function, parse_scalar, parser, [] { parser::symbol_table t; return parser::parse_scalar("sin(x)", t); }()) \
  X(function, parse_tensor, parser, [] { parser::symbol_table t; t.get_or_declare_tensor("A", 2, 3); return parser::parse_tensor("trans(A)", t); }()) \
  X(function, parse_t2s, parser, [] { parser::symbol_table t; t.get_or_declare_tensor("A", 2, 3); return parser::parse_t2s("tr(A)", t); }())

// The error hierarchy: name and direct base.
#define NUMSIM_CAS_ERRORS(X)                                                   \
  X(cas_error, std::runtime_error) \
  X(evaluation_error, cas_error) \
  X(not_implemented_error, cas_error) \
  X(invalid_expression_error, cas_error) \
  X(invalid_assumption_error, cas_error) \
  X(internal_error, cas_error)

#define NUMSIM_CAS_PARSER_ERRORS(X)                                            \
  X(parse_error, cas_error) \
  X(lexical_error, parse_error) \
  X(syntax_error, parse_error) \
  X(unknown_symbol_error, parse_error) \
  X(unknown_function_error, parse_error) \
  X(arity_error, parse_error) \
  X(type_mismatch_error, parse_error) \
  X(redeclaration_error, parse_error) \
  X(type_collision_error, parse_error)
// clang-format on

#endif // NUMSIM_CAS_HAND_KEPT_API_H
