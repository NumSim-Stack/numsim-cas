# Names no row lists yet, as the scan found them; each group waits for a
# decision: a row in docs/public_api.json, a move into detail, or `internal`.
set(unlisted
    # Named as public by the issue; each needs a row
    sequence match_strategy exact_match_strategy exact_node_match match_chain
    match_residual substitution_context propagate_undefined throw_on_undefined
    exact_match exact_match_t substitution_result
    # Row, detail or internal: basic_functions.h
    get_all
    # Row, detail or internal: core/assumptions.h
    real_tag complex_tag symmetric skewsymmetric volumetric deviatoric unkown
    numeric_assumption_less tensor_algebra_assumption_less symbol_seal
    basic_assumption_manager equal not_equal greater greater_equal less
    less_equal relation cmp_vec cmp_vecseq numeric_assumption
    tensor_algebra_assumption numeric_assumption_manager
    tensor_algebra_assumption_manager kind set
    # Row, detail or internal: core/binary_op.h
    binary_op operator< operator> operator== operator!=
    # Row, detail or internal: core/contains_expression.h
    depends_on_tensor
    # Row, detail or internal: core/core_fwd.h
    expression_holder n_ary_tree n_ary_vector symbol_base unary_op
    # Row, detail or internal: core/differentiation_variable.h
    differentiation_variable
    # Row, detail or internal: core/domain_traits.h
    domain_traits get_coefficient basic_expression_domain
    arithmetic_expression_domain
    # Row, detail or internal: core/evaluator_base.h
    evaluator_base tensor_data_base
    # Row, detail or internal: core/expression.h
    expression
    # Row, detail or internal: core/expression_depth.h
    default_max_expression_depth
    # Row, detail or internal: core/expression_holder.h
    expression_details same_term assumption_fact_for
    # Row, detail or internal: core/hash_functions.h
    hash_combine hash_t
    # Row, detail or internal: core/like_term_index.h
    like_term_index no_like_term_index
    # Row, detail or internal: core/limit_algebra.h
    limit_algebra
    # Row, detail or internal: core/limit_memo.h
    memo
    # Row, detail or internal: core/limit_result.h
    growth_rate limit_result limit_target
    # Row, detail or internal: core/limit_sign.h
    target_side target_is_zero target_side_excluded int_exponent real_value
    for_each_factor nonnegative_sign near_target vanishes_like_power strictly
    # Row, detail or internal: core/n_ary_tree.h
    get is_sum_node_v
    # Row, detail or internal: core/operators.h
    operator+ operator- operator* operator/
    # Row, detail or internal: core/piecewise_kernel.h
    piecewise_kernel
    # Row, detail or internal: core/print_mul_fractions.h
    fraction_entry prints_as_root divisor_reads_back partition_mul_fractions
    wrapped_fractions print_denominator
    # Row, detail or internal: core/require_valid.h
    require_valid
    # Row, detail or internal: core/scalar_number.h
    rational_t big_exact scalar_number number_format number_string write_number
    one_of_kind exact_numerator exact_denominator exact_value exact_floor
    exact_gcd
    # Row, detail or internal: core/structural_match.h
    pattern_form additive_terms factor_powers multiplicative_factors
    sub_multiset_match power_match structural_match
    # Row, detail or internal: core/term_scaling.h
    term_scaling
    # Row, detail or internal: core/ternary_op.h
    ternary_op
    # Row, detail or internal: core/unary_op.h
    negation_op
    # Row, detail or internal: core/visitor_base.h
    visitable visitable_impl visitor_return visitor visitor_const
    # Row, detail or internal: functions.h
    fold_into_term add_insert_signed
    # Row, detail or internal: latex_config.h
    latex_config
    # Row, detail or internal: latex_printer_base.h
    latex_printer_base
    # Row, detail or internal: numsim_tenscas_forward.h
    compare_less_operator
    # Row, detail or internal: numsim_tenscas_type_traits.h
    visitor_output visitor_evaluate visitor_derivative scalar_expr_less get_type
    operator_overload variant_index result_expression variant expr_set expr_map
    tensor_data_ptr expr_ordered_map expr_vector remove_cvref_t type_id
    tensor_data_eval_up_unary tensor_data_eval_up_binary get_type_t is_detected
    has_coefficient has_symbol_map has_update_hash isScalarOne isScalarZero
    isScalarConstant result_expression_t holds_alternative visit is_detected_v
    # Row, detail or internal: parser/parser.h
    parsed_expression
    # Row, detail or internal: printer_base.h
    Precedence printer_base nested_factor_precedence
    # Row, detail or internal: scalar/scalar_assume.h
    infer_assumptions apply_assumption
    # Row, detail or internal: scalar/scalar_diff.h
    tag_invoke
    # Row, detail or internal: scalar/scalar_expression.h
    scalar_expression scalar_expr_holder
    # Row, detail or internal: scalar/scalar_function_domains.h
    scalar_function_table scalar_argument_facts
    # Row, detail or internal: scalar/scalar_functions.h
    get_scalar_number try_int_constant
    # Row, detail or internal: scalar/scalar_globals.h
    get_scalar_zero get_scalar_one
    # Row, detail or internal: scalar/scalar_io.h
    print operator<<
    # Row, detail or internal: scalar/scalar_operands.h
    operands with_operands
    # Row, detail or internal: scalar/scalar_solve.h
    polynomial_solver polynomial_coefficients
    # Row, detail or internal: scalar/scalar_visitor_typedef.h
    scalar_node_types scalar_visitor_return_t scalar_visitor_return_expr_t
    scalar_visitor_t scalar_visitor_const_t scalar_visitable_t
    scalar_node_base_t
    # Row, detail or internal: scalar/visitors/scalar_assumption_propagator.h
    scalar_assumption_propagator propagate_assumptions
    # Row, detail or internal: scalar/visitors/scalar_differentiation.h
    scalar_differentiation
    # Row, detail or internal: scalar/visitors/scalar_latex_printer.h
    scalar_latex_printer
    # Row, detail or internal: scalar/visitors/scalar_printer.h
    scalar_printer
    # Row, detail or internal: scalar/visitors/scalar_rebuild_visitor.h
    scalar_rebuild_visitor
    # Row, detail or internal: scalar/visitors/scalar_substitution.h
    scalar_substitution
    # Row, detail or internal: solve_result.h
    nonzero_condition nonnegative_condition solve_condition_domain solve_branch
    solve_roots solve_all_values solve_independent solve_unsupported
    solve_condition solve_condition_domain_t
    # Row, detail or internal: substitution_guard.h
    validate_substitution
    # Row, detail or internal: tensor/data/spectral_decomposition_cache.h
    cached_decompose decomposition
    # Row, detail or internal: tensor/data/tensor_data.h
    tensor_data
    # Row, detail or internal: tensor/data/tensor_data_add.h
    tensor_data_add
    # Row, detail or internal: tensor/data/tensor_data_eval.h
    tensor_data_eval
    # Row, detail or internal: tensor/data/tensor_data_inner_product.h
    tensor_data_inner_product
    # Row, detail or internal: tensor/data/tensor_data_isotropic.h
    tensor_data_isotropic_value_wrapper tensor_data_divided_difference_wrapper
    tensor_data_spectral_guard_wrapper
    # Row, detail or internal: tensor/data/tensor_data_make_imp.h
    make_tensor_data_imp
    # Row, detail or internal: tensor/data/tensor_data_outer_product.h
    tensor_data_outer_product
    # Row, detail or internal: tensor/data/tensor_data_permute_indices.h
    tensor_data_permute_indices
    # Row, detail or internal: tensor/data/tensor_data_projector.h
    tensor_data_projector
    # Row, detail or internal: tensor/data/tensor_data_scalar_mul.h
    tensor_data_scalar_mul
    # Row, detail or internal: tensor/data/tensor_data_sub.h
    tensor_data_sub
    # Row, detail or internal: tensor/data/tensor_data_to_scalar_wrapper.h
    tensor_data_to_scalar_wrapper tensor_data_dcontract_wrapper
    tensor_data_eigenvalue_wrapper trace_op det_op norm_op dcontract_self_op
    # Row, detail or internal: tensor/data/tensor_data_unary_wrapper.h
    tensor_data_unary_wrapper tensor_data_unary_checked_wrapper
    tensor_data_eigenprojection_wrapper tensor_data_eigenvector_wrapper
    tensor_data_identity tensor_data_levi_civita invf adj neg
    tmech_op_with_domain
    # Row, detail or internal: tensor/isotropic_kind.h
    isotropic_kind name
    # Row, detail or internal: tensor/projection_tensor.h
    Parallel Perp tensor_trace_print_visitor
    # Row, detail or internal: tensor/projector_algebra.h
    ProjKind projector_contraction_info ContractionRule
    contraction_simplification classify_space classify space_for_kind
    as_projector_contraction contraction_rule addition_rule
    try_simplify_projector_contraction apply_projection
    # Row, detail or internal: tensor/sequence.h
    concat concat_all split split_many permute invert_perm
    # Row, detail or internal: tensor/skew_classification.h
    contains_skew_factor
    # Row, detail or internal: tensor/tensor.h
    call_tensor
    # Row, detail or internal: tensor/tensor_expression.h
    tensor_expression tensor_expr_holder
    # Row, detail or internal: tensor/tensor_fact_inference.h
    tensor_fact_view infer_tensor_facts tensor_facts
    # Row, detail or internal: tensor/tensor_functions.h
    dev_projection sym_projection vol_projection skew_projection
    projector_function
    # Row, detail or internal: tensor/tensor_solve.h
    tensor_solver
    # Row, detail or internal: tensor/tensor_space.h
    Full Sym_r Anti_r Harm_r tensor_space space_tag walk_space hash_space
    space_less refine_tensor_space join_tensor_space
    # Row, detail or internal: tensor/tensor_visitor_typedef.h
    tensor_node_types tensor_visitor_return_t tensor_visitor_return_expr_t
    tensor_visitor_t tensor_visitor_const_t tensor_visitable_t
    tensor_node_base_t
    # Row, detail or internal: tensor/visitors/tensor_differentiation.h
    tensor_differentiation
    # Row, detail or internal: tensor/visitors/tensor_differentiation_wrt_scalar.h
    tensor_differentiation_wrt_scalar
    # Row, detail or internal: tensor/visitors/tensor_latex_printer.h
    tensor_latex_printer
    # Row, detail or internal: tensor/visitors/tensor_printer.h
    tensor_printer
    # Row, detail or internal: tensor/visitors/tensor_rebuild_visitor.h
    tensor_rebuild_visitor
    # Row, detail or internal: tensor/visitors/tensor_substitution.h
    tensor_substitution
    # Row, detail or internal: tensor_to_scalar/tensor_to_scalar_expression.h
    tensor_to_scalar_expression tensor_to_scalar_expr_holder
    # Row, detail or internal: tensor_to_scalar/tensor_to_scalar_function_domains.h
    tensor_to_scalar_function_table tensor_to_scalar_argument_facts
    # Row, detail or internal: tensor_to_scalar/tensor_to_scalar_positivity_propagation.h
    read
    # Row, detail or internal: tensor_to_scalar/tensor_to_scalar_visitor_typedef.h
    tensor_to_scalar_node_types tensor_to_scalar_visitor_return_t
    tensor_to_scalar_visitor_return_expr_t tensor_to_scalar_visitor_t
    tensor_to_scalar_visitor_const_t tensor_to_scalar_visitable_t
    tensor_to_scalar_node_base_t
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h
    tensor_to_scalar_differentiation
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_differentiation_wrt_scalar.h
    tensor_to_scalar_differentiation_wrt_scalar
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h
    tensor_to_scalar_latex_printer
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h
    dependency_mode
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_printer.h
    tensor_to_scalar_printer
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_rebuild_visitor.h
    tensor_to_scalar_rebuild_visitor
    # Row, detail or internal: tensor_to_scalar/visitors/tensor_to_scalar_substitution.h
    tensor_to_scalar_substitution
    # Row, detail or internal: term_order.h
    term_order print_order structural_term_order hash_term_order
    default_print_order
    # Row, detail or internal: type_list.h
    type_list get_derived type_list_contains node_id node_ids_unique get_index
    type_list_contains_v
    # Row, detail or internal: update_hash.h
    update_hash
    # Row, detail or internal: utility_func.h
    tuple
    # Simplifier helpers; move to detail or mark internal: core/sign_rules.h
    sum product exponent_number at_least_nonneg at_least_nonpos
    provably_negative closed exponent_number_of power negated maximum minimum
    either indicator facts
    # Simplifier helpers; move to detail or mark internal: core/simplifier/sum_form.h
    normal_form_traits
    # Simplifier helpers; move to detail or mark internal: scalar/scalar_binary_simplify_fwd.h
    binary_scalar_pow_simplify fold_scalar_numeric_pow
    binary_scalar_mul_simplify binary_scalar_add_simplify
    binary_scalar_sub_simplify
    # Simplifier helpers; move to detail or mark internal: scalar/simplifier/scalar_function_rules.h
    fold fold_power try_value_at_zero try_sin_zero try_sin_inverse try_sin_odd
    try_cos_zero try_cos_inverse try_cos_even try_tan_zero try_tan_inverse
    try_tan_odd try_asin_zero try_asin_odd try_acos_one try_atan_zero
    try_atan_odd try_exp_zero try_exp_of_log try_log_one try_log_of_exp
    try_log_of_sqrt try_log_of_pow try_sqrt_zero try_sqrt_one try_sqrt_of_square
    try_sqrt_of_exp try_abs_nonneg try_abs_nonpos try_sign_zero
    try_sign_positive try_sign_negative try_cos_of_asin try_sin_of_acos
    try_tan_of_asin try_sin_of_atan try_cos_of_atan holder traits inverse_pair
    sin_of_asin cos_of_acos tan_of_atan exp_of_log log_of_exp sign_of_positive
    sign_of_negative
    # Simplifier helpers; move to detail or mark internal: scalar/simplifier/scalar_function_simplifier.h
    scalar_function_simplifier
    # Simplifier helpers; move to detail or mark internal: scalar/simplifier/scalar_simplifier_mul.h
    split_shared_pow_product scalar_traits
    # Simplifier helpers; move to detail or mark internal: scalar/simplifier/scalar_simplifier_pow.h
    pow_default pow_pow pow_base
    # Simplifier helpers; move to detail or mark internal: tensor/simplifier/tensor_function_rules.h
    compose_negative_powers merge_negative_power cancel_negative_power
    projector_pair inv_of_inv
    # Simplifier helpers; move to detail or mark internal: tensor/simplifier/tensor_projector_simplifier.h
    tensor_projector_simplifier
    # Simplifier helpers; move to detail or mark internal: tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h
    try_dot_product_zero try_dot_zero try_dot_negative try_trace_zero
    try_trace_identity try_trace_of_trans try_trace_scalar_mul try_trace_add
    try_trace_negative try_trace_outer_product try_norm_zero try_norm_of_trans
    try_norm_scalar_mul try_norm_negative try_det_zero try_det_identity
    try_det_singular try_det_chirality try_det_inv try_det_trans
    try_det_outer_product try_det_scalar_mul try_det_mul try_det_negative
    try_sqrt_wrapper_one tensor_holder t2s_holder
    # Simplifier helpers; move to detail or mark internal: tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_mul.h
    tensor_to_scalar_traits)
