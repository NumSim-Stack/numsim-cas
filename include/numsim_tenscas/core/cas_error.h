#ifndef CAS_ERROR_H
#define CAS_ERROR_H

#include <stdexcept>

namespace numsim::tenscas {

class cas_error : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

class evaluation_error : public cas_error {
  using cas_error::cas_error;
};

class not_implemented_error : public cas_error {
  using cas_error::cas_error;
};

class invalid_expression_error : public cas_error {
  using cas_error::cas_error;
};

// Thrown by expression_holder::assumption() when invoked on a compound
// expression. In the SymPy-style assumption model, only Symbols (leaves)
// can carry user-asserted facts; compounds derive their facts from
// leaves + structural rules.
class invalid_assumption_error : public cas_error {
  using cas_error::cas_error;
};

class internal_error : public cas_error {
  using cas_error::cas_error;
};

// Thrown when a node would nest deeper than max_expression_depth() (see
// expression_depth.h), or when a parse would run out of thread stack.
class depth_limit_error : public cas_error {
  using cas_error::cas_error;
};

} // namespace numsim::tenscas

// Every error class with its base, for bindings; the API test checks that the
// list matches the classes.
#define NUMSIM_TENSCAS_ERROR_LIST(X)                                           \
  X(cas_error, std::runtime_error)                                             \
  X(evaluation_error, cas_error)                                               \
  X(not_implemented_error, cas_error)                                          \
  X(invalid_expression_error, cas_error)                                       \
  X(invalid_assumption_error, cas_error)                                       \
  X(internal_error, cas_error)                                                 \
  X(depth_limit_error, cas_error)

#endif // CAS_ERROR_H
