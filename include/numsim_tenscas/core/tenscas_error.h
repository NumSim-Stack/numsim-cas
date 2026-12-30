#ifndef TENSCAS_ERROR_H
#define TENSCAS_ERROR_H

#include <stdexcept>

namespace numsim::tenscas {

class tenscas_error : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

class evaluation_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

class not_implemented_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

class invalid_expression_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

// Thrown by expression_holder::assumption() when invoked on a compound
// expression. In the SymPy-style assumption model, only Symbols (leaves)
// can carry user-asserted facts; compounds derive their facts from
// leaves + structural rules.
class invalid_assumption_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

class internal_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

// Thrown when a node would nest deeper than max_expression_depth() (see
// expression_depth.h), or when a parse would run out of thread stack.
class depth_limit_error : public tenscas_error {
  using tenscas_error::tenscas_error;
};

} // namespace numsim::tenscas

// Every error class with its base, for bindings; the API test checks that the
// list matches the classes.
#define NUMSIM_TENSCAS_ERROR_LIST(X)                                           \
  X(tenscas_error, std::runtime_error)                                         \
  X(evaluation_error, tenscas_error)                                           \
  X(not_implemented_error, tenscas_error)                                      \
  X(invalid_expression_error, tenscas_error)                                   \
  X(invalid_assumption_error, tenscas_error)                                   \
  X(internal_error, tenscas_error)                                             \
  X(depth_limit_error, tenscas_error)

#endif // TENSCAS_ERROR_H
