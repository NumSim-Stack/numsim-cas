#ifndef PUBLIC_API_TEST_H
#define PUBLIC_API_TEST_H

#include "public_api/hand_kept_api.h"
#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#ifdef NUMSIM_CAS_PARSER_ENABLED
#include <numsim_cas/parser/parse_error.h>
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>
#endif

namespace numsim::cas {
namespace {
// Runs the use of each hand-kept row on fresh samples; a row whose entry
// was renamed or removed no longer compiles, one that broke throws.
template <typename Use> void expect_usable(Use use, char const *row) {
  try {
    use();
  } catch (std::exception const &error) {
    ADD_FAILURE() << row << ": " << error.what();
  }
}

#define NUMSIM_CAS_API_USE(KIND, NAME, DOMAIN, USE)                            \
  expect_usable(                                                               \
      [] {                                                                     \
        public_api::api_samples s;                                             \
        [[maybe_unused]] auto const used = USE;                                \
      },                                                                       \
      #KIND " " #NAME " (" #DOMAIN ")");

TEST(PublicApi,
     HandKeptEntriesAreUsable){NUMSIM_CAS_HAND_KEPT_API(NUMSIM_CAS_API_USE)}

#ifdef NUMSIM_CAS_PARSER_ENABLED
TEST(PublicApi, HandKeptParserEntriesAreUsable) {
  NUMSIM_CAS_HAND_KEPT_PARSER_API(NUMSIM_CAS_API_USE)
}
#endif
#undef NUMSIM_CAS_API_USE

// Each listed error derives from the listed base.
#define NUMSIM_CAS_API_ERROR(NAME, BASE)                                       \
  static_assert(std::is_base_of_v<BASE, NAME>, #NAME " derives from " #BASE);

TEST(PublicApi, ErrorsDeriveFromTheirListedBase) {
  NUMSIM_CAS_ERRORS(NUMSIM_CAS_API_ERROR)
#ifdef NUMSIM_CAS_PARSER_ENABLED
  using namespace parser;
  NUMSIM_CAS_PARSER_ERRORS(NUMSIM_CAS_API_ERROR)
#endif
  SUCCEED();
}
#undef NUMSIM_CAS_API_ERROR

// The manifest marks a fact assertable from the closure table; check that
// the fluent API agrees for every alternative of the fact variant.
template <std::size_t... I>
constexpr bool assertable_matches_fluent_api(std::index_sequence<I...>) {
  return (
      (detail::assertable_scalar_fact<
           std::variant_alternative_t<I, numeric_assumption>> ==
       assumption_fact_for<scalar_expression, std::variant_alternative_t<
                                                  I, numeric_assumption>>) &&
      ...);
}

TEST(PublicApi, AssertableScalarFactsMatchTheFluentApi) {
  static_assert(assertable_matches_fluent_api(
      std::make_index_sequence<std::variant_size_v<numeric_assumption>>{}));
  SUCCEED();
}
} // namespace
} // namespace numsim::cas

#endif // PUBLIC_API_TEST_H
