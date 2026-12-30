#ifndef PUBLIC_API_TEST_H
#define PUBLIC_API_TEST_H

#include "public_api/hand_kept_api.h"
#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parse_error.h>
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

namespace numsim::tenscas {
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

// NUMSIM_TENSCAS_API_SETUP declares what the uses of a list see.
#define NUMSIM_TENSCAS_API_ROW(KIND, NAME, DOMAIN, USE)                        \
  expect_usable(                                                               \
      [] {                                                                     \
        NUMSIM_TENSCAS_API_SETUP;                                              \
        return USE;                                                            \
      },                                                                       \
      #KIND " " #NAME " (" #DOMAIN ")");
#define NUMSIM_TENSCAS_API_CALL(KIND, NAME, DOMAIN, ARGS)                      \
  static_assert(public_api::is_one_of(public_api::call_kinds, #KIND) &&        \
                    public_api::is_one_of(public_api::domains, #DOMAIN),       \
                #NAME " needs a CALL kind and a listed domain");               \
  NUMSIM_TENSCAS_API_ROW(KIND, NAME, DOMAIN, NAME ARGS)
#define NUMSIM_TENSCAS_API_USE(KIND, NAME, DOMAIN, USE)                        \
  static_assert(public_api::is_one_of(public_api::use_kinds, #KIND) &&         \
                    public_api::is_one_of(public_api::domains, #DOMAIN),       \
                #NAME " needs a USE kind and a listed domain");                \
  NUMSIM_TENSCAS_API_ROW(KIND, NAME, DOMAIN, USE)

#define NUMSIM_TENSCAS_API_SETUP public_api::api_samples s
TEST(PublicApi, HandKeptEntriesAreUsable) {
  NUMSIM_TENSCAS_HAND_KEPT_API(NUMSIM_TENSCAS_API_CALL, NUMSIM_TENSCAS_API_USE)
}
#undef NUMSIM_TENSCAS_API_SETUP

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#define NUMSIM_TENSCAS_API_SETUP                                               \
  using namespace parser;                                                      \
  symbol_table t;                                                              \
  t.get_or_declare_tensor("A", 2, 3)
TEST(PublicApi, HandKeptParserEntriesAreUsable) {
  NUMSIM_TENSCAS_HAND_KEPT_PARSER_API(NUMSIM_TENSCAS_API_CALL,
                                      NUMSIM_TENSCAS_API_USE)
}
#undef NUMSIM_TENSCAS_API_SETUP
#endif
#undef NUMSIM_TENSCAS_API_ROW
#undef NUMSIM_TENSCAS_API_CALL
#undef NUMSIM_TENSCAS_API_USE

// Each listed error derives from its listed base. The header scan
// (PublicApi.HeadersAreListed) checks that the base is the declared one.
#define NUMSIM_TENSCAS_API_ERROR(NAME, BASE)                                   \
  static_assert(std::is_base_of_v<BASE, NAME>, #NAME " derives from " #BASE);

TEST(PublicApi, ErrorsDeriveFromTheirListedBase) {
  NUMSIM_TENSCAS_ERROR_LIST(NUMSIM_TENSCAS_API_ERROR)
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
  using namespace parser;
  NUMSIM_TENSCAS_PARSER_ERROR_LIST(NUMSIM_TENSCAS_API_ERROR)
#endif
  SUCCEED();
}
#undef NUMSIM_TENSCAS_API_ERROR

// The manifest's `implies` column is closure_of(fact); asserting an
// assertable fact on a symbol must leave all of it on the symbol.
TEST(PublicApi, AssertingAScalarFactLeavesItsClosure) {
  public_api::for_each_tag<numeric_assumption>([]<typename Tag>(Tag tag) {
    if constexpr (detail::assertable_scalar_fact<Tag>) {
      auto x = std::get<0>(make_scalar_variable("x"));
      x.assumption(tag);
      for (auto const &fact : detail::closure_of(tag).data())
        EXPECT_TRUE(x.get().assumptions().contains(fact))
            << detail::numeric_assumption_name(tag) << " -> "
            << detail::numeric_assumption_name(fact);
    }
  });
}
} // namespace
} // namespace numsim::tenscas

#endif // PUBLIC_API_TEST_H
