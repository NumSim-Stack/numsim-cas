#ifndef PARSERTEST_H
#define PARSERTEST_H

// Parser tests for issue #214 — the PEGTL string parser.
//
// File is always included in tests/units/parser_printer.cpp; body is gated on
// NUMSIM_TENSCAS_PARSER_ENABLED, defined only when the CMake option
// NUMSIM_TENSCAS_BUILD_PARSER=ON wires up the NumSim_TensCAS::Parser library
// target and links it into the test binary. When the option is OFF
// this file is a no-op.

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED

#include <gtest/gtest.h>
#include <iomanip>
#include <sstream>

#include "cas_test_helpers.h"

#include "decimal_literal.h"
#include <numsim_tenscas/parser/parse_error.h>
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace numsim::tenscas::parser_test {

// Bring the parser's public types into scope unqualified to keep test
// bodies readable. Restricted to this anonymous-ish translation-unit
// namespace; doesn't leak to other test files.
using numsim::tenscas::parser::arity_error;
using numsim::tenscas::parser::lexical_error;
using numsim::tenscas::parser::parse;
using numsim::tenscas::parser::parse_error;
using numsim::tenscas::parser::parse_scalar;
using numsim::tenscas::parser::parse_t2s;
using numsim::tenscas::parser::parse_tensor;
using numsim::tenscas::parser::parsed_expression;
using numsim::tenscas::parser::redeclaration_error;
using numsim::tenscas::parser::symbol_table;
using numsim::tenscas::parser::syntax_error;
using numsim::tenscas::parser::type_collision_error;
using numsim::tenscas::parser::type_mismatch_error;
using numsim::tenscas::parser::unknown_function_error;
using numsim::tenscas::parser::unknown_symbol_error;

// numsim_tenscas core API used by integration tests.
using numsim::tenscas::diff;
using numsim::tenscas::identity_tensor;
using numsim::tenscas::make_expression;

// ─── symbol_table: scalar declarations ─────────────────────────────

TEST(SymbolTable, ImplicitScalarOnFirstUse) {
  symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  EXPECT_TRUE(x.is_valid());
  EXPECT_TRUE(st.has("x"));
}

TEST(SymbolTable, RepeatedScalarLookupReturnsSameHolder) {
  symbol_table st;
  auto a = st.get_or_declare_scalar("alpha");
  auto b = st.get_or_declare_scalar("alpha");
  EXPECT_EQ(a, b)
      << "Repeated lookups of an implicitly-declared scalar must return "
         "the same expression_holder so structural equality across the "
         "parse holds.";
}

TEST(SymbolTable, DifferentScalarsHaveDistinctHolders) {
  symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  auto y = st.get_or_declare_scalar("y");
  EXPECT_NE(x, y);
}

// ─── symbol_table: tensor declarations ─────────────────────────────

TEST(SymbolTable, TensorDeclaresWithRankAndDim) {
  symbol_table st;
  auto a = st.get_or_declare_tensor("A", /*rank=*/2, /*dim=*/3);
  EXPECT_TRUE(a.is_valid());
  EXPECT_EQ(a.get().rank(), 2u);
  EXPECT_EQ(a.get().dim(), 3u);
}

TEST(SymbolTable, TensorIdenticalRedeclarationReturnsSameHolder) {
  symbol_table st;
  auto a1 = st.get_or_declare_tensor("A", 2, 3);
  auto a2 = st.get_or_declare_tensor("A", 2, 3);
  EXPECT_EQ(a1, a2);
}

TEST(SymbolTable, TensorRedeclarationWithDifferentRankThrows) {
  symbol_table st;
  st.get_or_declare_tensor("A", 2, 3);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = st.get_or_declare_tensor("A", 4, 3); },
      redeclaration_error);
}

TEST(SymbolTable, TensorRedeclarationWithDifferentDimThrows) {
  symbol_table st;
  st.get_or_declare_tensor("A", 2, 3);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = st.get_or_declare_tensor("A", 2, 2); },
      redeclaration_error);
}

// ─── symbol_table: cross-type collision ────────────────────────────

TEST(SymbolTable, ScalarThenTensorThrowsCollision) {
  symbol_table st;
  st.get_or_declare_scalar("X");
  EXPECT_THROW(
      { [[maybe_unused]] auto e = st.get_or_declare_tensor("X", 2, 3); },
      type_collision_error);
}

TEST(SymbolTable, TensorThenScalarThrowsCollision) {
  symbol_table st;
  st.get_or_declare_tensor("X", 2, 3);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = st.get_or_declare_scalar("X"); },
      type_collision_error);
}

// ─── symbol_table: read-only inspection ────────────────────────────

TEST(SymbolTable, TensorShapeReturnsRankAndDim) {
  symbol_table st;
  st.get_or_declare_tensor("A", 4, 3);
  auto shape = st.tensor_shape("A");
  ASSERT_TRUE(shape.has_value());
  EXPECT_EQ(shape->first, 4u);
  EXPECT_EQ(shape->second, 3u);
}

TEST(SymbolTable, TensorShapeOfScalarReturnsNullopt) {
  symbol_table st;
  st.get_or_declare_scalar("x");
  EXPECT_FALSE(st.tensor_shape("x").has_value());
}

TEST(SymbolTable, TensorShapeOfUnknownReturnsNullopt) {
  symbol_table st;
  EXPECT_FALSE(st.tensor_shape("never_declared").has_value());
}

TEST(SymbolTable, HasReportsBothScalarAndTensor) {
  symbol_table st;
  st.get_or_declare_scalar("x");
  st.get_or_declare_tensor("A", 2, 3);
  EXPECT_TRUE(st.has("x"));
  EXPECT_TRUE(st.has("A"));
  EXPECT_FALSE(st.has("y"));
}

// ─── #222: parse is transactional w.r.t. symbol_table ──────────────

TEST(SymbolTable, FailedParseRollsBackDeclarations) {
  // `A{...}` declares A during the parse, then the trailing `+` fails.
  // The declaration must not survive the throw.
  symbol_table st;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("A{rank=2, dim=3} +", st); },
      parse_error);
  EXPECT_FALSE(st.has("A"));
}

TEST(SymbolTable, SuccessfulParseCommitsDeclarations) {
  symbol_table st;
  [[maybe_unused]] auto e = parse("A{rank=2, dim=3}", st);
  EXPECT_TRUE(st.has("A"));
}

TEST(SymbolTable, FailedDeclDoesNotBlockLaterRedecl) {
  // REPL footgun (#222): a typo'd declaration must not leave a ghost
  // declaration that then collides with the user's corrected one.
  symbol_table st;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("Y{rank=2, dim=3} +", st); },
      parse_error);
  EXPECT_NO_THROW(
      { [[maybe_unused]] auto e = parse_tensor("Y{rank=4, dim=3}", st); });
}

TEST(SymbolTable, WrapperDomainMismatchRollsBack) {
  // #222/#314 — parse_scalar on a tensor expression throws type_mismatch
  // *and* rolls back the declaration parse() committed internally.
  symbol_table st;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("A{rank=2, dim=3}", st); },
      type_mismatch_error);
  EXPECT_FALSE(st.has("A"));
}

// ─── parse_error: snippet rendering ────────────────────────────────

TEST(ParseError, NoSourceGivesBareMessage) {
  parse_error e("something went wrong", 0, std::string_view{});
  std::string what = e.what();
  EXPECT_EQ(what, "parse error: something went wrong");
  EXPECT_FALSE(e.has_position());
}

TEST(ParseError, SingleLineSourceRendersSnippetWithCaret) {
  std::string src = "sin(x + 2";
  parse_error e("expected ')'", /*pos=*/src.size(), src);
  std::string what = e.what();
  // Header reports line=1, col=10 (one past the last char).
  EXPECT_NE(what.find("at 1:10:"), std::string::npos)
      << "Header missing line:col. what() was:\n"
      << what;
  // Snippet must include the offending line and a caret at col 10.
  EXPECT_NE(what.find("sin(x + 2"), std::string::npos);
  EXPECT_NE(what.find("\n           ^"), std::string::npos)
      << "Caret should be at column 10 (9 spaces + ^). what() was:\n"
      << what;
  EXPECT_TRUE(e.has_position());
  EXPECT_EQ(e.line(), 1u);
  EXPECT_EQ(e.column(), 10u);
}

TEST(ParseError, MultiLineSourceCaretAlignsWithCorrectLine) {
  std::string src = "line one\nline two has the error here\nline three";
  // Point at 'e' in "error" — column 18 of line 2.
  // ("line two has the " is 17 chars; 'e' is at column 18, 1-based.)
  auto pos = src.find("error");
  ASSERT_NE(pos, std::string::npos);
  parse_error e("unexpected 'error'", pos, src);
  EXPECT_EQ(e.line(), 2u);
  EXPECT_EQ(e.column(), 18u);
  std::string what = e.what();
  // Snippet must be the *second* line, not the first.
  EXPECT_NE(what.find("line two has the error here"), std::string::npos);
  EXPECT_EQ(what.find("line one"), std::string::npos)
      << "First line should not appear in the snippet. what() was:\n"
      << what;
  // Caret should be at column 18 (17 spaces + ^).
  EXPECT_NE(what.find("\n  " + std::string(17, ' ') + '^'), std::string::npos)
      << "Caret column mismatch. what() was:\n"
      << what;
}

// ─── Diagnostics: no PEGTL internals, bounded snippets ─────────────

namespace {
// Returns what() for a failing parse; fails the calling test if the
// parse succeeds.
std::string parse_failure_message(std::string const &src) {
  symbol_table syms;
  try {
    [[maybe_unused]] auto e = parse(src, syms);
  } catch (parse_error const &e) {
    return e.what();
  }
  ADD_FAILURE() << "expected a parse error for: " << src;
  return {};
}

void expect_no_internals(std::string const &what, std::string const &src) {
  EXPECT_EQ(what.find("tao::pegtl"), std::string::npos)
      << "PEGTL type name leaked for input '" << src << "':\n"
      << what;
  EXPECT_EQ(what.find("grammar::"), std::string::npos)
      << "grammar rule name leaked for input '" << src << "':\n"
      << what;
}
} // namespace

// Every must-guarded rule reports in user terms. One case per rule that
// can raise: eof, expression, function_call_close, index_list items,
// index_list_close, tensor_kv_list, tensor_decl_close.
TEST(ParserDiagnostics, MustFailuresAreHumanReadable) {
  struct Case {
    char const *src;
    char const *expect;
  };
  const Case cases[] = {
      {"1 + 2 $", "unexpected"},
      {"", "expression"},
      {"trace(A{rank=2,dim=3}", ")"},
      {"A{rank=2", "}"},
      {"A{rank=2,dim=3} + ", "unexpected"},
      {"inner_product(A{rank=2,dim=3},[],A,[1,2])", "index"},
      {"inner_product(A{rank=2,dim=3},[1,,2],A,[1,2])", "]"},
      {"A{oops=2}", "rank"},
  };
  for (auto const &c : cases) {
    auto what = parse_failure_message(c.src);
    expect_no_internals(what, c.src);
    EXPECT_NE(what.find(c.expect), std::string::npos)
        << "input '" << c.src << "' should mention '" << c.expect
        << "'; what() was:\n"
        << what;
  }
}

// An out-of-range literal is well-formed input, not garbage. Integers have
// no range: they are exact numbers of any size.
TEST(ParserDiagnostics, OutOfRangeLiteralsReportRange) {
  symbol_table syms;
  auto const integer = parse_scalar("99999999999999999999", syms);
  EXPECT_EQ(to_string(integer), "99999999999999999999");
  EXPECT_EQ(integer, make_scalar_constant(
                         *numsim::tenscas::scalar_number::from_decimal_integer(
                             "99999999999999999999")));

  auto decimal_what = parse_failure_message(std::string(400, '9') + ".0");
  EXPECT_EQ(decimal_what.find("malformed"), std::string::npos) << decimal_what;
  EXPECT_NE(decimal_what.find("range"), std::string::npos) << decimal_what;

  for (auto const *literal : {"1e9999", "1E9999", "1e-9999"}) {
    auto what = parse_failure_message(literal);
    EXPECT_NE(what.find("decimal literal exceeds representable range"),
              std::string::npos)
        << literal << ": " << what;
  }
}

// The reader used without floating-point std::from_chars gives the same bits
// and the same errors; the expected values are libstdc++'s from_chars.
TEST(ParserDecimalLiteral, FallbackMatchesFromChars) {
  namespace decimal = numsim::tenscas::parser::decimal;
  struct literal_case {
    char const *text;
    std::errc ec;
    double value;
  };
  auto const ok = std::errc{};
  auto const range = std::errc::result_out_of_range;
  auto const malformed = std::errc::invalid_argument;
  double const denorm = std::numeric_limits<double>::denorm_min();
  literal_case const cases[] = {
      {"0.0", ok, 0.0},
      {"1.0", ok, 1.0},
      {"0.1", ok, 0.1},
      {"2.5e-3", ok, 2.5e-3},
      {"2.", ok, 2.0},
      {"1E+5", ok, 1e5},
      {"1e308", ok, 1e308},
      {"1.7976931348623157e308", ok, std::numeric_limits<double>::max()},
      {"1.7976931348623158e308", ok, std::numeric_limits<double>::max()},
      {"1.7976931348623159e308", range, 0.0},
      {"1e309", range, 0.0},
      {"1e-310", ok, 1e-310},
      {"4.9e-324", ok, denorm},
      {"2.48e-324", ok, denorm},
      {"2.47e-324", range, 0.0},
      {"1e-400", range, 0.0},
      {"0e-400", ok, 0.0},
      {"0.000e999", ok, 0.0},
      {"123456789012345678901234567890.0", ok, 1.2345678901234568e29},
      {"", malformed, 0.0},
      {".", malformed, 0.0},
      {"e5", malformed, 0.0},
      {"1e", malformed, 0.0},
      {"1e+", malformed, 0.0},
      {"1.0.0", malformed, 0.0},
      {"1,5", malformed, 0.0},
      {"1.0x", malformed, 0.0},
      {"0x1p3", malformed, 0.0},
      {"+1.0", malformed, 0.0},
      {" 1.0", malformed, 0.0},
  };
  for (auto const &c : cases) {
    double const untouched = -7.0;
    auto const expected =
        std::bit_cast<std::uint64_t>(c.ec == ok ? c.value : untouched);
    double fallback = untouched;
    EXPECT_EQ(decimal::parse_decimal_fallback(c.text, fallback), c.ec)
        << c.text;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(fallback), expected) << c.text;
    double selected = untouched;
    EXPECT_EQ(decimal::parse_decimal(c.text, selected), c.ec) << c.text;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(selected), expected) << c.text;
  }
}

// what() must stay readable regardless of input size.
TEST(ParserDiagnostics, SnippetIsBoundedForLongInput) {
  std::string big(200000, '1');
  big[100000] = '$';
  auto what = parse_failure_message(big);
  EXPECT_LT(what.size(), 4096u) << "what() was " << what.size() << " bytes";
  EXPECT_NE(what.find('^'), std::string::npos) << what;
}

// A run of continuation bytes is not a code point: it must not widen the
// window.
TEST(ParserDiagnostics, SnippetIsBoundedForInvalidUtf8) {
  const std::string run(200000, '\x80');
  auto what = parse_failure_message("x $ " + run);
  EXPECT_LT(what.size(), 4096u) << "what() was " << what.size() << " bytes";
  EXPECT_NE(what.find('^'), std::string::npos);

  // Caret inside the run, so both window edges sit on continuation bytes.
  parse_error mid("boom", run.size() / 2, run);
  EXPECT_LT(std::string(mid.what()).size(), 4096u);
}

// Bounding the edge adjustment must still keep 2-, 3- and 4-byte code points
// whole.
TEST(ParserDiagnostics, WindowKeepsMultiByteCodePointsWhole) {
  auto valid_utf8 = [](std::string const &s) {
    std::size_t pending = 0;
    for (unsigned char c : s) {
      if (pending > 0) {
        if ((c & 0xC0) != 0x80) {
          return false;
        }
        --pending;
      } else if ((c & 0xE0) == 0xC0) {
        pending = 1;
      } else if ((c & 0xF0) == 0xE0) {
        pending = 2;
      } else if ((c & 0xF8) == 0xF0) {
        pending = 3;
      } else if (c >= 0x80) {
        return false;
      }
    }
    return pending == 0;
  };
  for (std::string const unit :
       {"\xc3\xa9", "\xe2\x82\xac", "\xf0\x9f\x98\x80"}) {
    std::string src;
    for (int i = 0; i < 150; ++i) {
      src += unit;
    }
    // Every byte offset, including those that put the caret mid code point.
    for (std::size_t offset = 0; offset <= src.size(); ++offset) {
      parse_error e("boom", offset, src);
      std::string what = e.what();
      EXPECT_TRUE(valid_utf8(what))
          << unit.size() << "-byte unit, offset " << offset;
      EXPECT_LT(what.size(), 256u);
    }
  }
}

// Windowing shifts the snippet, so the caret must shift with it and the
// reported position must stay in source coordinates.
TEST(ParserDiagnostics, WindowedCaretStillMarksTheOffendingByte) {
  std::string src = std::string(200, 'x') + " $ " + std::string(200, 'y');
  symbol_table syms;
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "expected a parse error";
  } catch (parse_error const &e) {
    std::string what = e.what();
    auto snippet_begin = what.find("\n  ");
    ASSERT_NE(snippet_begin, std::string::npos) << what;
    auto caret_begin = what.find("\n  ", snippet_begin + 1);
    ASSERT_NE(caret_begin, std::string::npos) << what;
    std::string snippet =
        what.substr(snippet_begin + 3, caret_begin - snippet_begin - 3);
    std::string caret_line = what.substr(caret_begin + 3);
    auto caret = caret_line.find('^');
    ASSERT_NE(caret, std::string::npos) << what;
    ASSERT_LT(caret, snippet.size()) << what;
    EXPECT_EQ(snippet[caret], '$') << what;
    // Position accessors report the source, not the window.
    EXPECT_EQ(e.position(), src.find('$'));
    EXPECT_EQ(e.column(), src.find('$') + 1);
  }
}

// ─── parse_error: subclass extra fields ────────────────────────────

TEST(ParseError, UnknownSymbolErrorCarriesName) {
  unknown_symbol_error e("foo", 0, std::string_view{});
  EXPECT_EQ(e.name(), "foo");
  EXPECT_NE(std::string(e.what()).find("foo"), std::string::npos);
}

// A window edge must not split a multi-byte code point.
TEST(ParseError, WindowKeepsUtf8CodePointsWhole) {
  std::string src;
  for (int i = 0; i < 150; ++i) {
    src += "\xc3\xa9";
  }
  auto valid_utf8 = [](std::string const &s) {
    std::size_t pending = 0;
    for (unsigned char c : s) {
      if (pending > 0) {
        if ((c & 0xC0) != 0x80) {
          return false;
        }
        --pending;
      } else if ((c & 0xE0) == 0xC0) {
        pending = 1;
      } else if ((c & 0xC0) == 0x80) {
        return false;
      }
    }
    return pending == 0;
  };
  for (std::size_t offset = 0; offset <= src.size(); offset += 2) {
    parse_error e("boom", offset, src);
    EXPECT_TRUE(valid_utf8(e.what())) << "offset " << offset;
  }
  // Odd offsets put the caret mid code point; the snippet must still be whole.
  for (std::size_t offset = 1; offset < src.size(); offset += 2) {
    parse_error e("boom", offset, src);
    EXPECT_TRUE(valid_utf8(e.what())) << "offset " << offset;
  }
}

// At the end of input and at the window limits the caret stays on its byte.
TEST(ParseError, WindowCaretAtEndAndAtTheLimits) {
  auto caret_col = [](std::string const &what) {
    auto snippet = what.find("\n  ");
    auto caret_line = what.find("\n  ", snippet + 1);
    return what.find('^', caret_line) - caret_line - 3;
  };
  // Exactly 120 bytes: not windowed.
  std::string s120(120, 'x');
  EXPECT_EQ(caret_col(parse_error("m", 120, s120).what()), 120u);
  // 121 bytes: windowed; caret at the end sits under the position after the
  // last window byte.
  std::string s121(121, 'x');
  std::string end_what = parse_error("m", 121, s121).what();
  EXPECT_EQ(end_what.substr(end_what.find("\n  ") + 3, 3), "...");
  EXPECT_EQ(caret_col(end_what), 63u);
  // Caret at the start: no leading ellipsis, trailing one.
  std::string start_what = parse_error("m", 0, s121).what();
  EXPECT_EQ(caret_col(start_what), 0u);
  EXPECT_NE(start_what.find("xxx..."), std::string::npos);
}

// A name with several registered arities must report all of them, not
// whichever overload was visited first.
TEST(ParseError, ArityErrorListsEveryExpectedArity) {
  arity_error e("contract", std::vector<std::size_t>{1, 4}, /*actual=*/2, 0,
                std::string_view{});
  std::string what = e.what();
  EXPECT_NE(what.find("1"), std::string::npos) << what;
  EXPECT_NE(what.find("4"), std::string::npos) << what;
  EXPECT_NE(what.find("2"), std::string::npos) << what;
  EXPECT_EQ(e.expected_arities(), (std::vector<std::size_t>{1, 4}));
  EXPECT_EQ(e.actual_arity(), 2u);
}

TEST(ParseError, ArityErrorCarriesCounts) {
  arity_error e("sin", /*expected=*/1, /*actual=*/2, 0, std::string_view{});
  EXPECT_EQ(e.function(), "sin");
  EXPECT_EQ(e.expected_arity(), 1u);
  EXPECT_EQ(e.actual_arity(), 2u);
  EXPECT_NE(std::string(e.what()).find("sin"), std::string::npos);
  EXPECT_NE(std::string(e.what()).find("1"), std::string::npos);
  EXPECT_NE(std::string(e.what()).find("2"), std::string::npos);
}

// ─── Grammar (phase 2a): numbers, identifiers, + - * / and parens ──

// Helper: evaluate a scalar expression with all named scalar symbols
// in `bindings` bound to the given doubles. Returns the result.
inline double eval_scalar(
    expression_holder<scalar_expression> const &expr, symbol_table &syms,
    std::initializer_list<std::pair<std::string, double>> bindings = {}) {
  numsim::tenscas::scalar_evaluator<double> ev;
  for (auto const &[name, value] : bindings) {
    ev.set(syms.get_or_declare_scalar(name), value);
  }
  return ev.apply(expr);
}

TEST(ParserGrammar, IntegerLiteralEvaluatesToValue) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("42", syms), syms), 42.0);
}

TEST(ParserGrammar, DecimalLiteralEvaluatesToValue) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("3.14", syms), syms), 3.14);
}

// The raw double of a top-level literal, so exactness is checked bitwise
// rather than through the evaluator's tolerance.
inline double literal_value(std::string const &text) {
  symbol_table syms;
  auto e = parse_scalar(text, syms);
  auto const &raw = e.get<numsim::tenscas::scalar_constant>().value().raw();
  return std::get<double>(raw);
}

TEST(ParserGrammar, ExponentLiteralsParseExactly) {
  for (char const *text : {"1e-7", "1e-07", "2.5e+10", "1E5", "3.e2", "7e0",
                           "123.456e-3", "1e300", "4.9e-324"}) {
    EXPECT_EQ(literal_value(text), std::strtod(text, nullptr)) << text;
  }
}

TEST(ParserGrammar, ExponentLiteralsCombineWithOperators) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("1e-07*x", syms), syms, {{"x", 2.0}}), 2e-7);
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("2.5e+10+x", syms), syms, {{"x", 1.0}}),
      2.5e10 + 1.0);
  // the exponent belongs to the literal, never to a following identifier
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("2e-3*x", syms), syms, {{"x", 4.0}}), 8e-3);
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("x^2e-3", syms), syms, {{"x", 2.0}}),
      std::pow(2.0, 2e-3));
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("2e-3-x", syms), syms, {{"x", 1.0}}),
      2e-3 - 1.0);
}

TEST(ParserGrammar, ExponentLiteralOutOfRangeIsAParseError) {
  symbol_table syms;
  try {
    [[maybe_unused]] auto e = parse_scalar("1e999", syms);
    ADD_FAILURE() << "expected a parse error for 1e999";
  } catch (parse_error const &e) {
    EXPECT_NE(std::string(e.what()).find("exceeds representable range"),
              std::string::npos)
        << e.what();
  }
}

// The printer must emit every digit the parser needs to read the same
// double back.
TEST(ParserGrammar, PrintedDoublesRoundTripExactly) {
  symbol_table syms;
  for (double v : {1.0 / 3.0, 1.23456789012345678e-7, 0.1 + 0.2, 1e300, 5e-324,
                   123456789.123456789, 2.5, 1e-7, 6.02214076e23,
                   // whole doubles beyond the int64 range
                   1.8446744073709552e19, 9.3e18, 1e19}) {
    auto printed = to_string(make_expression<scalar_constant>(v));
    EXPECT_EQ(eval_scalar(parse_scalar(printed, syms), syms), v) << printed;
  }
}

// #516 — exponent notation, as operator<< writes it at precision 17.
TEST(ParserGrammar, ExponentLiteralEvaluatesToValue) {
  symbol_table syms;
  EXPECT_EQ(eval_scalar(parse_scalar("2.7182818284590448e-07", syms), syms),
            2.7182818284590448e-07);
  EXPECT_EQ(eval_scalar(parse_scalar("6.02214076e+23", syms), syms),
            6.02214076e+23);
  EXPECT_EQ(eval_scalar(parse_scalar("1e5", syms), syms), 1e5);
  EXPECT_EQ(eval_scalar(parse_scalar("2.5E3", syms), syms), 2500.0);
  EXPECT_EQ(eval_scalar(parse_scalar("3.e-2*x", syms), syms, {{"x", 2.0}}),
            0.06);
  EXPECT_EQ(eval_scalar(parse_scalar("1e-07", syms), syms), 1e-07);
  EXPECT_EQ(eval_scalar(parse_scalar("1E+300", syms), syms), 1e300);
  EXPECT_EQ(eval_scalar(parse_scalar("5e-324", syms), syms), 5e-324);
}

TEST(ParserGrammar, PrintedExpressionWithTinyConstantRoundTrips) {
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto e = make_scalar_constant(2.718281828459045e-7) * x +
           make_scalar_constant(6.02214076e23);
  std::ostringstream os;
  os << std::setprecision(17) << e;
  EXPECT_EQ(parse_scalar(os.str(), syms), e) << os.str();
}

TEST(ParserGrammar, ExponentNeedsDigits) {
  symbol_table syms;
  EXPECT_ANY_THROW((void)parse_scalar("2e", syms));
  EXPECT_ANY_THROW((void)parse_scalar("2e+", syms));
  for (char const *text : {"2e", "2e+", "2E-", "1e5.5", "1e+e"}) {
    EXPECT_THROW(
        { [[maybe_unused]] auto e = parse_scalar(text, syms); }, parse_error)
        << text;
  }
}

// A printed double reads back as a double, so an expression with one is the
// same expression after parse(to_string(e)), not only the same value.
TEST(ParserGrammar, PrintedDoublesKeepTheirNumberKind) {
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto const d = [](double v) { return make_scalar_constant(v); };
  auto const q = [](std::int64_t n, std::int64_t m) {
    return make_scalar_constant(numsim::tenscas::scalar_number{n, m});
  };
  std::vector<numsim::tenscas::expression_holder<
      numsim::tenscas::scalar_expression>> const cases{
      d(2.0),
      d(2.0) * x,
      x + d(3.0),
      pow(x, d(2.0)),
      d(1e19) * x,
      d(18446744073709551616.0) + x,
      // a double base is not split into a whole part and a remainder
      pow(d(2.0), q(-1, 2)),
      pow(d(2.0), q(3, 2)),
      pow(d(4.0), q(3, 2)),
      x / pow(d(2.0), q(1, 2)),
      // the exact spellings of the same powers stay exact
      pow(make_scalar_constant(2), q(-1, 2)),
      pow(make_scalar_constant(4), q(3, 2)),
      x / pow(make_scalar_constant(2), q(1, 2)),
  };
  for (auto const &e : cases) {
    auto const printed = to_string(e);
    auto const back = parse_scalar(printed, syms);
    EXPECT_EQ(back, e) << printed;
    EXPECT_EQ(to_string(back), printed);
  }
  // The two kinds of one value print differently.
  EXPECT_NE(to_string(pow(d(2.0), q(-1, 2))),
            to_string(pow(make_scalar_constant(2), q(-1, 2))));
  EXPECT_NE(to_string(d(2.0) * x), to_string(make_scalar_constant(2) * x));
}

TEST(ParserGrammar, IdentifierResolvesToScalarVariable) {
  symbol_table syms;
  auto e = parse_scalar("x", syms);
  EXPECT_TRUE(syms.has("x"));
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 7.0}}), 7.0);
}

TEST(ParserGrammar, AdditionLeftAssociative) {
  symbol_table syms;
  // a + b + c parses as ((a + b) + c). Either is fine for + since it's
  // associative, but the lock-in test pins evaluation regardless.
  auto e = parse_scalar("a + b + c", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 1}, {"b", 2}, {"c", 3}}), 6.0);
}

TEST(ParserGrammar, SubtractionLeftAssociative) {
  symbol_table syms;
  // a - b - c must parse as ((a - b) - c) = a - b - c, NOT a - (b - c).
  auto e = parse_scalar("10 - 3 - 2", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 5.0)
      << "Subtraction must be left-associative.";
}

TEST(ParserGrammar, MultiplicationBindsTighterThanAddition) {
  symbol_table syms;
  // 2 + 3 * 4 should be 14, not 20.
  auto e = parse_scalar("2 + 3 * 4", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 14.0);
}

TEST(ParserGrammar, DivisionLeftAssociative) {
  symbol_table syms;
  // 100 / 10 / 2 must be 5, not 20.
  auto e = parse_scalar("100 / 10 / 2", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 5.0)
      << "Division must be left-associative.";
}

TEST(ParserGrammar, ParensOverridePrecedence) {
  symbol_table syms;
  auto e = parse_scalar("(2 + 3) * 4", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 20.0);
}

TEST(ParserGrammar, NestedParensEvaluateCorrectly) {
  symbol_table syms;
  auto e = parse_scalar("((1 + 2) * (3 + 4))", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 21.0);
}

TEST(ParserGrammar, WhitespaceIsSkippedFreely) {
  symbol_table syms;
  auto e = parse_scalar("  1  +  2  *  3  ", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms), 7.0);
}

TEST(ParserGrammar, IdentifierAndLiteralCombine) {
  symbol_table syms;
  auto e = parse_scalar("2 * x + 3", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 5}}), 13.0);
}

TEST(ParserGrammar, SameIdentifierTwiceUsesSameVariable) {
  // Critical: `x + x` should evaluate to `2x`, NOT to `x + freshly-
  // declared-x`. Verifies the symbol_table lookup-or-declare path
  // returns the same holder on both lookups.
  symbol_table syms;
  auto e = parse_scalar("x + x", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 4}}), 8.0);
}

TEST(ParserGrammar, ParserReturnsScalarVariant) {
  symbol_table syms;
  auto result = parse("1 + 2", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<scalar_expression>>(result))
      << "Top-level scalar expression should land in the scalar variant "
         "alternative.";
}

TEST(ParserGrammar, ParseTensorOnScalarExpressionThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_tensor("1 + 2", syms); },
      type_mismatch_error);
}

// A scalar is a tensor-to-scalar expression through the scalar wrapper.
TEST(ParserGrammar, ParseT2sReadsScalarText) {
  symbol_table syms;
  auto const e = parse_t2s("1 + 2", syms);
  using numsim::tenscas::tensor_to_scalar_expression;
  auto const three = numsim::tenscas::make_scalar_constant(3);
  EXPECT_TRUE(
      *e ==
      *numsim::tenscas::domain_traits<tensor_to_scalar_expression>::from_scalar(
          three));
}

TEST(ParserGrammar, ParseT2sOnTensorExpressionThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_t2s("A{rank=2, dim=3}", syms); },
      type_mismatch_error);
}

// A kept nested power reads back as itself (#647).
TEST(ParserGrammar, NestedPowerPrintReadsBack) {
  symbol_table syms;
  auto y = syms.get_or_declare_scalar("y");
  auto x = syms.get_or_declare_scalar("x");
  using numsim::tenscas::make_scalar_constant;
  auto const four = make_scalar_constant(4);
  auto const minus_one = make_scalar_constant(-1);
  auto const two = make_scalar_constant(2);
  auto const inv_y = pow(y, minus_one);
  for (auto const &e :
       {four * pow(inv_y, -two), x / pow(inv_y, two) / y, x / inv_y,
        x / inv_y / y, pow(pow(x, -two), -two) / x}) {
    EXPECT_TRUE(*parse_scalar(numsim::tenscas::to_string(e), syms) == *e)
        << numsim::tenscas::to_string(e);
  }
  EXPECT_EQ(numsim::tenscas::to_string(four * pow(inv_y, -two)),
            "4*pow(pow(y,-1),-2)");
}

// A power the printer would show as a divisor that reads back as another
// number kind or power stays a factor (#754).
TEST(ParserGrammar, DoubleAndSymbolicNegativePowersReadBack) {
  symbol_table syms;
  auto y = syms.get_or_declare_scalar("y");
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  using numsim::tenscas::make_scalar_constant;
  using numsim::tenscas::to_string;
  auto const half = make_scalar_constant(0.5);
  auto const scalar = half * pow(y, make_scalar_constant(-1.0));
  EXPECT_EQ(to_string(scalar), "0.5*pow(y,-1.0)");
  EXPECT_TRUE(*parse_scalar(to_string(scalar), syms) == *scalar);
  for (auto const &base : {y, make_scalar_constant(-0.5)}) {
    auto t = pow(base, -half * y) * A;
    EXPECT_TRUE(*parse_tensor(to_string(t), syms) == *t) << to_string(t);
  }
}

// Expressions that fold to zero read back from their print (#662).
TEST(ParserGrammar, ZeroPrintsReadBack) {
  symbol_table syms;
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto B = syms.get_or_declare_tensor("B", 4, 2);
  using numsim::tenscas::to_string;
  auto const t2s_zero = det(A) * numsim::tenscas::make_scalar_constant(0);
  EXPECT_TRUE(*parse_t2s(to_string(t2s_zero), syms) == *t2s_zero);
  for (auto zero : {A - A, B - B, skew(sym(A))}) {
    EXPECT_TRUE(*parse_tensor(to_string(zero), syms) == *zero)
        << to_string(zero);
  }
}

TEST(ParserGrammar, MalformedInputThrowsSyntaxError) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("1 +", syms); }, parse_error);
}

TEST(ParserGrammar, TrailingGarbageThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("1 + 2 banana", syms); },
      parse_error);
}

// ─── Phase 2b: power, unary minus, comparisons ─────────────────────

TEST(ParserGrammar, PowerBasic) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("2 ^ 3", syms), syms), 8.0);
}

TEST(ParserGrammar, PowerRightAssociative) {
  // 2 ^ 3 ^ 2 must be 2^(3^2) = 2^9 = 512, NOT (2^3)^2 = 64.
  // Lock-in for the right-recursive grammar (the known PEGTL gotcha
  // documented in grammar.h).
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("2 ^ 3 ^ 2", syms), syms), 512.0);
}

TEST(ParserGrammar, PowerBindsTighterThanMul) {
  // 2 * 3 ^ 2 = 2 * 9 = 18, NOT (2*3)^2 = 36.
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("2 * 3 ^ 2", syms), syms), 18.0);
}

TEST(ParserGrammar, UnaryMinusOnLiteral) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("-5", syms), syms), -5.0);
}

TEST(ParserGrammar, UnaryMinusOnIdentifier) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("-x", syms), syms, {{"x", 3.0}}),
                   -3.0);
}

TEST(ParserGrammar, UnaryMinusBindsTighterThanMul) {
  // -2 * x = (-2) * x, evaluated at x=4 → -8.
  symbol_table syms;
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("-2 * x", syms), syms, {{"x", 4.0}}), -8.0);
}

TEST(ParserGrammar, PowerBindsTighterThanUnaryMinus) {
  // -x^2 = -(x^2), evaluated at x=3 → -9.
  symbol_table syms;
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("-x ^ 2", syms), syms, {{"x", 3.0}}), -9.0);
}

TEST(ParserGrammar, DoubleUnaryMinusCancels) {
  // - -x = -(-x) = x. The construction-time simplifier folds the
  // double-negation away; either evaluation order gives the same
  // numeric result.
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("- -x", syms), syms, {{"x", 5.0}}),
                   5.0);
}

TEST(ParserGrammar, BinaryMinusVsUnaryMinusAfterBinary) {
  // 5 - -3 should be 5 + 3 = 8 (binary minus then unary minus on 3).
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("5 - -3", syms), syms), 8.0);
}

TEST(ParserGrammar, NegativeExponentLiteral) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("2^-3", syms), syms), 0.125);
}

TEST(ParserGrammar, NegativeExponentOnIdentifier) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("x^-1", syms), syms, {{"x", 4.0}}),
                   0.25);
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("x^-2.5", syms), syms, {{"x", 4.0}}),
      std::pow(4.0, -2.5));
}

TEST(ParserGrammar, NegativeExponentMatchesParenthesizedForm) {
  symbol_table bare;
  symbol_table parens;
  auto a = parse_scalar("x^-3", bare);
  auto b = parse_scalar("x^(-3)", parens);
  EXPECT_EQ(a.get().hash_value(), b.get().hash_value());
  EXPECT_TRUE(*a == *b);
}

TEST(ParserGrammar, NegativeExponentKeepsRightAssociativity) {
  // 2^-3^2 = 2^(-(3^2)) = 2^-9: the '^' tail binds before the
  // negation of the exponent.
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("2^-3^2", syms), syms),
                   std::pow(2.0, -9.0));
}

TEST(ParserGrammar, UnaryMinusOnTensorMatchesCppNegation) {
  symbol_table syms;
  auto parsed = parse_tensor("-A{rank=2, dim=3}", syms);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  EXPECT_TRUE(*parsed == *(-A));
}

TEST(ParserGrammar, UnaryMinusOnT2sMatchesCppNegation) {
  symbol_table syms;
  auto parsed = parse_t2s("-trace(A{rank=2, dim=3})", syms);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  EXPECT_TRUE(*parsed == *(-trace(A)));
}

TEST(ParserGrammar, UnaryMinusOnTensorSum) {
  symbol_table syms;
  auto parsed = parse_tensor("-(A{rank=2, dim=3} + B{rank=2, dim=3})", syms);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto B = syms.get_or_declare_tensor("B", 2, 3);
  EXPECT_TRUE(*parsed == *(-(A + B)));
}

// inf and nan read back as the numbers they print, so the NaN of a shape
// survives a round trip.
TEST(ParserGrammar, InfAndNaNReadBackAsNumbers) {
  symbol_table syms;
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(parse_scalar("nan", syms), make_scalar_constant(nan));
  EXPECT_EQ(parse_scalar("inf", syms), make_scalar_constant(inf));
  EXPECT_EQ(parse_scalar("-inf", syms), make_scalar_constant(-inf));
  EXPECT_EQ(parse_scalar("x+nan", syms), make_scalar_constant(nan));
  EXPECT_EQ(to_string(parse_scalar("2*inf*x", syms)), "inf*x");
  auto const A = syms.get_or_declare_tensor("A", 2, 3);
  auto const B = syms.get_or_declare_tensor("B", 2, 3);
  auto const nan_tensor = make_scalar_constant(nan) * A;
  for (auto e :
       {nan_tensor, nan_tensor + B, -(make_scalar_constant(inf) * A)}) {
    auto const text = to_string(e);
    EXPECT_EQ(parse_tensor(text, syms), e) << text;
  }
  EXPECT_EQ(to_string(parse_tensor("nan*zero_tensor(3,2)+B", syms)),
            "nan*zero_tensor(3,2)");
  EXPECT_EQ(to_string(parse_t2s("inf*trace(A)-inf*trace(A)", syms)), "nan");
}

// A declaration named inf or nan could never be referred to: the bare name
// reads as the number.
TEST(ParserGrammar, InfAndNaNCannotBeDeclared) {
  for (std::string const name : {"inf", "nan"}) {
    symbol_table syms;
    auto const decl = name + "{rank=2, dim=3}";
    EXPECT_THROW((void)parse(decl, syms), syntax_error) << name;
    EXPECT_THROW((void)parse_scalar("trace(" + decl + ")", syms), syntax_error);
    EXPECT_THROW((void)parse_tensor(name + " {dim=3, rank=2}", syms),
                 syntax_error);
    EXPECT_THROW((void)parse_t2s("trace(" + decl + ")", syms), syntax_error);
    EXPECT_THROW((void)syms.get_or_declare_scalar(name), syntax_error);
    EXPECT_THROW((void)syms.get_or_declare_tensor(name, 2, 3), syntax_error);
    EXPECT_FALSE(syms.has(name));
    try {
      (void)parse("x + " + decl, syms);
      ADD_FAILURE() << "declared " << name;
    } catch (syntax_error const &e) {
      EXPECT_EQ(e.column(), 5u);
      EXPECT_NE(std::string(e.what()).find(
                    "'" + name + "' is a number and cannot be declared"),
                std::string::npos)
          << e.what();
    }
    EXPECT_EQ(syms.size(), 0u);
  }
  symbol_table syms;
  EXPECT_NO_THROW((void)parse("trace(infty{rank=2, dim=3}) + Inf + NaN", syms));
  EXPECT_EQ(syms.size(), 3u);
}

TEST(ParserGrammar, DoubleUnaryMinusOnTensorCancels) {
  symbol_table syms;
  auto parsed = parse_tensor("- -A{rank=2, dim=3}", syms);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  EXPECT_TRUE(*parsed == *A);
}

TEST(ParserGrammar, UnaryMinusOnDetIsT2s) {
  symbol_table syms;
  auto parsed = parse_t2s("-det(A{rank=2, dim=3})", syms);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  EXPECT_TRUE(*parsed == *(-det(A)));
}

TEST(ParserGrammar, UnaryMinusRejectsBracketList) {
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse_scalar(
            "inner_product(A{rank=2, dim=3}, -[1, 2], A, [1, 2])", syms);
      },
      parse_error);
}

TEST(ParserGrammar, ComparisonLtReturnsIndicator) {
  // Comparisons produce Option B scalar indicators: 1.0 if true, else 0.0.
  symbol_table syms;
  auto e = parse_scalar("x < y", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 1}, {"y", 2}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 5}, {"y", 2}}), 0.0);
  // Equal evaluates as not-less-than.
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 2}, {"y", 2}}), 0.0);
}

TEST(ParserGrammar, ComparisonLeIncludesEquality) {
  symbol_table syms;
  auto e = parse_scalar("x <= y", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 2}, {"y", 2}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 3}, {"y", 2}}), 0.0);
}

TEST(ParserGrammar, ComparisonGtAndGe) {
  symbol_table syms;
  auto egt = parse_scalar("a > b", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(egt, syms, {{"a", 5}, {"b", 2}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(egt, syms, {{"a", 2}, {"b", 5}}), 0.0);
  auto ege = parse_scalar("a >= b", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(ege, syms, {{"a", 2}, {"b", 2}}), 1.0);
}

TEST(ParserGrammar, ComparisonEqAndNe) {
  symbol_table syms;
  auto eq_e = parse_scalar("a == b", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(eq_e, syms, {{"a", 3}, {"b", 3}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(eq_e, syms, {{"a", 3}, {"b", 4}}), 0.0);
  auto ne_e = parse_scalar("a != b", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(ne_e, syms, {{"a", 3}, {"b", 3}}), 0.0);
  EXPECT_DOUBLE_EQ(eval_scalar(ne_e, syms, {{"a", 3}, {"b", 4}}), 1.0);
}

TEST(ParserGrammar, ComparisonBindsLooserThanArithmetic) {
  // x + 1 < y * 2 must parse as (x+1) < (y*2), not as x + (1 < y) * 2.
  symbol_table syms;
  auto e = parse_scalar("x + 1 < y * 2", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 2}, {"y", 3}}), 1.0); // 3 < 6
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 9}, {"y", 3}}), 0.0); // 10 < 6
}

TEST(ParserGrammar, EqualityBindsLooserThanComparison) {
  // a < b == c parses as (a < b) == c, not a < (b == c).
  // With a=1, b=2, c=1: (1 < 2)=1, 1 == 1 → 1.
  // With a=3, b=2, c=1: (3 < 2)=0, 0 == 1 → 0.
  symbol_table syms;
  auto e = parse_scalar("a < b == c", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 1}, {"b", 2}, {"c", 1}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 3}, {"b", 2}, {"c", 1}}), 0.0);
}

// ─── Phase 2c: function calls ──────────────────────────────────────

TEST(ParserGrammar, UnaryFunctionSin) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("sin(0)", syms), syms), 0.0);
}

TEST(ParserGrammar, UnaryFunctionCos) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("cos(0)", syms), syms), 1.0);
}

TEST(ParserGrammar, UnaryFunctionExp) {
  symbol_table syms;
  EXPECT_NEAR(eval_scalar(parse_scalar("exp(1)", syms), syms), std::exp(1.0),
              1e-12);
}

TEST(ParserGrammar, UnaryFunctionLog) {
  symbol_table syms;
  EXPECT_NEAR(eval_scalar(parse_scalar("log(exp(2))", syms), syms), 2.0, 1e-12);
}

TEST(ParserGrammar, UnaryFunctionSqrt) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("sqrt(9)", syms), syms), 3.0);
}

TEST(ParserGrammar, UnaryFunctionAbs) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(
      eval_scalar(parse_scalar("abs(x)", syms), syms, {{"x", -5.0}}), 5.0);
}

TEST(ParserGrammar, UnaryFunctionSinOnIdentifier) {
  symbol_table syms;
  auto e = parse_scalar("sin(x)", syms);
  EXPECT_NEAR(eval_scalar(e, syms, {{"x", 1.5}}), std::sin(1.5), 1e-12);
}

TEST(ParserGrammar, HyperbolicTanh) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("tanh(0)", syms), syms), 0.0);
}

TEST(ParserGrammar, BinaryFunctionPow) {
  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("pow(2, 8)", syms), syms), 256.0);
}

TEST(ParserGrammar, BinaryFunctionLt) {
  symbol_table syms;
  auto e = parse_scalar("lt(x, y)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 1}, {"y", 2}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 5}, {"y", 2}}), 0.0);
}

// ─── β-2a additions: piecewise + constitutive primitives ──────────

TEST(ParserGrammar, BinaryFunctionMax) {
  symbol_table syms;
  auto e = parse_scalar("max(x, y)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 2}, {"y", 5}}), 5.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 7}, {"y", 5}}), 7.0);
}

TEST(ParserGrammar, BinaryFunctionMin) {
  symbol_table syms;
  auto e = parse_scalar("min(x, y)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 2}, {"y", 5}}), 2.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 7}, {"y", 5}}), 5.0);
}

TEST(ParserGrammar, TernaryFunctionIfThenElse) {
  // Condition non-zero → 'then' branch. Uses symbolic args so the
  // construction-time folds in scalar_std.h (cond==scalar_zero,
  // cond==scalar_one, numeric-constant cond) cannot fire; the
  // dispatch genuinely flows through the registered entry and the
  // make_expression<scalar_if_then_else> call.
  symbol_table syms;
  auto e = parse_scalar("if_then_else(c, a, b)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"c", 1}, {"a", 10}, {"b", 20}}),
                   10.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"c", 0}, {"a", 10}, {"b", 20}}),
                   20.0);
  // Structural lock-in (qa review H1): parse must produce the same
  // node as a hand-built if_then_else with identical sub-expressions.
  // If the registration were removed, the parser would throw
  // unknown_function_error; if it were rewired to a different factory,
  // the hash would diverge.
  auto c = syms.get_or_declare_scalar("c");
  auto a = syms.get_or_declare_scalar("a");
  auto b = syms.get_or_declare_scalar("b");
  auto expected = if_then_else(c, a, b);
  EXPECT_EQ(e.get().hash_value(), expected.get().hash_value());
}

TEST(ParserGrammar, TernaryFunctionIfThenElseArityErrors) {
  // qa review H3: the first 3-arg registry entry — confirm the
  // dispatch enforces arity. Out-of-bounds access in scalar_ternary
  // (reading a[2] from a length-2 arg_vec) would be UB and only an
  // explicit arity check catches it cleanly.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("if_then_else(x, y)", syms); },
      arity_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("if_then_else(x)", syms); },
      arity_error);
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse_scalar("if_then_else(x, y, z, w)", syms);
      },
      arity_error);
}

TEST(ParserGrammar, IfThenElseTensorBranchesRaiseTypeMismatch) {
  // Code-reviewer MED-2 (pass-1): documents the partial-coverage
  // decision in function_registry.h — the (scalar cond, tensor then,
  // tensor else) overload from tensor_std.h is unreachable from the
  // parser today, and any future change that "fixes" this without
  // updating the comment should fail here.
  //
  // TRIPWIRE (pass-8 M-1): this is a deferred-resolution lock-in,
  // not a permanent contract. When the remaining 2 of 7 #229
  // checkboxes (t2s / tensor `if_then_else` registry bindings) land,
  // DELETE OR FLIP THIS TEST — at that point parsing tensor branches
  // should succeed, not throw.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("if_then_else(x, A{rank=2, dim=3}, B{rank=2, dim=3})", syms);
      },
      type_mismatch_error);
}

TEST(ParserGrammar, UnaryFunctionMacauleyPlus) {
  // <e>+ = max(e, 0): clips negatives to 0.
  symbol_table syms;
  auto e = parse_scalar("macauley_plus(x)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 3.5}}), 3.5);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", -2.0}}), 0.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 0.0}}), 0.0);
}

TEST(ParserGrammar, UnaryFunctionMacauleyMinus) {
  // <e>- = -min(e, 0): magnitude of the negative part, 0 on
  // non-negatives. qa review M2: include the x=0 boundary (parallel
  // to macauley_plus above).
  symbol_table syms;
  auto e = parse_scalar("macauley_minus(x)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 3.5}}), 0.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", -2.0}}), 2.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 0.0}}), 0.0);
}

TEST(ParserGrammar, UnaryFunctionHeaviside) {
  // H(e) = ge(e, 0): right-continuous step, H(0) = 1. The argument is
  // a symbol (not a literal) so the runtime evaluator path is tested;
  // a literal 0 would constant-fold in ge() before the evaluator runs.
  symbol_table syms;
  auto e = parse_scalar("heaviside(x)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 1.0}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 0.0}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", -1.0}}), 0.0);
}

TEST(ParserGrammar, BinaryFunctionSmoothedMacauley) {
  // (e + sqrt(e² + ε²)) / 2 — for ε > 0, smooths max(e, 0).
  symbol_table syms;
  auto e = parse_scalar("smoothed_macauley(x, eps)", syms);
  // At ε = 0.1, x = 1: (1 + sqrt(1 + 0.01)) / 2.
  const double expected = (1.0 + std::sqrt(1.0 + 0.01)) / 2.0;
  EXPECT_NEAR(eval_scalar(e, syms, {{"x", 1.0}, {"eps", 0.1}}), expected,
              1e-12);
}

TEST(ParserGrammar, MacauleyPlusLowersToMax) {
  // Pass-3 review (architect F4 + qa F1): macauley_plus has no
  // dedicated AST node — it constructs `max(x, 0)` at parse time.
  // Lock the lowering with a hash check so β-2d's round-trip story
  // has a documented baseline: SEMANTIC round-trip (hash) holds;
  // SYNTACTIC round-trip (string) does not (printer emits
  // `max(x, 0)`, not `macauley_plus(x)`).
  // Pass-4 hardening (qa): also assert the node type so a
  // hypothetical hash-coincidental rewrite to a different node would
  // be caught (paranoid but cheap — the assertion documents intent).
  symbol_table syms_named;
  auto from_name = parse_scalar("macauley_plus(x)", syms_named);
  symbol_table syms_lowered;
  auto from_lowered = parse_scalar("max(x, 0)", syms_lowered);
  EXPECT_EQ(from_name.get().hash_value(), from_lowered.get().hash_value());
  EXPECT_TRUE(is_same<scalar_max>(from_name));
}

TEST(ParserGrammar, MacauleyMinusLowersToNegMin) {
  // macauley_minus(x) constructs `-min(x, 0)`.
  symbol_table syms_named;
  auto from_name = parse_scalar("macauley_minus(x)", syms_named);
  symbol_table syms_lowered;
  auto from_lowered = parse_scalar("-min(x, 0)", syms_lowered);
  EXPECT_EQ(from_name.get().hash_value(), from_lowered.get().hash_value());
  EXPECT_TRUE(is_same<scalar_negative>(from_name));
}

TEST(ParserGrammar, HeavisideLowersToGe) {
  // heaviside(x) constructs `ge(x, 0)` (right-continuous step).
  symbol_table syms_named;
  auto from_name = parse_scalar("heaviside(x)", syms_named);
  symbol_table syms_lowered;
  auto from_lowered = parse_scalar("ge(x, 0)", syms_lowered);
  EXPECT_EQ(from_name.get().hash_value(), from_lowered.get().hash_value());
  EXPECT_TRUE(is_same<scalar_ge>(from_name));
}

TEST(ParserGrammar, SmoothedMacauleyLowersToArithmetic) {
  // smoothed_macauley(x, eps) constructs `(x + sqrt(x² + eps²)) / 2`: a
  // number times one sum is the flat sum, so the top-level node is
  // scalar_add.
  // Pass-5 hardening: symmetric with the other *LowersTo* tests
  // (pin the expected top-level type alongside the hash equality).
  symbol_table syms_named;
  auto from_name = parse_scalar("smoothed_macauley(x, eps)", syms_named);
  symbol_table syms_lowered;
  auto from_lowered =
      parse_scalar("(x + sqrt(pow(x, 2) + pow(eps, 2))) / 2", syms_lowered);
  EXPECT_EQ(from_name.get().hash_value(), from_lowered.get().hash_value());
  EXPECT_TRUE(is_same<scalar_add>(from_name));
}

TEST(ParserGrammar, BinaryFunctionSmoothedMacauleyZeroEpsCollapses) {
  // qa review M1: ε → 0 limit recovers the non-smooth Macauley
  // bracket (scalar_std.h:756). Pass-6 verified the literal `0`
  // routes through `make_scalar_constant(int64_t{0})` and returns
  // the `scalar_zero` singleton — so the construction-time fold
  // `if (is_same<scalar_zero>(eps)) return macauley_plus(e)` always
  // fires here and the expression IS `macauley_plus(x)` = `max(x, 0)`.
  // Pass-7 hardening: also assert the node type. If the fold
  // silently regresses to the numerical (e + sqrt(e²+0))/2 path,
  // evaluation would still produce the same numbers but the test
  // would no longer pin the fold. Symmetric with the *LowersTo*
  // tests' node-type pins.
  symbol_table syms;
  auto e = parse_scalar("smoothed_macauley(x, 0)", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 3.0}}), 3.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", -3.0}}), 0.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 0.0}}), 0.0);
  EXPECT_TRUE(is_same<scalar_max>(e));
}

TEST(ParserGrammar, FunctionCallNestedInArithmetic) {
  // sin(x)^2 + cos(x)^2 == 1 for any x — the classic identity.
  symbol_table syms;
  auto e = parse_scalar("sin(x) ^ 2 + cos(x) ^ 2", syms);
  EXPECT_NEAR(eval_scalar(e, syms, {{"x", 0.7}}), 1.0, 1e-12);
  EXPECT_NEAR(eval_scalar(e, syms, {{"x", -2.3}}), 1.0, 1e-12);
}

TEST(ParserGrammar, FunctionCallNestedInsideFunctionCall) {
  // exp(sin(0)) == exp(0) == 1.
  symbol_table syms;
  auto e = parse_scalar("exp(sin(x))", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 0.0}}), 1.0);
}

TEST(ParserGrammar, FunctionCallWithComplexArguments) {
  // pow(x + 1, 2 * y) — args are full expressions.
  symbol_table syms;
  auto e = parse_scalar("pow(x + 1, 2 * y)", syms);
  // (3 + 1) ^ (2 * 1.5) = 4 ^ 3 = 64.
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"x", 3}, {"y", 1.5}}), 64.0);
}

TEST(ParserGrammar, UnknownFunctionThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("nope(x)", syms); },
      unknown_function_error);
}

TEST(ParserGrammar, ArityMismatchThrows) {
  symbol_table syms;
  // sin is unary. Two args is an arity error.
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("sin(x, y)", syms); },
      arity_error);
  // pow is binary. One arg is an arity error.
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("pow(2)", syms); }, arity_error);
  // pow with zero args.
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("pow()", syms); }, arity_error);
}

TEST(ParserGrammar, IdentifierWithoutParensIsScalarNotFunction) {
  // `sin` without parens is a bare identifier (scalar variable).
  // The grammar must NOT consume "sin" as a function-call prefix
  // and leave the parse in a bad state.
  symbol_table syms;
  auto e = parse_scalar("sin + 3", syms);
  EXPECT_TRUE(syms.has("sin"))
      << "'sin' without '(' should be declared as a scalar variable.";
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"sin", 4.0}}), 7.0);
}

TEST(ParserGrammar, FunctionCallMissingCloseParenThrows) {
  // Once `(` is consumed, the if_must<> in the grammar makes a
  // missing `)` a hard error rather than silent backtracking.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("sin(x", syms); }, parse_error);
}

// ─── Phase 2d: tensor declarations, tensor & t2s functions ────────

TEST(ParserGrammar, TensorDeclarationRegistersTensor) {
  symbol_table syms;
  auto e = parse_tensor("A{rank=2, dim=3}", syms);
  EXPECT_TRUE(e.is_valid());
  EXPECT_EQ(e.get().rank(), 2u);
  EXPECT_EQ(e.get().dim(), 3u);
  auto shape = syms.tensor_shape("A");
  ASSERT_TRUE(shape.has_value());
  EXPECT_EQ(shape->first, 2u);
  EXPECT_EQ(shape->second, 3u);
}

TEST(ParserGrammar, TensorDeclarationKvOrderIndependent) {
  symbol_table syms;
  auto e1 = parse_tensor("A{rank=4, dim=3}", syms);
  symbol_table syms2;
  auto e2 = parse_tensor("A{dim=3, rank=4}", syms2);
  EXPECT_EQ(e1.get().rank(), 4u);
  EXPECT_EQ(e1.get().dim(), 3u);
  EXPECT_EQ(e2.get().rank(), 4u);
  EXPECT_EQ(e2.get().dim(), 3u);
}

TEST(ParserGrammar, BareIdentAfterTensorDeclResolvesToTensor) {
  symbol_table syms;
  [[maybe_unused]] auto decl = parse_tensor("A{rank=2, dim=3}", syms);
  auto result = parse("A", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_expression>>(result))
      << "Bare ident after tensor decl should resolve to the existing tensor.";
}

TEST(ParserGrammar, TensorDeclWithoutBothKvsThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_tensor("A{rank=2}", syms); },
      parse_error);
}

TEST(ParserGrammar, TensorRedeclarationMismatchThrows) {
  symbol_table syms;
  [[maybe_unused]] auto decl = parse_tensor("A{rank=2, dim=3}", syms);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_tensor("A{rank=4, dim=3}", syms); },
      redeclaration_error);
}

TEST(ParserGrammar, TraceReturnsT2s) {
  symbol_table syms;
  auto result = parse("trace(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_to_scalar_expression>>(
          result))
      << "trace(tensor) should land in the tensor_to_scalar variant.";
}

TEST(ParserGrammar, TransReturnsTensor) {
  symbol_table syms;
  auto result = parse("trans(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_expression>>(result))
      << "trans(tensor) should land in the tensor variant.";
}

TEST(ParserGrammar, InvOfTensorReturnsTensor) {
  symbol_table syms;
  auto result = parse_tensor("inv(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(result.is_valid());
}

// ─── β-2a additions: rank-2 projectors + outer product ────────────

TEST(ParserGrammar, SymReturnsTensor) {
  symbol_table syms;
  auto result = parse_tensor("sym(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(result.is_valid());
}

TEST(ParserGrammar, SkewReturnsTensor) {
  symbol_table syms;
  auto result = parse_tensor("skew(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(result.is_valid());
}

TEST(ParserGrammar, DevReturnsTensor) {
  symbol_table syms;
  auto result = parse_tensor("dev(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(result.is_valid());
}

TEST(ParserGrammar, VolReturnsTensor) {
  symbol_table syms;
  auto result = parse_tensor("vol(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(result.is_valid());
}

TEST(ParserGrammar, SymOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("sym(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, DevOfScalarThrowsTypeMismatch) {
  // qa review M4: arg-kind checks are per-entry; mistyping one of the
  // projection helpers would only be caught by its own test.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("dev(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, VolOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("vol(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, SkewOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("skew(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, OuterProductReturnsTensor) {
  // otimes(A_ij, B_kl) is a rank-4 tensor; parser names it `otimes`
  // or `outer_product` (alias). Both bind to the 2-arg form.
  symbol_table syms;
  auto e1 = parse_tensor("otimes(A{rank=2, dim=3}, B{rank=2, dim=3})", syms);
  EXPECT_TRUE(e1.is_valid());
  EXPECT_EQ(e1.get().rank(), 4u);
  symbol_table syms2;
  auto e2 =
      parse_tensor("outer_product(A{rank=2, dim=3}, B{rank=2, dim=3})", syms2);
  EXPECT_TRUE(e2.is_valid());
  EXPECT_EQ(e2.get().rank(), 4u);
}

TEST(ParserGrammar, OuterProductAliasProducesIdenticalExpression) {
  // qa review H2: `otimes` and `outer_product` are two registry
  // entries each holding their own dispatch lambda. Lock the alias
  // contract: identical source expression → identical hash. A future
  // editor that "optimizes" one path without touching the other
  // would fail here.
  symbol_table syms1;
  auto e1 = parse_tensor("otimes(A{rank=2, dim=3}, B{rank=2, dim=3})", syms1);
  symbol_table syms2;
  auto e2 =
      parse_tensor("outer_product(A{rank=2, dim=3}, B{rank=2, dim=3})", syms2);
  EXPECT_EQ(e1.get().hash_value(), e2.get().hash_value());
}

TEST(ParserGrammar, TrAliasProducesTheTraceExpression) {
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto const expected = trace(C);
  EXPECT_TRUE(*parse_t2s("tr(C)", syms) == *expected);
  EXPECT_TRUE(*parse_t2s("trace(C)", syms) == *expected);
  EXPECT_EQ(numsim::tenscas::to_string(expected), "tr(C)");
  EXPECT_TRUE(*parse_t2s(numsim::tenscas::to_string(expected), syms) ==
              *expected);
  // a symbol named tr is still a symbol: a call needs the parenthesis
  auto tr = syms.get_or_declare_scalar("tr");
  EXPECT_TRUE(*parse_scalar("tr + 1", syms) == *(tr + make_scalar_constant(1)));
}

TEST(ParserGrammar, OuterProductOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("otimes(x, y)", syms); },
      type_mismatch_error);
}

// ─── β-2c: tensor constants (function-form) + permute_indices ─────

TEST(ParserGrammar, ZeroTensorFactoryBuildsTensorZero) {
  // zero_tensor(dim=3, rank=2) → tensor_zero(dim=3, rank=2).
  // Locks the dispatch with hash equality against a hand-built
  // tensor_zero, mirroring the *LowersTo* pattern. Hash includes
  // dim+rank in tensor_zero, so a wrong arg order would fail.
  symbol_table syms;
  auto from_name = parse_tensor("zero_tensor(3, 2)", syms);
  auto expected = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_EQ(from_name.get().hash_value(), expected.get().hash_value());
  EXPECT_EQ(from_name.get().rank(), 2u);
  EXPECT_EQ(from_name.get().dim(), 3u);
}

TEST(ParserGrammar, IdentityTensorFactoryBuildsIdentity) {
  symbol_table syms;
  auto from_name = parse_tensor("identity_tensor(3, 2)", syms);
  auto expected =
      make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_EQ(from_name.get().hash_value(), expected.get().hash_value());
  EXPECT_EQ(from_name.get().rank(), 2u);
  EXPECT_EQ(from_name.get().dim(), 3u);
}

TEST(ParserGrammar, LeviCivitaFactoryBuildsTensor) {
  // levi_civita(3) → levi_civita_tensor(dim=3). Rank == dim for LC.
  // Renamed from `eps` (#281 review M1) because `eps` is a standard
  // scalar identifier for machine epsilon / Newton tolerance.
  symbol_table syms;
  auto from_name = parse_tensor("levi_civita(3)", syms);
  auto expected = numsim::tenscas::levi_civita(std::size_t{3});
  EXPECT_EQ(from_name.get().hash_value(), expected.get().hash_value());
  EXPECT_EQ(from_name.get().rank(), 3u);
  EXPECT_EQ(from_name.get().dim(), 3u);
}

TEST(ParserGrammar, LeviCivitaCoversMultipleDims) {
  // Dim 2 / 4 stress separate code paths in the LC factory. The
  // happy-path test above only covers dim=3 (the eval ceiling per
  // #270, also the most-used). Without these the dim=4 register path
  // could regress silently.
  symbol_table syms2;
  auto lc2 = parse_tensor("levi_civita(2)", syms2);
  EXPECT_EQ(lc2.get().rank(), 2u);
  EXPECT_EQ(lc2.get().dim(), 2u);
  symbol_table syms4;
  auto lc4 = parse_tensor("levi_civita(4)", syms4);
  EXPECT_EQ(lc4.get().rank(), 4u);
  EXPECT_EQ(lc4.get().dim(), 4u);
}

TEST(ParserGrammar, ZeroTensorRejectsNonPositiveDim) {
  // The to_positive_size_t helper rejects 0 and negatives; the parser
  // surfaces this as type_mismatch_error (the same error class used
  // for arg-kind mismatches).
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("zero_tensor(0, 2)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, ZeroTensorRejectsNonIntegerLiteral) {
  // Decimal literal — scalar_number variant alternative is double,
  // not int64_t; the helper rejects it.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("zero_tensor(3.5, 2)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, ZeroTensorRejectsNonConstantExpression) {
  // Symbol — not a scalar_constant at all. Worth pinning because
  // a future user might write `zero_tensor(n, m)` and the helper
  // must reject it cleanly rather than crash.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("zero_tensor(n, 2)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, IdentityTensorRejectsNonPositiveDim) {
  // Pass-1 review M3: each factory's `m.emplace` is a separate site;
  // a typo in identity_tensor_entry's call to to_positive_size_t
  // (wrong arg name, wrong index) wouldn't be caught by zero_tensor's
  // error tests. Cover each registered factory's error path.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("identity_tensor(0, 2)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, IdentityTensorRejectsNonIntegerLiteral) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("identity_tensor(3, 2.5)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, IdentityTensorRejectsNonConstantExpression) {
  // Pass-3 review: zero_tensor has a non-constant-expression test
  // but identity_tensor didn't. The to_positive_size_t helper has a
  // separate `is_same<scalar_constant>` guard with its own error
  // message — covering it on identity_tensor too pins the message
  // path against a future copy-paste typo in identity_tensor_entry.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("identity_tensor(n, 2)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaRejectsNonPositiveDim) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(0)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaRejectsNonIntegerLiteral) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(3.5)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaRejectsNonConstantExpression) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(n)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaAcceptsDoubleNegationLiteral) {
  // Pass-5 review: try_int_constant recurses through scalar_negative
  // unconditionally, so `--3` (parsed as two unary minuses, since the
  // parser doesn't treat `--` as a pre-decrement operator) strips
  // both negations to `+3` and SUCCEEDS as levi_civita(3). Lock the
  // surprise — a future refactor that changed try_int_constant to
  // single-strip semantics would flip this to a reject and the test
  // would fail visibly.
  symbol_table syms;
  auto from_dn = parse_tensor("levi_civita(--3)", syms);
  EXPECT_TRUE(from_dn.is_valid());
  EXPECT_EQ(from_dn.get().rank(), 3u);
  EXPECT_EQ(from_dn.get().dim(), 3u);
}

TEST(ParserGrammar, LeviCivitaRejectsNegativeLiteral) {
  // Pass-3/4 review: a literal `-3` parses as scalar_negative
  // wrapping scalar_constant{3} — a bare is_same<scalar_constant>
  // check would mis-reject this as "non-constant expression". The
  // refactor to use try_int_constant() handles the negation
  // correctly, surfacing the actual domain error ("must be
  // positive (got -3)") instead.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(-3)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaRejectsRationalFold) {
  // Pass-3 review (asymmetric counterpart to AcceptsIntegerDivisionFold):
  // `3/6` folds at parse time to `rational_t{1, 2}` — NOT collapsed
  // to int64_t since denominator > 1. The to_positive_size_t helper
  // sees holds_alternative<int64_t> == false and rejects as
  // non-integer literal. Distinct from LeviCivitaRejectsNonInteger
  // Literal which exercises the `double` variant via decimal parsing
  // — this one tests the `rational_t` variant.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(3 / 6)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeviCivitaDim1Throws) {
  // Pass-3 review: levi_civita_tensor's constructor enforces
  // 2 <= dim <= 4 (see levi_civita_tensor.h:81-82). Pin the
  // dim=1 lower-bound rejection so a future change to the
  // valid-dim range stays visible at the parser surface.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("levi_civita(1)", syms); },
      invalid_expression_error);
}

TEST(ParserGrammar, LeviCivitaAcceptsIntegerDivisionFold) {
  // Pass-1 review L1 (corrected during pass-2 fixes): empirically the
  // parser DOES constant-fold `6/3` to a single scalar_constant{2} at
  // parse time (the construction-time folds in pow/mul collapse
  // `6 * pow(3, -1)` to a rational 6/3 → normalized to int64_t{2}
  // via scalar_number::normalize_rational). So `levi_civita(6/3)`
  // succeeds and is equivalent to `levi_civita(2)`. Locked here so a
  // future change that disables the fold (e.g. for symbolic
  // preservation) makes this test fail visibly.
  symbol_table syms_div;
  auto from_div = parse_tensor("levi_civita(6 / 3)", syms_div);
  symbol_table syms_lit;
  auto from_lit = parse_tensor("levi_civita(2)", syms_lit);
  EXPECT_EQ(from_div.get().hash_value(), from_lit.get().hash_value());
  EXPECT_EQ(from_div.get().rank(), 2u);
}

TEST(ParserGrammar, VectorTimesVectorThrows) {
  // The parser's `*` table has no (tensor, tensor) pair, so it refuses two
  // vectors before the tensor operator* is reached.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("a{rank=1, dim=3} * b{rank=1, dim=3}", syms);
      },
      type_mismatch_error);
}

TEST(ParserGrammar, PermuteIndicesFactoryBuildsPermutation) {
  // permute_indices(A{rank=2, dim=3}, [2, 1]) is the trans form.
  // Pass-1 review QA-4: hash-compare against trans(A) so the test
  // catches a registry bug that silently returns the original
  // tensor (which would have the right rank/dim but wrong content).
  symbol_table syms_a;
  auto from_permute =
      parse_tensor("permute_indices(A{rank=2, dim=3}, [2, 1])", syms_a);
  symbol_table syms_b;
  auto from_trans = parse_tensor("trans(A{rank=2, dim=3})", syms_b);
  EXPECT_EQ(from_permute.get().hash_value(), from_trans.get().hash_value());
  EXPECT_EQ(from_permute.get().rank(), 2u);
  EXPECT_EQ(from_permute.get().dim(), 3u);
}

TEST(ParserGrammar, PermuteIndicesRankMismatchThrows) {
  // 3-element index list against a rank-2 tensor — caught by
  // permute_indices() itself (the rank-size gate) as
  // invalid_expression_error.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("permute_indices(A{rank=2, dim=3}, [2, 1, 3])", syms);
      },
      invalid_expression_error);
}

TEST(ParserGrammar, PermuteIndicesDuplicateIndexThrows) {
  // Pass-1 review QA-3: [1, 1] (duplicate, not a valid permutation)
  // previously slipped through and produced a malformed AST node.
  // The new permutation-property gate in permute_indices() rejects.
  // Pass-3 review: assert on the message content so a copy-paste of
  // the wrong error string (e.g. "out of range" on the duplicate
  // branch) is caught.
  symbol_table syms;
  try {
    [[maybe_unused]] auto e =
        parse("permute_indices(A{rank=2, dim=3}, [1, 1])", syms);
    FAIL() << "Expected duplicate-index to throw";
  } catch (invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("appears more than once"),
              std::string::npos)
        << "what() should identify the duplicate; was:\n"
        << e.what();
  }
}

TEST(ParserGrammar, PermuteIndicesOutOfRangeThrows) {
  // Pass-1 review QA-3: [1, 99] (out-of-range index for a rank-2
  // tensor) previously dereferenced an invalid position downstream.
  // The new range gate in permute_indices() rejects at construction.
  symbol_table syms;
  try {
    [[maybe_unused]] auto e =
        parse("permute_indices(A{rank=2, dim=3}, [1, 99])", syms);
    FAIL() << "Expected out-of-range index to throw";
  } catch (invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("out of range"), std::string::npos)
        << "what() should identify the range failure; was:\n"
        << e.what();
  }
}

TEST(ParserGrammar, PermuteIndicesRank3HappyPath) {
  // Pass-3 review: the existing happy-path test uses rank-2 only
  // (transpose-equivalence via [2, 1]). The general permute_indices
  // code path includes rank>=3 composition logic in
  // tensor_functions.h that is unreachable from the parser without
  // a rank-3+ test. permute_indices(A{rank=3,dim=3}, [2,3,1]) is a
  // proper non-trivial 3-cycle.
  symbol_table syms;
  auto result =
      parse_tensor("permute_indices(A{rank=3, dim=3}, [2, 3, 1])", syms);
  EXPECT_TRUE(result.is_valid());
  EXPECT_EQ(result.get().rank(), 3u);
  EXPECT_EQ(result.get().dim(), 3u);
}

TEST(ParserGrammar, PermuteIndicesZeroIndexCaughtAtParseTime) {
  // Index list literal is 1-based at the grammar level; a 0 index
  // is rejected by the index_list_literal action before reaching
  // permute_indices(). Pass-2 review LOW-2: tightened to
  // lexical_error so a regression that changes the throw to
  // syntax_error (another parse_error subclass) is caught.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("permute_indices(A{rank=2, dim=3}, [0, 1])", syms);
      },
      lexical_error);
}

TEST(ParserGrammar, PermuteIndicesOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("permute_indices(x, [1])", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, TraceOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("trace(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, SinOfTensorThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("sin(A{rank=2, dim=3})", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, ScalarTimesTensorReturnsTensor) {
  symbol_table syms;
  auto result = parse("2 * A{rank=2, dim=3}", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_expression>>(result));
}

TEST(ParserGrammar, TensorTimesScalarReturnsTensor) {
  symbol_table syms;
  auto result = parse("A{rank=2, dim=3} * 2", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_expression>>(result));
}

TEST(ParserGrammar, TensorPlusScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("A{rank=2, dim=3} + 2", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, ScalarDivTensorThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("2 / A{rank=2, dim=3}", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, TraceCompositionAcrossTwoTensors) {
  symbol_table syms;
  auto result =
      parse("trace(A{rank=2, dim=3}) + trace(B{rank=2, dim=3})", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_to_scalar_expression>>(
          result));
}

TEST(ParserGrammar, ScalarTimesTraceReturnsT2s) {
  symbol_table syms;
  auto result = parse("2 * trace(A{rank=2, dim=3})", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_to_scalar_expression>>(
          result));
}

// ─── Phase 2d review-pass additions ────────────────────────────────

TEST(ParserGrammar, TensorDeclDuplicateRankThrows) {
  // Review finding (bug 1): the kv_list grammar accepts repeated
  // kvs, and without an explicit guard the second one silently
  // overwrites the first. Pin the explicit-throw contract.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse_tensor("A{rank=2, rank=4, dim=3}", syms);
      },
      syntax_error);
}

TEST(ParserGrammar, TensorDeclDuplicateDimThrows) {
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse_tensor("A{rank=2, dim=3, dim=4}", syms);
      },
      syntax_error);
}

TEST(ParserGrammar, TensorDeclZeroRankThrows) {
  // Review finding (bug 2): the tensor constructor takes rank/dim
  // verbatim; degenerate values explode at evaluation. Validate at
  // the parser level instead.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_tensor("A{rank=0, dim=3}", syms); },
      syntax_error);
}

TEST(ParserGrammar, TensorDeclZeroDimThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_tensor("A{rank=2, dim=0}", syms); },
      syntax_error);
}

TEST(ParserGrammar, ChainedComparisonIsCStyleNotMathAnd) {
  // Review finding (coverage gap 3): comparison ops left-associate
  // at the comparison precedence level. `a < b < c` parses as
  // `(a < b) < c`, NOT `(a < b) AND (b < c)`. The result of `a < b`
  // is a 0/1 indicator; that's then compared against c.
  //
  // With a=0, b=1, c=2: (0 < 1) = 1, 1 < 2 = 1.
  // With a=0, b=1, c=1: (0 < 1) = 1, 1 < 1 = 0.
  // With a=1, b=0, c=2: (1 < 0) = 0, 0 < 2 = 1  (NOT math-AND, which
  //                                              would be 1<0=F → 0).
  // The third case is the clearest behavioural divergence from a
  // math-user's chain interpretation; lock it in.
  symbol_table syms;
  auto e = parse_scalar("a < b < c", syms);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 0}, {"b", 1}, {"c", 2}}), 1.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 0}, {"b", 1}, {"c", 1}}), 0.0);
  EXPECT_DOUBLE_EQ(eval_scalar(e, syms, {{"a", 1}, {"b", 0}, {"c", 2}}), 1.0)
      << "Chained-comparison should be C-style (value-of-comparison "
         "then compare), NOT math-style AND.";
}

TEST(ParserGrammar, T2sPlusScalarMatchesCppOperator) {
  symbol_table syms;
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto parsed = parse_t2s("trace(A) + 2", syms);
  EXPECT_TRUE(*parsed == *(trace(A) + make_scalar_constant(2)));
}

TEST(ParserGrammar, EmptyInputThrows) {
  // Review finding (coverage gap 6): empty source must throw, not
  // return some null variant.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("", syms); }, parse_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("   ", syms); }, parse_error);
}

TEST(ParserGrammar, BareOpenParenThrows) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse_scalar("(", syms); }, parse_error);
}

TEST(ParserGrammar, TensorFunctionOnScalarMentionsExpectedType) {
  // Review finding (coverage gap 5): error message should be useful.
  // The error needs to convey what failed; assert the call name
  // and arg-position appear in what().
  symbol_table syms;
  try {
    [[maybe_unused]] auto e = parse("trans(x)", syms);
    FAIL() << "Expected type_mismatch_error to be thrown.";
  } catch (type_mismatch_error const &e) {
    std::string what = e.what();
    EXPECT_NE(what.find("trans"), std::string::npos)
        << "Error message should mention the function name. what() was:\n"
        << what;
    EXPECT_NE(what.find("argument"), std::string::npos)
        << "Error message should mention 'argument'. what() was:\n"
        << what;
  }
}

TEST(ParserGrammar, InvOfScalarThrowsTypeMismatch) {
  // Review finding (coverage gap 7): inv expects tensor; parallel to
  // the trace test.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("inv(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, TransOfScalarThrowsTypeMismatch) {
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("trans(x)", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, LeadingAndTrailingWhitespaceTensorDecl) {
  // Whitespace handling around a sole tensor_decl.
  symbol_table syms;
  auto e = parse_tensor("   A{rank=2, dim=3}   ", syms);
  EXPECT_EQ(e.get().rank(), 2u);
  EXPECT_EQ(e.get().dim(), 3u);
}

// ─── Phase 2e: bracket-list indices + contraction functions ───────

TEST(ParserGrammar, InnerProductBasicReturnsTensor) {
  // inner_product(A, [3,4], B, [1,2]) — full contraction of the last
  // two indices of A with the first two of B. With A rank-4 and B
  // rank-2, the result is rank-(4+2-2-2)=2 tensor.
  symbol_table syms;
  auto result =
      parse("inner_product(A{rank=4, dim=3}, [3, 4], B{rank=2, dim=3}, [1, 2])",
            syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_expression>>(result));
}

TEST(ParserGrammar, DotProductReturnsT2s) {
  // dot_product over matching indices yields a scalar (t2s).
  symbol_table syms;
  auto result = parse(
      "dot_product(A{rank=2, dim=3}, [1, 2], B{rank=2, dim=3}, [1, 2])", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_to_scalar_expression>>(
          result));
}

TEST(ParserGrammar, BracketListAcceptsSingleIndex) {
  // [1] — a single-index bracket-list. Useful for first/last-axis
  // contractions.
  symbol_table syms;
  auto result =
      parse("dot_product(A{rank=1, dim=3}, [1], B{rank=1, dim=3}, [1])", syms);
  EXPECT_TRUE(
      std::holds_alternative<expression_holder<tensor_to_scalar_expression>>(
          result));
}

TEST(ParserGrammar, BracketListEmptyThrows) {
  // [] not allowed — contraction requires at least one index per side.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse(
            "inner_product(A{rank=2, dim=3}, [], B{rank=2, dim=3}, [1, 2])",
            syms);
      },
      parse_error);
}

TEST(ParserGrammar, BracketListZeroIndexThrows) {
  // Indices are 1-based; 0 is invalid.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("inner_product(A{rank=2, dim=3}, [0, 1], B{rank=2, dim=3}, "
                  "[1, 2])",
                  syms);
      },
      lexical_error);
}

TEST(ParserGrammar, BracketListAsToplevelExpressionThrows) {
  // A bare bracket-list at the top is not an expression.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("[1, 2, 3]", syms); }, parse_error);
}

TEST(ParserGrammar, BracketListPassedToNonContractionThrows) {
  // sin doesn't take an index list — passing one is a type mismatch.
  symbol_table syms;
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("sin([1, 2])", syms); },
      type_mismatch_error);
}

TEST(ParserGrammar, InnerProductWithExpressionWhereIndexExpectedThrows) {
  // inner_product expects arg-positions 1 and 3 to be bracket-lists,
  // not expressions. Passing an expression there is a type mismatch.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e =
            parse("inner_product(A{rank=2, dim=3}, 1 + 2, B{rank=2, dim=3}, "
                  "[1, 2])",
                  syms);
      },
      type_mismatch_error);
}

// ─── Phase 2e review-pass additions ────────────────────────────────

// Local tensor-data factory: TensorEvaluatorTest.h's `make_test_data` lives in
// an anonymous namespace of another translation unit. Duplication is two lines.
namespace parser_test_detail {
template <std::size_t Dim, std::size_t Rank>
inline auto make_tensor_data(std::initializer_list<double> values) {
  auto ptr =
      std::make_shared<numsim::tenscas::tensor_data<double, Dim, Rank>>();
  auto *raw = ptr->raw_data();
  std::size_t i = 0;
  for (auto v : values) {
    raw[i++] = v;
  }
  return ptr;
}
} // namespace parser_test_detail

TEST(ParserGrammar, DotProductEvaluatorRoundTrip) {
  // Review finding (gap 1): pin the end-to-end value, not just the
  // variant alternative. dot_product over matching indices computes
  // sum_ij A_ij * A_ij for A = [[1, 2], [3, 4]]:
  //   1*1 + 2*2 + 3*3 + 4*4 = 1 + 4 + 9 + 16 = 30.
  //
  // Catches any off-by-one in to_sequence (1-based → 0-based), any
  // lhs/rhs swap in the dispatch lambda, and any index-list flow
  // breakage between the action stack and the function call.
  symbol_table syms;
  auto expr = parse_t2s(
      "dot_product(A{rank=2, dim=2}, [1, 2], A{rank=2, dim=2}, [1, 2])", syms);

  // Recover the parser-declared tensor holder so we can bind data
  // to the SAME holder the parsed expression references.
  auto lookup = syms.get("A");
  ASSERT_TRUE(lookup.has_value());
  auto *A_ptr = std::get_if<expression_holder<tensor_expression>>(&*lookup);
  ASSERT_NE(A_ptr, nullptr);

  numsim::tenscas::tensor_to_scalar_evaluator<double> ev;
  ev.set(*A_ptr,
         parser_test_detail::make_tensor_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  EXPECT_NEAR(ev.apply(expr), 30.0, 1e-12);
}

TEST(ParserGrammar, DotProductEvaluatorRoundTripAsymmetricMatrix) {
  // Round-trip with an asymmetric matrix to confirm the index
  // conversion doesn't accidentally transpose. For B = [[1, 2],
  // [3, 4]] paired against C = [[5, 6], [7, 8]]:
  //   dot_product(B, [1, 2], C, [1, 2]) = sum_ij B_ij C_ij
  //   = 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70.
  symbol_table syms;
  auto expr = parse_t2s(
      "dot_product(B{rank=2, dim=2}, [1, 2], C{rank=2, dim=2}, [1, 2])", syms);
  auto b_lookup = syms.get("B");
  auto c_lookup = syms.get("C");
  ASSERT_TRUE(b_lookup.has_value() && c_lookup.has_value());
  auto *B_ptr = std::get_if<expression_holder<tensor_expression>>(&*b_lookup);
  auto *C_ptr = std::get_if<expression_holder<tensor_expression>>(&*c_lookup);
  ASSERT_NE(B_ptr, nullptr);
  ASSERT_NE(C_ptr, nullptr);
  numsim::tenscas::tensor_to_scalar_evaluator<double> ev;
  ev.set(*B_ptr,
         parser_test_detail::make_tensor_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  ev.set(*C_ptr,
         parser_test_detail::make_tensor_data<2, 2>({5.0, 6.0, 7.0, 8.0}));
  EXPECT_NEAR(ev.apply(expr), 70.0, 1e-12);
}

TEST(ParserGrammar, BracketListTrailingCommaThrows) {
  // Review finding (gap 2): `[1, 2,]` — trailing comma.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse(
            "dot_product(A{rank=2, dim=3}, [1, 2,], B{rank=2, dim=3}, [1, 2])",
            syms);
      },
      parse_error);
}

TEST(ParserGrammar, BracketListMissingCommaThrows) {
  // `[1 2]` — missing comma.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse(
            "dot_product(A{rank=2, dim=3}, [1 2], B{rank=2, dim=3}, [1, 2])",
            syms);
      },
      parse_error);
}

TEST(ParserGrammar, BracketListDoubleCommaThrows) {
  // `[1,,2]` — double comma.
  symbol_table syms;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse(
            "dot_product(A{rank=2, dim=3}, [1,,2], B{rank=2, dim=3}, [1, 2])",
            syms);
      },
      parse_error);
}

// ─── Phase 3a: integration tests ───────────────────────────────────
//
// End-to-end checks that parse-produced ASTs participate correctly in
// the rest of the library: differentiation, evaluation, and
// locale-independent number parsing. Each test parses a non-trivial
// input, hands the result to an existing-library API, and asserts the
// numeric or printed-form outcome. These are the first tests that
// exercise the parser the way real callers will — grammar tests
// confirm the parse succeeds; these confirm the AST is well-formed
// enough for downstream visitors.

TEST(ParserIntegration, PythagoreanDerivativeIsZero) {
  // d/dx (sin(x)^2 + cos(x)^2) ≡ 0 for all x. Catches mistakes in the
  // scalar function-call dispatch (sin/cos registry entries), `^` AST
  // shape, and any construction-time simplification that would corrupt
  // the chain rule downstream.
  symbol_table syms;
  auto e = parse_scalar("sin(x)^2 + cos(x)^2", syms);
  auto x = syms.get_or_declare_scalar("x");
  auto d = numsim::tenscas::diff(e, x);

  numsim::tenscas::scalar_evaluator<double> ev;
  for (double val : {0.0, 0.5, 1.0, 1.5, -0.7, 3.14159, 100.0}) {
    ev.set(x, val);
    EXPECT_NEAR(ev.apply(d), 0.0, 1e-12)
        << "Pythagorean derivative should be 0 at x = " << val;
  }
}

TEST(ParserIntegration, TraceGradientEqualsIdentity) {
  // Two assertions woven into one test:
  //
  //  (a) The bare-`A` reference after `A{rank=2, dim=3}` resolves to
  //      the SAME holder that lives inside the trace expression. The
  //      diff result alone can't prove this — `diff(trace(A_x), A_y)`
  //      would yield `identity_tensor` regardless of whether A_x and
  //      A_y are literally the same holder, since the diff visitor
  //      compares by value-equality on named tensors. The EXPECT_EQ
  //      below is what actually pins phase 2d's lookup-first contract.
  //  (b) d(trace(A))/dA = I (rank-2 identity tensor of matching dim).
  //      Pins the (t2s, tensor) diff routing via tag_invoke.
  symbol_table syms;
  auto trace_expr = parse_t2s("trace(A{rank=2, dim=3})", syms);
  auto A_bare = parse_tensor("A", syms);
  auto A_lookup = syms.get("A");
  ASSERT_TRUE(A_lookup.has_value());
  auto *A_in_syms =
      std::get_if<expression_holder<tensor_expression>>(&*A_lookup);
  ASSERT_NE(A_in_syms, nullptr);
  EXPECT_EQ(A_bare, *A_in_syms)
      << "Bare `A` must resolve to the SAME holder as the declared tensor.";

  auto d = diff(trace_expr, A_bare);
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_SAME_PRINT(d, I);
}

TEST(ParserIntegration, MultiVariablePolynomialEvaluatesAtSampledPoints) {
  // Parse `a*x^2 + b*x + c`, implicitly declaring four scalars in one
  // go, then evaluate at sample (a, b, c, x). With (1, -3, 2):
  //   polynomial = x^2 - 3x + 2 = (x-1)(x-2), roots at x=1, x=2.
  //
  // Verifies the parser composes literals + named scalars + mixed
  // operators (* with both name-name and name-literal, then `+`)
  // into an AST the scalar_evaluator can walk, AND that the
  // symbol_table threads four implicit scalar declarations through
  // one parse without cross-pollution.
  symbol_table syms;
  auto e = parse_scalar("a*x^2 + b*x + c", syms);
  EXPECT_DOUBLE_EQ(
      eval_scalar(e, syms, {{"a", 1}, {"b", -3}, {"c", 2}, {"x", 1.0}}), 0.0);
  EXPECT_DOUBLE_EQ(
      eval_scalar(e, syms, {{"a", 1}, {"b", -3}, {"c", 2}, {"x", 2.0}}), 0.0);
  EXPECT_DOUBLE_EQ(
      eval_scalar(e, syms, {{"a", 1}, {"b", -3}, {"c", 2}, {"x", 0.0}}), 2.0);
  EXPECT_DOUBLE_EQ(
      eval_scalar(e, syms, {{"a", 1}, {"b", -3}, {"c", 2}, {"x", 4.0}}), 6.0);
  EXPECT_DOUBLE_EQ(
      eval_scalar(e, syms, {{"a", 1}, {"b", -3}, {"c", 2}, {"x", -1.0}}), 6.0);
}

TEST(ParserIntegration, NumberLiteralIsLocaleIndependent) {
  // Number-literal parsing uses std::from_chars, which ignores the
  // global C locale. Set a comma-decimal locale, parse "1.5", and
  // verify the value is 1.5 — proving we don't silently fall through
  // to std::strtod / std::stod (both honor the global locale and
  // would either misparse or throw in de_DE).
  //
  // CI runners may not have de_DE.UTF-8 installed; if no comma-decimal
  // locale is available, skip rather than fail.
  // Try a broad set of comma-decimal locales — most Linux/macOS CI
  // images ship at least one of these, even if `de_DE` is missing.
  // en_DK.utf8 is unusual because it's Danish English (so it's
  // installed on hosts that don't have any continental European
  // locales) but it still uses comma-decimal.
  std::locale saved;
  bool locale_set = false;
  for (auto const *loc_name : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", //
                               "fr_FR.UTF-8", "fr_FR.utf8", "fr_FR", //
                               "it_IT.UTF-8", "it_IT.utf8",          //
                               "es_ES.UTF-8", "es_ES.utf8",          //
                               "nl_NL.UTF-8", "nl_NL.utf8",          //
                               "pt_PT.UTF-8", "pt_PT.utf8",          //
                               "ru_RU.UTF-8", "ru_RU.utf8",          //
                               "en_DK.UTF-8", "en_DK.utf8"}) {
    try {
      saved = std::locale::global(std::locale(loc_name));
      locale_set = true;
      break;
    } catch (std::runtime_error const &) {
      // try the next candidate name
    }
  }
  if (!locale_set) {
    GTEST_SKIP() << "no comma-decimal locale installed; skipping";
  }

  // RAII-restore the locale even if the EXPECT below throws.
  struct LocaleRestorer {
    std::locale saved;
    ~LocaleRestorer() { std::locale::global(saved); }
  } restorer{saved};

  symbol_table syms;
  EXPECT_DOUBLE_EQ(eval_scalar(parse_scalar("1.5", syms), syms), 1.5)
      << "Parser must read '1.5' as 1.5 regardless of the global C "
         "locale's decimal separator.";
}

// ─── Phase 3b: error-coverage tests ────────────────────────────────
//
// Phase 2 confirmed every error path raises *some* `parse_error`.
// These tests tighten that: the right subclass fires, `position()`
// points at the offending byte (verified inside multi-line input for
// at least one path), `what()` mentions a relevant token, and the
// subclass-specific accessors (`name()`, `expected_arity()`, …)
// carry the values the throw site supplied. A regression that
// broadened a throw to the base `parse_error` would still pass the
// existing `EXPECT_THROW(..., parse_error)` checks; these don't.

TEST(ParserErrorCoverage, BracketListZeroIndexFiresLexicalErrorWithPosition) {
  symbol_table syms;
  std::string src =
      "inner_product(A{rank=2, dim=3}, [0, 1], B{rank=2, dim=3}, [1, 2])";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected lexical_error.";
  } catch (lexical_error const &e) {
    EXPECT_EQ(e.position(), src.find('0'))
        << "Position should point at the offending '0'.";
    EXPECT_NE(std::string(e.what()).find("1-based"), std::string::npos)
        << "Message should mention the 1-based constraint. what():\n"
        << e.what();
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, BracketListOverflowFiresLexicalErrorWithMessage) {
  symbol_table syms;
  std::string src =
      "inner_product(A{rank=2, dim=3}, [99999999999999999999, 1], "
      "B{rank=2, dim=3}, [1, 2])";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected lexical_error (overflow path).";
  } catch (lexical_error const &e) {
    EXPECT_NE(std::string(e.what()).find("exceeds"), std::string::npos)
        << "Overflow message should differ from the generic 'must be "
           "positive 1-based' message. what():\n"
        << e.what();
  }
}

TEST(ParserErrorCoverage, ZeroRankTensorFiresSyntaxErrorAtDeclaration) {
  symbol_table syms;
  std::string src = "trace(A{rank=0, dim=3})";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected syntax_error.";
  } catch (syntax_error const &e) {
    // Action raises with the tensor_decl start position (the `A`).
    EXPECT_EQ(e.position(), src.find('A'));
    EXPECT_NE(std::string(e.what()).find("rank"), std::string::npos);
    EXPECT_NE(std::string(e.what()).find(">= 1"), std::string::npos);
  }
}

TEST(ParserErrorCoverage, ArityErrorCarriesFunctionNameAndCounts) {
  symbol_table syms;
  std::string src = "sin(x, y)";
  try {
    [[maybe_unused]] auto e = parse_scalar(src, syms);
    FAIL() << "Expected arity_error.";
  } catch (arity_error const &e) {
    EXPECT_EQ(e.function(), "sin");
    EXPECT_EQ(e.expected_arity(), 1u);
    EXPECT_EQ(e.actual_arity(), 2u);
    EXPECT_NE(std::string(e.what()).find("sin"), std::string::npos);
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, UnknownFunctionErrorCarriesName) {
  symbol_table syms;
  std::string src = "no_such_fn(x, y)";
  try {
    [[maybe_unused]] auto e = parse_scalar(src, syms);
    FAIL() << "Expected unknown_function_error.";
  } catch (unknown_function_error const &e) {
    EXPECT_EQ(e.name(), "no_such_fn");
    EXPECT_NE(std::string(e.what()).find("no_such_fn"), std::string::npos);
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, TypeMismatchMessageMentionsOperand) {
  // `sin(A{...})` — sin's arg_kind is scalar, A is tensor. The
  // function-call action's type-check should reject with the call
  // name and argument index in the message so the user can locate
  // the mistake.
  symbol_table syms;
  std::string src = "sin(A{rank=2, dim=3})";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected type_mismatch_error.";
  } catch (type_mismatch_error const &e) {
    EXPECT_NE(std::string(e.what()).find("sin"), std::string::npos);
    EXPECT_NE(std::string(e.what()).find("argument"), std::string::npos);
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, TypeCollisionScalarThenTensorInSameParse) {
  // `x` is implicitly declared scalar by the first reference. The
  // later `x{rank=2, dim=3}` tries to declare it as a tensor and
  // hits symbol_table's collision check, which the parser re-throws
  // as a type_collision_error with the call site's position.
  symbol_table syms;
  std::string src = "x + x{rank=2, dim=3}";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected type_collision_error.";
  } catch (type_collision_error const &e) {
    EXPECT_NE(std::string(e.what()).find("x"), std::string::npos);
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, RedeclarationDifferentShapeInSameParse) {
  // Two tensor decls in one expression with mismatched (rank, dim).
  symbol_table syms;
  std::string src = "trace(A{rank=2, dim=3}) + dot(A{rank=4, dim=3})";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected redeclaration_error.";
  } catch (redeclaration_error const &e) {
    EXPECT_NE(std::string(e.what()).find("A"), std::string::npos);
    EXPECT_TRUE(e.has_position());
  }
}

TEST(ParserErrorCoverage, MultiLineInputPreservesLineAndColumn) {
  // Multi-line input where the error fires on line 3 (the zero-rank
  // tensor). Verifies the byte-offset → line:column translation in
  // parse_error.cpp survives whitespace-padded multi-line input.
  symbol_table syms;
  std::string src = "1 +\n  2 *\n  trace(A{rank=0, dim=3})\n";
  try {
    [[maybe_unused]] auto e = parse(src, syms);
    FAIL() << "Expected syntax_error.";
  } catch (syntax_error const &e) {
    EXPECT_EQ(e.line(), 3u) << "Error should land on line 3. what():\n"
                            << e.what();
    EXPECT_TRUE(e.has_position());
    // Snippet should include line 3's text, not lines 1 or 2.
    std::string what = e.what();
    EXPECT_NE(what.find("trace(A{rank=0, dim=3})"), std::string::npos);
    EXPECT_EQ(what.find("1 +"), std::string::npos)
        << "Line 1 should not appear in the snippet. what():\n"
        << what;
  }
}

TEST(ParserErrorCoverage, PegtlTranslatedErrorPropagatesAsSyntaxError) {
  // Regression test: parser.cpp's `translate_pegtl_error` used to
  // return by value of base type `parse_error`, which sliced the
  // `syntax_error` constructed inside it down to the base before the
  // throw — so PEGTL-originated must-failures (missing close paren,
  // unexpected EOF) arrived at the catch site as base `parse_error`
  // instead of `syntax_error`. Now the function returns by `syntax_error`,
  // preserving the type through the throw. Lock that in:
  //
  // `sin(x` triggers PEGTL's `must<function_call_close>` failure path,
  // which goes through translate_pegtl_error. Must arrive as the
  // narrow subclass.
  symbol_table syms;
  try {
    [[maybe_unused]] auto e = parse_scalar("sin(x", syms);
    FAIL() << "Expected syntax_error.";
  } catch (syntax_error const &) {
    SUCCEED();
  } catch (parse_error const &e) {
    FAIL() << "PEGTL-translated error was sliced to base parse_error. what():\n"
           << e.what();
  }
}

TEST(ParserErrorCoverage, UnknownSymbolErrorIsUnreachableFromParser) {
  // Documentation test: the parser never raises unknown_symbol_error
  // because every bare identifier in scalar position is implicitly
  // declared by `get_or_declare_scalar`. The error class exists for
  // potential future use (e.g. a strict mode that disables implicit
  // declaration) and is exercised at the constructor level by
  // ParseError.UnknownSymbolErrorCarriesName.
  //
  // This test pins the current behavior: a bare reference to a
  // never-declared name in scalar position succeeds and implicitly
  // declares the name as scalar.
  symbol_table syms;
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_scalar("never_seen_before + 1", syms);
  });
  EXPECT_TRUE(syms.has("never_seen_before"));
}

// ─── Newly registered functions (invariants, otimesu/l, isotropic, spectral)

namespace fn_detail {
// Hash of a parsed t2s / tensor expression — pins a parse to its intended NODE,
// not merely its result domain (a mis-wired dispatch of the same domain would
// otherwise slip through).
inline std::size_t t2s_hash(std::string const &s, symbol_table &st) {
  return parse_t2s(s, st).get().hash_value();
}
inline std::size_t tensor_hash(std::string const &s, symbol_table &st) {
  return parse_tensor(s, st).get().hash_value();
}
} // namespace fn_detail

TEST(ParserFunctions, PrincipalInvariantsAreDistinctT2sNodes) {
  using namespace fn_detail;
  symbol_table st;
  std::string const A = "A{rank=2, dim=3}";
  auto i1 = t2s_hash("first_invariant(" + A + ")", st);
  auto i2 = t2s_hash("second_invariant(" + A + ")", st);
  auto i3 = t2s_hash("third_invariant(" + A + ")", st);
  // Distinct nodes — a dispatch mis-wired to the wrong invariant would collide.
  EXPECT_NE(i1, i2);
  EXPECT_NE(i2, i3);
  EXPECT_NE(i1, i3);
  // Lock the identities the lowering uses: I1 == tr, I3 == det.
  EXPECT_EQ(i1, t2s_hash("trace(" + A + ")", st));
  EXPECT_EQ(i3, t2s_hash("det(" + A + ")", st));
}

TEST(ParserFunctions, MinorBasisOuterProductsAreDistinctTensorNodes) {
  using namespace fn_detail;
  symbol_table st;
  std::string const AB = "A{rank=2, dim=3}, B{rank=2, dim=3}";
  auto ou = tensor_hash("otimesu(" + AB + ")", st);
  auto ol = tensor_hash("otimesl(" + AB + ")", st);
  auto oo = tensor_hash("otimes(" + AB + ")", st);
  // The three index pairings are genuinely different — a swap would be caught.
  EXPECT_NE(ou, ol);
  EXPECT_NE(ou, oo);
  EXPECT_NE(ol, oo);
}

// The isotropic log/exp/sqrt overloads: same name, resolved by argument kind.
TEST(ParserFunctions, IsotropicTensorFunctionsOverloadOnArgKind) {
  symbol_table st;
  EXPECT_NO_THROW(
      { [[maybe_unused]] auto e = parse_tensor("log(A{rank=2, dim=3})", st); });
  EXPECT_NO_THROW(
      { [[maybe_unused]] auto e = parse_tensor("exp(A{rank=2, dim=3})", st); });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_tensor("sqrt(A{rank=2, dim=3})", st);
  });
  // The scalar overload is untouched.
  EXPECT_NO_THROW({ [[maybe_unused]] auto e = parse_scalar("log(x)", st); });
  EXPECT_NO_THROW({ [[maybe_unused]] auto e = parse_scalar("sqrt(y)", st); });
}

// A t2s (scalar-valued) argument resolves the t2s overload: log/exp/sqrt of an
// invariant parse and stay in the t2s domain.
TEST(ParserFunctions, ScalarFunctionsAcceptT2sArguments) {
  symbol_table st;
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_t2s("log(trace(A{rank=2, dim=3}))", st);
  });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_t2s("sqrt(det(A{rank=2, dim=3}))", st);
  });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_t2s("exp(norm(A{rank=2, dim=3}))", st);
  });
}

TEST(ParserFunctions, SpectralAccessors) {
  using namespace fn_detail;
  symbol_table st;
  // eigenvalue → t2s, eigenvector/eigenprojection → tensor.
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e = parse_t2s("eigenvalue(A{rank=2, dim=3}, 1)", st);
  });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e =
        parse_tensor("eigenvector(A{rank=2, dim=3}, 2)", st);
  });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto e =
        parse_tensor("eigenprojection(A{rank=2, dim=3}, 3)", st);
  });
  // The index is part of the node — different index ⇒ different eigenvalue.
  EXPECT_NE(t2s_hash("eigenvalue(A{rank=2, dim=3}, 1)", st),
            t2s_hash("eigenvalue(A{rank=2, dim=3}, 2)", st));
  // Indices are 1-based (like the bracket-list contraction indices); 0 is
  // rejected.
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse("eigenvalue(A{rank=2, dim=3}, 0)", st);
      },
      type_mismatch_error);
}

TEST(ParserFunctions, OverloadResolutionErrors) {
  symbol_table st;
  // No tensor-arg overload of a purely-scalar composition: eigenvalue wants a
  // tensor first arg.
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("eigenvalue(x, 1)", st); },
      type_mismatch_error);
  // Wrong arity for log (no overload takes 2 args).
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("log(A{rank=2, dim=3}, 5)", st); },
      arity_error);
}

// The parser's own literal-index check is re-raised as a POSITIONED parse
// error at the call site.
TEST(ParserFunctions, NonLiteralIndexErrorIsPositioned) {
  symbol_table st;
  try {
    [[maybe_unused]] auto e = parse("eigenvalue(A{rank=2, dim=3}, k)", st);
    FAIL() << "expected a parse error for a non-literal index";
  } catch (parse_error const &pe) {
    EXPECT_TRUE(pe.has_position());
  }
}

// cas construction errors from the spectral accessors keep their own type and
// message (the established contract for construction-time validation), rather
// than being reclassified as parser errors.
TEST(ParserFunctions, SpectralConstructionErrorsPropagate) {
  symbol_table st;
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse("eigenvalue(A{rank=4, dim=3}, 1)", st);
      },
      invalid_expression_error); // not rank-2
  EXPECT_THROW(
      {
        [[maybe_unused]] auto e = parse("eigenvalue(A{rank=2, dim=3}, 5)", st);
      },
      invalid_expression_error); // index out of range
}

// ─── Powers of tensor-to-scalar expressions ────────────────────────

namespace t2s_pow_detail {
using scalar_h = expression_holder<scalar_expression>;
inline scalar_h num(long long v) { return make_scalar_constant(v); }
inline scalar_h minus_third() { return num(-1) / num(3); }
} // namespace t2s_pow_detail

TEST(ParserT2sPow, NeoHookeanInvariantForm) {
  using namespace t2s_pow_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto Id = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto mu = syms.get_or_declare_scalar("mu");
  auto parsed = parse_t2s(
      "0.5*mu*(trace(C)*det(C)^(-1/3) - trace(identity_tensor(3, 2)))", syms);
  auto expected = scalar_h{make_expression<scalar_constant>(0.5)} * mu *
                  (trace(C) * pow(det(C), minus_third()) - trace(Id));
  EXPECT_TRUE(*parsed == *expected);
  EXPECT_SAME_PRINT(parsed, expected);
}

TEST(ParserT2sPow, PolynomialInInvariant) {
  using namespace t2s_pow_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto Id = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto c1 = syms.get_or_declare_scalar("c1");
  auto c2 = syms.get_or_declare_scalar("c2");
  auto parsed = parse_t2s("c1*(trace(C) - trace(identity_tensor(3, 2))) + "
                          "c2*(trace(C) - trace(identity_tensor(3, 2)))^2",
                          syms);
  auto I1m3 = trace(C) - trace(Id);
  auto expected = c1 * I1m3 + c2 * pow(I1m3, 2);
  EXPECT_TRUE(*parsed == *expected);
}

TEST(ParserT2sPow, FunctionFormMatchesOperator) {
  using namespace t2s_pow_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto f = parse_t2s("pow(det(C), -1/3)", syms);
  auto o = parse_t2s("det(C)^(-1/3)", syms);
  EXPECT_TRUE(*f == *pow(det(C), minus_third()));
  EXPECT_TRUE(*f == *o);
}

TEST(ParserT2sPow, T2sExponent) {
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto op = parse_t2s("det(C)^trace(C)", syms);
  auto fn = parse_t2s("pow(det(C), trace(C))", syms);
  EXPECT_TRUE(*op == *pow(det(C), trace(C)));
  EXPECT_TRUE(*fn == *op);
}

TEST(ParserT2sPow, DerivativeMatchesCppBuiltEnergy) {
  using namespace t2s_pow_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto Id = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto mu = syms.get_or_declare_scalar("mu");
  auto c1 = syms.get_or_declare_scalar("c1");
  auto c2 = syms.get_or_declare_scalar("c2");
  auto W1 = parse_t2s(
      "0.5*mu*(trace(C)*det(C)^(-1/3) - trace(identity_tensor(3, 2)))", syms);
  auto E1 = scalar_h{make_expression<scalar_constant>(0.5)} * mu *
            (trace(C) * pow(det(C), minus_third()) - trace(Id));
  EXPECT_SAME_PRINT(diff(W1, C), diff(E1, C));
  auto W2 = parse_t2s("c1*(trace(C) - trace(identity_tensor(3, 2))) + "
                      "c2*(trace(C) - trace(identity_tensor(3, 2)))^2",
                      syms);
  auto I1m3 = trace(C) - trace(Id);
  auto E2 = c1 * I1m3 + c2 * pow(I1m3, 2);
  EXPECT_SAME_PRINT(diff(W2, C), diff(E2, C));
}

TEST(ParserT2sPow, PrintedFormRoundTrips) {
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto e = pow(det(C), norm(C));
  auto back = parse_t2s(numsim::tenscas::to_string(e), syms);
  EXPECT_TRUE(*back == *e);
  auto e2 = parse_t2s("det(C)^(-1/3)", syms);
  auto back2 = parse_t2s(numsim::tenscas::to_string(e2), syms);
  EXPECT_TRUE(*back2 == *e2);
}

// cof(A) prints as cof(A) and reads back as the node.
TEST(ParserGrammar, CofRoundTrips) {
  symbol_table syms;
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto e = cof(A);
  EXPECT_EQ(numsim::tenscas::to_string(e), "cof(A)");
  EXPECT_TRUE(*parse_tensor("cof(A)", syms) == *e);
  EXPECT_TRUE(*parse_tensor(numsim::tenscas::to_string(e), syms) == *e);
}

TEST(ParserT2sPow, PrecedenceMatchesScalar) {
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto I = trace(C);
  // right associative, unary minus binds looser than ^
  EXPECT_TRUE(*parse_t2s("trace(C)^2^3", syms) ==
              *pow(I, pow(make_expression<scalar_constant>(2),
                          make_expression<scalar_constant>(3))));
  EXPECT_TRUE(*parse_t2s("-trace(C)^2", syms) == *(-pow(I, 2)));
  EXPECT_TRUE(*parse_t2s("2*trace(C)^2", syms) ==
              *(make_expression<scalar_constant>(2) * pow(I, 2)));
  EXPECT_TRUE(*parse_t2s("trace(C)^-2", syms) == *pow(I, -2));
}

TEST(ParserT2sPow, RefusesTensorOperands) {
  symbol_table syms;
  syms.get_or_declare_tensor("C", 2, 3);
  try {
    [[maybe_unused]] auto e = parse("C^2", syms);
    FAIL() << "tensor base must be refused";
  } catch (type_mismatch_error const &e) {
    EXPECT_NE(std::string(e.what()).find("base"), std::string::npos);
  }
  try {
    [[maybe_unused]] auto e = parse("trace(C)^C", syms);
    FAIL() << "tensor exponent must be refused";
  } catch (type_mismatch_error const &e) {
    EXPECT_NE(std::string(e.what()).find("exponent"), std::string::npos);
  }
  auto message_of = [&](char const *src) {
    try {
      [[maybe_unused]] auto e = parse(src, syms);
    } catch (type_mismatch_error const &e) {
      return std::string(e.what());
    }
    ADD_FAILURE() << src << " must be refused";
    return std::string{};
  };
  EXPECT_NE(message_of("pow(trace(C), C)").find("no overload of 'pow'"),
            std::string::npos);
  EXPECT_NE(message_of("pow(C, 2)").find("no overload of 'pow'"),
            std::string::npos);
  EXPECT_NE(message_of("2^trace(C)").find("scalar base"), std::string::npos);
  EXPECT_NE(message_of("2^C").find("expects a scalar exponent"),
            std::string::npos);
  EXPECT_NE(
      message_of("trace(C)^C").find("scalar or tensor-to-scalar exponent"),
      std::string::npos);
  // both operands tensors: the base is reported first
  auto both = message_of("C^C");
  EXPECT_NE(both.find("base"), std::string::npos);
  EXPECT_EQ(both.find("exponent"), std::string::npos);
}

// ─── scalar / t2s ──────────────────────────────────────────────────

namespace t2s_div_detail {
using scalar_h = expression_holder<scalar_expression>;
inline scalar_h num(long long v) { return make_scalar_constant(v); }
} // namespace t2s_div_detail

TEST(ParserT2sDiv, ScalarOverT2sMatchesCpp) {
  using namespace t2s_div_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto x = syms.get_or_declare_scalar("x");
  EXPECT_TRUE(*parse_t2s("x / det(C)", syms) == *(x / det(C)));
  EXPECT_TRUE(*parse_t2s("1/trace(C)", syms) == *(num(1) / trace(C)));
}

TEST(ParserT2sDiv, EnergyTermsMatchCpp) {
  using namespace t2s_div_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto mu = syms.get_or_declare_scalar("mu");
  auto x = syms.get_or_declare_scalar("x");
  auto third = num(1) / num(3);
  auto twothirds = num(2) / num(3);
  struct row {
    char const *src;
    expression_holder<tensor_to_scalar_expression> expected;
  };
  row const rows[] = {
      {"mu*det(C)^(-2/3)", mu * pow(det(C), -twothirds)},
      {"2*det(C)^(-1/3)", num(2) * pow(det(C), -third)},
      {"x*det(C)^-2", x * pow(det(C), -2)},
      {"det(C)^-1*norm(C)^-2", pow(det(C), -1) * pow(norm(C), -2)},
      {"1/trace(C)", num(1) / trace(C)},
  };
  for (auto const &r : rows) {
    SCOPED_TRACE(r.src);
    EXPECT_TRUE(*parse_t2s(r.src, syms) == *r.expected);
  }
}

TEST(ParserT2sDiv, QuotientFormRoundTrips) {
  using namespace t2s_div_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto x = syms.get_or_declare_scalar("x");
  for (auto const &e : {x * pow(det(C), -2), x / det(C), x / norm(C)}) {
    SCOPED_TRACE(numsim::tenscas::to_string(e));
    auto back = parse_t2s(numsim::tenscas::to_string(e), syms);
    EXPECT_TRUE(*back == *e);
  }
}

TEST(ParserT2sDiv, ScalarOverTensorStillRefused) {
  symbol_table syms;
  syms.get_or_declare_tensor("C", 2, 3);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("2/C", syms); }, type_mismatch_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto e = parse("C/trace(C)", syms); },
      type_mismatch_error);
}

namespace t2s_scalar_detail {
using scalar_h = expression_holder<scalar_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;

struct scalar_case {
  char const *src;
  scalar_h value;
};

inline std::vector<scalar_case> scalar_cases(symbol_table &syms) {
  auto x = syms.get_or_declare_scalar("x");
  return {{"2", make_scalar_constant(2)},
          {"0.5", make_scalar_constant(0.5)},
          {"x", x},
          {"(x*x+1)", x * x + make_scalar_constant(1)},
          {"(-2)", make_scalar_constant(-2)}};
}
} // namespace t2s_scalar_detail

TEST(ParserT2sScalar, AllOperatorsBothOrdersMatchCpp) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto q = trace(C);
  for (auto const &c : scalar_cases(syms)) {
    auto const &s = c.value;
    std::string const k = c.src;
    struct row {
      std::string src;
      t2s_h expected;
    };
    row const rows[] = {
        {"trace(C) + " + k, q + s}, {k + " + trace(C)", s + q},
        {"trace(C) - " + k, q - s}, {k + " - trace(C)", s - q},
        {"trace(C) * " + k, q * s}, {k + " * trace(C)", s * q},
        {"trace(C) / " + k, q / s}, {k + " / trace(C)", s / q},
    };
    for (auto const &r : rows) {
      SCOPED_TRACE(r.src);
      EXPECT_TRUE(*parse_t2s(r.src, syms) == *r.expected);
    }
  }
}

TEST(ParserT2sScalar, NestedFormsMatchCpp) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto mu = syms.get_or_declare_scalar("mu");
  auto two = make_scalar_constant(2);
  auto three = make_scalar_constant(3);
  struct row {
    char const *src;
    t2s_h expected;
  };
  row const rows[] = {
      {"mu/2*(trace(C) - 3)", mu / two * (trace(C) - three)},
      {"(trace(C) - 3)^2", pow(trace(C) - three, 2)},
      {"1 - det(C)", make_scalar_constant(1) - det(C)},
      {"2/trace(C)", two / trace(C)},
      {"trace(C)/2 - log(det(C))", trace(C) / two - log(det(C))},
      {"mu*(trace(C) - 3) + 2", mu * (trace(C) - three) + two},
      {"-(trace(C) + mu)", -(trace(C) + mu)},
  };
  for (auto const &r : rows) {
    SCOPED_TRACE(r.src);
    EXPECT_TRUE(*parse_t2s(r.src, syms) == *r.expected);
  }
}

TEST(ParserT2sScalar, UnaryMinusAndPowersMatchCpp) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto x = syms.get_or_declare_scalar("x");
  EXPECT_TRUE(*parse_t2s("-trace(C)", syms) == *(-trace(C)));
  EXPECT_TRUE(*parse_t2s("trace(C)^x", syms) == *pow(trace(C), x));
  EXPECT_TRUE(*parse_t2s("trace(C)^2", syms) == *pow(trace(C), 2));
  EXPECT_TRUE(*parse_t2s("trace(C)^det(C)", syms) == *pow(trace(C), det(C)));
}

TEST(ParserT2sScalar, ZeroAndOneMatchCpp) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto q = trace(C);
  auto zero = make_scalar_constant(0);
  auto one = make_scalar_constant(1);
  struct row {
    char const *src;
    t2s_h expected;
  };
  row const rows[] = {
      {"trace(C) + 0", q + zero}, {"trace(C) - 0", q - zero},
      {"0 - trace(C)", zero - q}, {"0 + trace(C)", zero + q},
      {"trace(C) * 0", q * zero}, {"0 * trace(C)", zero * q},
      {"trace(C) * 1", q * one},  {"1 * trace(C)", one * q},
      {"trace(C) / 1", q / one},  {"0 / trace(C)", zero / q},
  };
  for (auto const &r : rows) {
    SCOPED_TRACE(r.src);
    EXPECT_TRUE(*parse_t2s(r.src, syms) == *r.expected);
  }
}

TEST(ParserT2sScalar, ZeroAndOneFoldToTheirExplicitForms) {
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto q = trace(C);
  for (char const *src : {"trace(C) * 0", "0 * trace(C)", "0 / trace(C)"}) {
    SCOPED_TRACE(src);
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(parse_t2s(src, syms)));
  }
  for (char const *src : {"trace(C) + 0", "0 + trace(C)", "trace(C) - 0",
                          "trace(C) * 1", "1 * trace(C)", "trace(C) / 1"}) {
    SCOPED_TRACE(src);
    EXPECT_TRUE(*parse_t2s(src, syms) == *q);
  }
  EXPECT_TRUE(*parse_t2s("0 - trace(C)", syms) == *(-q));
}

TEST(ParserT2sScalar, DivisionByLiteralZeroFollowsCpp) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto zero = make_scalar_constant(0);
  bool cpp_throws = false;
  t2s_h expected;
  try {
    expected = trace(C) / zero;
  } catch (std::exception const &) {
    cpp_throws = true;
  }
  if (cpp_throws) {
    EXPECT_THROW(
        { [[maybe_unused]] auto e = parse_t2s("trace(C) / 0", syms); },
        std::exception);
  } else {
    EXPECT_TRUE(*parse_t2s("trace(C) / 0", syms) == *expected);
  }
}

TEST(ParserT2sScalar, PrintedFormsParseBack) {
  using namespace t2s_scalar_detail;
  symbol_table syms;
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto mu = syms.get_or_declare_scalar("mu");
  std::vector<t2s_h> exprs;
  for (auto const &q : {det(C), trace(C)}) {
    for (auto const &c : scalar_cases(syms)) {
      auto const &s = c.value;
      exprs.insert(exprs.end(),
                   {q + s, s + q, q - s, s - q, q * s, s * q, q / s, s / q});
    }
  }
  auto q = trace(C);
  exprs.push_back(mu / make_scalar_constant(2) * (q - make_scalar_constant(3)));
  exprs.push_back(pow(q - make_scalar_constant(3), 2));
  exprs.push_back(q / make_scalar_constant(2) - log(norm(C)));
  exprs.push_back(-(q + mu));
  for (auto const &e : exprs) {
    SCOPED_TRACE(numsim::tenscas::to_string(e));
    auto back = parse_t2s(numsim::tenscas::to_string(e), syms);
    EXPECT_TRUE(*back == *e);
  }
}

TEST(ParserT2sScalar, TensorMixesStayRefused) {
  symbol_table syms;
  syms.get_or_declare_tensor("C", 2, 3);
  for (char const *src : {"C + 2", "2 + C", "C - 2", "2 - C", "C + trace(C)",
                          "trace(C) + C", "C - trace(C)", "trace(C) - C"}) {
    SCOPED_TRACE(src);
    EXPECT_THROW(
        { [[maybe_unused]] auto e = parse(src, syms); }, type_mismatch_error);
  }
}

// Products whose operands are sums or negations print with the brackets
// they need: the printed string parses back to the same expression.
namespace print_grouping_detail {
using scalar_h = expression_holder<scalar_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;
using tensor_h = expression_holder<tensor_expression>;

// Sums and negations of a and b, built alike in every domain; the last one
// prints with a leading negative number.
template <typename E> std::vector<E> grouped(E const &a, E const &b) {
  return {a + b, a - b, -a, -(a + b), b - 3 * a};
}

// The parser reads no t2s*tensor or tensor*tensor product. Those strings are
// read with the tensors A and B replaced by the scalars a and b, which bind
// alike under + - *, and compared by value.
inline std::string tensors_as_scalars(std::string s) {
  for (std::size_t i = 0; i < s.size(); ++i) {
    bool const word_start = i == 0 || !std::isalnum((unsigned char)s[i - 1]);
    bool const word_end =
        i + 1 == s.size() || !std::isalnum((unsigned char)s[i + 1]);
    if (word_start && word_end && (s[i] == 'A' || s[i] == 'B'))
      s[i] = static_cast<char>(s[i] - 'A' + 'a');
  }
  return s;
}

// The tensor to_string takes no const holder.
template <typename Expr> std::string printed(Expr e) {
  return numsim::tenscas::to_string(e);
}

template <typename Expr, typename Parse>
void expect_reads_back(Expr const &e, symbol_table &syms, Parse parse_fn) {
  SCOPED_TRACE(printed(e));
  EXPECT_TRUE(*parse_fn(printed(e), syms) == *e);
}
} // namespace print_grouping_detail

TEST(ParserPrintGrouping, ProductsOfSumsReadBackInEveryDomain) {
  using namespace print_grouping_detail;
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto y = syms.get_or_declare_scalar("y");
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto B = syms.get_or_declare_tensor("B", 2, 3);
  auto ss = grouped(x, y);
  ss.push_back(x - 3);
  // Products with scalar factors, so that products of two operands repeat a
  // scalar factor, x*y*(x*tr(C)), in every bracketing.
  ss.push_back(x * y);
  ss.push_back(x * (x + y));
  auto qs = grouped(trace(C), det(C));
  qs.push_back(trace(C) - 3);
  qs.push_back(trace(C) + x);
  qs.push_back(x * trace(C));
  qs.push_back((x + y) * det(C));
  auto const ts = grouped(A, B);
  auto const ps = [](auto const &src, auto &sy) {
    return parse_scalar(src, sy);
  };
  auto const pq = [](auto const &src, auto &sy) { return parse_t2s(src, sy); };
  auto const pt = [](auto const &src, auto &sy) {
    return parse_tensor(src, sy);
  };
  for (auto const &a : ss) {
    for (auto const &b : ss) {
      expect_reads_back(a * b, syms, ps);
      expect_reads_back(a / b, syms, ps);
    }
    for (auto const &q : qs) {
      for (auto const &e : {a * q, q * a, a / q, q / a})
        expect_reads_back(e, syms, pq);
    }
    for (auto const &t : ts) {
      for (auto const &e : {a * t, t * a, t / a})
        expect_reads_back(e, syms, pt);
    }
  }
  for (auto const &p : qs) {
    for (auto const &q : qs) {
      expect_reads_back(p * q, syms, pq);
      expect_reads_back(p / q, syms, pq);
    }
  }
  for (auto const &e : ss)
    expect_reads_back(-e, syms, ps);
  for (auto const &e : qs)
    expect_reads_back(-e, syms, pq);
  for (auto const &e : ts)
    expect_reads_back(-e, syms, pt);
}

// A t2s product has one form whatever the bracketing: its scalar factors
// merge into one wrapped scalar, like factors into powers, before the t2s
// factors, so the printed string reads back to the same node.
TEST(ParserPrintGrouping, RepeatedScalarFactorsOfT2sProductsReadBack) {
  using namespace print_grouping_detail;
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto y = syms.get_or_declare_scalar("y");
  auto A = syms.get_or_declare_tensor("A", 2, 3);
  auto const pq = [](auto const &src, auto &sy) { return parse_t2s(src, sy); };

  auto const merged = (x * y) * (x * trace(A));
  EXPECT_EQ(printed(merged), "pow(x,2)*y*tr(A)");
  EXPECT_TRUE(*merged == *(pow(x, 2) * y * trace(A)));
  EXPECT_TRUE(*merged == *(x * (y * (x * trace(A)))));
  EXPECT_TRUE(*parse_t2s("x*x*y*tr(A)", syms) == *merged);
  expect_reads_back(merged, syms, pq);

  auto const grouped_sum = x * (x + y) * trace(A);
  for (auto const &e : {x * ((x + y) * trace(A)), (x + y) * (x * trace(A)),
                        (x * trace(A)) * (x + y)})
    EXPECT_TRUE(*e == *grouped_sum) << printed(e);
  EXPECT_TRUE(*parse_t2s("x*(x+y)*tr(A)", syms) == *grouped_sum);
  expect_reads_back(grouped_sum, syms, pq);

  // a scalar divisor is a factor of the wrapped scalar and prints after it
  auto const quotient = trace(A) / x;
  EXPECT_EQ(printed(quotient), "tr(A)/x");
  EXPECT_TRUE(*quotient == *(pow(x, -1) * trace(A)));
  EXPECT_TRUE(*parse_t2s("pow(x,-1)*tr(A)", syms) == *quotient);
  for (auto const &e :
       {quotient, (x * trace(A)) / x, x * (trace(A) / x), trace(A) / x / y,
        y * trace(A) / x, trace(A) / (x + y), trace(A) / x / det(A),
        y / det(A) / x, trace(A) / pow(x, 2), trace(A) / sqrt(x),
        (trace(A) + det(A)) / x, 2 * trace(A) / x, trace(A) / 2,
        (2 * trace(A)) / 2, x / y * trace(A) / pow(det(A), 2)})
    expect_reads_back(e, syms, pq);
}

TEST(ParserPrintGrouping, TensorProductsOfSumsReadBackByValue) {
  using namespace print_grouping_detail;
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto a = syms.get_or_declare_scalar("a");
  auto b = syms.get_or_declare_scalar("b");
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto qs = grouped(trace(C), det(C));
  qs.push_back(trace(C) - 3);
  qs.push_back(trace(C) + x);
  auto const ts = grouped(A, B);
  auto const stand_ins = grouped(a, b);

  tensor_to_scalar_evaluator<double> ev;
  scalar_evaluator<double> sev;
  ev.set(C, parser_test_detail::make_tensor_data<3, 2>(
                {2.0, 0.5, 0.25, 0.5, 3.0, 0.75, 0.25, 0.75, 5.0}));
  for (auto const &[s, v] : {std::pair{x, 0.7}, {a, 1.3}, {b, -0.4}}) {
    ev.set_scalar(s, v);
    sev.set(s, v);
  }
  auto const value = [&](auto const &e) { return ev.apply(e); };
  auto const svalue = [&](auto const &e) { return sev.apply(e); };
  auto const read = [&](auto const &e) {
    return tensors_as_scalars(printed(e));
  };
  for (std::size_t i = 0; i < ts.size(); ++i) {
    for (auto const &q : qs) {
      for (auto const &[e, expected] : {std::pair{q * ts[i], q * stand_ins[i]},
                                        {ts[i] * q, stand_ins[i] * q}}) {
        SCOPED_TRACE(printed(e));
        EXPECT_NEAR(value(parse_t2s(read(e), syms)), value(expected), 1e-9);
      }
    }
    for (std::size_t j = 0; j < ts.size(); ++j) {
      auto const e = ts[i] * ts[j];
      SCOPED_TRACE(printed(e));
      EXPECT_NEAR(svalue(parse_scalar(read(e), syms)),
                  svalue(stand_ins[i] * stand_ins[j]), 1e-9);
    }
  }
}

// pow with a tensor-to-scalar operand, scalar bases included, alone, nested
// and inside products, quotients and sums.
TEST(ParserRoundTrip, PowersWithTensorToScalarOperands) {
  using namespace print_grouping_detail;
  symbol_table syms;
  auto x = syms.get_or_declare_scalar("x");
  auto y = syms.get_or_declare_scalar("y");
  auto C = syms.get_or_declare_tensor("C", 2, 3);
  auto const pq = [](auto const &src, auto &sy) { return parse_t2s(src, sy); };
  auto const num = [](auto v) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(
        make_scalar_constant(v));
  };
  auto const wrap = [](scalar_h const &s) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(s);
  };
  auto const t = trace(C);
  auto const d = det(C);
  std::vector<t2s_h> const scalar_bases{
      wrap(x),      wrap(x + y), wrap(x * y), wrap(-x),
      wrap(sin(x)), num(2),      num(-2),     num(scalar_number{1, 3}),
      num(1.0),     num(2.5)};
  std::vector<t2s_h> const exponents{d,     -t,    t + d,  2 * d,
                                     x * t, t / 2, log(d), t / d};
  std::vector<t2s_h> powers;
  for (auto const &b : scalar_bases)
    for (auto const &q : exponents)
      powers.push_back(pow(b, q));
  // t2s^scalar and t2s^t2s
  for (auto const &b : {t, d, t + d, x * t}) {
    for (auto const &k : {x, x + y, make_scalar_constant(scalar_number{-1, 3}),
                          make_scalar_constant(-2)})
      powers.push_back(pow(b, k));
    for (auto const &q : {d, -t, x * d})
      powers.push_back(pow(b, q));
  }
  // nested
  for (auto const &p : {pow(wrap(x), d), pow(t, d), pow(t, x)}) {
    powers.push_back(pow(wrap(y), p));
    powers.push_back(pow(p, t));
    powers.push_back(pow(p, x));
    powers.push_back(pow(p, make_scalar_constant(-1)));
    powers.push_back(pow(p, p));
  }
  for (auto const &p : powers) {
    for (auto const &e : {p, -p, 2 * p, y * p, p * t, p / y, t / p, p + t,
                          p * pow(wrap(y), t), log(p)})
      expect_reads_back(e, syms, pq);
  }

  EXPECT_EQ(printed(pow(wrap(x), d)), "pow(x,det(C))");
  EXPECT_TRUE(*parse_t2s("pow(x, det(C))", syms) == *pow(wrap(x), d));
  EXPECT_TRUE(*parse_t2s("pow(2.0, tr(C))", syms) == *pow(num(2.0), t));
}

// A divisor pow(b,k) that folds on reading, as hypot1(b)^2 to 1+b^2, is not
// printed as a quotient.
TEST(ParserRoundTrip, ReciprocalPowerOfEveryScalarFunction) {
  using namespace numsim::tenscas;
  symbol_table syms;
  auto x = parse_scalar("x", syms);
  auto y = parse_scalar("y", syms);
  auto n = parse_scalar("n", syms);
  scalar_evaluator<double> ev;
  auto const value = [&](auto const &e) {
    ev.set(x, 0.3);
    ev.set(y, 1.7);
    ev.set(n, 2.0);
    return ev.apply(e);
  };
  std::vector<expression_holder<scalar_expression>> const functions{
      -x,       exp(x),   log(x),    sqrt(x), sin(x),  cos(x),  tan(x),
      asin(x),  acos(x),  atan(x),   sinh(x), cosh(x), tanh(x), asinh(x),
      acosh(y), atanh(x), hypot1(x), abs(x),  sign(x), lt(x, y)};
  std::vector<expression_holder<scalar_expression>> exponents;
  for (int k : {-1, -2, -3, -4})
    exponents.push_back(make_scalar_constant(k));
  exponents.push_back(make_scalar_constant(scalar_number{-1, 2}));
  exponents.push_back(-(2 * n));
  for (auto const &f : functions) {
    for (auto const &k : exponents) {
      auto const p = pow(f, k);
      for (auto const &e : {p, 2 * p, y * p, p * pow(y, -2)}) {
        auto const text = to_string(e);
        auto const back = parse_scalar(text, syms);
        EXPECT_EQ(back, e) << text << " read as " << to_string(back);
        auto const v = value(e);
        if (std::isfinite(v)) {
          EXPECT_DOUBLE_EQ(value(back), v) << text;
        }
      }
    }
  }
}

TEST(ParserRoundTrip, FoldingDivisorStaysAPower) {
  using namespace numsim::tenscas;
  symbol_table syms;
  auto x = parse_scalar("x", syms);
  auto y = parse_scalar("y", syms);
  EXPECT_EQ(to_string(y * pow(hypot1(x), -2)), "y*pow(hypot1(x),-2)");
  EXPECT_EQ(to_string(y * pow(hypot1(x), -3)), "y/pow(hypot1(x),3)");
  auto A = parse_tensor("A{rank=2, dim=3}", syms);
  for (auto const &p : {pow(hypot1(x), -2), pow(hypot1(x), -4), pow(abs(x), -3),
                        pow(sign(x), -3)}) {
    auto t = p * A;
    EXPECT_EQ(parse_tensor(to_string(t), syms), t) << to_string(t);
    auto const s = p * trace(A);
    EXPECT_EQ(parse_t2s(to_string(s), syms), s) << to_string(s);
    auto const g = pow(hypot1(trace(A)), -2) * p;
    EXPECT_EQ(parse_t2s(to_string(g), syms), g) << to_string(g);
  }
  auto tr = trace(A);
  for (int k : {-2, -3, -4}) {
    for (auto const &f : {hypot1(tr), cosh(tr), exp(tr), sqrt(tr)}) {
      auto const e = det(A) * pow(f, k);
      EXPECT_EQ(parse_t2s(to_string(e), syms), e) << to_string(e);
    }
  }
}

} // namespace numsim::tenscas::parser_test

// #355 — deeply nested input must raise parse_error, not overflow the
// C++ stack (SIGSEGV pre-fix at ~10-20k frames, including the unclosed-
// paren error path).
TEST(ParserDepthGuard, DeepNestingRaisesParseError) {
  numsim::tenscas::parser::symbol_table syms;
  std::string deep(20000, '(');
  deep += "1";
  deep += std::string(20000, ')');
  EXPECT_THROW((void)numsim::tenscas::parser::parse(deep, syms),
               numsim::tenscas::parser::parse_error);

  std::string unclosed(20000, '(');
  unclosed += "1";
  EXPECT_THROW((void)numsim::tenscas::parser::parse(unclosed, syms),
               numsim::tenscas::parser::parse_error);

  std::string minuses(20000, '-');
  minuses += "1";
  EXPECT_THROW((void)numsim::tenscas::parser::parse(minuses, syms),
               numsim::tenscas::parser::parse_error);

  // review on #355: caret chains and PEGTL-space-separated minus runs
  // are recursion drivers too
  std::string carets = "1";
  for (int i = 0; i < 20000; ++i)
    carets += "^1";
  EXPECT_THROW((void)numsim::tenscas::parser::parse(carets, syms),
               numsim::tenscas::parser::parse_error);
  std::string vminus;
  for (int i = 0; i < 20000; ++i)
    vminus += "-\v";
  vminus += "1";
  EXPECT_THROW((void)numsim::tenscas::parser::parse(vminus, syms),
               numsim::tenscas::parser::parse_error);

  // moderate nesting still parses
  std::string ok(200, '(');
  ok += "1";
  ok += std::string(200, ')');
  EXPECT_NO_THROW((void)numsim::tenscas::parser::parse(ok, syms));
  std::string ok2 = "1";
  for (int i = 0; i < 100; ++i)
    ok2 += "^1";
  EXPECT_NO_THROW((void)numsim::tenscas::parser::parse(ok2, syms));
  // independent shallow carets are not one recursion chain (round-2 review)
  std::string ok3 = "x0^2";
  for (int i = 1; i < 600; ++i)
    ok3 += "*x" + std::to_string(i) + "^2";
  EXPECT_NO_THROW((void)numsim::tenscas::parser::parse(ok3, syms));

  // round-2 bypasses: bracketed exponents continue the ^-chain, and
  // compound payloads must sum along the path
  std::string bracket_carets = "1";
  for (int i = 0; i < 14000; ++i)
    bracket_carets += "^(1)";
  EXPECT_THROW((void)numsim::tenscas::parser::parse(bracket_carets, syms),
               numsim::tenscas::parser::parse_error);
  std::string compound;
  for (int i = 0; i < 200; ++i)
    compound += std::string(300, '-') + "(";
  compound += "1";
  compound += std::string(200, ')');
  EXPECT_THROW((void)numsim::tenscas::parser::parse(compound, syms),
               numsim::tenscas::parser::parse_error);
  // shallow bracketed exponents stay legal
  std::string ok4 = "1";
  for (int i = 0; i < 100; ++i)
    ok4 += "^(1)";
  EXPECT_NO_THROW((void)numsim::tenscas::parser::parse(ok4, syms));
}

#endif // NUMSIM_TENSCAS_PARSER_ENABLED

#endif // PARSERTEST_H
