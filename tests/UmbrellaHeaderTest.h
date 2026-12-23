#ifndef UMBRELLAHEADERTEST_H
#define UMBRELLAHEADERTEST_H

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <vector>

#ifdef NUMSIM_CAS_INCLUDE_DIR

namespace umbrella_detail {

namespace fs = std::filesystem;

// Headers deliberately not exported from numsim_cas.h. Anything else that
// stops being reachable is a regression: a consumer following the documented
// include pattern would have to discover an internal path to use it.
inline std::set<std::string> excluded_headers() {
  return {
      // Optional component: only built with NUMSIM_CAS_BUILD_PARSER, and
      // consumers include <numsim_cas/parser/parser.h> explicitly.
      "parser/parse_error.h",
      "parser/parser.h",
      "parser/symbol_table.h",
      // Implementation of to_latex(), which the *_latex_io.h facades declare.
      "latex_printer_base.h",
      "scalar/visitors/scalar_latex_printer.h",
      "tensor/visitors/tensor_latex_printer.h",
      "tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h",
      // Internal visitors with no user-facing entry point.
      "scalar/visitors/scalar_assumption_propagator.h",
      "scalar/visitors/scalar_comparison_print_helper.h",
      // Wired to nothing; kept until it is either used or removed.
      "tensor/simplifier/tensor_projector_simplifier.h",
      // Shared internal product normalization used by implementation files.
      "core/simplifier/simplifier_product.h",
      // Shared split of wrapped numbers, used by the t2s sum and product forms.
      "core/simplifier/wrapped_number.h",
      // Product rule shared by the differentiation implementation files.
      "core/product_rule.h",
      // Rule for d(0^h) shared by the differentiation implementation files.
      "core/zero_base_power_rule.h",
  };
}

inline fs::path include_root() { return fs::path{NUMSIM_CAS_INCLUDE_DIR}; }

// Relative paths of every header shipped under include/numsim_cas/.
inline std::set<std::string> all_headers() {
  std::set<std::string> headers;
  const auto root = include_root() / "numsim_cas";
  for (auto const &entry : fs::recursive_directory_iterator(root)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".h")
      continue;
    headers.insert(fs::relative(entry.path(), root).generic_string());
  }
  return headers;
}

// Target of an `#include` directive on this line, relative to
// include/numsim_cas/. Only lines that begin with `#` count, so a
// commented-out include cannot make a header look reachable.
inline std::optional<std::string> include_target(std::string const &line,
                                                 fs::path const &dir) {
  const auto hash = line.find_first_not_of(" \t");
  if (hash == std::string::npos || line[hash] != '#')
    return std::nullopt;
  const auto kw = line.find_first_not_of(" \t", hash + 1);
  if (kw == std::string::npos || line.compare(kw, 7, "include") != 0)
    return std::nullopt;
  const auto open = line.find_first_not_of(" \t", kw + 7);
  if (open == std::string::npos)
    return std::nullopt;
  const std::string angle = "<numsim_cas/";
  if (line.compare(open, angle.size(), angle) == 0) {
    const auto first = open + angle.size();
    const auto last = line.find('>', first);
    if (last == std::string::npos)
      return std::nullopt;
    return line.substr(first, last - first);
  }
  if (line[open] == '"') {
    const auto last = line.find('"', open + 1);
    if (last == std::string::npos)
      return std::nullopt;
    const auto target = line.substr(open + 1, last - open - 1);
    return (dir / target).lexically_normal().generic_string();
  }
  return std::nullopt;
}

// Headers included by one header, as paths relative to include/numsim_cas/.
// Both spellings occur: <numsim_cas/x.h> and "x.h" relative to the includer.
inline std::vector<std::string>
direct_includes(fs::path const &header, std::string const &relative_to) {
  std::vector<std::string> targets;
  std::ifstream in(header);
  std::string line;
  const auto dir = fs::path{relative_to}.parent_path();
  bool in_block_comment = false;
  while (std::getline(in, line)) {
    if (in_block_comment) {
      if (line.find("*/") != std::string::npos)
        in_block_comment = false;
      continue;
    }
    if (const auto c = line.find_first_not_of(" \t");
        c != std::string::npos && line.compare(c, 2, "/*") == 0 &&
        line.find("*/", c + 2) == std::string::npos) {
      in_block_comment = true;
      continue;
    }
    if (auto target = include_target(line, dir))
      targets.push_back(*target);
  }
  return targets;
}

// Headers reachable from numsim_cas.h by following includes.
inline std::set<std::string> reachable_headers() {
  const auto root = include_root() / "numsim_cas";
  std::set<std::string> seen;
  std::vector<std::string> pending{"numsim_cas.h"};
  while (!pending.empty()) {
    const auto current = pending.back();
    pending.pop_back();
    if (!seen.insert(current).second)
      continue;
    const auto path = root / current;
    if (!fs::exists(path))
      continue;
    for (auto const &target : direct_includes(path, current))
      pending.push_back(target);
  }
  return seen;
}

} // namespace umbrella_detail

// Every shipped header is reachable from the umbrella, or listed as excluded.
TEST(UmbrellaHeader, ExportsEveryPublicHeader) {
  const auto reachable = umbrella_detail::reachable_headers();
  const auto excluded = umbrella_detail::excluded_headers();
  std::vector<std::string> unreachable;
  for (auto const &header : umbrella_detail::all_headers()) {
    if (!reachable.count(header) && !excluded.count(header))
      unreachable.push_back(header);
  }
  EXPECT_TRUE(unreachable.empty())
      << "not reachable from numsim_cas.h:\n  " << [&] {
           std::string joined;
           for (auto const &header : unreachable)
             joined += header + "\n  ";
           return joined;
         }();
}

// The exclusion list names real headers, so a renamed or deleted header
// cannot leave a stale entry masking a genuine gap.
TEST(UmbrellaHeader, ExclusionsExist) {
  const auto headers = umbrella_detail::all_headers();
  for (auto const &excluded : umbrella_detail::excluded_headers())
    EXPECT_TRUE(headers.count(excluded)) << "stale exclusion: " << excluded;
}

// A commented-out include is not a dependency.
TEST(UmbrellaHeader, WalkerIgnoresCommentedIncludes) {
  using umbrella_detail::include_target;
  const std::filesystem::path dir{"tensor"};
  EXPECT_EQ(include_target("#include <numsim_cas/a/b.h>", dir), "a/b.h");
  EXPECT_EQ(include_target("  #  include \"c.h\"", dir), "tensor/c.h");
  EXPECT_FALSE(include_target("// #include <numsim_cas/a/b.h>", dir));
  EXPECT_FALSE(include_target("  //#include \"c.h\"", dir));
  EXPECT_FALSE(include_target(" * #include <numsim_cas/a/b.h>", dir));
  EXPECT_FALSE(include_target("int x; // #include <numsim_cas/a/b.h>", dir));
  EXPECT_FALSE(include_target("#include <vector>", dir));
}

#endif // NUMSIM_CAS_INCLUDE_DIR

#endif // UMBRELLAHEADERTEST_H
