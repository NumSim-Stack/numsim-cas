// Writes docs/public_api.json and docs/public-api.md from the library's own
// lists: the node lists, the fact closures and tag names, the parser's
// function registry, the error lists and the hand-kept rows. Usage:
//   public_api_dump --write <json> <md>   regenerate both files
//   public_api_dump --check <json> <md>   fail if either file is stale

#include "../../src/numsim_tenscas/parser/function_registry.h"
#include "hand_kept_api.h"
#include <numsim_tenscas/parser/parse_error.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::tenscas::public_api {
namespace {

using names = std::vector<std::string>;

// A table cell: text, a flag or a list of names.
struct cell {
  std::variant<std::string, bool, names> value;
  cell(char const *text) : value(std::string(text)) {}
  cell(std::string_view text) : value(std::string(text)) {}
  cell(bool flag) : value(flag) {}
  cell(names list) : value(std::move(list)) {}
};
using rows = std::vector<std::vector<cell>>;
// One manifest section: a JSON array of row objects and a markdown table.
struct section {
  std::string key, intro;
  std::vector<std::string> columns;
  rows body;
};

#define NUMSIM_TENSCAS_API_NAME(T) #T,
rows nodes() {
  return {{"scalar", names{NUMSIM_TENSCAS_SCALAR_NODE_LIST(
                         NUMSIM_TENSCAS_API_NAME, NUMSIM_TENSCAS_API_NAME)}},
          {"tensor", names{NUMSIM_TENSCAS_TENSOR_NODE_LIST(
                         NUMSIM_TENSCAS_API_NAME, NUMSIM_TENSCAS_API_NAME)}},
          {"tensor_to_scalar",
           names{NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODE_LIST(
               NUMSIM_TENSCAS_API_NAME, NUMSIM_TENSCAS_API_NAME)}}};
}
#undef NUMSIM_TENSCAS_API_NAME

names fact_names(auto const &facts) {
  names result;
  for (auto const &f : facts)
    result.emplace_back(detail::numeric_assumption_name(f));
  return result;
}

rows scalar_facts() {
  rows r;
  for_each_tag<numeric_assumption>([&]<typename Tag>(Tag tag) {
    auto const name = detail::numeric_assumption_name(tag);
    auto implied = fact_names(detail::closure_of(tag).data());
    std::erase(implied, std::string(name));
    r.push_back(
        {name, detail::assertable_scalar_fact<Tag>, std::move(implied)});
  });
  return r;
}

rows scalar_exclusive() {
  rows r;
  for (auto const &facts : detail::exclusive_facts())
    r.push_back({fact_names(facts)});
  return r;
}

constexpr char const *stores[] = {"algebra", "space.perm", "space.trace"};

rows tensor_facts() {
  rows r;
  auto const add = [&](char const *store) {
    return [&r, store]<typename Tag>(Tag) {
      r.push_back({detail::tag_name<Tag>::value, store,
                   assumption_fact_for<tensor_expression, Tag>});
    };
  };
  for_each_tag<tensor_algebra_assumption>(add(stores[0]));
  for_each_tag<decltype(tensor_space::perm)>(add(stores[1]));
  for_each_tag<decltype(tensor_space::trace)>(add(stores[2]));
  return r;
}

char const *kind_name(parser::registry::arg_kind kind) {
  using parser::registry::arg_kind;
  switch (kind) {
  case arg_kind::scalar:
    return "scalar";
  case arg_kind::tensor:
    return "tensor";
  case arg_kind::tensor_to_scalar:
    return "tensor_to_scalar";
  case arg_kind::index_list:
    return "index_list";
  }
  return "unknown";
}

// The registry is a hash map; sort so the manifest is the same everywhere.
rows parser_functions() {
  std::vector<std::pair<std::string, names>> overloads;
  for (auto const &[name, entry] : parser::registry::function_registry()) {
    names args;
    for (auto kind : entry.arg_kinds)
      args.emplace_back(kind_name(kind));
    overloads.emplace_back(name, std::move(args));
  }
  std::ranges::sort(overloads);
  rows r;
  for (auto &[name, args] : overloads)
    r.push_back({std::string_view{name}, std::move(args)});
  return r;
}

#define NUMSIM_TENSCAS_API_ROW(KIND, NAME, DOMAIN, USE) {#KIND, #NAME, #DOMAIN},
#define NUMSIM_TENSCAS_API_ERROR(NAME, BASE) {#NAME, #BASE},
std::vector<section> manifest() {
  return {
      {"nodes", "", {"domain", "nodes"}, nodes()},
      {"scalar_facts",
       "Assertable facts are accepted by `assumption()`; asserting one "
       "also asserts what it implies.",
       {"name", "assertable", "implies"},
       scalar_facts()},
      {"scalar_exclusive",
       "No value has all facts of one row; an assertion that completes a row "
       "is rejected.",
       {"facts"},
       scalar_exclusive()},
      {"tensor_facts", "", {"name", "store", "assertable"}, tensor_facts()},
      {"parser_functions",
       "One row per overload, by argument kinds.",
       {"name", "args"},
       parser_functions()},
      {"hand_kept",
       "Entry points the lists above do not reach; the `PublicApi` tests use "
       "each of them.",
       {"kind", "name", "domain"},
       {NUMSIM_TENSCAS_HAND_KEPT_API(NUMSIM_TENSCAS_API_ROW,
                                     NUMSIM_TENSCAS_API_ROW)
            NUMSIM_TENSCAS_HAND_KEPT_PARSER_API(NUMSIM_TENSCAS_API_ROW,
                                                NUMSIM_TENSCAS_API_ROW)}},
      {"errors",
       "",
       {"name", "base"},
       {NUMSIM_TENSCAS_ERROR_LIST(NUMSIM_TENSCAS_API_ERROR)
            NUMSIM_TENSCAS_PARSER_ERROR_LIST(NUMSIM_TENSCAS_API_ERROR)}}};
}
#undef NUMSIM_TENSCAS_API_ROW
#undef NUMSIM_TENSCAS_API_ERROR

// The one place each format is decided: a cell in JSON and in markdown.
std::string quoted(std::string_view text, std::string_view mark) {
  return std::string(mark).append(text).append(mark);
}

std::string render(cell const &c, bool json) {
  auto const text = [&](std::string const &s) {
    std::string escaped;
    for (char ch : s)
      escaped.append(json && (ch == '"' || ch == '\\') ? "\\" : "")
          .push_back(ch);
    return quoted(escaped, json ? "\"" : "`");
  };
  if (auto const *flag = std::get_if<bool>(&c.value))
    return json ? (*flag ? "true" : "false") : (*flag ? "yes" : "no");
  if (auto const *s = std::get_if<std::string>(&c.value))
    return text(*s);
  std::string out;
  for (auto const &item : std::get<names>(c.value))
    out += (out.empty() ? "" : ", ") + text(item);
  return json ? "[" + out + "]" : out.empty() ? "–" : out;
}

std::string to_json(std::vector<section> const &sections) {
  std::string out = "{\n  \"schema\": 1";
  for (auto const &s : sections) {
    out += ",\n  " + quoted(s.key, "\"") + ": [";
    for (std::size_t r = 0; r < s.body.size(); ++r) {
      out += r ? ",\n    {" : "\n    {";
      for (std::size_t c = 0; c < s.columns.size(); ++c)
        out += (c ? ", " : "") + quoted(s.columns[c], "\"") + ": " +
               render(s.body[r][c], true);
      out += "}";
    }
    out += "\n  ]";
  }
  return out + "\n}\n";
}

std::string listing(auto const &values) {
  std::string out;
  for (std::string_view value : values)
    out += (out.empty() ? "" : ", ") + quoted(value, "`");
  return out;
}

std::string to_markdown(std::vector<section> const &sections) {
  std::string out =
      "# Public API\n\n"
      "<!-- Generated by tests/public_api/public_api_dump.cpp; do not edit. "
      "Regenerate with `cmake --build <build> --target update_public_api`. "
      "-->\n\n"
      "The public API of TensCAS, as listed in `public_api.json`, one "
      "section per key. Bindings check their coverage against that file.\n\n"
      "## JSON contract\n\n"
      "`schema` is the version of this layout. It goes up by one whenever a "
      "key, a row key or a cell type changes, so a reader can refuse a layout "
      "it does not know. Every other key is a section: an array of row "
      "objects whose keys are the section's columns below. A cell is a "
      "string, a boolean (`assertable`) or an array of strings (`nodes`, "
      "`implies`, `facts`, `args`). Rows are unique by `name`, except in "
      "`nodes` (by `domain`), `scalar_exclusive` (by `facts`), "
      "`parser_functions` (by `name` and `args`: one row per overload) and "
      "`hand_kept` (by `kind`, `name` and `domain`). `hand_kept.kind` is one "
      "of " +
      listing(call_kinds) + ", " + listing(use_kinds) +
      "; `hand_kept.domain` is one of " + listing(domains) +
      "; `tensor_facts.store` is one of " + listing(stores) + ".\n";
  for (auto const &s : sections) {
    out +=
        "\n## `" + s.key + "`\n\n" + (s.intro.empty() ? "" : s.intro + "\n\n");
    std::string rule;
    for (auto const &column : s.columns) {
      out += "| " + column + " ";
      rule += "|---";
    }
    out += "|\n" + rule + "|\n";
    for (auto const &row : s.body) {
      for (auto const &c : row)
        out += "| " + render(c, false) + " ";
      out += "|\n";
    }
  }
  return out;
}

std::string read(std::string const &path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
} // namespace
} // namespace numsim::tenscas::public_api

int main(int argc, char **argv) {
  using namespace numsim::tenscas::public_api;
  std::string_view const mode = argc == 4 ? argv[1] : "";
  if (mode != "--write" && mode != "--check") {
    std::fprintf(stderr, "usage: %s --write|--check <json> <md>\n", argv[0]);
    return 2;
  }
  auto const sections = manifest();
  for (auto const &s : sections)
    for (auto const &row : s.body)
      if (row.size() != s.columns.size()) {
        std::fprintf(stderr, "a %s row has %zu cells for %zu columns\n",
                     s.key.c_str(), row.size(), s.columns.size());
        return 2;
      }
  std::pair<std::string, std::string> const files[] = {
      {argv[2], to_json(sections)}, {argv[3], to_markdown(sections)}};
  int failed = 0;
  for (auto const &[path, text] : files) {
    if (mode == "--write") {
      std::ofstream out(path, std::ios::binary);
      failed += !(out << text);
    } else if (read(path) != text) {
      std::fprintf(stderr,
                   "%s is stale; regenerate it with the "
                   "update_public_api target\n",
                   path.c_str());
      ++failed;
    }
  }
  return failed == 0 ? 0 : 1;
}
