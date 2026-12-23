// Writes docs/public_api.json and docs/public-api.md from the library's own
// lists: the node lists, the fact closures and name tables, the parser's
// function registry and the hand-kept rows. Usage:
//   public_api_dump --write <json> <md>   regenerate both files
//   public_api_dump --check <json> <md>   fail if either file is stale

#include "../../src/numsim_cas/parser/function_registry.h"
#include "hand_kept_api.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas::public_api {
namespace {

using names = std::vector<std::string>;

struct scalar_fact_row {
  std::string name;
  bool assertable;
  names implies;
};
struct tensor_fact_row {
  std::string name, store;
  bool assertable;
};
struct function_row {
  std::string name;
  names args;
  auto operator<=>(function_row const &) const = default;
};
struct hand_kept_row {
  std::string kind, name, domain;
};
struct error_row {
  std::string name, base;
};

struct manifest {
  std::vector<std::pair<std::string, names>> nodes;
  std::vector<scalar_fact_row> scalar_facts;
  std::vector<names> scalar_exclusive;
  std::vector<tensor_fact_row> tensor_facts;
  std::vector<function_row> functions;
  std::vector<hand_kept_row> hand_kept;
  std::vector<error_row> errors;
};

#define NUMSIM_CAS_API_NAME(T) #T,
names scalar_nodes() {
  return {
      NUMSIM_CAS_SCALAR_NODE_LIST(NUMSIM_CAS_API_NAME, NUMSIM_CAS_API_NAME)};
}
names tensor_nodes() {
  return {
      NUMSIM_CAS_TENSOR_NODE_LIST(NUMSIM_CAS_API_NAME, NUMSIM_CAS_API_NAME)};
}
names tensor_to_scalar_nodes() {
  return {NUMSIM_CAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_CAS_API_NAME,
                                                NUMSIM_CAS_API_NAME)};
}
#undef NUMSIM_CAS_API_NAME

names fact_names(numeric_assumption_manager const &facts) {
  names result;
  for (auto const &f : facts.data())
    result.emplace_back(detail::numeric_assumption_name(f));
  return result;
}

std::vector<scalar_fact_row> scalar_facts() {
  std::vector<scalar_fact_row> rows;
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (
        [&] {
          using tag = std::variant_alternative_t<I, numeric_assumption>;
          numeric_assumption const fact{tag{}};
          auto implied = fact_names(detail::closure_of(fact));
          std::erase(implied,
                     std::string(detail::numeric_assumption_name(fact)));
          rows.push_back({std::string(detail::numeric_assumption_name(fact)),
                          detail::assertable_scalar_fact<tag>,
                          std::move(implied)});
        }(),
        ...);
  }(std::make_index_sequence<std::variant_size_v<numeric_assumption>>{});
  return rows;
}

std::vector<names> scalar_exclusive() {
  std::vector<names> rows;
  for (auto const &row : detail::exclusive_facts()) {
    names r;
    for (auto const &f : row)
      r.emplace_back(detail::numeric_assumption_name(f));
    rows.push_back(std::move(r));
  }
  return rows;
}

// One tensor fact store: a variant whose alternatives are the tags.
template <typename Variant, std::size_t N>
void add_tensor_facts(std::vector<tensor_fact_row> &rows,
                      std::string_view store,
                      std::string_view const (&tag_names)[N]) {
  static_assert(N == std::variant_size_v<Variant>);
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((rows.push_back(
         {std::string(tag_names[I]), std::string(store),
          assumption_fact_for<tensor_expression,
                              std::variant_alternative_t<I, Variant>>})),
     ...);
  }(std::make_index_sequence<N>{});
}

std::vector<tensor_fact_row> tensor_facts() {
  std::vector<tensor_fact_row> rows;
  add_tensor_facts<tensor_algebra_assumption>(
      rows, "algebra", detail::tensor_algebra_assumption_names);
  add_tensor_facts<decltype(tensor_space::perm)>(
      rows, "space.perm", detail::tensor_space_perm_names);
  add_tensor_facts<decltype(tensor_space::trace)>(
      rows, "space.trace", detail::tensor_space_trace_names);
  return rows;
}

std::string kind_name(parser::registry::arg_kind kind) {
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
std::vector<function_row> parser_functions() {
  std::vector<function_row> rows;
  for (auto const &[name, entry] : parser::registry::function_registry()) {
    names args;
    for (auto kind : entry.arg_kinds)
      args.push_back(kind_name(kind));
    rows.push_back({name, std::move(args)});
  }
  std::ranges::sort(rows);
  return rows;
}

std::vector<hand_kept_row> hand_kept() {
#define NUMSIM_CAS_API_ROW(KIND, NAME, DOMAIN, USE) {#KIND, #NAME, #DOMAIN},
  return {NUMSIM_CAS_HAND_KEPT_API(NUMSIM_CAS_API_ROW)
              NUMSIM_CAS_HAND_KEPT_PARSER_API(NUMSIM_CAS_API_ROW)};
#undef NUMSIM_CAS_API_ROW
}

std::vector<error_row> errors() {
#define NUMSIM_CAS_ERROR_ROW(NAME, BASE) {#NAME, #BASE},
  return {NUMSIM_CAS_ERRORS(NUMSIM_CAS_ERROR_ROW)
              NUMSIM_CAS_PARSER_ERRORS(NUMSIM_CAS_ERROR_ROW)};
#undef NUMSIM_CAS_ERROR_ROW
}

manifest collect() {
  return {{{"scalar", scalar_nodes()},
           {"tensor", tensor_nodes()},
           {"tensor_to_scalar", tensor_to_scalar_nodes()}},
          scalar_facts(),
          scalar_exclusive(),
          tensor_facts(),
          parser_functions(),
          hand_kept(),
          errors()};
}

// ── JSON ───────────────────────────────────────────────────────────────
std::string json_string(std::string_view s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string list(names const &items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i)
    out += (i ? ", " : "") + json_string(items[i]);
  return out + "]";
}

// Writes `rows` as a JSON array, one row per line.
template <typename Rows, typename Row>
void array(std::ostream &os, std::string_view key, Rows const &rows, Row row,
           bool last = false) {
  os << "  " << json_string(key) << ": [\n";
  for (std::size_t i = 0; i < rows.size(); ++i)
    os << "    " << row(rows[i]) << (i + 1 < rows.size() ? ",\n" : "\n");
  os << "  ]" << (last ? "\n" : ",\n");
}

std::string to_json(manifest const &m) {
  std::ostringstream os;
  os << "{\n  \"schema\": 1,\n";
  os << "  \"nodes\": {\n";
  for (std::size_t i = 0; i < m.nodes.size(); ++i)
    os << "    " << json_string(m.nodes[i].first) << ": "
       << list(m.nodes[i].second) << (i + 1 < m.nodes.size() ? ",\n" : "\n");
  os << "  },\n";
  auto const flag = [](bool b) { return b ? "true" : "false"; };
  array(os, "scalar_facts", m.scalar_facts, [&](auto const &r) {
    return "{\"name\": " + json_string(r.name) +
           ", \"assertable\": " + flag(r.assertable) +
           ", \"implies\": " + list(r.implies) + "}";
  });
  array(os, "scalar_exclusive", m.scalar_exclusive,
        [](auto const &r) { return list(r); });
  array(os, "tensor_facts", m.tensor_facts, [&](auto const &r) {
    return "{\"name\": " + json_string(r.name) +
           ", \"store\": " + json_string(r.store) +
           ", \"assertable\": " + flag(r.assertable) + "}";
  });
  array(os, "parser_functions", m.functions, [](auto const &r) {
    return "{\"name\": " + json_string(r.name) + ", \"args\": " + list(r.args) +
           "}";
  });
  array(os, "hand_kept", m.hand_kept, [](auto const &r) {
    return "{\"kind\": " + json_string(r.kind) +
           ", \"name\": " + json_string(r.name) +
           ", \"domain\": " + json_string(r.domain) + "}";
  });
  array(
      os, "errors", m.errors,
      [](auto const &r) {
        return "{\"name\": " + json_string(r.name) +
               ", \"base\": " + json_string(r.base) + "}";
      },
      true);
  os << "}\n";
  return os.str();
}

// ── Markdown ───────────────────────────────────────────────────────────
std::string joined(names const &items) {
  if (items.empty())
    return "–";
  std::string out;
  for (std::size_t i = 0; i < items.size(); ++i)
    out += (i ? ", " : "") + ("`" + items[i] + "`");
  return out;
}

std::string to_markdown(manifest const &m) {
  std::ostringstream os;
  os << "# Public API\n\n"
        "<!-- Generated by tests/public_api/public_api_dump.cpp; do not edit. "
        "Regenerate with `cmake --build <build> --target "
        "update_public_api`. -->\n\n"
        "The public API of NumSim-CAS, as listed in `public_api.json`. "
        "Bindings check their coverage against that file. The node lists, "
        "the facts and the parser functions come from the library's own "
        "lists; the hand-kept rows are entry points those lists do not "
        "reach, and the `PublicApi` test uses each of them.\n\n";
  os << "## Nodes\n\n| Domain | Nodes |\n|---|---|\n";
  for (auto const &[domain, nodes] : m.nodes)
    os << "| `" << domain << "` | " << joined(nodes) << " |\n";
  os << "\n## Scalar facts\n\n"
        "Assertable facts are accepted by `assumption()` and the deprecated "
        "`assume()`; asserting one also asserts what it implies.\n\n"
        "| Fact | Assertable | Implies |\n|---|---|---|\n";
  for (auto const &r : m.scalar_facts)
    os << "| `" << r.name << "` | " << (r.assertable ? "yes" : "no") << " | "
       << joined(r.implies) << " |\n";
  os << "\nNo value has all facts of one row; an assertion that completes a "
        "row is rejected.\n\n| Exclusive facts |\n|---|\n";
  for (auto const &r : m.scalar_exclusive)
    os << "| " << joined(r) << " |\n";
  os << "\n## Tensor facts\n\n| Fact | Store | Assertable |\n|---|---|---|\n";
  for (auto const &r : m.tensor_facts)
    os << "| `" << r.name << "` | " << r.store << " | "
       << (r.assertable ? "yes" : "no") << " |\n";
  os << "\n## Parser functions\n\nOne row per overload, by argument kinds."
        "\n\n| Function | Arguments |\n|---|---|\n";
  for (auto const &r : m.functions)
    os << "| `" << r.name << "` | " << joined(r.args) << " |\n";
  os << "\n## Hand-kept entries\n\n| Kind | Name | Domain |\n|---|---|---|\n";
  for (auto const &r : m.hand_kept)
    os << "| " << r.kind << " | `" << r.name << "` | " << r.domain << " |\n";
  os << "\n## Errors\n\n| Error | Base |\n|---|---|\n";
  for (auto const &r : m.errors)
    os << "| `" << r.name << "` | `" << r.base << "` |\n";
  return os.str();
}

std::string read(std::string const &path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

bool write(std::string const &path, std::string const &text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
  return static_cast<bool>(out);
}
} // namespace
} // namespace numsim::cas::public_api

int main(int argc, char **argv) {
  using namespace numsim::cas::public_api;
  if (argc != 4 || (std::string_view{argv[1]} != "--write" &&
                    std::string_view{argv[1]} != "--check")) {
    std::fprintf(stderr, "usage: %s --write|--check <json> <md>\n", argv[0]);
    return 2;
  }
  auto const m = collect();
  std::pair<std::string, std::string> const files[] = {
      {argv[2], to_json(m)}, {argv[3], to_markdown(m)}};
  bool const check = std::string_view{argv[1]} == "--check";
  int stale = 0;
  for (auto const &[path, text] : files) {
    if (!check) {
      if (!write(path, text))
        return 1;
    } else if (read(path) != text) {
      std::fprintf(stderr,
                   "%s is stale; regenerate it with the update_public_api "
                   "target\n",
                   path.c_str());
      ++stale;
    }
  }
  return stale == 0 ? 0 : 1;
}
