#include <numsim_tenscas/term_order.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <memory>
#include <optional>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_io.h>
#include <numsim_tenscas/scalar/visitors/scalar_printer.h>
#include <numsim_tenscas/tensor/isotropic_kind.h>
#include <numsim_tenscas/tensor/tensor_domain_traits.h>
#include <numsim_tenscas/tensor/tensor_io.h>
#include <numsim_tenscas/tensor/visitors/tensor_printer.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_io.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

namespace numsim::tenscas {
namespace {

using scalar_h = expression_holder<scalar_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;
using tensor_h = expression_holder<tensor_expression>;
// Operands are read through pointers to the holders inside the nodes: the
// nodes outlive a sort, and no reference count changes.
using operand = std::variant<scalar_h const *, t2s_h const *, tensor_h const *>;

template <typename T> int three_way(T const &a, T const &b) {
  return a < b ? -1 : (b < a ? 1 : 0);
}

// Exact before double for equal values (2 before 2.0).
int compare_numbers(scalar_number const &a, scalar_number const &b) {
  if (int const c = three_way(a, b))
    return c;
  return three_way(!is_exact(a), !is_exact(b));
}

// Byte-wise as unsigned char, whatever the signedness of char.
int compare_names(std::string_view a, std::string_view b) {
  auto const byte = [](char c) { return static_cast<unsigned char>(c); };
  auto const ua = a | std::views::transform(byte);
  auto const ub = b | std::views::transform(byte);
  if (std::ranges::lexicographical_compare(ua, ub))
    return -1;
  return std::ranges::lexicographical_compare(ub, ua) ? 1 : 0;
}

template <typename Base>
std::optional<scalar_number> numeric(expression_holder<Base> const &e) {
  return domain_traits<Base>::try_numeric(e);
}

// Per-domain facts the order needs beyond domain_traits.
template <typename Base> struct order_hooks {
  // Degree-0 atoms that are not numbers: constant tensors, scalar parts of
  // a tensor-to-scalar expression.
  static bool is_constant_atom(expression_holder<Base> const &) {
    return false;
  }
  // The term and its factor of another domain, for s*A and tr(B)*A.
  static std::optional<std::pair<expression_holder<Base> const *, operand>>
  split_scale(expression_holder<Base> const &) {
    return std::nullopt;
  }
};

template <> struct order_hooks<tensor_to_scalar_expression> {
  static bool is_constant_atom(t2s_h const &e) {
    return is_same<tensor_to_scalar_scalar_wrapper>(e);
  }
  static std::optional<std::pair<t2s_h const *, operand>>
  split_scale(t2s_h const &) {
    return std::nullopt;
  }
};

template <> struct order_hooks<tensor_expression> {
  static bool is_constant_atom(tensor_h const &e) {
    return is_same<tensor_zero>(e) || is_same<identity_tensor>(e) ||
           is_same<levi_civita_tensor>(e) || is_same<tensor_projector>(e);
  }
  static std::optional<std::pair<tensor_h const *, operand>>
  split_scale(tensor_h const &e) {
    if (auto const m = is_same_r<tensor_scalar_mul>(e))
      return std::pair<tensor_h const *, operand>{&m->get().expr_rhs(),
                                                  &m->get().expr_lhs()};
    if (auto const m = is_same_r<tensor_to_scalar_with_tensor_mul>(e))
      return std::pair<tensor_h const *, operand>{&m->get().expr_lhs(),
                                                  &m->get().expr_rhs()};
    return std::nullopt;
  }
};

// A vector whose first N elements live inline: keys are built per operand
// and per comparison, and most hold a few values.
template <typename T, std::size_t N> class small_vector {
public:
  void push_back(T v) {
    if (m_heap.empty() && m_size < N) {
      m_inline[m_size++] = std::move(v);
      return;
    }
    if (m_heap.empty())
      m_heap.assign(std::make_move_iterator(m_inline.begin()),
                    std::make_move_iterator(m_inline.begin() + m_size));
    m_heap.push_back(std::move(v));
    ++m_size;
  }
  [[nodiscard]] std::size_t size() const noexcept { return m_size; }
  [[nodiscard]] bool empty() const noexcept { return m_size == 0; }
  [[nodiscard]] T *begin() noexcept {
    return m_heap.empty() ? m_inline.data() : m_heap.data();
  }
  [[nodiscard]] T *end() noexcept { return begin() + m_size; }
  [[nodiscard]] T const *begin() const noexcept {
    return m_heap.empty() ? m_inline.data() : m_heap.data();
  }
  [[nodiscard]] T const *end() const noexcept { return begin() + m_size; }
  [[nodiscard]] T const &operator[](std::size_t i) const { return begin()[i]; }
  [[nodiscard]] T const &front() const { return *begin(); }

private:
  std::array<T, N> m_inline{};
  std::vector<T> m_heap;
  std::size_t m_size{0};
};

using payload_t = small_vector<std::size_t, 6>;

// How many nodes the degree was read of, for tests that bound the work.
thread_local std::size_t degree_visits{0};

// Degrees by node: a shared subexpression is read once, so a key costs time
// linear in the graph, not in the tree.
using degree_map = std::unordered_map<void const *, scalar_number>;

template <typename Base>
scalar_number degree_of_node(expression_holder<Base> const &e,
                             degree_map &degrees);

// A symbol, whose degree costs less to read than to keep.
template <typename Base> bool is_symbol(expression_holder<Base> const &e) {
  if constexpr (std::is_same_v<Base, scalar_expression>)
    return is_same<scalar>(e);
  else if constexpr (std::is_same_v<Base, tensor_expression>)
    return is_same<tensor>(e);
  else
    return false;
}

// Polynomial degree: numbers and constant atoms 0, any other atom 1, sums
// their largest, products the sum, numeric powers the base times the exponent.
template <typename Base>
scalar_number degree(expression_holder<Base> const &e, degree_map &degrees) {
  if (!e.is_valid() || is_symbol(e))
    return degree_of_node(e, degrees);
  void const *const node{&e.get()};
  if (auto const it = degrees.find(node); it != degrees.end())
    return it->second;
  auto d = degree_of_node(e, degrees);
  degrees.emplace(node, d);
  return d;
}

template <typename Base>
scalar_number degree_of_node(expression_holder<Base> const &e,
                             degree_map &degrees) {
  ++degree_visits;
  using traits = domain_traits<Base>;
  using hooks = order_hooks<Base>;
  if (!e.is_valid() || numeric(e) || hooks::is_constant_atom(e))
    return scalar_number{0};
  if (auto const neg = is_same_r<typename traits::negative_type>(e))
    return degree(neg->get().expr(), degrees);
  if (auto const scaled = hooks::split_scale(e))
    return degree(*scaled->first, degrees);
  if constexpr (!std::is_void_v<typename traits::mul_type>) {
    if (auto const mul = is_same_r<typename traits::mul_type>(e)) {
      // Summed in sorted order: a sum of doubles must not follow the hash.
      small_vector<scalar_number, 4> parts;
      for (auto const &f : mul->get().symbol_map() | std::views::values)
        parts.push_back(degree(f, degrees));
      std::ranges::sort(parts, [](auto const &a, auto const &b) {
        return compare_numbers(a, b) < 0;
      });
      scalar_number sum{0};
      for (auto const &d : parts)
        sum = sum + d;
      return sum;
    }
  }
  if (auto const add = is_same_r<typename traits::add_type>(e)) {
    scalar_number max{0};
    for (auto const &t : add->get().symbol_map() | std::views::values)
      max = std::max(max, degree(t, degrees));
    return max;
  }
  if (auto const pow = is_same_r<typename traits::pow_type>(e)) {
    if (auto const k = numeric(pow->get().expr_rhs()))
      return degree(pow->get().expr_lhs(), degrees) * *k;
  }
  return scalar_number{1};
}

int compare(payload_t const &a, payload_t const &b) {
  auto const n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i)
    if (int const c = three_way(a[i], b[i]))
      return c;
  return three_way(a.size(), b.size());
}

struct term_key;
class key_cache;
using key_list = std::vector<term_key const *>;

// What the order reads of one node: fixed id, name, number, index payload and
// operands. Operands of a commutative node are sorted, so the view does not
// depend on the stored (hash) order. Their keys are built only when the rest
// ties, and once per view.
struct node_view {
  type_id id{};
  std::string_view name;
  std::optional<scalar_number> value;
  payload_t payload;
  operand node{};
  bool drop_factors{false}; // a product's set-aside factors are not operands
  mutable std::optional<key_list> operands;
};

// A term as the order reads it: its number, or the degree and view of its
// core with sign and scale set aside. Computed once per node and cache.
struct term_key {
  std::size_t domain{}; // index of the domain in `operand`
  bool valid{true};
  std::optional<scalar_number> number;
  scalar_number degree{std::int64_t{0}};
  node_view view;
  small_vector<operand, 2> scale; // coefficient, s of s*A, constant factors
  mutable std::optional<key_list> scale_keys; // built on a tie
  bool negative{false};
  operand term{}; // the whole operand, for the last tie-break
  mutable std::optional<std::string> text; // its printed text, on a tie
};

// Factors of a product compare by their base first (x, pow(x,2) before y),
// then as a whole.
struct factor_key {
  term_key const *base;
  term_key const *whole; // null when the factor is its own base
};

// Keys and degrees by node address, shared by the calls that pass it. Each
// entry holds its node, so no other node takes the address meanwhile.
class key_cache {
public:
  template <typename Base> struct entry {
    expression_holder<Base> holder; // what the key points into
    term_key key;
  };
  template <typename Base>
  using map = std::unordered_map<void const *, entry<Base>>;

  template <typename Base> map<Base> &keys() {
    return std::get<map<Base>>(m_keys);
  }

  degree_map degrees;

private:
  std::tuple<map<scalar_expression>, map<tensor_to_scalar_expression>,
             map<tensor_expression>>
      m_keys;
};

template <typename Base>
term_key const &key_of(expression_holder<Base> const &e, key_cache &cache);
template <typename Base>
factor_key factor_key_of(expression_holder<Base> const &e, key_cache &cache);
int compare(term_key const &a, term_key const &b, key_cache &cache);
int compare(factor_key const &a, factor_key const &b, key_cache &cache);

term_key const *whole_of(factor_key const &f) {
  return f.whole ? f.whole : f.base;
}

// The order of `keys`, stable: equal keys keep their position.
template <typename Key>
std::vector<std::size_t> sorted_index(std::vector<Key> const &keys,
                                      key_cache &cache) {
  std::vector<std::size_t> index(keys.size());
  for (std::size_t i = 0; i < index.size(); ++i)
    index[i] = i;
  std::ranges::stable_sort(index, [&](std::size_t l, std::size_t r) {
    if constexpr (std::is_pointer_v<Key>)
      return compare(*keys[l], *keys[r], cache) < 0;
    else
      return compare(keys[l], keys[r], cache) < 0;
  });
  return index;
}

template <typename Holder>
void push(key_list &out, Holder const &h, key_cache &cache) {
  if (h.is_valid())
    out.push_back(&key_of(h, cache));
}

// Integral elements only: std::optional is a range in C++26, and space()
// returns one on every tensor node.
template <std::ranges::range Seq>
requires std::integral<std::ranges::range_value_t<Seq>>
void append(node_view &w, Seq const &seq) {
  w.payload.push_back(static_cast<std::size_t>(std::ranges::distance(seq)));
  for (auto const i : seq)
    w.payload.push_back(static_cast<std::size_t>(i));
}

// A projector's space, as its hash reads it.
void append(node_view &w, tensor_space const &sp) {
  walk_space(sp, [&w](std::size_t v) { w.payload.push_back(v); });
}

template <typename Node> void fill_header(node_view &w, Node const &v) {
  w.id = Node::get_id();
  if constexpr (requires { std::string_view{v.name()}; })
    w.name = v.name();
  if constexpr (requires { std::string_view{name(v.kind())}; })
    w.name = name(v.kind());
  if constexpr (requires { scalar_number{v.value()}; })
    w.value = v.value();
  if constexpr (requires { std::size_t{v.dim()}; })
    w.payload.push_back(v.dim());
  if constexpr (requires { std::size_t{v.rank()}; })
    w.payload.push_back(v.rank());
  if constexpr (requires { std::size_t{v.acts_on_rank()}; })
    w.payload.push_back(v.acts_on_rank());
  if constexpr (requires { append(w, v.space()); })
    append(w, v.space());
  if constexpr (requires { std::size_t{v.index()}; })
    w.payload.push_back(v.index());
  if constexpr (requires { append(w, v.indices()); })
    append(w, v.indices());
  if constexpr (requires { append(w, v.indices_lhs()); })
    append(w, v.indices_lhs());
  if constexpr (requires { append(w, v.indices_rhs()); })
    append(w, v.indices_rhs());
}

template <typename Node>
void fill_operands(key_list &out, Node const &v, bool drop_factors,
                   key_cache &cache) {
  if constexpr (requires {
                  v.symbol_map();
                  v.coeff();
                }) {
    using base_t = typename Node::expr_t;
    constexpr bool product =
        std::is_same_v<Node, typename domain_traits<base_t>::mul_type>;
    if (!drop_factors)
      push(out, v.coeff(), cache);
    // Children in this order.
    using key_t = std::conditional_t<product, factor_key, term_key const *>;
    std::vector<key_t> keys;
    keys.reserve(v.symbol_map().size());
    for (auto const &c : v.symbol_map() | std::views::values) {
      if (drop_factors && order_hooks<base_t>::is_constant_atom(c))
        continue;
      if constexpr (product)
        keys.push_back(factor_key_of(c, cache));
      else
        keys.push_back(&key_of(c, cache));
    }
    for (auto const i : sorted_index(keys, cache)) {
      if constexpr (product)
        out.push_back(whole_of(keys[i]));
      else
        out.push_back(keys[i]);
    }
  } else if constexpr (requires {
                         v.data();
                         v.coeff();
                       }) {
    if (!drop_factors)
      push(out, v.coeff(), cache);
    for (auto const &c : v.data())
      push(out, c, cache);
  } else if constexpr (requires { v.expr_cond(); }) {
    push(out, v.expr_cond(), cache);
    push(out, v.expr_then(), cache);
    push(out, v.expr_else(), cache);
  } else if constexpr (requires {
                         v.expr_lhs();
                         v.expr_rhs();
                       }) {
    push(out, v.expr_lhs(), cache);
    push(out, v.expr_rhs(), cache);
  } else if constexpr (requires { v.expr(); }) {
    push(out, v.expr(), cache);
  }
}

// Fills the header of `view`, or with `operands` set the operand keys only.
#define NUMSIM_TENSCAS_VIEW_NODE(T)                                            \
  void operator()(T const &v) override {                                       \
    if (operands)                                                              \
      fill_operands(*operands, v, drop_factors, *cache);                       \
    else                                                                       \
      fill_header(*view, v);                                                   \
  }

struct scalar_view_builder final : scalar_visitor_const_t {
  node_view *view{nullptr};
  key_list *operands{nullptr};
  key_cache *cache{nullptr};
  bool drop_factors{false};
  NUMSIM_TENSCAS_SCALAR_NODE_LIST(NUMSIM_TENSCAS_VIEW_NODE,
                                  NUMSIM_TENSCAS_VIEW_NODE)
};
struct t2s_view_builder final : tensor_to_scalar_visitor_const_t {
  node_view *view{nullptr};
  key_list *operands{nullptr};
  key_cache *cache{nullptr};
  bool drop_factors{false};
  NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODE_LIST(NUMSIM_TENSCAS_VIEW_NODE,
                                            NUMSIM_TENSCAS_VIEW_NODE)
};
struct tensor_view_builder final : tensor_visitor_const_t {
  node_view *view{nullptr};
  key_list *operands{nullptr};
  key_cache *cache{nullptr};
  bool drop_factors{false};
  NUMSIM_TENSCAS_TENSOR_NODE_LIST(NUMSIM_TENSCAS_VIEW_NODE,
                                  NUMSIM_TENSCAS_VIEW_NODE)
};
#undef NUMSIM_TENSCAS_VIEW_NODE

template <typename Base> struct view_builder_of;
template <> struct view_builder_of<scalar_expression> {
  using type = scalar_view_builder;
};
template <> struct view_builder_of<tensor_to_scalar_expression> {
  using type = t2s_view_builder;
};
template <> struct view_builder_of<tensor_expression> {
  using type = tensor_view_builder;
};

template <typename Base>
void visit_node(expression_holder<Base> const &e,
                typename view_builder_of<Base>::type &builder) {
  static_cast<typename domain_traits<Base>::visitable_t const &>(e.get())
      .accept(builder);
}

template <typename Base>
node_view view_of(expression_holder<Base> const &e, bool drop_factors) {
  node_view w;
  w.node = &e;
  w.drop_factors = drop_factors;
  typename view_builder_of<Base>::type builder;
  builder.view = &w;
  visit_node(e, builder);
  return w;
}

key_list const &operands_of(node_view const &w, key_cache &cache) {
  if (!w.operands) {
    w.operands.emplace();
    std::visit(
        [&](auto const *e) {
          typename view_builder_of<
              typename std::remove_cvref_t<decltype(*e)>::expr_type>::type
              builder;
          builder.operands = &*w.operands;
          builder.cache = &cache;
          builder.drop_factors = w.drop_factors;
          visit_node(*e, builder);
        },
        w.node);
  }
  return *w.operands;
}

template <typename Base>
void fill_key(term_key &k, expression_holder<Base> const &e, key_cache &cache) {
  using traits = domain_traits<Base>;
  k.term = &e;
  k.domain = k.term.index();
  if (!e.is_valid()) {
    k.valid = false;
    return;
  }
  k.number = numeric(e);
  if (k.number)
    return;
  auto const *core = &e;
  while (auto const neg = is_same_r<typename traits::negative_type>(*core)) {
    k.negative = !k.negative;
    core = &neg->get().expr();
  }
  if (auto const scaled = order_hooks<Base>::split_scale(*core)) {
    core = scaled->first;
    k.scale.push_back(scaled->second);
  }
  bool drop_factors = false;
  if constexpr (!std::is_void_v<typename traits::mul_type>) {
    // A product sets aside its coefficient and its constant factors (the
    // scalar parts of a tensor-to-scalar product), as s*A sets aside s.
    if (auto const mul = is_same_r<typename traits::mul_type>(*core)) {
      auto const &m = mul->get();
      small_vector<expression_holder<Base> const *, 4> kept, aside;
      for (auto const &f : m.symbol_map() | std::views::values)
        (order_hooks<Base>::is_constant_atom(f) ? aside : kept).push_back(&f);
      if (m.coeff().is_valid() || !aside.empty()) {
        if (m.coeff().is_valid())
          k.scale.push_back(&m.coeff());
        // Keys of the set-aside factors, built once for the sort and kept.
        key_list keys;
        for (auto const &op : k.scale)
          keys.push_back(std::visit(
              [&cache](auto const *x) { return &key_of(*x, cache); }, op));
        key_list aside_keys;
        for (auto const *f : aside)
          aside_keys.push_back(&key_of(*f, cache));
        for (auto const i : sorted_index(aside_keys, cache)) {
          k.scale.push_back(aside[i]);
          keys.push_back(aside_keys[i]);
        }
        k.scale_keys = std::move(keys);
        if (kept.size() == 1)
          core = kept.front();
        else
          drop_factors = true;
      }
    }
  }
  k.degree = degree(*core, cache.degrees);
  k.view = view_of(*core, drop_factors);
}

// The key of `e`, built on its first use. The reference stays valid.
template <typename Base>
term_key const &key_of(expression_holder<Base> const &e, key_cache &cache) {
  auto const [it, added] = cache.keys<Base>().try_emplace(
      e.is_valid() ? static_cast<void const *>(&e.get()) : nullptr);
  auto &[holder, key] = it->second;
  if (added) {
    holder = e;
    fill_key(key, holder, cache);
  }
  return key;
}

// The same node, or two equal ones. The hash only short-cuts the test.
bool equal_nodes(operand const &a, operand const &b) {
  return a.index() == b.index() &&
         std::visit(
             [&b](auto const *x) {
               auto const *y = std::get<std::decay_t<decltype(x)>>(b);
               if (!x || !y || !x->is_valid() || !y->is_valid())
                 return false;
               return &x->get() == &y->get() ||
                      (x->get().hash_value() == y->get().hash_value() &&
                       *x == *y);
             },
             a);
}

int compare(node_view const &a, node_view const &b, key_cache &cache) {
  if (int const c = three_way(a.id, b.id))
    return c;
  if (int const c = compare_names(a.name, b.name))
    return c;
  if (a.value.has_value() != b.value.has_value())
    return a.value ? 1 : -1;
  if (a.value)
    if (int const c = compare_numbers(*a.value, *b.value))
      return c;
  if (int const c = compare(a.payload, b.payload))
    return c;
  // Equal nodes tie on every rule: no need to read their operands.
  if (equal_nodes(a.node, b.node))
    return 0;
  auto const &oa = operands_of(a, cache);
  auto const &ob = operands_of(b, cache);
  auto const n = std::min(oa.size(), ob.size());
  for (std::size_t i = 0; i < n; ++i)
    if (int const c = compare(*oa[i], *ob[i], cache))
      return c;
  return three_way(oa.size(), ob.size());
}

std::string text_of(operand const &e) {
  std::ostringstream os;
  std::visit([&os](auto const *x) { print(os, *x, default_print_order()); }, e);
  return os.str();
}

// Last rule, for operands that tie on everything the view reads but are not
// equal (a node with a field the view does not know): their printed text.
std::string const &text_of(term_key const &k) {
  if (!k.text)
    k.text = text_of(k.term);
  return *k.text;
}

int compare_text(term_key const &a, term_key const &b) {
  if (equal_nodes(a.term, b.term))
    return 0;
  return compare_names(text_of(a), text_of(b));
}

key_list const &scale_keys_of(term_key const &k, key_cache &cache) {
  if (!k.scale_keys) {
    k.scale_keys.emplace();
    k.scale_keys->reserve(k.scale.size());
    for (auto const &op : k.scale)
      k.scale_keys->push_back(std::visit(
          [&cache](auto const *e) { return &key_of(*e, cache); }, op));
  }
  return *k.scale_keys;
}

// The same node: shared subtrees end the comparison early.
bool same_node(operand const &a, operand const &b) {
  return a.index() == b.index() &&
         std::visit(
             [&b](auto const *x) {
               auto const *y = std::get<std::decay_t<decltype(x)>>(b);
               return x && y && x->is_valid() && y->is_valid() &&
                      &x->get() == &y->get();
             },
             a);
}

int compare(term_key const &a, term_key const &b, key_cache &cache) {
  if (int const c = three_way(a.domain, b.domain))
    return c;
  if (same_node(a.term, b.term))
    return 0;
  if (a.valid != b.valid)
    return a.valid ? 1 : -1;
  if (!a.valid)
    return 0;
  if (a.number.has_value() != b.number.has_value())
    return a.number ? -1 : 1;
  if (a.number)
    return compare_numbers(*a.number, *b.number);
  if (int const c = compare_numbers(a.degree, b.degree))
    return c;
  if (int const c = compare(a.view, b.view, cache))
    return c;
  if (!a.scale.empty() && !b.scale.empty()) {
    auto const &sa = scale_keys_of(a, cache);
    auto const &sb = scale_keys_of(b, cache);
    auto const n = std::min(sa.size(), sb.size());
    for (std::size_t i = 0; i < n; ++i)
      if (int const c = compare(*sa[i], *sb[i], cache))
        return c;
  }
  if (int const c = three_way(a.scale.size(), b.scale.size()))
    return c;
  if (int const c = three_way(a.negative, b.negative))
    return c;
  return compare_text(a, b);
}

template <typename Base>
int compare(expression_holder<Base> const &a, expression_holder<Base> const &b,
            key_cache &cache) {
  if (a.is_valid() && b.is_valid() && &a.get() == &b.get())
    return 0;
  return compare(key_of(a, cache), key_of(b, cache), cache);
}

template <typename Base>
factor_key factor_key_of(expression_holder<Base> const &e, key_cache &cache) {
  if (auto const pow = is_same_r<typename domain_traits<Base>::pow_type>(e))
    return {&key_of(pow->get().expr_lhs(), cache), &key_of(e, cache)};
  return {&key_of(e, cache), nullptr};
}

int compare(factor_key const &a, factor_key const &b, key_cache &cache) {
  if (int const c = compare(*a.base, *b.base, cache))
    return c;
  return compare(*whole_of(a), *whole_of(b), cache);
}

template <typename Base>
int compare_factor(expression_holder<Base> const &a,
                   expression_holder<Base> const &b, key_cache &cache) {
  return compare(factor_key_of(a, cache), factor_key_of(b, cache), cache);
}

// Stable sort of `items` that computes each key once.
template <typename Item, typename KeyOf>
void sort_by_key(std::vector<Item> &items, key_cache &cache,
                 KeyOf key_of_item) {
  if (items.size() < 2)
    return;
  using base_t = typename Item::expr_type;
  // Sized once for a large sort; growing at least twofold, so sorts that
  // share the cache don't rehash each time.
  if (auto &keys = cache.keys<base_t>(); items.size() > keys.size())
    keys.reserve(keys.size() + items.size());
  using key_t = decltype(key_of_item(items.front()));
  std::vector<key_t> keys;
  keys.reserve(items.size());
  for (auto const &item : items)
    keys.push_back(key_of_item(item));
  std::vector<Item> sorted;
  sorted.reserve(items.size());
  for (auto const i : sorted_index(keys, cache))
    sorted.push_back(std::move(items[i]));
  items = std::move(sorted);
}

template <typename Base>
void sort_terms(std::vector<expression_holder<Base>> &terms, key_cache &cache) {
  sort_by_key(terms, cache,
              [&cache](auto const &e) { return &key_of(e, cache); });
}

template <typename Base>
void sort_factors(std::vector<expression_holder<Base>> &factors,
                  key_cache &cache) {
  sort_by_key(factors, cache,
              [&cache](auto const &e) { return factor_key_of(e, cache); });
}

// Hash order of scalars: a power, or a sum or product of one operand, sorts
// by its base, so x comes before pow(x,2); the full order breaks ties.
scalar_h pretty_base(scalar_h const &e) {
  if (auto const add = is_same_r<scalar_add>(e);
      add && add->get().symbol_map().size() == 1)
    return add->get().symbol_map().begin()->second;
  if (auto const mul = is_same_r<scalar_mul>(e);
      mul && mul->get().symbol_map().size() == 1)
    return mul->get().symbol_map().begin()->second;
  if (auto const pow = is_same_r<scalar_pow>(e))
    return pow->get().expr_lhs();
  return e;
}

// Hash order of tensor-to-scalar terms: parts without a tensor first.
bool is_scalar_like(t2s_h const &e) {
  if (!e.is_valid())
    return false;
  if (is_same<tensor_to_scalar_scalar_wrapper>(e) ||
      is_same<tensor_to_scalar_one>(e) || is_same<tensor_to_scalar_zero>(e))
    return true;
  if (auto const mul = is_same_r<tensor_to_scalar_mul>(e))
    return std::ranges::all_of(mul->get().symbol_map() | std::views::values,
                               [](auto const &f) { return is_scalar_like(f); });
  if (auto const pow = is_same_r<tensor_to_scalar_pow>(e))
    return is_scalar_like(pow->get().expr_lhs());
  if (auto const neg = is_same_r<tensor_to_scalar_negative>(e))
    return is_scalar_like(neg->get().expr());
  return false;
}

// Stable sort by (key, holder), each key computed once.
template <typename Holder, typename KeyOf>
void sort_by_hash_key(std::vector<Holder> &operands, KeyOf key_of) {
  using key_t = decltype(key_of(operands.front()));
  std::vector<std::pair<key_t, Holder>> keyed;
  keyed.reserve(operands.size());
  for (auto &h : operands)
    keyed.emplace_back(key_of(h), std::move(h));
  std::stable_sort(keyed.begin(), keyed.end());
  for (std::size_t i = 0; i < keyed.size(); ++i)
    operands[i] = std::move(keyed[i].second);
}

void sort_scalars(std::vector<scalar_h> &operands) {
  sort_by_hash_key(operands, pretty_base);
}

void sort_t2s(std::vector<t2s_h> &operands) {
  sort_by_hash_key(operands, [](t2s_h const &e) { return !is_scalar_like(e); });
}

} // namespace

namespace detail {

template <typename ExprBase>
std::size_t first_in_structural_order(
    std::vector<expression_holder<ExprBase>> const &terms) {
  if (terms.size() < 2)
    return 0;
  key_cache cache;
  std::size_t first{0};
  auto const *first_key{&key_of(terms.front(), cache)};
  for (std::size_t i = 1; i < terms.size(); ++i) {
    auto const &key{key_of(terms[i], cache)};
    if (compare(key, *first_key, cache) < 0) {
      first = i;
      first_key = &key;
    }
  }
  return first;
}

template std::size_t first_in_structural_order(
    std::vector<expression_holder<scalar_expression>> const &);
template std::size_t first_in_structural_order(
    std::vector<expression_holder<tensor_to_scalar_expression>> const &);
template std::size_t first_in_structural_order(
    std::vector<expression_holder<tensor_expression>> const &);

std::size_t structural_degree_visits() noexcept { return degree_visits; }

} // namespace detail

template <typename ExprBase>
void term_order<ExprBase>::sort_terms(std::vector<expr_holder_t> &terms) const {
  std::ranges::stable_sort(
      terms, [this](auto const &l, auto const &r) { return less(l, r); });
}

template <typename ExprBase>
void term_order<ExprBase>::sort_factors(
    std::vector<expr_holder_t> &factors) const {
  std::ranges::stable_sort(factors, [this](auto const &l, auto const &r) {
    return less_factor(l, r);
  });
}

template class term_order<scalar_expression>;
template class term_order<tensor_to_scalar_expression>;
template class term_order<tensor_expression>;

namespace {

// The structural order of one print, keeping its cache between the sorts.
class cached_structural_order final : public print_order {
public:
  using print_order::less_factor;
  using print_order::sort_factors;

  bool less(scalar_h const &lhs, scalar_h const &rhs) const override {
    return compare(lhs, rhs, m_cache) < 0;
  }
  bool less(t2s_h const &lhs, t2s_h const &rhs) const override {
    return compare(lhs, rhs, m_cache) < 0;
  }
  bool less(tensor_h const &lhs, tensor_h const &rhs) const override {
    return compare(lhs, rhs, m_cache) < 0;
  }
  bool less_factor(scalar_h const &lhs, scalar_h const &rhs) const override {
    return compare_factor(lhs, rhs, m_cache) < 0;
  }
  bool less_factor(t2s_h const &lhs, t2s_h const &rhs) const override {
    return compare_factor(lhs, rhs, m_cache) < 0;
  }
  void sort_terms(std::vector<scalar_h> &terms) const override {
    tenscas::sort_terms(terms, m_cache);
  }
  void sort_terms(std::vector<t2s_h> &terms) const override {
    tenscas::sort_terms(terms, m_cache);
  }
  void sort_terms(std::vector<tensor_h> &terms) const override {
    tenscas::sort_terms(terms, m_cache);
  }
  void sort_factors(std::vector<scalar_h> &factors) const override {
    tenscas::sort_factors(factors, m_cache);
  }
  void sort_factors(std::vector<t2s_h> &factors) const override {
    tenscas::sort_factors(factors, m_cache);
  }

private:
  mutable key_cache m_cache; // one printer uses it, on one thread
};

} // namespace

std::unique_ptr<print_order> structural_term_order::for_one_print() const {
  return std::make_unique<cached_structural_order>();
}

bool structural_term_order::less(scalar_h const &lhs,
                                 scalar_h const &rhs) const {
  key_cache cache;
  return compare(lhs, rhs, cache) < 0;
}
bool structural_term_order::less(t2s_h const &lhs, t2s_h const &rhs) const {
  key_cache cache;
  return compare(lhs, rhs, cache) < 0;
}
bool structural_term_order::less(tensor_h const &lhs,
                                 tensor_h const &rhs) const {
  key_cache cache;
  return compare(lhs, rhs, cache) < 0;
}
bool structural_term_order::less_factor(scalar_h const &lhs,
                                        scalar_h const &rhs) const {
  key_cache cache;
  return compare_factor(lhs, rhs, cache) < 0;
}
bool structural_term_order::less_factor(t2s_h const &lhs,
                                        t2s_h const &rhs) const {
  key_cache cache;
  return compare_factor(lhs, rhs, cache) < 0;
}
void structural_term_order::sort_terms(std::vector<scalar_h> &terms) const {
  key_cache cache;
  tenscas::sort_terms(terms, cache);
}
void structural_term_order::sort_terms(std::vector<t2s_h> &terms) const {
  key_cache cache;
  tenscas::sort_terms(terms, cache);
}
void structural_term_order::sort_terms(std::vector<tensor_h> &terms) const {
  key_cache cache;
  tenscas::sort_terms(terms, cache);
}
void structural_term_order::sort_factors(std::vector<scalar_h> &factors) const {
  key_cache cache;
  tenscas::sort_factors(factors, cache);
}
void structural_term_order::sort_factors(std::vector<t2s_h> &factors) const {
  key_cache cache;
  tenscas::sort_factors(factors, cache);
}

bool hash_term_order::less(scalar_h const &lhs, scalar_h const &rhs) const {
  auto const l = pretty_base(lhs);
  auto const r = pretty_base(rhs);
  if (l < r)
    return true;
  if (r < l)
    return false;
  return lhs < rhs;
}
bool hash_term_order::less(t2s_h const &lhs, t2s_h const &rhs) const {
  bool const l = is_scalar_like(lhs);
  if (l != is_scalar_like(rhs))
    return l;
  return lhs < rhs;
}
bool hash_term_order::less(tensor_h const &lhs, tensor_h const &rhs) const {
  return lhs < rhs;
}

void hash_term_order::sort_terms(std::vector<scalar_h> &terms) const {
  sort_scalars(terms);
}
void hash_term_order::sort_terms(std::vector<t2s_h> &terms) const {
  sort_t2s(terms);
}
void hash_term_order::sort_factors(std::vector<scalar_h> &factors) const {
  sort_scalars(factors);
}
void hash_term_order::sort_factors(std::vector<t2s_h> &factors) const {
  sort_t2s(factors);
}

print_order const &default_print_order() noexcept {
  static structural_term_order const order;
  return order;
}

} // namespace numsim::tenscas
