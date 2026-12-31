// The nesting depth limit of new nodes. Its own executable: the small-stack
// thread needs platform headers, and the tests change the global limit.
#include <cstddef>
#include <exception>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parse_error.h>
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

namespace numsim::tenscas {
namespace {

using S = expression_holder<scalar_expression>;
using T = expression_holder<tensor_expression>;
using U = expression_holder<tensor_to_scalar_expression>;

// Resets the limit a test changed.
struct ExpressionDepth : ::testing::Test {
  void TearDown() override {
    set_max_expression_depth(default_max_expression_depth);
  }
  S x = make_expression<scalar>("x");
  T A = make_expression<tensor>("A", 3, 2);
};

// Raw nodes, so each step adds exactly one level.
S sin_chain(S z, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i)
    z = make_expression<scalar_sin>(z);
  return z;
}
T negative_chain(T z, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i)
    z = make_expression<tensor_negative>(z);
  return z;
}
U negative_chain(U z, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i)
    z = make_expression<tensor_to_scalar_negative>(z);
  return z;
}

TEST_F(ExpressionDepth, DefaultLimitIs256) {
  EXPECT_EQ(max_expression_depth(), default_max_expression_depth);
  EXPECT_EQ(default_max_expression_depth, 256u);
  EXPECT_EQ(x.get().depth(), 0u);
  EXPECT_EQ(sin_chain(x, 3).get().depth(), 3u);
}

TEST_F(ExpressionDepth, BuildingAtTheLimitWorksAndOnePastThrows) {
  std::size_t const limit = max_expression_depth();
  auto const s = sin_chain(x, limit);
  EXPECT_EQ(s.get().depth(), limit);
  EXPECT_THROW((void)make_expression<scalar_sin>(s), depth_limit_error);

  auto const t = negative_chain(A, limit);
  EXPECT_EQ(t.get().depth(), limit);
  EXPECT_THROW((void)make_expression<tensor_negative>(t), depth_limit_error);

  U const trace_a = make_expression<tensor_trace>(A); // depth 1
  auto const u = negative_chain(trace_a, limit - 1);
  EXPECT_EQ(u.get().depth(), limit);
  EXPECT_THROW((void)make_expression<tensor_to_scalar_negative>(u),
               depth_limit_error);
}

// Sums, products and powers check their operands too, and so do nodes that
// mix domains.
TEST_F(ExpressionDepth, EveryNodeKindChecksItsOperands) {
  std::size_t const limit = max_expression_depth();
  auto const s = sin_chain(x, limit);
  auto const y = make_expression<scalar>("y");
  EXPECT_THROW((void)(s + y), depth_limit_error);
  EXPECT_THROW((void)(s * y), depth_limit_error);
  EXPECT_THROW((void)pow(s, y), depth_limit_error);
  EXPECT_THROW((void)(s * A), depth_limit_error);

  auto const t = negative_chain(A, limit);
  auto const b = make_expression<tensor>("B", 3, 2);
  EXPECT_THROW((void)(t + b), depth_limit_error);
  EXPECT_THROW((void)(t * b), depth_limit_error);
  EXPECT_THROW((void)make_expression<tensor_trace>(t), depth_limit_error);
}

TEST_F(ExpressionDepth, TheErrorNamesTheLimitAndHowToRaiseIt) {
  auto const s = sin_chain(x, max_expression_depth());
  try {
    (void)make_expression<scalar_sin>(s);
    FAIL() << "no depth_limit_error";
  } catch (depth_limit_error const &e) {
    std::string const what = e.what();
    EXPECT_NE(what.find("256"), std::string::npos) << what;
    EXPECT_NE(what.find("set_max_expression_depth"), std::string::npos) << what;
  }
  // A tenscas_error like every library error.
  EXPECT_THROW((void)make_expression<scalar_sin>(s), tenscas_error);
}

TEST_F(ExpressionDepth, ACopyKeepsItsDepth) {
  auto const s = sin_chain(x, 10);
  EXPECT_EQ(deep_copy(s).get().depth(), 10u);
}

// A copy or move of node e, built as the simplifiers build them, keeps its
// depth.
template <typename Node, typename Holder>
void expect_copy_and_move_keep_depth(Holder const &e) {
  ASSERT_TRUE(is_same<Node>(e)) << typeid(Node).name();
  auto const depth = e.get().depth();
  ASSERT_GE(depth, 5u);
  auto const copy = make_expression<Node>(e.template get<Node>());
  EXPECT_EQ(copy.get().depth(), depth);
  auto fresh = make_expression<Node>(e.template get<Node>());
  auto const moved =
      make_expression<Node>(std::move(fresh.template get<Node>()));
  EXPECT_EQ(moved.get().depth(), depth);
}

TEST_F(ExpressionDepth, CopiesAndMovesOfSumsAndProductsKeepTheirDepth) {
  auto const y = make_expression<scalar>("y");
  auto const s = sin_chain(x, 10);
  expect_copy_and_move_keep_depth<scalar_add>(s + y);
  expect_copy_and_move_keep_depth<scalar_mul>(s * y);

  U u = make_expression<tensor_trace>(A);
  for (int i = 0; i < 10; ++i)
    u = make_expression<tensor_to_scalar_log>(u);
  U const trace_b = trace(make_expression<tensor>("B", 3, 2));
  expect_copy_and_move_keep_depth<tensor_to_scalar_add>(u + trace_b);
  expect_copy_and_move_keep_depth<tensor_to_scalar_mul>(u * trace_b);

  auto const b = make_expression<tensor>("B", 3, 2);
  expect_copy_and_move_keep_depth<tensor_add>(s * A + b);
  auto const c = make_expression<tensor>("C", 3, 2);
  expect_copy_and_move_keep_depth<tensor_mul>((s * A + b) * c);
}

// Each step nests the previous tree two levels deeper through sums the
// simplifier copies; the depth must follow and the limit must stop it.
TEST_F(ExpressionDepth, TensorSumsBuiltWithOperatorsStopAtTheLimit) {
  std::size_t const limit = max_expression_depth();
  auto const b = make_expression<tensor>("B", 3, 2);
  auto const c = make_expression<tensor>("C", 3, 2);
  auto const e = make_expression<tensor>("E", 3, 2);
  T z = A;
  bool threw = false;
  for (std::size_t i = 0; i < limit && !threw; ++i) {
    try {
      auto const sum = b + make_expression<tensor_negative>(z);
      std::size_t const before = z.get().depth();
      z = sum + c + e;
      ASSERT_GT(z.get().depth(), before);
      ASSERT_LE(z.get().depth(), limit);
    } catch (depth_limit_error const &) {
      threw = true;
    }
  }
  EXPECT_TRUE(threw);
}

// A fact query only reads the tree: for a sum at the limit it builds no
// transpose of a term, which would be one level too deep.
TEST_F(ExpressionDepth, FactQueriesOnASumAtTheLimitDoNotThrow) {
  std::size_t const limit = max_expression_depth();
  auto const B = make_expression<tensor>("B", 3, 2);
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  T t = B * A;
  T before = t;
  while (t.get().depth() + 2 < limit) {
    before = t;
    t = B * inv(t);
  }
  ASSERT_EQ(t.get().depth(), limit - 1);
  auto const e = S + t;
  ASSERT_EQ(e.get().depth(), limit);
  EXPECT_FALSE(is_symmetric(e));
  EXPECT_FALSE(is_skew(e));
  // a term and its transpose next to the limit still pair
  auto const d = before - trans(before);
  EXPECT_TRUE(is_skew(d));
  EXPECT_TRUE(is_symmetric(S + before + trans(before)));

  set_max_expression_depth(4);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const small = S + C * inv(C * A);
  EXPECT_FALSE(is_symmetric(small));
}

// Removing the deepest operand lowers the depth again.
TEST_F(ExpressionDepth, RemovingTheDeepestOperandLowersTheDepth) {
  std::size_t const limit = max_expression_depth();
  auto const y = make_expression<scalar>("y");
  auto const w = make_expression<scalar>("w");
  auto const d = sin_chain(x, limit - 1);
  auto const f = (y + w + d) - d;
  EXPECT_EQ(f.get().depth(), 1u);
  EXPECT_EQ(make_expression<scalar_sin>(f).get().depth(), 2u);

  auto const b = make_expression<tensor>("B", 3, 2);
  auto const c = make_expression<tensor>("C", 3, 2);
  auto const dt = sin_chain(x, limit - 2) * A;
  auto const g = (b + c + dt) - dt;
  EXPECT_EQ(g.get().depth(), 1u);
}

TEST_F(ExpressionDepth, RaisingTheLimitAdmitsDeeperTrees) {
  set_max_expression_depth(300);
  EXPECT_EQ(max_expression_depth(), 300u);
  auto const s = sin_chain(x, 300);
  EXPECT_EQ(s.get().depth(), 300u);
  EXPECT_THROW((void)make_expression<scalar_sin>(s), depth_limit_error);

  // Lowering it keeps existing trees but refuses to build on them.
  set_max_expression_depth(default_max_expression_depth);
  EXPECT_FALSE(to_string(s).empty());
  EXPECT_THROW((void)make_expression<scalar_sin>(s), depth_limit_error);
  EXPECT_THROW((void)sin_chain(x, default_max_expression_depth + 1),
               depth_limit_error);
}

TEST_F(ExpressionDepth, TheLimitMustBePositiveAndFit32Bits) {
  EXPECT_THROW(set_max_expression_depth(0), invalid_expression_error);
  EXPECT_THROW(set_max_expression_depth(std::size_t{1} << 40),
               invalid_expression_error);
  EXPECT_EQ(max_expression_depth(), default_max_expression_depth);
  set_max_expression_depth(1);
  EXPECT_NO_THROW((void)sin_chain(x, 1));
  EXPECT_THROW((void)sin_chain(x, 2), depth_limit_error);
}

// Runs f on a new thread with a stack of `bytes` and waits for it; false if
// the thread could not start.
bool run_on_stack(std::size_t bytes, std::function<void()> const &f) {
#ifdef _WIN32
  struct start {
    static DWORD WINAPI run(LPVOID arg) {
      (*static_cast<std::function<void()> const *>(arg))();
      return 0;
    }
  };
  HANDLE const th = CreateThread(nullptr, bytes, &start::run,
                                 const_cast<std::function<void()> *>(&f),
                                 STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  if (!th)
    return false;
  WaitForSingleObject(th, INFINITE);
  CloseHandle(th);
  return true;
#else
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, bytes);
  struct start {
    static void *run(void *arg) {
      (*static_cast<std::function<void()> const *>(arg))();
      return nullptr;
    }
  };
  pthread_t th;
  bool const started =
      pthread_create(&th, &attr, &start::run,
                     const_cast<std::function<void()> *>(&f)) == 0;
  pthread_attr_destroy(&attr);
  if (started)
    pthread_join(th, nullptr);
  return started;
#endif
}

// The stack the limit is chosen for; sanitizers enlarge every frame.
#if defined(__SANITIZE_ADDRESS__)
constexpr std::size_t small_stack = std::size_t{4} << 20;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr std::size_t small_stack = std::size_t{4} << 20;
#else
constexpr std::size_t small_stack = std::size_t{512} << 10;
#endif
#else
constexpr std::size_t small_stack = std::size_t{512} << 10;
#endif

// z = pow(z + c, 2) until the next step would pass the limit: the deepest
// tree of the chain the limit was measured on.
template <typename Holder, typename Constant, typename Exponent>
Holder deepest_chain(Holder z, Constant const &c, Exponent const &two) {
  try {
    for (;;)
      z = pow(z + c, two);
  } catch (depth_limit_error const &) {
  }
  return z;
}

// Building, differentiating, substituting, printing, evaluating and querying
// a tree at the limit, and destroying it, fit on the small stack.
TEST_F(ExpressionDepth, TreesAtTheLimitFitOnASmallThreadStack) {
  std::string failure = "did not run";
  std::string stage = "setup";
  bool const started = run_on_stack(small_stack, [&] {
    try {
      std::size_t const limit = max_expression_depth();
      auto const c = make_expression<scalar>("c");
      auto const y = make_expression<scalar>("y");
      auto const two = make_scalar_constant(2);
      auto Z = make_expression<tensor>("Z", 3, 2);
      auto C = make_expression<tensor>("C", 3, 2);
      auto Y = make_expression<tensor>("Y", 3, 2);
      for (auto *symbol : {&Z, &C, &Y})
        symbol->assumption(Symmetric{});

      stage = "build";
      auto const s = deepest_chain(x, c, two);
      U const trace_z = trace(Z);
      auto const u = deepest_chain(trace_z, c, two);
      auto t = deepest_chain(Z, C, 2);
      for (std::size_t depth :
           {s.get().depth(), u.get().depth(), t.get().depth()})
        if (depth + 2 < limit)
          throw std::runtime_error("chain too shallow");

      // A derivative is up to two levels deeper than its input here.
      set_max_expression_depth(limit + 8);
      stage = "scalar";
      (void)diff(s, x);
      (void)substitute(s, x, y);
      (void)to_string(s);
      (void)is_positive(s);
      scalar_evaluator<double> se;
      se.set(x, 0.0);
      se.set(c, 0.1);
      (void)se.apply(s);

      stage = "tensor-to-scalar";
      (void)diff(u, Z);
      (void)substitute(u, Z, Y);
      (void)to_string(u);
      tensor_to_scalar_evaluator<double> ue;
      ue.set(Z, make_tensor_data<double>(3, 2));
      ue.set_scalar(c, 0.1);
      (void)ue.apply(u);

      stage = "tensor";
      (void)diff(t, Z);
      (void)substitute(t, Z, Y);
      (void)to_string(t);
      (void)is_symmetric(t);
      tensor_evaluator<double> te;
      te.set(Z, make_tensor_data<double>(3, 2));
      te.set(C, make_tensor_data<double>(3, 2));
      (void)te.apply(t);
      failure.clear();
    } catch (std::exception const &e) {
      failure = stage + ": " + e.what();
    }
  });
  ASSERT_TRUE(started);
  EXPECT_EQ(failure, "");
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
std::string nested_sin(std::size_t n) {
  std::string text;
  for (std::size_t i = 0; i < n; ++i)
    text += "sin(";
  return text + "x" + std::string(n, ')');
}

TEST_F(ExpressionDepth, TheParserUsesTheSameLimit) {
  std::size_t const limit = max_expression_depth();
  parser::symbol_table syms;
  auto const at_limit = parser::parse_scalar(nested_sin(limit), syms);
  EXPECT_EQ(at_limit.get().depth(), limit);
  try {
    (void)parser::parse(nested_sin(limit + 1), syms);
    FAIL() << "no parse_error";
  } catch (parser::syntax_error const &e) {
    EXPECT_NE(std::string(e.what()).find(
                  detail::depth_limit_message(max_expression_depth())),
              std::string::npos)
        << e.what();
  }

  // Each `sin(...)+x` level costs one bracket but two nodes, so the node
  // check fires before the pre-scan; the error still has a position.
  std::string sums = "x";
  for (std::size_t i = 0; i < limit * 3 / 4; ++i)
    sums = "sin(" + sums + ")+x";
  try {
    (void)parser::parse(sums, syms);
    FAIL() << "no parse_error";
  } catch (parser::syntax_error const &e) {
    EXPECT_NE(std::string(e.what()).find("set_max_expression_depth"),
              std::string::npos);
    EXPECT_TRUE(e.has_position());
    EXPECT_GT(e.position(), 0u);
  }

  set_max_expression_depth(limit + 1);
  EXPECT_EQ(parser::parse_scalar(nested_sin(limit + 1), syms).get().depth(),
            limit + 1);
  EXPECT_THROW((void)parser::parse(nested_sin(limit + 2), syms),
               parser::syntax_error);
}

// Each recursion of the grammar nested n times: brackets, a call's argument
// list, unary minus and `^`.
std::vector<std::string> nested_inputs(std::size_t n) {
  std::string carets = "x";
  std::string pows;
  for (std::size_t i = 0; i < n; ++i) {
    carets += "^y";
    pows += "pow(y,";
  }
  pows += "x" + std::string(n, ')');
  return {nested_sin(n), std::string(n, '(') + "x" + std::string(n, ')'),
          std::string(n, '-') + "x", carets, pows};
}

// How a parse ended: "ok", "stack" (out of thread stack), "limit" (past
// max_expression_depth()) or the unexpected error.
std::string parse_outcome(std::string const &text) {
  try {
    parser::symbol_table syms;
    (void)parser::parse(text, syms);
    return "ok";
  } catch (depth_limit_error const &e) {
    if (std::string(e.what()).find("too deep for the thread's stack") !=
        std::string::npos)
      return "stack";
    return std::string("depth_limit_error: ") + e.what();
  } catch (parser::syntax_error const &e) {
    if (std::string(e.what()).find("expression nesting too deep: more than") !=
        std::string::npos)
      return "limit";
    return std::string("syntax_error: ") + e.what();
  } catch (std::exception const &e) {
    return e.what();
  }
}

// On a 256 KB thread stack, whatever the build, a parse at the limit succeeds
// or ends in a depth_limit_error, and with the limit raised far, a deep parse
// ends in a depth_limit_error; it never overflows the stack.
TEST_F(ExpressionDepth, TheParserStopsBeforeASmallStackRunsOut) {
  std::size_t const limit = max_expression_depth();
  std::vector<std::string> failures;
  auto const expect = [&](std::string const &text,
                          std::initializer_list<char const *> allowed) {
    std::string const outcome = parse_outcome(text);
    for (char const *a : allowed)
      if (outcome == a)
        return;
    failures.push_back(text.substr(0, 8) + ": " + outcome);
  };
  bool const started = run_on_stack(std::size_t{256} << 10, [&] {
    for (auto const &text : nested_inputs(8))
      expect(text, {"ok"});
    for (auto const &text : nested_inputs(limit))
      expect(text, {"ok", "stack"});
    for (auto const &text : nested_inputs(limit + 1))
      expect(text, {"limit"});
    set_max_expression_depth(std::size_t{1} << 20);
    for (auto const &text : nested_inputs(20000))
      expect(text, {"stack"});
  });
  ASSERT_TRUE(started);
  EXPECT_TRUE(failures.empty()) << failures.front();
}
#endif

} // namespace
} // namespace numsim::tenscas

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
