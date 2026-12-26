// The nesting depth limit of new nodes. Its own executable: the small-stack
// thread needs platform headers, and the tests change the global limit.
#include <cstddef>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>
#ifdef NUMSIM_CAS_PARSER_ENABLED
#include <numsim_cas/parser/parse_error.h>
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>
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

namespace numsim::cas {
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
  // A cas_error like every library error.
  EXPECT_THROW((void)make_expression<scalar_sin>(s), cas_error);
}

TEST_F(ExpressionDepth, ACopyKeepsItsDepth) {
  auto const s = sin_chain(x, 10);
  EXPECT_EQ(deep_copy(s).get().depth(), 10u);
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
  EXPECT_THROW(set_max_expression_depth(0), std::invalid_argument);
  EXPECT_THROW(set_max_expression_depth(std::size_t{1} << 40),
               std::invalid_argument);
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

#ifdef NUMSIM_CAS_PARSER_ENABLED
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

  set_max_expression_depth(limit + 1);
  EXPECT_EQ(parser::parse_scalar(nested_sin(limit + 1), syms).get().depth(),
            limit + 1);
  EXPECT_THROW((void)parser::parse(nested_sin(limit + 2), syms),
               parser::syntax_error);
}
#endif

} // namespace
} // namespace numsim::cas

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
