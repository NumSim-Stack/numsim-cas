#include <array>
#include <barrier>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_one.h>
#include <numsim_tenscas/scalar/scalar_zero.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_std.h>

namespace numsim::tenscas {
namespace {

// A pointer to a protected base member lets tests inspect caches without
// triggering their lazy accessors or casting a node to another dynamic type.
struct cache_probe : expression {
  static auto hash(expression const &e) {
    return e.*(&cache_probe::m_hash_value);
  }
  static auto value_hash(expression const &e) {
    return e.*(&cache_probe::m_value_hash);
  }
};

void expect_ready(expression_holder<scalar_expression> const &e) {
  auto const hash = cache_probe::hash(e.get());
  auto const value_hash = cache_probe::value_hash(e.get());
  EXPECT_NE(hash, 0u);
  EXPECT_NE(value_hash, 0u);
  EXPECT_TRUE(e.get().assumptions().inferred());
  EXPECT_EQ(hash, e.get().hash_value());
  EXPECT_EQ(value_hash, e.get().value_hash());
}

TEST(LibraryConstant, CachesReadyBeforeFirstUse) {
  // Fresh helper results ensure earlier tests cannot mask a lazy cache.
  expect_ready(make_expression<scalar_zero>());
  expect_ready(make_expression<scalar_one>());
  for (auto den : {2, 4, 8}) {
    auto e = make_expression<scalar_constant>(scalar_number{1, den});
    expect_ready(e);
    EXPECT_TRUE(e.get().assumptions().contains(positive{}));
    EXPECT_TRUE(e.get().assumptions().contains(rational{}));
  }
  expect_ready(get_scalar_zero());
  expect_ready(get_scalar_one());
}

TEST(LibraryConstant, SymmetricInverseCopiesDifferentiateConcurrently) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.assumption(Symmetric{});
  auto expr = inv(X);
  constexpr std::size_t count = 4;
  std::vector<expression_holder<tensor_expression>> args, copies;
  // This expression consists of an inverse and its tensor leaf. Copy both
  // nodes explicitly: tensor expressions do not yet have deep_copy().
  for (std::size_t i = 0; i < count; ++i) {
    args.push_back(
        make_expression<tensor>("X", std::size_t{3}, std::size_t{2}));
    copies.push_back(make_expression<tensor_inv>(args.back()));
    EXPECT_NE(args.back().data(), X.data());
    EXPECT_NE(copies.back().data(), expr.data());
  }
  std::barrier start(static_cast<std::ptrdiff_t>(count));
  std::array<std::size_t, count> hashes{};
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < count; ++i) {
    threads.emplace_back([&, i] {
      start.arrive_and_wait();
      for (int repeat = 0; repeat < 20; ++repeat) {
        auto derivative = diff(copies[i], args[i]);
        hashes[i] = derivative.get().value_hash();
      }
    });
  }
  for (auto &thread : threads)
    thread.join();
  EXPECT_NE(hashes[0], 0u);
  for (auto hash : hashes)
    EXPECT_EQ(hash, hashes[0]);
}

} // namespace
} // namespace numsim::tenscas

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
