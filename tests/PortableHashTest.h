#ifndef PORTABLEHASHTEST_H
#define PORTABLEHASHTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <bit>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

namespace numsim::tenscas {

// Hashes key the stored order of sums and products, so they are pinned to
// fixed values: every platform must compute the same 64-bit number.
TEST(PortableHash, HashTypeIs64Bit) {
  static_assert(std::is_same_v<expression::hash_type, std::uint64_t>);
}

TEST(PortableHash, NamesHashAsUnsignedBytes) {
  // "σ" is 0xCF 0x83 in UTF-8; a signed char would sign-extend both bytes.
  auto [sigma] = make_scalar_variable("\xCF\x83");
  hash_t expected = 0;
  hash_combine(expected, std::uint64_t{0xCF});
  hash_combine(expected, std::uint64_t{0x83});
  EXPECT_EQ(sigma.get().hash_value(), expected);
}

TEST(PortableHash, ScalarHashesArePinned) {
  auto [x, y, sigma] = make_scalar_variable("x", "y", "\xCF\x83");
  EXPECT_EQ(x.get().hash_value(), 2654435889u);
  EXPECT_EQ(sigma.get().hash_value(), 175247753302u);
  EXPECT_EQ((x + y).get().hash_value(), 11060557132496u);
  EXPECT_EQ((x * y).get().hash_value(), 11060557128611u);
  EXPECT_EQ(sin(x).get().hash_value(), 173676444507u);
  EXPECT_EQ(pow(x, 2).get().hash_value(), 11441477944090u);
  EXPECT_EQ(make_scalar_constant(3).get().hash_value(), 175247769239u);
  EXPECT_EQ(make_scalar_constant(0.5).get().hash_value(), 4602678994420416148u);
}

TEST(PortableHash, TensorHashesArePinned) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  EXPECT_EQ(A.get().hash_value(), 2654435834u);
  EXPECT_EQ((A + B).get().hash_value(), 11060557148577u);
  EXPECT_EQ(trace(A).get().hash_value(), 173676444120u);
  EXPECT_EQ((trace(A) * det(B)).get().hash_value(), 22010949052846u);
}

// A NaN hashes as quiet_NaN(), whatever its sign and payload: 0/0 gives a
// negative NaN on x86-64 and a positive one on AArch64.
TEST(PortableHash, NaNHashesCanonically) {
  hash_t expected = 0;
  hash_combine(expected, std::uint64_t{0x7FF8000000000000});
  for (double const nan : {std::numeric_limits<double>::quiet_NaN(),
                           -std::numeric_limits<double>::quiet_NaN(),
                           std::bit_cast<double>(0xFFF8000000000000ull),
                           std::bit_cast<double>(0x7FF0000000000001ull)}) {
    hash_t seed = 0;
    hash_combine(seed, nan);
    EXPECT_EQ(seed, expected);
  }
  auto const zero_by_zero = make_scalar_constant(scalar_number{0, 0});
  auto const negated = make_scalar_constant(-scalar_number{0, 0});
  EXPECT_EQ(zero_by_zero.get().hash_value(), 9221120412288859796u);
  EXPECT_EQ(negated.get().hash_value(), 9221120412288859796u);
}

TEST(PortableHash, NumberAndValueHashesArePinned) {
  auto [x] = make_scalar_variable("x");
  EXPECT_EQ(make_scalar_constant(-3).get().hash_value(), 351097847744u);
  EXPECT_EQ(make_scalar_constant(scalar_number{1, 3}).get().hash_value(),
            11093822468148u);
  EXPECT_EQ(make_scalar_constant(-0.0).get().hash_value(),
            make_scalar_constant(0.0).get().hash_value());
  EXPECT_EQ(make_scalar_constant(-0.0).get().hash_value(), 11093822468299u);
  EXPECT_EQ((2 * x).get().value_hash(), 728913582622194u);
  EXPECT_EQ((x + 1).get().value_hash(), 717272628110489u);
}

TEST(PortableHash, IndexAndConstantTensorHashesArePinned) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  // the node itself: inner_product() builds this contraction as A*B
  EXPECT_EQ(
      make_expression<inner_product_wrapper>(A, sequence{2}, B, sequence{1})
          .get()
          .hash_value(),
      45376978691489150u);
  EXPECT_EQ(permute_indices(A, sequence{2, 1}).get().hash_value(),
            717112882549184u);
  EXPECT_EQ(P_sym(3).get().hash_value(), 46082570984818765u);
  EXPECT_EQ(P_devi(3).get().hash_value(), 46082570984818755u);
  EXPECT_EQ(make_expression<identity_tensor>(3, 2).get().hash_value(),
            11093822739410u);
}

// Node ids enter the hash; they are fixed and do not follow the position of
// a node in its list.
TEST(PortableHash, NodeIdsArePinned) {
  EXPECT_EQ(scalar::get_id(), 0u);
  EXPECT_EQ(scalar_sin::get_id(), 8u);
  EXPECT_EQ(scalar_tanh::get_id(), 31u);
  EXPECT_EQ(scalar_asinh::get_id(), 32u);
  EXPECT_EQ(scalar_acosh::get_id(), 33u);
  EXPECT_EQ(scalar_atanh::get_id(), 34u);
  EXPECT_EQ(scalar_hypot1::get_id(), 35u);
  EXPECT_EQ(tensor_add::get_id(), 1u);
  EXPECT_EQ(tensor_if_then_else_t2s::get_id(), 20u);
  EXPECT_EQ(tensor_trace::get_id(), 0u);
  EXPECT_EQ(tensor_to_scalar_if_then_else::get_id(), 17u);
  EXPECT_EQ(tensor_to_scalar_asinh::get_id(), 18u);
  EXPECT_EQ(tensor_to_scalar_acosh::get_id(), 19u);
  EXPECT_EQ(tensor_to_scalar_atanh::get_id(), 20u);
  EXPECT_EQ(tensor_to_scalar_sinh::get_id(), 21u);
  EXPECT_EQ(tensor_to_scalar_cosh::get_id(), 22u);
  EXPECT_EQ(tensor_to_scalar_tanh::get_id(), 23u);
  EXPECT_EQ(tensor_to_scalar_hypot1::get_id(), 24u);
}

} // namespace numsim::tenscas

#endif // PORTABLEHASHTEST_H
