#ifndef PORTABLEHASHTEST_H
#define PORTABLEHASHTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <type_traits>

namespace numsim::cas {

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

// Node ids enter the hash; they are fixed and do not follow the position of
// a node in its list.
TEST(PortableHash, NodeIdsArePinned) {
  EXPECT_EQ(scalar::get_id(), 0u);
  EXPECT_EQ(scalar_sin::get_id(), 8u);
  EXPECT_EQ(scalar_tanh::get_id(), 31u);
  EXPECT_EQ(tensor_add::get_id(), 1u);
  EXPECT_EQ(tensor_if_then_else_t2s::get_id(), 20u);
  EXPECT_EQ(tensor_trace::get_id(), 0u);
  EXPECT_EQ(tensor_to_scalar_if_then_else::get_id(), 17u);
}

} // namespace numsim::cas

#endif // PORTABLEHASHTEST_H
