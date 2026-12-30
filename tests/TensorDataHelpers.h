#ifndef TENSORDATAHELPERS_H
#define TENSORDATAHELPERS_H

#include <cstddef>
#include <initializer_list>
#include <memory>

#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <tmech/tmech.h>

namespace numsim::tenscas {

namespace {

template <std::size_t Dim, std::size_t Rank>
auto make_test_data(std::initializer_list<double> values) {
  auto ptr = std::make_shared<tensor_data<double, Dim, Rank>>();
  auto *raw = ptr->raw_data();
  std::size_t i = 0;
  for (auto v : values)
    raw[i++] = v;
  return ptr;
}

template <std::size_t Dim, std::size_t Rank>
tmech::tensor<double, Dim, Rank>
make_tmech(std::initializer_list<double> values) {
  tmech::tensor<double, Dim, Rank> t;
  auto *raw = t.raw_data();
  std::size_t i = 0;
  for (auto v : values)
    raw[i++] = v;
  return t;
}

} // namespace

} // namespace numsim::tenscas

#endif // TENSORDATAHELPERS_H
