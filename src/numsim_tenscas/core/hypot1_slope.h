#ifndef HYPOT1_SLOPE_H
#define HYPOT1_SLOPE_H

namespace numsim::tenscas::detail {

// hypot1'(g) = g/hypot1(g), as tanh(asinh(g)): a product would merge g with the
// factors of g' and overflow, e.g. into s*t^2/hypot1(s*t) for g = s*t.
template <typename Holder> Holder hypot1_slope(Holder const &g) {
  return tanh(asinh(g));
}

} // namespace numsim::tenscas::detail

#endif // HYPOT1_SLOPE_H
