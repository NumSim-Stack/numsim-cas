#ifndef LIMIT_MEMO_H
#define LIMIT_MEMO_H

#include <numsim_tenscas/core/limit_result.h>

#include <cstddef>
#include <unordered_map>

namespace numsim::tenscas::limit_sign {

// Limits of the nodes evaluated during one top-level query, keyed by node
// address: the sign and power queries ask again for limits of subtrees
// already evaluated, which would otherwise cost 2^depth.
class memo {
public:
  template <typename Holder, typename Evaluate>
  limit_result get(Holder const &e, Evaluate evaluate) {
    if (m_depth == 0)
      m_results.clear();
    void const *const key = e.data().get();
    if (auto const it = m_results.find(key); it != m_results.end())
      return it->second;
    ++m_depth;
    ++m_evaluations;
    struct leave {
      std::size_t &depth;
      ~leave() { --depth; }
    } const guard{m_depth};
    auto const result = evaluate();
    m_results.emplace(key, result);
    return result;
  }

  // no evaluation is running: the next get starts a top-level query
  [[nodiscard]] bool idle() const { return m_depth == 0; }

  // nodes evaluated so far, over all queries
  [[nodiscard]] std::size_t evaluations() const { return m_evaluations; }

private:
  std::unordered_map<void const *, limit_result> m_results;
  std::size_t m_depth = 0;
  std::size_t m_evaluations = 0;
};

} // namespace numsim::tenscas::limit_sign

#endif // LIMIT_MEMO_H
