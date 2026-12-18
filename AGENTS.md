# Repository workflow rules

- Every non-merge commit must include a `Signed-off-by:` trailer. Use `git commit -s -m "..."` (or `git cs -m "..."` after setting `git config alias.cs "commit -s"`). The configured identity is `petlenz <98174228+petlenz@users.noreply.github.com>`.
- Do not add a `Co-Authored-By` trailer.
- Before pushing, verify every non-merge commit in the PR range has a sign-off; the DCO CI check requires one on each commit.
- Do not force-push an already-pushed branch. If a pushed commit lacks sign-off, prefer a replacement branch with signed-off commits and a new PR.
