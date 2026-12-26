# Changelog fragments

Don't edit `CHANGELOG.md` in a PR. Add one file here per change instead, so parallel PRs don't conflict.

- **Name**: `<issue-or-PR number>.<section>.md`, where the section is `added`, `changed`, `deprecated`, `removed`, `fixed`, `security` or `documentation`. A second file for the same number and section takes a suffix: `785.changed.md`, `785.changed.2.md`.
- **Content**: the bullet(s) exactly as they should appear in `CHANGELOG.md`, each starting with `- `. Indent continuation lines and sub-bullets; no headings or blank lines.
- **Check**: `python3 tools/assemble_changelog.py --check` (CI runs it).
- **Release**: `python3 tools/assemble_changelog.py` moves the fragments into the `[Unreleased]` section of `CHANGELOG.md` and deletes them. Run it before naming the release.
