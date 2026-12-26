#!/usr/bin/env python3
"""Check the fragments in changelog.d/, or fold them into CHANGELOG.md."""

import argparse
import re
import sys
import tempfile
from pathlib import Path

# Heading order under [Unreleased]; a fragment names one in lower case.
SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security",
            "Documentation")
NAME = re.compile(r"([1-9][0-9]*)\.([a-z]+)(?:\.([2-9]|[1-9][0-9]+))?\.md")


def read_fragments(directory):
    """Return (fragments sorted by section, number and suffix; errors)."""
    fragments, errors = [], []
    for path in sorted(directory.iterdir()):
        if path.name == "README.md" or path.name.startswith("."):
            continue
        match = NAME.fullmatch(path.name)
        section = match.group(2).capitalize() if match else None
        if section not in SECTIONS:
            errors.append(f"{path.name}: expected <number>.<section>[.<n>].md "
                          f"with section one of "
                          f"{', '.join(s.lower() for s in SECTIONS)}")
            continue
        try:
            lines = path.read_text(encoding="utf-8").strip("\n").split("\n")
        except (OSError, UnicodeError) as error:
            errors.append(f"{path.name}: {error}")
            continue
        # A bullet, then more bullets or indented continuation lines.
        if not (lines[0].startswith("- ") and all(
                line.startswith(("- ", "  ")) and line.strip() not in ("", "-")
                for line in lines)):
            errors.append(f"{path.name}: content must be non-empty '- ' bullets "
                          "without blank lines; indent continuation lines")
            continue
        key = (SECTIONS.index(section), int(match.group(1)),
               int(match.group(3) or 1))
        fragments.append((key, path, lines))
    return sorted(fragments, key=lambda f: f[0]), errors


def insert(changelog, fragments):
    """Return the changelog text with the fragments under [Unreleased]."""
    lines = changelog.split("\n")
    try:
        start = lines.index("## [Unreleased]") + 1
    except ValueError:
        raise SystemExit("CHANGELOG.md has no '## [Unreleased]' heading")
    # The section ends at the next release or at the link references.
    end = next((i for i in range(start, len(lines))
                if lines[i].startswith("## ") or re.match(r"\[[^]]+\]: ",
                                                          lines[i])),
               len(lines))
    body = lines[start:end]

    for index, section in enumerate(SECTIONS):
        new = [line for key, _, text in fragments if key[0] == index
               for line in text]
        if not new:
            continue
        heading = f"### {section}"
        if heading in body:
            # New entries go on top of the ones already there.
            at = body.index(heading) + 1
            while at < len(body) and not body[at]:
                at += 1
            rest = body[at:]
            if rest and not rest[0].startswith("- "):
                new.append("")
            body = body[:body.index(heading) + 1] + [""] + new + rest
        else:
            later = {f"### {s}" for s in SECTIONS[index + 1:]}
            at = next((i for i, line in enumerate(body) if line in later),
                      len(body))
            head, rest = body[:at], body[at:]
            while head and not head[-1]:
                head.pop()
            body = head + ["", heading, ""] + new + [""] + rest

    while body and not body[-1]:
        body.pop()
    return "\n".join(lines[:start] + body + [""] + lines[end:])


def run(root, check):
    directory = root / "changelog.d"
    fragments, errors = read_fragments(directory)
    if errors:
        print("\n".join(f"changelog.d/{e}" for e in errors), file=sys.stderr)
        return 1
    if check:
        print(f"{len(fragments)} changelog fragment(s) ok")
        return 0
    if fragments:
        changelog = root / "CHANGELOG.md"
        text = insert(changelog.read_text(encoding="utf-8"), fragments)
        changelog.write_bytes(text.encode("utf-8"))
        for _, path, _ in fragments:
            path.unlink()
    print(f"assembled {len(fragments)} changelog fragment(s)")
    return 0


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "changelog.d").mkdir()

        def write(name, text):
            (root / name).write_bytes(text.encode("utf-8"))

        write("CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n"
              "### Added\n\n- old a\n\n### Fixed\n\n- old f\n\n"
              "[Unreleased]: url\n")
        write("changelog.d/README.md", "not a fragment\n")
        write("changelog.d/10.added.md", "- ten\n  - nested\n")
        write("changelog.d/9.added.2.md", "- nine, second\n")
        write("changelog.d/9.added.md", "- nine \u03b5\n")
        write("changelog.d/3.changed.md", "- changed\n")
        write("changelog.d/4.documentation.md", "- documented\n")
        assert run(root, check=True) == 0
        assert run(root, check=False) == 0
        result = (root / "CHANGELOG.md").read_text(encoding="utf-8")
        expected = ("# Changelog\n\n## [Unreleased]\n\n"
                    "### Added\n\n- nine \u03b5\n- nine, second\n- ten\n"
                    "  - nested\n- old a\n\n"
                    "### Changed\n\n- changed\n\n"
                    "### Fixed\n\n- old f\n\n"
                    "### Documentation\n\n- documented\n\n"
                    "[Unreleased]: url\n")
        assert result == expected, result
        assert [p.name for p in (root / "changelog.d").iterdir()] == [
            "README.md"]

        for name, text in (("x.added.md", "- a\n"), ("1.new.md", "- a\n"),
                           ("1.added.1.md", "- a\n"), ("1.added.txt", "- a\n"),
                           ("1.added.md", ""), ("1.added.md", "text\n"),
                           ("1.added.md", "- \n"),
                           ("1.added.md", "- a\n\n- b\n"),
                           ("1.added.md", "- a\n## [1.0.0]\n")):
            write(f"changelog.d/{name}", text)
            assert read_fragments(root / "changelog.d")[1], (name, text)
            assert run(root, check=False) == 1
            assert (root / "changelog.d" / name).exists()
            (root / "changelog.d" / name).unlink()
        assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == expected
    print("self-test ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="validate the fragments, change nothing")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(__file__).resolve().parent.parent, args.check)


if __name__ == "__main__":
    sys.exit(main())
