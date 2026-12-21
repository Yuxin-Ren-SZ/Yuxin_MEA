#!/usr/bin/env python3
"""Block commits that would publish local paths or private file names.

This repository is public. The check looks only at what a commit *adds* (new
lines, and names of new or renamed files), so files that already contain local
paths can still be edited.

    python scripts/check_private_paths.py                       # staged changes
    python scripts/check_private_paths.py --range origin/dev..dev   # unpushed commits
    python scripts/check_private_paths.py --all                 # every tracked file

Private terms
-------------
Lab, host, user and dataset names must not be listed here, since that would
publish them. Put them in ``<git common dir>/info/private-terms``: one
case-insensitive regex per line, ``#`` for comments. That file cannot be
committed and is shared by every worktree of a clone, but not by other clones.

When a commit is blocked
------------------------
In a terminal you are asked what to do:

* ``r`` replaces the paths/terms in the *staged* version only. The file on disk
  keeps them, so a working config still works. Then run ``git commit`` again.
* ``force`` commits as is.
* anything else stops the commit.

Without a terminal (editor, CI, coding agent) the commit is just blocked. To
force it there, skip this one hook: ``SKIP=private-paths git commit ...``.

Exceptions
----------
End a line with ``allow-private-path`` to accept a generic path match. Private
terms cannot be waived this way.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ALLOW_MARKER = "allow-private-path"

# Placeholders such as /home/user, /home/<name>, /mnt/... and $HOME don't match.
PATH_PATTERNS = [
    re.compile(
        r"(?<![\w.~$})-])/(?:home|Users|mnt|media|Volumes|scratch)/"
        r"(?!(?:user|username|you|me)\b)[A-Za-z0-9_][\w.-]*"
    ),
    re.compile(r"\b[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)(?!(?:user|username|you)\b)\w[\w.-]*"),
    re.compile(r"\b(?:smb|nfs|afp|sftp)://[\w.-]+"),
]
# A whole absolute path, used to replace all of it and not only the matched part.
WHOLE_PATH = re.compile(
    r"(?:(?<![\w.~$})-])/|\b[A-Za-z]:[\\/]|\b(?:smb|nfs|afp|sftp)://)"
    r"[^\s'\"`,;:()\[\]{}<>|]*"
)
PATH_PLACEHOLDER = "/path/to/private"
TERM_PLACEHOLDER = "REDACTED"
NAME_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"(^|/)\.env(?!\.example$)(\.|$)",
        r"\.(pem|key|p12|pfx)$",
        r"(^|/)id_(rsa|dsa|ecdsa|ed25519)$",
        r"(^|/)credentials[^/]*\.json$",
        r"(^|/)settings\.local\.json$",
        r"_(local|nas)\.(json|ya?ml|toml)$",
        r"(^|/)treatment_map\.csv$",
    )
]


class Line(NamedTuple):
    commit: str
    path: str
    number: int
    text: str


class Finding(NamedTuple):
    commit: str
    path: str
    number: int  # 0 = the file name itself
    text: str
    reason: str


def git_bytes(*args: str, stdin: bytes | None = None) -> bytes:
    out = subprocess.run(["git", *args], capture_output=True, input=stdin)
    if out.returncode:
        sys.exit(f"git {args[0]} failed: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout


def git(*args: str) -> str:
    return git_bytes(*args).decode("utf-8", errors="replace")


def load_private_terms() -> list[re.Pattern[str]]:
    path = Path(git("rev-parse", "--git-common-dir").strip()) / "info" / "private-terms"
    if not path.exists():
        print(f"note: {path} not found; checking generic patterns only.", file=sys.stderr)
        return []
    terms = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        term = raw.strip()
        if not term or term.startswith("#"):
            continue
        try:
            terms.append(re.compile(term, re.I))
        except re.error as exc:
            sys.exit(f"{path}:{number}: invalid regex: {exc}")
    return terms


_DIFF_OPTS = [
    "-U0", "-M", "--no-color", "--no-ext-diff", "--no-textconv",
    "--src-prefix=a/", "--dst-prefix=b/",
]
_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_added(diff: str) -> list[Line]:
    """Added lines of a ``-U0`` diff. Hunk sizes are counted, so file content
    that happens to look like a diff header is not mistaken for one."""
    added: list[Line] = []
    commit = path = ""
    old_left = new_left = number = 0
    for line in diff.split("\n"):
        if new_left and line.startswith("+"):
            added.append(Line(commit, path, number, line[1:].rstrip("\r")))
            number += 1
            new_left -= 1
        elif old_left and line.startswith("-"):
            old_left -= 1
        elif line.startswith("\0"):
            commit = line[1:]
        elif line.startswith("+++ "):
            path = line[4:].rstrip("\t").strip('"').removeprefix("b/")
        elif m := _HUNK.match(line):
            old_left = int(m[1] or 1)
            number = int(m[2])
            new_left = int(m[3] or 1)
    return added


def staged_changes(base: str | None = None) -> tuple[list[Line], list[tuple[str, str]]]:
    cmd = ["-c", "core.quotePath=false", "diff", "--cached", *([base] if base else [])]
    names = git(*cmd, "-M", "--name-only", "-z", "--diff-filter=ACR").split("\0")
    return parse_added(git(*cmd, *_DIFF_OPTS)), [("", n) for n in names if n]


def collect_staged() -> tuple[list[Line], list[tuple[str, str]]]:
    lines, names = staged_changes()
    # While concluding a merge, everything from the other branch is staged. Only
    # keep what is new relative to that branch too.
    merge_head = Path(git("rev-parse", "--git-path", "MERGE_HEAD").strip())
    if merge_head.exists():
        for base in merge_head.read_text().split():
            other_lines, other_names = staged_changes(base)
            seen = {(ln.path, ln.text) for ln in other_lines}
            lines = [ln for ln in lines if (ln.path, ln.text) in seen]
            names = [n for n in names if n in other_names]
    return lines, names


def collect_range(rev_range: str) -> tuple[list[Line], list[tuple[str, str]]]:
    """Every commit in the range, since a push publishes intermediate versions."""
    lines = parse_added(git("-c", "core.quotePath=false", "log", "-p", "--format=%x00%h", *_DIFF_OPTS, rev_range, "--"))
    names, commit = [], ""
    log = git("-c", "core.quotePath=false", "log", "-M", "--name-only",
              "--diff-filter=ACR", "--format=%x00%h", rev_range, "--")
    for row in log.split("\n"):
        if row.startswith("\0"):
            commit = row[1:]
        elif row:
            names.append((commit, row))
    return lines, names


def collect_all() -> tuple[list[Line], list[tuple[str, str]]]:
    lines, names = [], []
    for name in filter(None, git("ls-files", "-z").split("\0")):
        names.append(("", name))
        path = Path(name)
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8000]:
            continue
        for number, text in enumerate(data.decode("utf-8", errors="replace").split("\n"), 1):
            lines.append(Line("", name, number, text))
    return lines, names


def scan(lines, names, terms) -> list[Finding]:
    findings = []
    for commit, name in names:
        hit = next((m for p in [*terms, *NAME_PATTERNS] if (m := p.search(name))), None)
        if hit:
            findings.append(Finding(commit, name, 0, name, "private file name"))
    for commit, path, number, text in lines:
        if hit := next((m for p in terms if (m := p.search(text))), None):
            findings.append(Finding(commit, path, number, hit[0], "private term"))
        elif ALLOW_MARKER not in text:
            if hit := next((m for p in PATH_PATTERNS if (m := p.search(text))), None):
                findings.append(Finding(commit, path, number, hit[0], "local path"))
    return findings


def redact(text: str, terms: list[re.Pattern[str]]) -> str:
    """Replace whole paths where possible, then any private term left over."""
    patterns = terms if ALLOW_MARKER in text else [*terms, *PATH_PATTERNS]
    text = WHOLE_PATH.sub(
        lambda m: PATH_PLACEHOLDER if any(p.search(m[0]) for p in patterns) else m[0], text
    )
    for term in terms:
        text = term.sub(TERM_PLACEHOLDER, text)
    return text


def redact_staged(findings: list[Finding], terms: list[re.Pattern[str]]) -> None:
    """Rewrite the flagged lines in the index. Files on disk are not touched."""
    by_path: dict[str, set[int]] = {}
    for f in findings:
        if f.number:
            by_path.setdefault(f.path, set()).add(f.number)
    for path, numbers in by_path.items():
        entry = git("ls-files", "-s", "-z", "--", f":(literal){path}").split("\0")[0]
        if not entry:
            continue  # unusual quoted name: the re-scan keeps the commit blocked
        mode, blob = entry.split()[:2]
        # surrogateescape round-trips bytes that are not valid UTF-8.
        rows = git_bytes("cat-file", "blob", blob).decode("utf-8", "surrogateescape").split("\n")
        for n in numbers:
            rows[n - 1] = redact(rows[n - 1], terms)
        data = "\n".join(rows).encode("utf-8", "surrogateescape")
        new = git_bytes("hash-object", "-w", "--stdin", stdin=data).decode().strip()
        git("update-index", "--cacheinfo", f"{mode},{new},{path}")


def open_terminal():
    """The user's terminal, or None when nobody is there to answer.

    Git and pre-commit take over stdin/stdout, so /dev/tty is used directly. A
    coding agent can share the user's terminal without the user being at the
    prompt, and reading from a background process would hang.
    """
    if os.environ.get("CI") or os.environ.get("CLAUDECODE"):
        return None
    try:
        tty = open("/dev/tty", "r+b", buffering=0)
    except OSError:
        return None
    try:
        if os.tcgetpgrp(tty.fileno()) == os.getpgrp():
            return tty
    except OSError:
        pass
    tty.close()
    return None


def ask(tty, findings: list[Finding], lines: list[Line], can_redact: bool,
        terms: list[re.Pattern[str]]) -> str:
    """Show the findings on the terminal; return "redact", "force" or "stop"."""
    def say(msg: str) -> None:
        tty.write((msg + "\n").encode("utf-8", "replace"))

    text = {(ln.path, ln.number): ln.text for ln in lines}
    say(f"\n\n{len(findings)} private path/name finding(s) in this commit. This repo is public.\n")
    for f in findings:
        if not f.number:
            say(f"  {f.path}\n      {f.reason} (rename or unstage it yourself)")
            continue
        old = text[f.path, f.number].strip()
        say(f"  {f.path}:{f.number}: {f.reason}\n    - {old[:200]}")
        if can_redact:
            say(f"    + {redact(old, terms)[:200]}")
    say("")
    if can_redact:
        say("  r      remove: commit the '+' version; your files on disk stay unchanged")
    elif any(f.number for f in findings):
        say("  (remove is not available with 'git commit -a' or 'git commit <file>':")
        say("   use 'git add' and a plain 'git commit')")
    say("  force  commit as is, publishing the above on the next push")
    say("  Enter  stop")
    tty.write(b"> ")
    answer = tty.readline().decode("utf-8", "replace").strip().lower()
    if answer == "force":
        return "force"
    return "redact" if can_redact and answer in ("r", "remove") else "stop"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Find local paths and private names.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--range", metavar="A..B", help="scan every commit in a range")
    mode.add_argument("--all", action="store_true", help="scan all tracked files")
    args = ap.parse_args(argv)

    # Diffs report paths from the repo root, so work from there.
    os.chdir(git("rev-parse", "--show-toplevel").strip())

    if args.range:
        lines, names = collect_range(args.range)
    elif args.all:
        lines, names = collect_all()
    else:
        lines, names = collect_staged()

    terms = load_private_terms()
    findings = scan(lines, names, terms)

    staged_mode = not (args.range or args.all)
    if findings and staged_mode and (tty := open_terminal()):
        # 'git commit -a' and 'git commit <file>' use a temporary index that git
        # drops when the hook fails, so an edit there would be lost.
        index = os.path.basename(os.environ.get("GIT_INDEX_FILE", "index"))
        can_redact = index == "index" and any(f.number for f in findings)
        with tty:
            choice = ask(tty, findings, lines, can_redact, terms)
        if choice == "force":
            print("Private path check overridden by the user.")
            return 0
        if choice == "redact":
            redact_staged(findings, terms)
            findings = scan(*collect_staged(), terms)
            if not findings:
                print("Removed from the staged version; files on disk are unchanged.\n"
                      "Run 'git commit' again to commit it.")
                return 1  # pre-commit stops a commit whose staged content changed
            print("Still found after removing what could be removed:")

    for f in findings:
        where = f"{f.commit + ' ' if f.commit else ''}{f.path}{f':{f.number}' if f.number else ''}"
        print(f"{where}: {f.reason}: {f.text}")
    if findings:
        print(
            f"\n{len(findings)} private path/name finding(s). This repo is public: use a "
            "relative path, a config value or a placeholder such as /path/to/data.\n"
            f"If a generic path is harmless, end its line with '{ALLOW_MARKER}'."
        )
        if staged_mode:
            print("To commit anyway (repo owner's decision, not an agent's): "
                  "SKIP=private-paths git commit ...")
    return bool(findings)


if __name__ == "__main__":
    raise SystemExit(main())
