"""scripts/check_private_paths.py: blocks new local paths, ignores old ones."""
from __future__ import annotations

import os
import pty
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_private_paths.py"
# Built at runtime so this file does not trip the check itself.
LOCAL = "/" + "mnt/disk9/lab/data"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    for var in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
        monkeypatch.delenv(var, raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "t")
    git(root, "config", "user.email", "t@example.com")
    (root / ".git" / "info").mkdir(exist_ok=True)
    (root / ".git" / "info" / "private-terms").write_text("# comment\n\nsecretlab\n")
    commit(root, "old.txt", f"root = {LOCAL}\n")
    return root


def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True)


def stage(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git(root, "add", "-f", name)


def commit(root, name, text):
    stage(root, name, text)
    git(root, "commit", "-qm", name)


def check(cwd, *args):
    r = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode in (0, 1) and not r.stderr.startswith("Traceback"), r.stderr
    return r.returncode, r.stdout


@pytest.mark.parametrize("text", [
    f"x = '{LOCAL}'",
    "/" + "home/alice/code",
    "file:///" + "Users/alice/code",
    "C:" + r"\Users\alice\code",
    '"C:' + r'\\Users\\alice"',
    "smb:" + "//server1/share",
    "contact SecretLab",
])
def test_blocks_added_line(repo, text):
    stage(repo, "new.txt", f"ok\n{text}\n")
    code, out = check(repo)
    assert code == 1 and "new.txt:2:" in out


@pytest.mark.parametrize("text", [
    "/path/to/data", "/" + "home/user/x", "/" + "mnt/...", "/" + "home/<name>/x",
    "docs/media/figure", "https://example.com/home/page",
    f"{LOCAL}  # allow-private-path",
])
def test_allows_harmless_line(repo, text):
    stage(repo, "new.txt", text + "\n")
    assert check(repo) == (0, "")


def test_marker_does_not_waive_private_terms(repo):
    stage(repo, "new.txt", "secretlab  # allow-private-path\n")
    assert check(repo)[0] == 1


def test_editing_a_file_with_an_old_path_is_allowed(repo):
    stage(repo, "old.txt", f"root = {LOCAL}\nmore = 1\n")
    assert check(repo) == (0, "")


@pytest.mark.parametrize("name", [
    ".env", "a/id_rsa", "run_local.json", "x/SecretLab_run.txt", "with space secretlab.txt",
])
def test_blocks_new_file_name(repo, name):
    stage(repo, name, "")
    assert check(repo)[0] == 1


def test_rename_into_private_name_is_blocked(repo):
    git(repo, "mv", "old.txt", "secretlab.txt")
    assert check(repo)[0] == 1


def test_content_that_looks_like_a_diff_header(repo):
    stage(repo, "new.txt", f"++ b/fake\n@@ -1 +1 @@\n{LOCAL}\n")
    code, out = check(repo)
    assert code == 1 and "new.txt:3:" in out


def test_range_finds_a_path_that_a_later_commit_removed(repo):
    commit(repo, "a.txt", LOCAL + "\n")
    commit(repo, "a.txt", "clean\n")
    assert check(repo, "--range", "HEAD~2..HEAD")[0] == 1
    assert check(repo, "--range", "HEAD~1..HEAD") == (0, "")


def test_all_reports_old_paths(repo):
    code, out = check(repo, "--all")
    assert code == 1 and "old.txt:1:" in out


def test_merge_reports_only_lines_new_to_both_sides(repo):
    commit(repo, "c.txt", "base\n")
    git(repo, "checkout", "-qb", "other")
    commit(repo, "c.txt", "other\n")
    commit(repo, "theirs.txt", LOCAL + "\n")
    git(repo, "checkout", "-q", "main")
    commit(repo, "c.txt", "main\n")
    git(repo, "merge", "other", check=False)
    stage(repo, "c.txt", "resolved\n")
    assert check(repo) == (0, "")
    stage(repo, "c.txt", f"resolved {LOCAL}\n")
    assert check(repo)[0] == 1


def test_private_terms_apply_in_a_linked_worktree(repo, tmp_path):
    git(repo, "worktree", "add", "-q", str(tmp_path / "wt"))
    stage(tmp_path / "wt", "new.txt", "secretlab\n")
    assert check(tmp_path / "wt")[0] == 1


def answer(cwd, reply, **env):
    """Run the check on a pseudo-terminal, as a person at a shell would see it."""
    full_env = {k: v for k, v in os.environ.items() if k not in ("CI", "CLAUDECODE")} | env
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execve(sys.executable, [sys.executable, str(SCRIPT)], full_env)
    os.write(fd, reply.encode() + b"\n")
    out = b""
    try:
        while chunk := os.read(fd, 4096):
            out += chunk
    except OSError:  # Linux reports EIO once the child closes the terminal
        pass
    os.close(fd)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), out.decode()


def test_prompt_remove_changes_only_the_staged_copy(repo):
    text = f'{{"keep": "/usr/bin",\r\n "root": "{LOCAL}/run1", "by": "SecretLab"}}\n'
    with open(repo / "cfg é.json", "w", newline="") as fh:
        fh.write(text)
    git(repo, "add", "-A")
    code, out = answer(repo, "r")
    assert code == 1 and "Run 'git commit' again" in out
    staged = subprocess.run(["git", "show", ":cfg é.json"], cwd=repo, capture_output=True).stdout
    assert staged.decode() == (
        '{"keep": "/usr/bin",\r\n "root": "/path/to/private", "by": "REDACTED"}\n')
    assert (repo / "cfg é.json").read_bytes().decode() == text
    assert check(repo) == (0, "")


def test_prompt_remove_leaves_old_lines_alone(repo):
    stage(repo, "old.txt", f"root = {LOCAL}\nnew = {LOCAL}\n")
    answer(repo, "r")
    assert git(repo, "show", ":old.txt").stdout == f"root = {LOCAL}\nnew = /path/to/private\n"


def test_prompt_force_and_stop(repo):
    stage(repo, "new.txt", LOCAL + "\n")
    assert answer(repo, "force")[0] == 0
    for reply in ("", "f", "y"):
        assert answer(repo, reply)[0] == 1
    assert git(repo, "show", ":new.txt").stdout == LOCAL + "\n"


def test_prompt_remove_cannot_fix_a_file_name(repo):
    stage(repo, "secretlab.txt", LOCAL + "\n")
    code, out = answer(repo, "r")
    assert code == 1 and "Still found" in out


def test_prompt_does_not_offer_remove_on_a_temporary_index(repo):
    stage(repo, "new.txt", LOCAL + "\n")
    lock = repo / ".git" / "index.lock"
    lock.write_bytes((repo / ".git" / "index").read_bytes())
    code, out = answer(repo, "r", GIT_INDEX_FILE=str(lock))
    assert code == 1 and "not available" in out


@pytest.mark.parametrize("var", ["CI", "CLAUDECODE"])
def test_no_prompt_for_ci_or_agents(repo, var):
    stage(repo, "new.txt", LOCAL + "\n")
    code, out = answer(repo, "force", **{var: "1"})
    assert code == 1 and "SKIP=private-paths" in out
