"""Git awareness: the verbs a coding agent actually needs, guarded.

Copilot-style flows lean on git for three things: knowing what changed
(``status``/``diff``/``log``), recording work (``commit``), and undoing a bad
edit (``restore``). The destructive verbs (``reset --hard``, ``clean -f``,
force-push) are gated in :mod:`tools_safety` so "fix everything" can never
become "discard everything".
"""
from __future__ import annotations

import subprocess
from typing import List, Optional

from config import PROJECT_ROOT
from tools_safety import git_guard

#: What ``git rev-parse --is-inside-work-tree`` prints inside a real checkout.
_TRUTHY = {"true", "1", "yes"}


def _in_work_tree() -> bool:
    """Is ``PROJECT_ROOT`` inside a git work tree?

    THE SIDECAR HAS NO CHECKOUT, and that is by design: it mounts the
    deployment directory READ-ONLY and ships no ``.git``. Every git verb there
    answers

        exit=128 [stderr] fatal: not a git repository ...

    Measured across 203 scheduled passes (2026-11-27T09  ->  2026-12-03T20):
    ``git_status`` was called **4 times and failed 4 times -- 100%**, and
    ``git_diff``/``git_log``/``git_commit`` were called **zero** times in the
    same window. So the discipline :mod:`prompts` demands -- "git_status
    before your first edit, git_diff after your last" -- was not merely
    failing, it was ABANDONED after the first try. The cost is not the four
    turns; it is that no pass in that window read the diff it had produced.

    A missing repository is not a broken tool, and it must not be reported as
    a crash: the answer is a refusal that names the tree and says what to use
    instead, so a pass stops asking and the console stops painting a warning
    on a correct answer.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=10)
    except Exception:  # noqa: BLE001 -- no git binary: same answer as no repo
        return False
    return (proc.returncode == 0
            and (proc.stdout or "").strip().lower() in _TRUTHY)


def _no_repo(verb: str) -> str:
    """Why a git verb cannot run here, and what to use instead.

    Worded as ``REFUSED`` on purpose: :func:`session._failed` treats ERROR /
    TIMEOUT / NOT FOUND / DECLINED as failures but not a refusal, because the
    tool DID answer the question it was asked ("is there anything staged?"
    -> "there is no checkout"). Scoring it as a failure inflated the warning
    markers on runs that were doing exactly what their brief said.
    """
    return (
        f"REFUSED git {verb}: {PROJECT_ROOT} is not a git work tree.\n"
        f"This deployment mounts the project READ-ONLY and ships no .git, so "
        f"nothing here can be staged, diffed, committed or restored. That is "
        f"the environment, not a failed command -- do not retry it.\n"
        f"To change deployed files, stage a deploy_request (the host applier "
        f"mirrors accepted payloads into git). Keep findings with memory_append."
    )


def _git(args: List[str], timeout: int = 60) -> str:
    ok, why = git_guard(" ".join(args))
    if not ok:
        return why
    if not _in_work_tree():
        return _no_repo(" ".join(args))
    try:
        proc = subprocess.run(["git", *args], cwd=str(PROJECT_ROOT),
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout}s: git {' '.join(args)}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR running git: {type(exc).__name__}: {exc}"
    out = proc.stdout or ""
    if proc.stderr:
        out += ("\n" if out else "") + "[stderr]\n" + proc.stderr
    return f"exit={proc.returncode}\n{out.strip() or '(no output)'}"


def git_status() -> str:
    """Working-tree state: branch, staged/unstaged/untracked files.

    Run this BEFORE editing anything so you know the starting point, and
    after edits so the diff you describe is the diff that exists.
    """
    return _git(["status", "--short", "--branch"])


def git_diff(staged: bool = False, path: str = "") -> str:
    """The current diff. ``staged=True`` limits to the index; ``path`` scopes
    to one file. Use after editing to verify WHAT changed, not just that
    something did."""
    args = ["diff"]
    if staged:
        args.append("--cached")
    if path:
        args += ["--", path]
    return _git(args)


def git_log(limit: int = 15, path: str = "") -> str:
    """Recent commits (oneline + date). Use to find the last known-good
    revision before rolling a file back."""
    args = ["log", f"--max-count={max(1, int(limit))}",
            "--pretty=%h %ad %s", "--date=short"]
    if path:
        args += ["--", path]
    return _git(args)


def git_show(revision: str, path: str = "") -> str:
    """Show one commit (or ``rev:path`` for a file at a revision)."""
    args = ["show", "--stat", "--patch", revision]
    if path:
        args += ["--", path]
    return _git(args)


def git_commit(message: str, paths: Optional[List[str]] = None) -> str:
    """Stage ``paths`` (or everything when omitted) and commit.

    Committing is a CAUTION-class action: it is recorded and narrated but not
    refused. Write a message that says WHY, not just WHAT.
    """
    if not (message or "").strip():
        return "REFUSED: empty commit message."
    if paths:
        staged = _git(["add", "--", *paths])
    else:
        staged = _git(["add", "-A"])
    if staged.startswith(("REFUSED", "ERROR", "TIMEOUT")):
        return staged
    return _git(["commit", "-m", message])


def git_restore(path: str, from_revision: str = "HEAD") -> str:
    """Roll ONE file back to a revision (default HEAD) -- the safe undo.

    This is the recovery path the safety rails point at after three failed
    edits of the same file. It discards that file's uncommitted changes, so
    it is reported as a caution, never run silently.
    """
    if not (path or "").strip():
        return "REFUSED: git_restore needs a path."
    return _git(["restore", "--source", from_revision, "--", path])
