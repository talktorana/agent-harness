#!/usr/bin/env python3
"""REGRESSION: a git verb in a tree with no repository must ANSWER, not crash.

Measured across 203 scheduled passes (2026-11-27T09 -> 2026-12-03T20) on the
sidecar, where ``PROJECT_ROOT`` is a READ-ONLY project mount that ships no
``.git``.

  * ``git_status`` was called **4 times and failed 4 times -- 100%**, each
    returning the bare shell fatal

        exit=128
        [stderr] fatal: not a git repository (or any parent up to mount point)
        Stopping at filesystem boundary ...

  * ``git_diff`` / ``git_log`` / ``git_commit`` were called **zero** times in
    the same window.

So the harness PROMPT told every run "Run `git_status` before your first edit
and `git_diff` after your last one" in an environment where that is
impossible. The defect is not the four wasted turns -- it is that the
instruction was silently abandoned after the first try, so no pass in that
window ever read the diff it had produced, while the console painted a
failure marker on a call that had correctly answered the only question it
could be asked.

The fix has two halves, and the second is why this test exists:
  1. ``tools_git._git`` refuses with a REASON that names the tree and says
     what to use instead (``deploy_request`` / ``memory_*``);
  2. ``prompts.SYSTEM`` no longer demands the impossible action.

Both are asserted below, because fixing only the tool leaves the prompt
producing the same useless call every pass.

    python -m unittest test_git_no_repo
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prompts            # noqa: E402
import session            # noqa: E402
import tools_git          # noqa: E402

CHECKOUT = Path(__file__).resolve().parent


def _non_repo_dir() -> str:
    """A directory that is NOT inside any git work tree.

    A bare temp dir is not automatically safe: if the system temp root ever
    sits inside a checkout, git would find THAT repo and the test would pass
    for the wrong reason. Assert the property instead of assuming it.
    """
    path = tempfile.mkdtemp(prefix="nogit-")
    try:
        proc = __import__("subprocess").run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=path, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            raise unittest.SkipTest(
                f"{path} is inside a git work tree; nothing to test")
    except FileNotFoundError:
        raise unittest.SkipTest("git is not installed")
    return path


class NonRepoAnswersTest(unittest.TestCase):
    """The refusal half: the tool explains itself instead of echoing a fatal."""

    def setUp(self):
        self.tmp = _non_repo_dir()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        patcher = mock.patch.object(tools_git, "PROJECT_ROOT", Path(self.tmp))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_status_refuses_with_a_reason(self):
        out = tools_git.git_status()
        self.assertTrue(out.startswith("REFUSED git status"),
                        f"must be a refusal, got: {out[:80]!r}")
        self.assertIn("not a git work tree", out)
        self.assertIn(self.tmp, out,
                      "the refusal must name the tree it looked at")

    def test_the_raw_fatal_is_gone(self):
        """The old answer was `exit=128` + a git fatal. That is a dead end."""
        out = tools_git.git_status()
        self.assertFalse(out.lstrip().startswith("exit=128"),
                         "a bare shell fatal is what made passes give up")
        self.assertNotIn("fatal: not a git repository", out)

    def test_refusal_says_what_to_use_instead(self):
        out = tools_git.git_status()
        self.assertIn("deploy_request", out,
                      "the reader must be told the supported path")
        self.assertIn("memory_append", out)

    def test_refusal_tells_the_reader_not_to_retry(self):
        out = tools_git.git_status()
        self.assertIn("do not retry", out,
                      "without this the next pass repeats the call")

    def test_a_refusal_is_not_scored_as_a_failure(self):
        """``session._failed`` paints the warning markers the pass counts.

        A missing checkout is not a broken tool, so it must not inflate the
        failure count a pass uses to judge its own efficiency.
        """
        out = tools_git.git_status()
        self.assertFalse(session._failed(out),
                         "a refusal is an answer, not a crash")

    def test_every_git_verb_refuses_the_same_way(self):
        for out in (tools_git.git_diff(),
                    tools_git.git_log(),
                    tools_git.git_show("HEAD"),
                    tools_git.git_restore("somefile.py")):
            self.assertTrue(out.startswith("REFUSED git "),
                            f"unexpected answer: {out[:70]!r}")
            self.assertIn("not a git work tree", out)

    def test_a_write_verb_does_not_reach_the_shell(self):
        """git_commit must not run `git add -A` against a non-repo."""
        out = tools_git.git_commit("should never land")
        self.assertTrue(out.startswith("REFUSED git "), out[:80])
        self.assertIn("not a git work tree", out)

    def test_probe_itself_says_no(self):
        self.assertFalse(tools_git._in_work_tree())


class RealRepoStillWorksTest(unittest.TestCase):
    """The other half: the guard must not break a tree that IS a checkout."""

    def test_checkout_is_detected(self):
        with mock.patch.object(tools_git, "PROJECT_ROOT", CHECKOUT):
            self.assertTrue(tools_git._in_work_tree(),
                            "this harness checkout has a .git; the probe must "
                            "see it, or the guard eats every real git call")

    def test_status_still_returns_git_output(self):
        with mock.patch.object(tools_git, "PROJECT_ROOT", CHECKOUT):
            out = tools_git.git_status()
        self.assertTrue(out.startswith("exit="), out[:80])
        self.assertNotIn("not a git work tree", out)


class PromptNoLongerDemandsTheImpossibleTest(unittest.TestCase):
    """The prompt half. Fixing only the tool leaves the same call every pass."""

    def test_prompt_describes_the_read_only_mount(self):
        self.assertIn("not a git work tree", prompts.SYSTEM,
                      "the prompt must tell a run what that answer means")

    def test_prompt_names_the_supported_fallback(self):
        self.assertIn("deploy_request", prompts.SYSTEM)

    def test_prompt_no_longer_issues_the_unconditional_order(self):
        old = ("Run `git_status` before your first edit and `git_diff` after "
               "your last one.")
        self.assertNotIn(old, prompts.SYSTEM,
                         "this sentence is what made a sidecar pass call a "
                         "verb that cannot work")

    def test_prompt_still_keeps_the_destructive_git_warning(self):
        for phrase in ("reset --hard", "clean -f", "force-push"):
            self.assertIn(phrase, prompts.SYSTEM,
                          "the safety text must survive the rewording")


if __name__ == "__main__":
    unittest.main(verbosity=2)