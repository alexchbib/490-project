"""scripts/reproduce.sh explains a missing archive instead of stopping on git's raw error."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "reproduce.sh"


def find_tool(name: str) -> str | None:
    """The tool on PATH, or Git for Windows' copy next to git.exe."""
    found = shutil.which(name)
    if found:
        return found
    git = shutil.which("git")
    candidates = []
    if git:
        root = Path(git).resolve().parent.parent
        candidates.append(root / "usr" / "bin" / f"{name}.exe")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        for sub in ("usr/bin", "cmd"):
            candidates += sorted(Path(local).glob(f"GitHubDesktop/app-*/resources/app/git/{sub}/{name}.exe"))
    return next((str(c) for c in reversed(candidates) if c.exists()), None)


SH = find_tool("sh")
GIT = find_tool("git")


@unittest.skipIf(SH is None, "no POSIX sh available")
class ReproduceWithoutArchiveTests(unittest.TestCase):
    def run_copy(self, make_git_repo: bool) -> tuple[subprocess.CompletedProcess, Path]:
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, True)
        (work / "scripts").mkdir()
        shutil.copy(SCRIPT, work / "scripts" / "reproduce.sh")
        # A stub docker records any call: the script must stop before building anything.
        stubs = work / "stubs"
        stubs.mkdir()
        marker = work / "docker_was_called"
        (stubs / "docker").write_text(f'#!/bin/sh\ntouch "{marker.as_posix()}"\n', encoding="utf-8", newline="\n")
        (stubs / "docker").chmod(0o755)
        env = dict(os.environ)
        path = [str(stubs), str(Path(SH).parent)] + ([str(Path(GIT).parent)] if GIT else [])
        env["PATH"] = os.pathsep.join(path + [env.get("PATH", "")])
        env["GIT_TERMINAL_PROMPT"] = "0"
        if make_git_repo:
            if GIT is None:
                self.skipTest("git not available")
            subprocess.run([GIT, "init", "-q", str(work)], check=True)
        result = subprocess.run([SH, "scripts/reproduce.sh"], cwd=work, env=env, capture_output=True,
                                text=True, timeout=120)
        return result, marker

    def assert_explained(self, result, marker):
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("The pinned collection archive is unavailable", result.stderr)
        self.assertIn("--data-dir", result.stderr)
        self.assertFalse(marker.exists(), "docker must not run without the archive")

    def test_zip_download_without_git_history(self):
        self.assert_explained(*self.run_copy(make_git_repo=False))

    def test_clone_without_access_to_the_archive(self):
        # A repository with no 'origin' remote: the fetch fails like a missing permission would.
        self.assert_explained(*self.run_copy(make_git_repo=True))


if __name__ == "__main__":
    unittest.main()
