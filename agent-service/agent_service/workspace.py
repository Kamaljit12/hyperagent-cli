"""
Per-task workspace manager.

Each task gets an isolated directory:
  {WORKSPACE_BASE_DIR}/{task_id}/repo/   ← git worktree or clone

Large / repeat repos use a shared bare-repo cache:
  {REPO_CACHE_DIR}/{repo_slug}/          ← bare clone, updated with fetch
  Worktrees are added from the cache for each task, then removed on cleanup.
"""

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path

from .config import settings

log = logging.getLogger(__name__)


def _repo_slug(repo_url: str) -> str:
    return hashlib.sha256(repo_url.encode()).hexdigest()[:16]


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command {' '.join(cmd)} failed:\n{result.stderr}"
        )


class WorkspaceManager:
    def __init__(self):
        self.base = Path(settings.workspace_base_dir)
        self.cache = Path(settings.repo_cache_dir)

    def workspace_path(self, task_id: str) -> Path:
        return self.base / task_id

    def repo_path(self, task_id: str) -> Path:
        return self.workspace_path(task_id) / "repo"

    def _bare_cache_path(self, repo_url: str) -> Path:
        return self.cache / _repo_slug(repo_url)

    def setup(self, task_id: str, repo_url: str, base_branch: str) -> Path:
        """
        Clone or update the repo into an isolated workspace.
        Uses a bare-repo cache + git worktree for repos already cached,
        shallow clone for first-time repos.
        Returns the path to the checked-out working tree.
        """
        self.base.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        ws = self.workspace_path(task_id)
        ws.mkdir(parents=True, exist_ok=True)
        repo_dir = self.repo_path(task_id)
        bare = self._bare_cache_path(repo_url)

        # Remove stale worktree dir from any previous failed run, then prune
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
            log.info("[%s] Removed stale worktree dir %s", task_id, repo_dir)
        try:
            _run(["git", "worktree", "prune"], cwd=bare)
        except Exception:
            pass  # prune is best-effort

        if bare.exists():
            # Update the shared cache then add a worktree.
            # After fetch, FETCH_HEAD points to the fetched commit — use it
            # instead of origin/<branch> which doesn't exist in bare repos.
            log.info("[%s] Updating bare cache for %s", task_id, repo_url)
            _run(["git", "fetch", "--depth=1", "origin", base_branch], cwd=bare)
            log.info("[%s] Adding worktree at %s", task_id, repo_dir)
            _run(
                ["git", "worktree", "add", "--detach", str(repo_dir), "FETCH_HEAD"],
                cwd=bare,
            )
        else:
            # First time: shallow partial clone into bare cache.
            # In a bare clone, branches are at refs/heads/<branch>, not
            # refs/remotes/origin/<branch>, so use HEAD which always resolves.
            log.info("[%s] Bare-cloning %s", task_id, repo_url)
            _run([
                "git", "clone", "--bare", "--depth=1",
                "--filter=blob:none",
                f"--branch={base_branch}",
                repo_url, str(bare),
            ])
            _run(
                ["git", "worktree", "add", "--detach", str(repo_dir), "HEAD"],
                cwd=bare,
            )

        log.info("[%s] Workspace ready at %s", task_id, repo_dir)
        return repo_dir

    def cleanup(self, task_id: str, repo_url: str) -> None:
        """Remove the worktree and task workspace directory."""
        bare = self._bare_cache_path(repo_url)
        repo_dir = self.repo_path(task_id)

        if bare.exists() and repo_dir.exists():
            try:
                _run(["git", "worktree", "remove", "--force", str(repo_dir)], cwd=bare)
            except Exception as exc:
                log.warning("[%s] Worktree remove failed: %s", task_id, exc)

        self.base.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        ws = self.workspace_path(task_id)
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)
            log.info("[%s] Workspace cleaned up", task_id)
