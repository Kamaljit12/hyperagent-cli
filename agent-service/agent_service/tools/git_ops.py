"""
GitPython-based git operations tool.

Protected branches (main, master, production, release/*) can never
be pushed to — the tool raises immediately.
"""

import logging
import re
from pathlib import Path

import git

log = logging.getLogger(__name__)

_PROTECTED = re.compile(r"^(main|master|production|release/.+)$")


def _repo(repo_path: str | Path) -> git.Repo:
    return git.Repo(str(repo_path))


def create_branch(repo_path: str | Path, branch_name: str, base_branch: str) -> str:
    """Create and checkout a new branch from the current HEAD. Returns branch name.

    The worktree is already checked out at the right commit (FETCH_HEAD /
    HEAD from the bare-repo cache), so there is no need to re-fetch or
    reference origin/<branch> which does not exist in bare-repo worktrees.
    """
    repo = _repo(repo_path)

    if _PROTECTED.match(branch_name):
        raise ValueError(f"Cannot create protected branch name: {branch_name}")

    # On a retry the branch may already exist locally — reset it to current HEAD
    if branch_name in repo.heads:
        repo.heads[branch_name].set_commit("HEAD")
        repo.heads[branch_name].checkout()
    else:
        new_branch = repo.create_head(branch_name, "HEAD")
        new_branch.checkout()

    log.info("Created branch %s from HEAD (%s)", branch_name, base_branch)
    return branch_name


def get_diff(repo_path: str | Path) -> str:
    """Return the unified diff of all staged + unstaged changes."""
    repo = _repo(repo_path)
    staged = repo.git.diff("--cached")
    unstaged = repo.git.diff()
    return "\n".join(filter(None, [staged, unstaged]))


def _ensure_git_identity(repo: git.Repo) -> None:
    """Ensure local git user.name and user.email exist so commits never fail in containers."""
    reader = repo.config_reader()
    has_name = reader.has_option("user", "name")
    has_email = reader.has_option("user", "email")
    if not has_name or not has_email:
        with repo.config_writer() as writer:
            if not has_name:
                writer.set_value("user", "name", "Agent Service")
            if not has_email:
                writer.set_value("user", "email", "agent@hypercoder.local")


def commit_all(repo_path: str | Path, message: str) -> str:
    """Stage all modified/new files and commit. Returns the commit SHA."""
    from .editor import cleanup_snapshots

    cleanup_snapshots(repo_path)
    repo = _repo(repo_path)
    _ensure_git_identity(repo)
    repo.git.add("-A")

    if repo.head.is_valid() and not repo.index.diff("HEAD") and not repo.untracked_files:
        log.info("Nothing to commit in %s", repo_path)
        return repo.head.commit.hexsha

    commit = repo.index.commit(message)
    log.info("Committed %s: %s", commit.hexsha[:8], message[:60])
    return commit.hexsha


def push_branch(repo_path: str | Path, branch_name: str, github_token: str, repo_url: str) -> str:
    """
    Push branch_name to origin. Injects the GitHub token into the remote URL.
    Returns the remote URL (without the token) for display.
    """
    if _PROTECTED.match(branch_name):
        raise ValueError(f"Push to protected branch '{branch_name}' is blocked.")

    repo = _repo(repo_path)

    # Build authenticated remote URL
    if "https://" in repo_url:
        if not github_token:
            raise ValueError("GITHUB_TOKEN is required to push over HTTPS.")
        auth_url = repo_url.replace("https://", f"https://x-access-token:{github_token}@")
    else:
        auth_url = repo_url  # SSH keys — token not needed

    origin = repo.remotes["origin"]
    origin.set_url(auth_url)

    # Force-push: agent fix branches may already exist on the remote from a
    # previous failed attempt. They are agent-owned (task_id in the name) and
    # never have human commits, so force-push is always safe.
    origin.push(refspec=f"{branch_name}:{branch_name}", force=True)

    # Remove token from stored URL immediately
    origin.set_url(repo_url)

    log.info("Pushed branch %s to origin", branch_name)
    return repo_url


def diff_summary(repo_path: str | Path) -> str:
    """Return a compact summary of changed files and line counts."""
    repo = _repo(repo_path)
    try:
        stat = repo.git.diff("HEAD~1", "--stat")
        return stat
    except git.GitCommandError:
        return repo.git.diff("--stat")


def git_status_summary(repo_path: str | Path) -> dict:
    """Return branch, modified/staged files, and untracked files."""
    repo = _repo(repo_path)
    try:
        branch = repo.active_branch.name
    except Exception:
        branch = "HEAD (detached)"
    staged = [d.a_path for d in repo.index.diff("HEAD")] if repo.head.is_valid() else []
    modified = [d.a_path for d in repo.index.diff(None)]
    untracked = [f for f in repo.untracked_files if not f.endswith(".snap")]
    return {
        "branch": branch,
        "staged": staged[:100],
        "modified": modified[:100],
        "untracked": untracked[:100],
        "clean": not (staged or modified or untracked),
    }


def git_log_summary(repo_path: str | Path, limit: int = 10) -> list[dict]:
    """Return recent git commits (sha, author, message, date)."""
    repo = _repo(repo_path)
    cap = max(1, min(int(limit or 10), 30))
    if not repo.head.is_valid():
        return []
    commits = []
    for c in repo.iter_commits(max_count=cap):
        commits.append({
            "sha": c.hexsha[:8],
            "author": str(c.author.name or ""),
            "date": c.committed_datetime.strftime("%Y-%m-%d %H:%M"),
            "message": str(c.message or "").strip().splitlines()[0][:120],
        })
    return commits
