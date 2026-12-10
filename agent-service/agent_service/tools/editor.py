"""
Syntax-safe file editor.

All writes:
  1. Save a snapshot for rollback.
  2. Apply the change.
  3. Validate syntax with tree-sitter (for supported languages).
  4. Roll back and raise on syntax error.
"""

import hashlib
import logging
import shutil
import tempfile
from pathlib import Path

from .ast_reader import _detect_language, _get_parser

log = logging.getLogger(__name__)


def _snapshot_dir() -> Path:
    primary = Path.home() / ".hyperagent" / "snapshots"
    try:
        primary.mkdir(parents=True, exist_ok=True)
        probe = primary / ".write_probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return primary
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "hyperagent_snapshots"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _snapshot_path(file_path: Path) -> Path:
    resolved = str(file_path.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:24]
    return _snapshot_dir() / f"{digest}_{file_path.name}.snap"


def _validate_syntax(file_path: Path, source: str) -> tuple[bool, str]:
    """Return (ok, error_message). Always passes for unsupported languages."""
    lang = _detect_language(str(file_path))
    parser = _get_parser(lang) if lang else None
    if parser is None:
        return True, ""
    tree = parser.parse(source.encode())
    if tree.root_node.has_error:
        return False, f"Syntax error in {file_path} after edit"
    return True, ""


def replace_lines(
    file_path: str | Path,
    start_line: int,
    end_line: int,
    new_content: str,
) -> str:
    """
    Replace lines [start_line, end_line] (1-indexed, inclusive) with new_content.
    Returns the full new file content on success.
    Raises ValueError on syntax error (original file is preserved).
    """
    path = Path(file_path)
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)

    before = lines[:start_line - 1]
    after = lines[end_line:]
    replacement = new_content if new_content.endswith("\n") else new_content + "\n"

    new_source = "".join(before) + replacement + "".join(after)

    ok, err = _validate_syntax(path, new_source)
    if not ok:
        raise ValueError(err)

    # Save snapshot before writing (outside workspace)
    snap = _snapshot_path(path)
    snap.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, snap)

    path.write_text(new_source, encoding="utf-8")
    log.info("Edited %s lines %d–%d (%d bytes)", path, start_line, end_line, len(new_source))
    return new_source


def create_file(file_path: str | Path, content: str) -> None:
    """Create or overwrite a file, saving a .snap backup if it already exists and validating syntax."""
    path = Path(file_path)

    ok, err = _validate_syntax(path, content)
    if not ok:
        raise ValueError(err)

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        snap = _snapshot_path(path)
        snap.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, snap)
    path.write_text(content, encoding="utf-8")
    log.info("Created %s (%d bytes)", path, len(content))


def delete_file(file_path: str | Path) -> None:
    path = Path(file_path)
    snap = _snapshot_path(path)
    snap.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, snap)      # snapshot before delete
    path.unlink()
    log.info("Deleted %s (snapshot kept at %s)", path, snap)


def rollback(file_path: str | Path) -> bool:
    """Restore from snapshot. Returns True if snapshot existed."""
    path = Path(file_path)
    snap = _snapshot_path(path)
    if snap.exists():
        shutil.copy2(snap, path)
        snap.unlink()
        log.info("Rolled back %s from snapshot", path)
        return True
    return False


def read_file(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{file_path} not found")
    return path.read_text(encoding="utf-8", errors="ignore")


def cleanup_snapshots(root_dir: str | Path) -> int:
    """Remove any leftover .snap backup files under root_dir (excluding .git)."""
    root = Path(root_dir)
    removed = 0
    if not root.exists():
        return 0
    for snap in root.rglob("*.snap"):
        if ".git" in snap.parts:
            continue
        try:
            snap.unlink()
            removed += 1
        except OSError as exc:
            log.warning("Could not remove snapshot %s: %s", snap, exc)
    return removed
