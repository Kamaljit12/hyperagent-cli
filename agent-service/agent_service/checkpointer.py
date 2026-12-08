"""
LangGraph checkpoint management.

Uses SqliteSaver backed by a file on the persistent /workspaces Docker volume.
Each agent session is identified by a thread_id:
  - Architect:  "analyze-{issue_id}"
  - Coder:      "execute-{issue_id}"

Checkpoints are saved automatically after each node completes.
On retry, LangGraph resumes from the last completed node.
Checkpoints are deleted:
  - On successful job completion (by the terminal node)
  - On explicit "Restart from scratch" (via DELETE /agent/checkpoints/{thread_id})
"""

import logging
import os
import sqlite3
import tempfile
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import settings

log = logging.getLogger(__name__)


def _resolve_db_path() -> Path:
    base = Path(settings.workspace_base_dir)
    if settings.workspace_base_dir == "/workspaces" and (os.name == "nt" or not os.access("/workspaces", os.W_OK)):
        home_base = Path.home() / ".hyperagent"
        try:
            home_base.mkdir(parents=True, exist_ok=True)
            base = home_base
        except OSError:
            base = Path(tempfile.gettempdir()) / "hyperagent"
    return base / "checkpoints" / "agent_checkpoints.db"


_DB_PATH = _resolve_db_path()

# Tables created by langgraph-checkpoint-sqlite
_TABLES = ["checkpoints", "checkpoint_blobs", "checkpoint_writes"]

# Module-level singleton: open the connection once and reuse it.
# SqliteSaver requires a live sqlite3.Connection, not a path string.
_checkpointer: SqliteSaver | None = None


def get_checkpointer() -> SqliteSaver:
    """Return a SqliteSaver backed by the persistent workspaces volume."""
    global _checkpointer
    if _checkpointer is None:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
    return _checkpointer


def delete_checkpoint(thread_id: str) -> None:
    """
    Delete all checkpoint data for a thread.
    Called on:
      - Successful completion (terminal node)
      - Explicit "Restart from scratch" (DELETE /agent/checkpoints/{thread_id})
    """
    if not _DB_PATH.exists():
        return
    try:
        conn = sqlite3.connect(str(_DB_PATH))
        for table in _TABLES:
            try:
                conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
            except sqlite3.OperationalError:
                pass  # table may not exist yet on first run
        conn.commit()
        conn.close()
        log.info("Deleted checkpoint for thread '%s'", thread_id)
    except Exception as exc:
        log.warning("Failed to delete checkpoint for '%s': %s", thread_id, exc)
