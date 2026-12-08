"""
ripgrep-based fast code search tool.

Returns a list of match dicts:
  { file, line_number, column, text, context_before, context_after }

ripgrep must be installed and on PATH (included in the Docker image).
"""

import fnmatch
import json
import logging
import os
import re
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

_MAX_RESULTS = 200
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


def _python_search(
    repo_path: str | Path,
    pattern: str,
    *,
    glob: str | None = None,
    max_results: int = _MAX_RESULTS,
    context_lines: int = 3,
    fixed_strings: bool = False,
) -> list[dict]:
    root = Path(repo_path)
    regex = re.compile(re.escape(pattern) if fixed_strings else pattern)
    hits: list[dict] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            fp = Path(dirpath) / fname
            rel = fp.relative_to(root).as_posix()
            if glob and not (fnmatch.fnmatch(fname, glob) or fnmatch.fnmatch(rel, glob)):
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                if regex.search(line):
                    start = max(0, idx - context_lines)
                    hits.append({
                        "file": str(fp),
                        "line_number": idx + 1,
                        "text": line.rstrip(),
                        "context_before": [l.rstrip() for l in lines[start:idx]],
                    })
                    if len(hits) >= max_results:
                        return hits
    return hits


def search(
    repo_path: str | Path,
    pattern: str,
    *,
    glob: str | None = None,
    max_results: int = _MAX_RESULTS,
    context_lines: int = 3,
    fixed_strings: bool = False,
) -> list[dict]:
    """
    Run ripgrep and return structured match results.

    Args:
        repo_path: Root of the repository to search.
        pattern: Regex pattern (or literal string if fixed_strings=True).
        glob: File glob filter, e.g. "*.ts" or "src/**/*.py".
        max_results: Cap on number of matches returned.
        context_lines: Lines of context to include around each match.
        fixed_strings: Use literal string search instead of regex.
    """
    cmd = [
        "rg",
        "--json",
        f"--context={context_lines}",
        f"--max-count={max_results}",
        "--no-heading",
    ]
    for skip_dir in sorted(_SKIP_DIRS):
        cmd += ["--glob", f"!{skip_dir}/**"]

    if fixed_strings:
        cmd.append("--fixed-strings")
    if glob:
        cmd += ["--glob", glob]

    cmd += [pattern, str(repo_path)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        log.info("ripgrep (rg) not found on PATH; using pure-Python search fallback")
        return _python_search(
            repo_path,
            pattern,
            glob=glob,
            max_results=max_results,
            context_lines=context_lines,
            fixed_strings=fixed_strings,
        )
    except subprocess.TimeoutExpired:
        log.warning("ripgrep timed out for pattern: %s", pattern)
        return []

    hits: list[dict] = []
    current_context_before: list[str] = []

    for line in result.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        type_ = obj.get("type")

        if type_ == "context":
            current_context_before.append(obj["data"]["lines"]["text"].rstrip())
            if len(current_context_before) > context_lines:
                current_context_before.pop(0)

        elif type_ == "match":
            data = obj["data"]
            hits.append({
                "file": data["path"]["text"],
                "line_number": data["line_number"],
                "text": data["lines"]["text"].rstrip(),
                "context_before": list(current_context_before),
            })
            current_context_before = []

            if len(hits) >= max_results:
                break

    log.debug("ripgrep found %d hits for pattern '%s'", len(hits), pattern)
    return hits


def search_symbol(repo_path: str | Path, symbol: str, language: str = "") -> list[dict]:
    """Convenience wrapper to find function/class definitions by name."""
    patterns = {
        "typescript": rf"(function|const|class|interface|type)\s+{symbol}",
        "python": rf"(def|class)\s+{symbol}",
        "javascript": rf"(function|const|class)\s+{symbol}",
    }
    pattern = patterns.get(language.lower(), rf"\b{symbol}\b")
    return search(repo_path, pattern, context_lines=5)
