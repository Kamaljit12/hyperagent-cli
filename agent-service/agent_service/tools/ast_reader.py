"""
AST-aware code reader using tree-sitter.

Extracts functions, classes, imports, and line-numbered slices
so agents read exact code blocks rather than whole large files.

Supported languages: Python, TypeScript, TSX, JavaScript.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class CodeSymbol:
    name: str
    kind: str           # "function" | "class" | "method" | "import"
    file: str
    start_line: int
    end_line: int
    source: str


def _get_parser(language: str):
    """Return a configured tree-sitter Parser for the given language."""
    lang = language.lower()
    try:
        from tree_sitter import Language, Parser
        if lang in ("python", "py"):
            import tree_sitter_python as ts_lang
        elif lang in ("typescript", "ts"):
            import tree_sitter_typescript as ts_lang
            return Parser(Language(ts_lang.language_typescript()))
        elif lang == "tsx":
            import tree_sitter_typescript as ts_lang
            return Parser(Language(ts_lang.language_tsx()))
        elif lang in ("javascript", "js", "jsx"):
            import tree_sitter_javascript as ts_lang
        else:
            log.warning("Unsupported language: %s, falling back to plain text", language)
            return None

        return Parser(Language(ts_lang.language()))
    except ImportError as exc:
        log.warning("tree-sitter grammar not installed for %s: %s", language, exc)
        return None


def _detect_language(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    return {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".js": "javascript",
        ".jsx": "javascript",
    }.get(ext, "")


def _extract_symbols_python(source: str, file: str) -> list[CodeSymbol]:
    from tree_sitter import Language, Parser
    import tree_sitter_python as tsp

    parser = Parser(Language(tsp.language()))
    tree = parser.parse(source.encode())
    symbols = []
    lines = source.splitlines()

    def walk(node):
        if node.type in ("function_definition", "async_function_definition"):
            name_node = node.child_by_field_name("name")
            if name_node:
                symbols.append(CodeSymbol(
                    name=name_node.text.decode(),
                    kind="function",
                    file=file,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    source="\n".join(lines[node.start_point[0]:node.end_point[0] + 1]),
                ))
        elif node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                symbols.append(CodeSymbol(
                    name=name_node.text.decode(),
                    kind="class",
                    file=file,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    source="\n".join(lines[node.start_point[0]:node.end_point[0] + 1]),
                ))
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return symbols


def _extract_symbols_js_like(parser, source: str, file: str) -> list[CodeSymbol]:
    tree = parser.parse(source.encode())
    symbols = []
    lines = source.splitlines()

    def walk(node):
        if node.type in ("function_declaration", "arrow_function", "method_definition"):
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode() if name_node else "<anonymous>"
            symbols.append(CodeSymbol(
                name=name,
                kind="function",
                file=file,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                source="\n".join(lines[node.start_point[0]:node.end_point[0] + 1]),
            ))
        elif node.type == "class_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                symbols.append(CodeSymbol(
                    name=name_node.text.decode(),
                    kind="class",
                    file=file,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    source="\n".join(lines[node.start_point[0]:node.end_point[0] + 1]),
                ))
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return symbols


def _extract_symbols_ts(source: str, file: str, is_tsx: bool = False) -> list[CodeSymbol]:
    from tree_sitter import Language, Parser
    import tree_sitter_typescript as tst

    lang_fn = tst.language_tsx if is_tsx else tst.language_typescript
    parser = Parser(Language(lang_fn()))
    return _extract_symbols_js_like(parser, source, file)


def _extract_symbols_js(source: str, file: str) -> list[CodeSymbol]:
    from tree_sitter import Language, Parser
    import tree_sitter_javascript as tsjs

    parser = Parser(Language(tsjs.language()))
    return _extract_symbols_js_like(parser, source, file)


def extract_symbols(file_path: str | Path) -> list[CodeSymbol]:
    """Parse a source file and return all top-level symbols with line ranges."""
    path = Path(file_path)
    if not path.exists():
        return []

    source = path.read_text(encoding="utf-8", errors="ignore")
    lang = _detect_language(str(file_path))

    try:
        if lang == "python":
            return _extract_symbols_python(source, str(file_path))
        elif lang in ("typescript", "tsx"):
            return _extract_symbols_ts(source, str(file_path), is_tsx=(lang == "tsx"))
        elif lang == "javascript":
            return _extract_symbols_js(source, str(file_path))
        else:
            return []
    except Exception as exc:
        log.warning("AST extraction failed for %s: %s", file_path, exc)
        return []


def read_lines(file_path: str | Path, start: int, end: int) -> str:
    """Read a specific line range from a file (1-indexed, inclusive)."""
    path = Path(file_path)
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[max(0, start - 1): end])


def file_summary(file_path: str | Path) -> str:
    """Return a compact summary of a file: symbols with line ranges."""
    symbols = extract_symbols(file_path)
    if not symbols:
        path = Path(file_path)
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines() if path.exists() else []
        return f"[{file_path}] — {len(lines)} lines (no parseable symbols)"

    lines = [f"[{file_path}]"]
    for s in symbols:
        lines.append(f"  {s.kind} {s.name}  (lines {s.start_line}–{s.end_line})")
    return "\n".join(lines)
