import asyncio
import inspect
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import git
import pytest


def _ensure_stubs():
    if "rq" not in sys.modules:
        rq_mod = types.ModuleType("rq")
        rq_mod.Queue = MagicMock
        sys.modules["rq"] = rq_mod


_ensure_stubs()

from agent_service import cli
from agent_service.agents.adk import runner as adk_runner
from agent_service.agents.adk import tools as adk_tools
from agent_service.agents.adk.agents import build_root_agent
from agent_service.agents.adk.llm_adapter import _mask_old_observations
from agent_service.agents.ide import list_ide_sessions, rename_ide_session, run_ide_turn
from agent_service.agents.ide.tools_registry import execute_ide_tool, tools_for_mode
from agent_service.llm import router as router_mod
from agent_service.llm.budget import RunBudget
from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
from agent_service.llm.router import LLMResponse, LLMRouter
from agent_service.tools.ast_reader import extract_symbols


def test_m1_read_files_batch_and_small_repo_pruning(tmp_path: Path):
    (tmp_path / "index.html").write_text("<h1>Hi</h1>\n", encoding="utf-8")
    (tmp_path / "style.css").write_text("body { color: #111; }\n", encoding="utf-8")

    # Batch read returns valid files and graceful per-file error for missing ones
    res_str, _ = execute_ide_tool(
        str(tmp_path),
        "read_files",
        {"file_paths": ["index.html", "style.css", "missing.js"]},
    )
    data = json.loads(res_str)
    assert len(data["files"]) == 3
    assert "<h1>Hi</h1>" in data["files"][0]["content"]
    assert "body" in data["files"][1]["content"]
    assert "error" in data["files"][2]

    # Small repo (1..6 files) prunes sub-agents from hyper_orchestrator
    root = build_root_agent(mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-small")
    assert root.name == "hyper_orchestrator"
    assert root.sub_agents == []


def test_m2_multi_edit_tolerant_match_replace_lines_and_js_ast(tmp_path: Path):
    js_file = tmp_path / "app.js"
    js_file.write_text(
        "class Widget {\r\n  render() { return 1; }\r\n}\r\nfunction helper() {\r\n  return 2;\r\n}\r\n",
        encoding="utf-8",
    )

    # 1. JS AST symbol extraction
    syms = extract_symbols(js_file)
    names = {s.name for s in syms}
    assert "Widget" in names
    assert "helper" in names

    # 2. Tolerant CRLF / whitespace match + multi-edit atomic search_replace
    res_str, mod = execute_ide_tool(
        str(tmp_path),
        "search_replace",
        {
            "file_path": "app.js",
            "edits": [
                {"old_text": "render() { return 1; }", "new_text": "render() { return 10; }"},
                {"old_text": "function helper() {\n  return 2;\n}", "new_text": "function helper() {\n  return 20;\n}"},
            ],
        },
    )
    res_data = json.loads(res_str)
    assert res_data["ok"] is True
    assert res_data["edits_applied"] == 2
    assert mod == ["app.js"]
    updated = js_file.read_text(encoding="utf-8")
    assert "return 10;" in updated and "return 20;" in updated

    # 3. replace_lines tool
    rep_str, _ = execute_ide_tool(
        str(tmp_path),
        "replace_lines",
        {"file_path": "app.js", "start_line": 4, "end_line": 6, "new_content": "function helper() {\n  return 99;\n}"},
    )
    assert json.loads(rep_str)["ok"] is True
    assert "return 99;" in js_file.read_text(encoding="utf-8")

    # 4. search_symbol tool
    sym_str, _ = execute_ide_tool(str(tmp_path), "search_symbol", {"symbol": "Widget", "language": "javascript"})
    assert len(json.loads(sym_str)["hits"]) >= 1


def test_m3_scoped_search_find_files_git_tools_outline_and_async(tmp_path: Path):
    repo = git.Repo.init(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "main.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "tests" / "test_main.py").write_text("def test_greet():\n    assert True\n", encoding="utf-8")
    with repo.config_writer() as w:
        w.set_value("user", "name", "Dev")
        w.set_value("user", "email", "dev@example.com")
    repo.git.add("-A")
    repo.index.commit("feat: initial commit")
    (tmp_path / "src" / "extra.py").write_text("# extra\n", encoding="utf-8")

    # find_files
    ff = json.loads(execute_ide_tool(str(tmp_path), "find_files", {"pattern": "*.py", "sub_path": "src"})[0])
    assert any(p.endswith("main.py") for p in ff["files"])

    # search_code scoped to src/
    sc = json.loads(execute_ide_tool(str(tmp_path), "search_code", {"pattern": "greet", "sub_path": "src"})[0])
    assert sc["count"] == 1
    assert sc["hits"][0]["file"] == "src/main.py"

    # get_repo_outline
    ol = json.loads(execute_ide_tool(str(tmp_path), "get_repo_outline", {})[0])
    assert "greet" in ol["outline"]

    # git_status & git_log
    gs = json.loads(execute_ide_tool(str(tmp_path), "git_status", {})[0])
    assert "src/extra.py" in gs["untracked"]
    gl = json.loads(execute_ide_tool(str(tmp_path), "git_log", {"limit": 5})[0])
    assert gl["commits"][0]["message"] == "feat: initial commit"

    # ADK tools are async coroutines
    assert inspect.iscoroutinefunction(adk_tools.read_files)
    assert inspect.iscoroutinefunction(adk_tools.search_code)
    assert inspect.iscoroutinefunction(adk_tools.verify_project)


def test_m4_plan_mode_verify_project_and_enhanced_init(tmp_path: Path):
    # plan mode uses read-only tools + architect output_key="plan"
    plan_tool_names = {t["function"]["name"] for t in tools_for_mode("plan")}
    assert "read_files" in plan_tool_names
    assert "search_replace" not in plan_tool_names

    plan_agent = build_root_agent(mode="plan", profile_name="default", workspace_path=str(tmp_path), session_id="s-plan")
    assert plan_agent.name == "architect"
    assert plan_agent.output_key == "plan"

    # verify_project runs project.verifier.json commands and captures pass/fail
    (tmp_path / "project.verifier.json").write_text(
        json.dumps({"commands": [f"{sys.executable} -c \"print('ok')\""]}),
        encoding="utf-8",
    )
    vp = json.loads(execute_ide_tool(str(tmp_path), "verify_project", {})[0])
    assert vp["passed"] is True
    assert vp["commands_run"] == 1

    # enhanced /init populates detected stack and commands
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    cli._init_project_doc(str(tmp_path))
    doc = (tmp_path / "HYPERAGENT.md").read_text(encoding="utf-8")
    assert "Python (`pyproject.toml`)" in doc
    assert "Verification & Test Commands" in doc


def test_m5_m6_observation_masking_cooldown_checklist_and_resume(tmp_path: Path, capsys):
    # 1. Observation masking keeps last 4 tool messages and shrinks older bulky outputs
    msgs = [{"role": "user", "content": "hi"}]
    for i in range(6):
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps({"file": f"f{i}.py", "content": "x" * 1000})})
    masked = _mask_old_observations(msgs, keep_recent=4, max_chars=200)
    old_payload = json.loads(masked[1]["content"])
    recent_payload = json.loads(masked[-1]["content"])
    assert old_payload["omitted"] is True
    assert "f0.py" in old_payload["summary"]
    assert "content" in recent_payload

    # 2. Provider cooldown skips flaky primary and routes directly to fallback
    router_mod._PROVIDER_COOLDOWNS.clear()
    fb_cfg = RoleConfig(provider="openai", model="gpt-4.1", api_key="k2")
    prim_cfg = RoleConfig(provider="gemini", model="gemini-3.5-flash-lite", api_key="k1", fallbacks=[fb_cfg])
    profile = LLMProfile(profile="default", roles={"CODER": prim_cfg}, budget=BudgetConfig())

    seen_models = []
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="from fallback", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
    )

    async def fake_acompletion(**kwargs):
        seen_models.append(kwargs["model"])
        if "gemini" in kwargs["model"]:
            raise RuntimeError("503 UNAVAILABLE")
        return ok_resp

    router = LLMRouter()
    budget = RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)
    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_acompletion),
        patch("agent_service.llm.router.asyncio.sleep", AsyncMock()),
    ):
        r1 = asyncio.run(router.complete_with_tools(role="CODER", messages=[{"role": "user", "content": "a"}], tools=[], budget=budget))
        r2 = asyncio.run(router.complete_with_tools(role="CODER", messages=[{"role": "user", "content": "b"}], tools=[], budget=budget))

    assert r1.content == "from fallback"
    assert r2.content == "from fallback"
    # Second call skipped cooled-down gemini completely
    assert seen_models == [
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-flash-lite",
        "openai/gpt-4.1",
        "openai/gpt-4.1",
    ]

    # 3. Live checklist rendering in _StreamDisplay
    disp = cli._StreamDisplay()
    disp.on_event({"type": "steps_update", "steps": [{"title": "Inspect", "status": "done"}, {"title": "Edit", "status": "in_progress"}]})
    out = capsys.readouterr().out
    assert "Inspect" in out and "Edit" in out

    # 4. list_ide_sessions lists persisted ADK session
    db_file = tmp_path / "adk_sessions_list.db"
    reply = LLMResponse(content="hi", tool_calls=[], model_used="openai/gpt-4.1", prompt_tokens=5, completion_tokens=2, cost_usd=0.0, latency_ms=1)
    with (
        patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(return_value=reply)),
    ):
        run_ide_turn("sess-list-1", str(tmp_path), "hello", mode="ask", engine="adk")
        listed = list_ide_sessions()
        assert any(s["session_id"] == "sess-list-1" for s in listed)

        # Rename existing session and verify persisted title
        rename_ide_session("sess-list-1", "test-session", engine="adk")
        listed_after = list_ide_sessions()
        match = next(s for s in listed_after if s["session_id"] == "sess-list-1")
        assert match["title"] == "test-session"

        # Rename before first turn is also preserved once session starts
        rename_ide_session("sess-pre-rename", "early-title", engine="adk")
        run_ide_turn("sess-pre-rename", str(tmp_path), "first prompt", mode="ask", engine="adk")
        listed_pre = list_ide_sessions()
        match_pre = next(s for s in listed_pre if s["session_id"] == "sess-pre-rename")
        assert match_pre["title"] == "early-title"
