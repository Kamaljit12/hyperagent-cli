import json
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _ensure_stubs():
    if "rq" not in sys.modules:
        rq_mod = types.ModuleType("rq")
        rq_mod.Queue = MagicMock
        sys.modules["rq"] = rq_mod


_ensure_stubs()

from agent_service.agents.adk import runner as adk_runner
from agent_service.agents.adk.agents import build_root_agent
from agent_service.agents.ide import (
    compact_ide_session,
    delete_ide_session,
    get_ide_session_info,
    resume_ide_approval,
    run_ide_turn,
)
from agent_service.agents.ide.tools_registry import execute_ide_tool, is_outside_workspace
from agent_service.llm.budget import BudgetExceededError, RunBudget
from agent_service.llm.router import LLMResponse


@pytest.fixture()
def isolated_adk_db(tmp_path: Path):
    db_dir = tmp_path / "_adk_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "adk_test_sessions.db"
    with patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"):
        yield db_file


def test_adk_mode_agent_hierarchy_and_tool_scoping(tmp_path: Path):
    ask_root = build_root_agent(mode="ask", profile_name="default", workspace_path=str(tmp_path), session_id="s-ask")
    assert ask_root.name == "explorer"
    assert not ask_root.sub_agents
    ask_tool_names = {getattr(fn, "__name__", getattr(fn, "name", "")) for fn in ask_root.tools}
    assert "list_files" in ask_tool_names
    assert "search_replace" not in ask_tool_names
    assert "run_command" not in ask_tool_names

    edit_root = build_root_agent(mode="edit", profile_name="default", workspace_path=str(tmp_path), session_id="s-edit")
    assert edit_root.name == "hyper_orchestrator"
    assert [a.name for a in edit_root.sub_agents] == ["explorer", "architect", "coder"]
    edit_tool_names = {getattr(fn, "__name__", getattr(fn, "name", "")) for fn in edit_root.tools}
    assert "search_replace" in edit_tool_names
    assert "run_command" not in edit_tool_names

    agent_root = build_root_agent(mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-agent")
    assert agent_root.name == "hyper_orchestrator"
    assert [a.name for a in agent_root.sub_agents] == ["explorer", "architect", "coder", "verifier"]
    agent_tool_names = {getattr(fn, "__name__", getattr(fn, "name", "")) for fn in agent_root.tools}
    assert "run_command" in agent_tool_names
    assert "web_search" in agent_tool_names


def test_adk_pause_approve_and_reject(tmp_path: Path, isolated_adk_db: Path):
    target = tmp_path / "hello.py"
    target.write_text("msg = 'old'\n", encoding="utf-8")

    edit_call = LLMResponse(
        content="Updating hello.py.",
        tool_calls=[{
            "id": "call_edit_1",
            "type": "function",
            "function": {
                "name": "search_replace",
                "arguments": '{"file_path": "hello.py", "old_text": "old", "new_text": "new"}',
            },
        }],
        model_used="openai/gpt-4.1",
        prompt_tokens=20,
        completion_tokens=10,
        cost_usd=0.001,
        latency_ms=10,
    )
    done_resp = LLMResponse(
        content="Updated hello.py to 'new'.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=25,
        completion_tokens=8,
        cost_usd=0.001,
        latency_ms=10,
    )

    events = []
    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=[edit_call, done_resp])),
    ):
        paused = run_ide_turn(
            "adk-sess-1",
            str(tmp_path),
            "Replace old with new",
            approval_policy="safe",
            engine="adk",
            on_event=events.append,
        )
        assert paused["status"] == "approval_required"
        assert paused["pending_approval"]["tool_calls"][0]["name"] == "search_replace"
        assert "old" in target.read_text(encoding="utf-8")

        resumed = resume_ide_approval("adk-sess-1", "approve", on_event=events.append, engine="adk")
        assert resumed["status"] == "completed"
        assert "new" in target.read_text(encoding="utf-8")
        assert "hello.py" in resumed["changed_files"]
        assert "Updated hello.py" in resumed["reply"]
        assert any(e.get("type") == "tool_end" and "hello.py" in e.get("modified", []) for e in events)

    # Now test reject path preserves file
    delete_call = LLMResponse(
        content="",
        tool_calls=[{
            "id": "call_del_1",
            "type": "function",
            "function": {"name": "delete_file", "arguments": '{"file_path": "hello.py"}'},
        }],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )
    after_reject = LLMResponse(
        content="Okay, I kept hello.py untouched.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=15,
        completion_tokens=8,
        cost_usd=0.0,
        latency_ms=5,
    )
    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=[delete_call, after_reject])),
    ):
        paused2 = run_ide_turn("adk-sess-1", str(tmp_path), "Delete hello.py", approval_policy="safe", engine="adk")
        assert paused2["status"] == "approval_required"

        rejected = resume_ide_approval("adk-sess-1", "reject", "Keep hello.py", engine="adk")
        assert rejected["status"] == "completed"
        assert target.exists()
        assert "kept hello.py" in rejected["reply"].lower()


def test_adk_multi_agent_delegation_and_subagent_approval(tmp_path: Path, isolated_adk_db: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    # >6 files ensures full multi-agent hierarchy (small-repo pruning stays off)
    for idx in range(7):
        (ws / f"mod_{idx}.py").write_text(f"x = {idx}\n", encoding="utf-8")

    events = []
    # Sequence across root -> coder -> approval pause -> coder done -> verifier -> root done
    calls = [
        # 1. Orchestrator delegates to coder
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_del_coder",
                "type": "function",
                "function": {"name": "coder", "arguments": '{"request": "Create app.py printing ok"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 2. Coder calls create_file (will pause for approval under safe policy)
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_create",
                "type": "function",
                "function": {"name": "create_file", "arguments": '{"file_path": "app.py", "content": "print(\\"ok\\")\\n"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 3. Coder finishes after approval & execution
        LLMResponse(
            content="Created app.py.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=5,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 4. Orchestrator delegates to verifier
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_del_ver",
                "type": "function",
                "function": {"name": "verifier", "arguments": '{"request": "Run app.py"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=20,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 5. Verifier runs command (auto-approved under auto_edit? No, safe pauses; let's use auto_edit or approve twice - here safe pauses again)
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_run",
                "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"{sys.executable} app.py"})},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 6. Verifier summarizes pass
        LLMResponse(
            content="app.py exited 0 and printed ok.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=8,
            cost_usd=0.0,
            latency_ms=5,
        ),
        # 7. Orchestrator final reply
        LLMResponse(
            content="Created and verified app.py.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=20,
            completion_tokens=8,
            cost_usd=0.0,
            latency_ms=5,
        ),
    ]

    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=50000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=calls)),
    ):
        t1 = run_ide_turn("adk-multi", str(ws), "Create and test app.py", approval_policy="safe", engine="adk", on_event=events.append)
        assert t1["status"] == "approval_required"
        assert t1["pending_approval"]["tool_calls"][0]["name"] == "create_file"

        t2 = resume_ide_approval("adk-multi", "approve", on_event=events.append, engine="adk")
        assert t2["status"] == "approval_required"
        assert t2["pending_approval"]["tool_calls"][0]["name"] == "run_command"

        t3 = resume_ide_approval("adk-multi", "approve", on_event=events.append, engine="adk")
        assert t3["status"] == "completed"
        assert (ws / "app.py").exists()
        assert "Created and verified app.py." in t3["reply"]
        assert any(e.get("type") == "agent_delegate" and e.get("agent") == "coder" for e in events)
        assert any(e.get("type") == "agent_delegate" and e.get("agent") == "verifier" for e in events)


def test_adk_text_tool_fallback_and_malformed_json_recovery(tmp_path: Path, isolated_adk_db: Path):
    (tmp_path / "note.txt").write_text("hello adk\n", encoding="utf-8")

    # 1st response emits JSON tool call in plain text (Ollama-style)
    text_tc_resp = LLMResponse(
        content='{"name": "list_files", "arguments": {"max_depth": 2}}',
        tool_calls=[],
        model_used="ollama_chat/qwen2.5-coder:latest",
        prompt_tokens=10,
        completion_tokens=10,
        cost_usd=0.0,
        latency_ms=5,
    )
    # 2nd response has malformed JSON arguments -> should surface error cleanly without crashing
    bad_args_resp = LLMResponse(
        content="",
        tool_calls=[{
            "id": "tc_bad",
            "type": "function",
            "function": {"name": "read_file_lines", "arguments": "{bad json"},
        }],
        model_used="ollama_chat/qwen2.5-coder:latest",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )
    final_resp = LLMResponse(
        content="Found note.txt.",
        tool_calls=[],
        model_used="ollama_chat/qwen2.5-coder:latest",
        prompt_tokens=12,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )

    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=[text_tc_resp, bad_args_resp, final_resp])),
    ):
        res = run_ide_turn("adk-fallback", str(tmp_path), "List files", mode="ask", engine="adk")
        assert res["status"] == "completed"
        assert "note.txt" in res["reply"]


def test_adk_budget_exceeded_and_compaction_and_clear(tmp_path: Path, isolated_adk_db: Path):
    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=100, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=BudgetExceededError("token limit reached"))),
    ):
        res = run_ide_turn("adk-budget", str(tmp_path), "Hi", mode="ask", engine="adk")
        assert res["status"] == "budget_exceeded"
        assert "token limit reached" in (res["error_message"] or "")

    # Multi-turn history + compact + clear
    replies = [
        LLMResponse(content=f"Reply {i}", tool_calls=[], model_used="openai/gpt-4.1", prompt_tokens=10, completion_tokens=5, cost_usd=0.0, latency_ms=2)
        for i in range(4)
    ]
    summary_resp = LLMResponse(
        content="User asked 4 questions; all answered.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=20,
        completion_tokens=10,
        cost_usd=0.0,
        latency_ms=5,
    )
    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=replies + [summary_resp])),
    ):
        for i in range(4):
            r = run_ide_turn("adk-hist", str(tmp_path), f"Question {i}", mode="ask", engine="adk")
            assert r["status"] == "completed"

        info_before = get_ide_session_info("adk-hist", engine="adk")
        assert len(info_before["messages"]) == 8

        cmp = compact_ide_session("adk-hist", engine="adk")
        assert cmp["compacted"] is True
        assert cmp["new_count"] < cmp["old_count"]

        delete_ide_session("adk-hist")
        info_after = get_ide_session_info("adk-hist", engine="adk")
        assert info_after["messages"] == []


def test_tool_hardening_backups_hints_and_outside_paths(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "ext"
    outside.mkdir()

    from agent_service.tools.editor import _snapshot_path

    # 1. create_file saves .snap outside workspace when overwriting an existing file
    f = ws / "mod.py"
    f.write_text("x = 1\n", encoding="utf-8")
    execute_ide_tool(str(ws), "create_file", {"file_path": "mod.py", "content": "x = 2\n"})
    assert not (ws / "mod.py.snap").exists()
    snap = _snapshot_path(f)
    assert snap.exists()
    assert "x = 1" in snap.read_text(encoding="utf-8")

    # 2. search_replace returns closest-match hint on miss
    err_json, _ = execute_ide_tool(str(ws), "search_replace", {"file_path": "mod.py", "old_text": "x = 999", "new_text": "x = 3"})
    err_data = json.loads(err_json)
    assert "Closest match" in err_data["error"]

    # 3. read_file_lines includes total_lines and truncated metadata
    (ws / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 20)), encoding="utf-8")
    read_json, _ = execute_ide_tool(str(ws), "read_file_lines", {"file_path": "big.txt", "start_line": 1, "end_line": 5})
    read_data = json.loads(read_json)
    assert read_data["total_lines"] == 19
    assert read_data["truncated"] is True

    # 4. is_outside_workspace catches dir_path, source_path, and dest_path
    assert is_outside_workspace(str(ws), "create_dir", {"dir_path": str(outside / "sub")}) is not None
    assert is_outside_workspace(str(ws), "move_file", {"source_path": "mod.py", "dest_path": str(outside)}) is not None
    assert is_outside_workspace(str(ws), "move_file", {"source_path": str(outside / "a.txt"), "dest_path": "a.txt"}) is not None


def test_adk_llm_calls_limit_and_search_loop_guard(tmp_path: Path, isolated_adk_db: Path):
    (tmp_path / "app.py").write_text("theme = 'dark'\n", encoding="utf-8")

    # 1. Verify hitting max_llm_calls returns cleanly without raising LlmCallsLimitExceededError
    infinite_search = LLMResponse(
        content="",
        tool_calls=[{
            "id": "tc_loop",
            "type": "function",
            "function": {"name": "search_code", "arguments": '{"pattern": "theme"}'},
        }],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=2,
    )

    with (
        patch.object(adk_runner, "_MAX_LLM_CALLS_PER_TURN", 3),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(return_value=infinite_search)),
    ):
        res = run_ide_turn("adk-limit", str(tmp_path), "Search forever", mode="ask", engine="adk")
        assert res["status"] == "completed"
        assert "maximum" in res["reply"].lower()

    # 2. Verify duplicate search_code + >6 searches after read_file_lines triggers loop guard
    read_call = LLMResponse(
        content="",
        tool_calls=[{
            "id": "tc_read",
            "type": "function",
            "function": {"name": "read_file_lines", "arguments": '{"file_path": "app.py"}'},
        }],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=2,
    )
    dup_search = LLMResponse(
        content="",
        tool_calls=[
            {"id": "s1", "type": "function", "function": {"name": "search_code", "arguments": '{"pattern": "theme"}'}},
            {"id": "s2", "type": "function", "function": {"name": "search_code", "arguments": '{"pattern": "theme"}'}},
        ],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=2,
    )
    done_resp = LLMResponse(
        content="Done reading app.py.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=2,
    )
    with (
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=[read_call, dup_search, done_resp])),
    ):
        res2 = run_ide_turn("adk-dup-search", str(tmp_path), "Inspect app.py", mode="ask", engine="adk")
        assert res2["status"] == "completed"
        assert "app.py" in res2["reply"]
