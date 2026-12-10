import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import git
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver


def _ensure_stubs():
    if "litellm" not in sys.modules:
        m = types.ModuleType("litellm")
        m.set_verbose = False
        m.drop_params = True
        m.disable_cost_calc = True
        m.acompletion = AsyncMock()
        m.completion_cost = MagicMock(return_value=0.0)
        sys.modules["litellm"] = m

    if "rq" not in sys.modules:
        rq_mod = types.ModuleType("rq")
        rq_mod.Queue = MagicMock
        sys.modules["rq"] = rq_mod

    if "langgraph.checkpoint.sqlite" not in sys.modules:
        sq = types.ModuleType("langgraph.checkpoint.sqlite")
        sq.SqliteSaver = lambda conn: MemorySaver()
        sys.modules["langgraph.checkpoint.sqlite"] = sq


_ensure_stubs()

# Patch get_checkpointer to return a shared MemorySaver before importing ide graph/routes
_mem_saver = MemorySaver()
with patch("agent_service.checkpointer.get_checkpointer", return_value=_mem_saver):
    from agent_service.agents.ide.graph import resume_ide_approval, run_ide_turn
    from agent_service.agents.ide.tools_registry import requires_approval, tools_for_mode
    from agent_service.llm.router import LLMResponse
    from agent_service.main import app
    from agent_service.tools.ide_tools import list_files, run_command, safe_repo_path, search_replace


def test_safe_repo_path_and_list_files(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "a.js").write_text("x", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")

    entries = list_files(tmp_path)
    paths = [e["path"] for e in entries]
    assert "src" in paths
    assert "src/app.py" in paths
    assert ".git/config" not in paths
    assert "node_modules/a.js" not in paths

    with pytest.raises(ValueError, match="Unsafe file path"):
        safe_repo_path(tmp_path, "../secret.txt")


def test_search_replace_unique_and_ambiguous(tmp_path: Path):
    f = tmp_path / "mod.py"
    f.write_text("x = 1\ny = 2\n", encoding="utf-8")

    from agent_service.tools.editor import _snapshot_path

    res = search_replace(tmp_path, "mod.py", "x = 1", "x = 42")
    assert res["file"] == "mod.py"
    assert "x = 42" in f.read_text(encoding="utf-8")
    assert not (tmp_path / "mod.py.snap").exists()
    assert _snapshot_path(f).exists()

    # Ambiguous match must fail
    f.write_text("dup = 1\ndup = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matched 2 times"):
        search_replace(tmp_path, "mod.py", "dup = 1", "dup = 2")


def test_run_command_executes_in_workspace(tmp_path: Path):
    res = run_command(tmp_path, f"{sys.executable} -c \"print('hello-ide')\"")
    assert res.exit_code == 0
    assert "hello-ide" in res.stdout


def test_ide_mode_tools_and_approval_policy():
    ask_names = {t["function"]["name"] for t in tools_for_mode("ask")}
    assert "list_files" in ask_names
    assert "search_replace" not in ask_names
    assert "run_command" not in ask_names

    assert requires_approval("list_files", "safe") is False
    assert requires_approval("search_replace", "safe") is True
    assert requires_approval("search_replace", "auto_edit") is False
    assert requires_approval("run_command", "auto_edit") is True
    assert requires_approval("run_command", "full_auto") is False


def test_ide_agent_interrupt_and_approve(tmp_path: Path):
    target = tmp_path / "hello.py"
    target.write_text("msg = 'old'\n", encoding="utf-8")

    tool_call_resp = LLMResponse(
        content="I will update hello.py.",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "search_replace",
                    "arguments": '{"file_path": "hello.py", "old_text": "old", "new_text": "new"}',
                },
            }
        ],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.001,
        latency_ms=10,
    )
    final_resp = LLMResponse(
        content="Updated hello.py to say 'new'.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=15,
        completion_tokens=8,
        cost_usd=0.001,
        latency_ms=10,
    )

    with (
        patch("agent_service.agents.ide.graph._resolve_budget") as mock_budget,
        patch(
            "agent_service.agents.ide.graph._router.complete_with_tools",
            AsyncMock(side_effect=[tool_call_resp, final_resp]),
        ),
    ):
        from agent_service.llm.budget import RunBudget
        mock_budget.return_value = RunBudget(
            max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2
        )

        # First run pauses at approval_gate
        turn = run_ide_turn("sess-1", str(tmp_path), "Change old to new", approval_policy="safe")
        assert turn["status"] == "approval_required"
        assert turn["pending_approval"]["tool_calls"][0]["name"] == "search_replace"
        assert "old" in target.read_text(encoding="utf-8")

        # Approve and resume
        resumed = resume_ide_approval("sess-1", "approve")
        assert resumed["status"] == "completed"
        assert "new" in target.read_text(encoding="utf-8")
        assert "Updated hello.py" in resumed["reply"]


def test_ide_rest_endpoints(tmp_path: Path):
    repo = git.Repo.init(tmp_path)
    f = tmp_path / "app.py"
    f.write_text("a = 1\n", encoding="utf-8")
    with repo.config_writer() as w:
        w.set_value("user", "name", "Test")
        w.set_value("user", "email", "test@example.com")
    repo.git.add("-A")
    repo.index.commit("init")

    client = TestClient(app)

    # Create session
    r = client.post("/ide/sessions", json={"local_path": str(tmp_path)})
    assert r.status_code == 201
    sid = r.json()["session_id"]

    # List files
    r = client.get(f"/ide/sessions/{sid}/files")
    assert r.status_code == 200
    assert any(e["path"] == "app.py" for e in r.json()["entries"])

    # Read & block traversal
    r = client.get(f"/ide/sessions/{sid}/file", params={"path": "app.py"})
    assert r.status_code == 200
    assert r.json()["content"] == "a = 1\n"
    r_bad = client.get(f"/ide/sessions/{sid}/file", params={"path": "../secret.txt"})
    assert r_bad.status_code == 400

    # Save file & check diff
    r = client.put(f"/ide/sessions/{sid}/file", json={"path": "app.py", "content": "a = 2\n", "validate_syntax": False})
    assert r.status_code == 200
    r_diff = client.get(f"/ide/sessions/{sid}/diff")
    assert r_diff.status_code == 200
    assert "-a = 1" in r_diff.json()["diff"]
    assert "+a = 2" in r_diff.json()["diff"]

    # Rollback
    r_rb = client.post(f"/ide/sessions/{sid}/rollback")
    assert r_rb.status_code == 200
    assert f.read_text(encoding="utf-8") == "a = 1\n"

    # Delete session
    r_del = client.delete(f"/ide/sessions/{sid}")
    assert r_del.status_code == 200


def test_docker_safe_api_base_only_rewrites_in_docker():
    from agent_service.llm.router import docker_safe_api_base

    with patch("agent_service.llm.router._running_in_docker", return_value=False):
        assert docker_safe_api_base("http://localhost:11434") == "http://localhost:11434"

    with patch("agent_service.llm.router._running_in_docker", return_value=True):
        assert docker_safe_api_base("http://localhost:11434") == "http://host.docker.internal:11434"


def test_local_profile_store_fallback(tmp_path: Path):
    from agent_service.llm import profile_store

    local_file = tmp_path / "profiles.json"
    with (
        patch.object(profile_store, "_LOCAL_CONFIG_PATH", local_file),
        patch.object(profile_store, "_conn", side_effect=ConnectionError("redis down")),
    ):
        profile_store._cache.clear()
        prof = profile_store.LLMProfile(
            profile="cli-test",
            roles={
                "CODER": profile_store.RoleConfig(
                    provider="ollama_chat",
                    model="qwen2.5-coder:latest",
                    api_base="http://localhost:11434",
                )
            },
        )
        profile_store.save(prof)
        profile_store._cache.clear()
        loaded = profile_store.get("cli-test")
        assert loaded is not None
        assert loaded.roles["CODER"].model == "qwen2.5-coder:latest"
        assert loaded.roles["CODER"].api_base == "http://localhost:11434"


def test_hyperagent_project_doc_and_inline_mentions(tmp_path: Path):
    from agent_service.agents.ide.graph import _expand_inline_mentions, _load_project_instructions
    from agent_service.cli import _init_project_doc, _preview_tool_diff

    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "main.py"
    target.write_text("x = 1\n", encoding="utf-8")

    _init_project_doc(str(tmp_path))
    assert (tmp_path / "HYPERAGENT.md").exists()

    instructions = _load_project_instructions(str(tmp_path))
    assert "HYPERAGENT.md" in instructions
    assert "src/main.py" in instructions

    expanded = _expand_inline_mentions(str(tmp_path), "Explain @src/main.py please")
    assert "--- @src/main.py ---" in expanded
    assert "x = 1" in expanded

    diff_preview = _preview_tool_diff(
        str(tmp_path),
        "search_replace",
        {"file_path": "src/main.py", "old_text": "x = 1", "new_text": "x = 2"},
    )
    assert "-x = 1" in diff_preview
    assert "+x = 2" in diff_preview


def test_ollama_tools_route_via_v1_and_text_fallback():
    import asyncio
    from types import SimpleNamespace
    from agent_service.agents.ide.graph import _extract_text_tool_calls
    from agent_service.llm.budget import RunBudget
    from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
    from agent_service.llm.router import LLMRouter

    profile = LLMProfile(
        profile="default",
        roles={
            "CODER": RoleConfig(
                provider="ollama_chat",
                model="qwen2.5-coder:latest",
                api_base="http://localhost:11434",
            )
        },
        budget=BudgetConfig(),
    )

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    captured_kwargs = {}

    async def fake_acompletion(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_resp

    router = LLMRouter()
    budget = RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router._running_in_docker", return_value=False),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_acompletion),
    ):
        asyncio.run(
            router.complete_with_tools(
                role="CODER",
                messages=[{"role": "user", "content": "list files"}],
                tools=[{"type": "function", "function": {"name": "list_files", "parameters": {}}}],
                budget=budget,
            )
        )

    assert captured_kwargs["model"] == "openai/qwen2.5-coder:latest"
    assert captured_kwargs["api_base"] == "http://localhost:11434/v1"
    assert captured_kwargs["drop_params"] is False
    assert len(captured_kwargs["tools"]) == 1

    parsed = _extract_text_tool_calls('```json\n{"name": "list_files", "arguments": {"max_depth": 2}}\n```', {"list_files"})
    assert len(parsed) == 1
    assert parsed[0]["function"]["name"] == "list_files"


def test_router_complete_with_tools_streaming():
    import asyncio
    from types import SimpleNamespace
    from agent_service.llm.budget import RunBudget
    from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
    from agent_service.llm.router import LLMRouter

    profile = LLMProfile(
        profile="default",
        roles={"CODER": RoleConfig(provider="openai", model="gpt-4.1", api_key="k")},
        budget=BudgetConfig(),
    )

    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello ", tool_calls=None))], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world!", tool_calls=None))], usage=None),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[SimpleNamespace(index=0, id="tc_1", function=SimpleNamespace(name="list_files", arguments='{"max_depth": 2}'))],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8),
        ),
    ]

    async def fake_stream(**kwargs):
        async def _gen():
            for c in chunks:
                yield c
        return _gen()

    tokens = []
    router = LLMRouter()
    budget = RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_stream),
    ):
        resp = asyncio.run(
            router.complete_with_tools(
                role="CODER",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "list_files", "parameters": {}}}],
                budget=budget,
                on_token=tokens.append,
            )
        )

    assert tokens == ["Hello ", "world!"]
    assert resp.content == "Hello world!"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["function"]["name"] == "list_files"
    assert budget.tokens_used == 20


def test_outside_workspace_requires_permission_and_blocks_by_default(tmp_path: Path):
    from agent_service.agents.ide.tools_registry import execute_ide_tool

    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "note.txt").write_text("hi", encoding="utf-8")

    # Default (allow_external_paths=False) blocks outside access
    res_str, _ = execute_ide_tool(str(ws), "list_files", {"sub_path": str(outside)})
    assert "Unsafe file path" in res_str

    # With allow_external_paths=True, even read-only tool in full_auto pauses for approval
    tool_call_resp = LLMResponse(
        content="",
        tool_calls=[
            {
                "id": "call_out",
                "type": "function",
                "function": {"name": "list_files", "arguments": f'{{"sub_path": "{outside.as_posix()}"}}'},
            }
        ],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )
    final_resp = LLMResponse(
        content="Found note.txt outside.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )

    with (
        patch("agent_service.agents.ide.graph._resolve_budget") as mock_budget,
        patch(
            "agent_service.agents.ide.graph._router.complete_with_tools",
            AsyncMock(side_effect=[tool_call_resp, final_resp]),
        ),
    ):
        from agent_service.llm.budget import RunBudget
        mock_budget.return_value = RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)

        turn = run_ide_turn(
            "sess-out-1",
            str(ws),
            "list outside",
            approval_policy="full_auto",
            allow_external_paths=True,
        )
        assert turn["status"] == "approval_required"
        assert "outside_workspace" in turn["pending_approval"]["tool_calls"][0]

        resumed = resume_ide_approval("sess-out-1", "approve")
        assert resumed["status"] == "completed"
        assert "note.txt" in resumed["reply"] or resumed["reply"]


def test_bare_home_folder_name_triggers_outside_approval(tmp_path: Path):
    from agent_service.agents.ide.tools_registry import is_outside_workspace

    ws = tmp_path / "repo"
    ws.mkdir()
    fake_home = tmp_path / "home"
    (fake_home / "Desktop").mkdir(parents=True)

    with patch("agent_service.agents.ide.tools_registry.Path.home", return_value=fake_home):
        outside = is_outside_workspace(str(ws), "list_files", {"sub_path": "Desktop"})
        assert outside == str((fake_home / "Desktop").resolve())


def test_ide_session_persistence_messages_and_compact(tmp_path: Path):
    from agent_service.routes import ide as ide_routes

    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

    sessions_db = tmp_path / "ide_sessions.db"
    with patch.object(ide_routes, "_SESSIONS_DB", sessions_db):
        ide_routes._sessions.clear()
        client = TestClient(app)

        r = client.post("/ide/sessions", json={"local_path": str(ws)})
        assert r.status_code == 201
        sid = r.json()["session_id"]

        # Simulate server restart by clearing in-memory cache
        ide_routes._sessions.clear()

        r_list = client.get("/ide/sessions")
        assert r_list.status_code == 200
        assert any(s["session_id"] == sid for s in r_list.json()["sessions"])

        r_msgs = client.get(f"/ide/sessions/{sid}/messages")
        assert r_msgs.status_code == 200
        assert "context" in r_msgs.json()
        assert r_msgs.json()["context"]["context_limit"] > 0

        r_cmp = client.post(f"/ide/sessions/{sid}/compact")
        assert r_cmp.status_code == 200
        assert r_cmp.json()["compacted"] is False


def test_ide_agent_update_steps_emits_and_persists(tmp_path: Path):
    from agent_service.agents.ide import get_ide_session_info

    events = []
    plan_call = LLMResponse(
        content="",
        tool_calls=[
            {
                "id": "call_plan",
                "type": "function",
                "function": {
                    "name": "update_steps",
                    "arguments": '{"steps": [{"title": "Inspect code", "status": "in_progress"}, {"title": "Run tests", "status": "pending"}]}',
                },
            }
        ],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=10,
        cost_usd=0.0,
        latency_ms=5,
    )
    done_resp = LLMResponse(
        content="All done.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=5,
    )

    with (
        patch("agent_service.agents.ide.graph._resolve_budget") as mock_budget,
        patch(
            "agent_service.agents.ide.graph._router.complete_with_tools",
            AsyncMock(side_effect=[plan_call, done_resp]),
        ),
    ):
        from agent_service.llm.budget import RunBudget
        mock_budget.return_value = RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)

        turn = run_ide_turn("sess-steps", str(tmp_path), "Build and test app", on_event=events.append)
        assert turn["status"] == "completed"
        assert len(turn["steps"]) == 2
        assert any(e.get("type") == "steps_update" for e in events)

        info = get_ide_session_info("sess-steps")
        assert len(info["steps"]) == 2


def test_sandbox_gvisor_args_and_local_browse_lockdown(tmp_path: Path):
    from agent_service import sandbox
    from agent_service.config import settings

    with (
        patch.object(settings, "sandbox_runtime", "runsc"),
        patch.object(settings, "sandbox_memory", "2g"),
        patch.object(settings, "sandbox_cpus", "1.5"),
        patch.object(settings, "sandbox_pids_limit", 64),
    ):
        args = sandbox.build_run_args("abc123", str(tmp_path))
        assert "--runtime" in args and "runsc" in args
        assert "--memory" in args and "2g" in args
        assert "--cpus" in args and "1.5" in args
        assert "--pids-limit" in args and "64" in args

    client = TestClient(app)
    with patch.object(settings, "allow_local_browse", False):
        cap = client.get("/ide/capabilities")
        assert cap.status_code == 200
        assert cap.json()["allow_local_browse"] is False

        br = client.get("/ide/browse")
        assert br.status_code == 403

        sess = client.post("/ide/sessions", json={"local_path": str(tmp_path)})
        assert sess.status_code == 403


def test_ide_tool_create_dir_and_move_file(tmp_path: Path):
    import json
    from agent_service.agents.ide.tools_registry import execute_ide_tool

    (tmp_path / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    res1, mod1 = execute_ide_tool(str(tmp_path), "create_dir", {"dir_path": "new_dir"})
    assert json.loads(res1)["ok"] is True
    assert "new_dir" in mod1

    res2, mod2 = execute_ide_tool(
        str(tmp_path),
        "move_file",
        {"source_path": "index.html", "dest_path": "new_dir"},
    )
    assert json.loads(res2)["ok"] is True
    assert not (tmp_path / "index.html").exists()
    assert (tmp_path / "new_dir" / "index.html").exists()
    assert "new_dir" in mod2


def test_text_tool_call_parser_handles_json_array():
    from agent_service.agents.ide.graph import _extract_text_tool_calls

    raw = """Here are the steps:
```json
[
  {"name": "move_file", "arguments": {"source_path": "index.html", "dest_path": "new_dir"}},
  {"name": "move_file", "arguments": {"source_path": "script.js", "dest_path": "new_dir"}}
]
```
"""
    calls = _extract_text_tool_calls(raw, {"move_file"})
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "move_file"
    assert calls[1]["function"]["name"] == "move_file"


def test_text_tool_call_parser_handles_ndjson_and_workspace_snapshot(tmp_path: Path):
    from agent_service.agents.ide.graph import _build_system_prompt, _extract_text_tool_calls

    ndjson = (
        '{"name": "create_dir", "arguments": {"dir_path": "new_dir"}}\n'
        '{"name": "move_file", "arguments": {"source_path": "index.html", "dest_path": "new_dir"}}\n'
        '{"name": "move_file", "arguments": {"source_path": "script.js", "dest_path": "new_dir"}}'
    )
    calls = _extract_text_tool_calls(ndjson, {"create_dir", "move_file"})
    assert len(calls) == 3
    assert calls[0]["function"]["name"] == "create_dir"
    assert calls[1]["function"]["name"] == "move_file"
    assert calls[2]["function"]["name"] == "move_file"

    (tmp_path / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    prompt = _build_system_prompt(str(tmp_path))
    assert "Workspace Files:" in prompt
    assert "index.html" in prompt


def test_background_command_start_and_stop(tmp_path: Path):
    import json
    from agent_service.agents.ide.tools_registry import execute_ide_tool

    cmd = f"{sys.executable} -c \"import time; time.sleep(30)\""
    res_str, _ = execute_ide_tool(str(tmp_path), "run_command", {"command": cmd, "background": True})
    data = json.loads(res_str)
    assert data["status"] == "running"
    job_id = data["job_id"]
    assert job_id

    stop_str, _ = execute_ide_tool(str(tmp_path), "stop_background_command", {"job_id": job_id})
    stop_data = json.loads(stop_str)
    assert stop_data["ok"] is True
    assert stop_data["stopped"] is True


def test_system_prompt_app_run_guidance_and_free_port(tmp_path: Path):
    from agent_service.agents.ide.graph import _build_system_prompt
    from agent_service.tools.ide_tools import find_free_port

    prompt = _build_system_prompt(str(tmp_path))
    assert "NEVER ask which file or command to run" in prompt
    assert "background=true" in prompt

    port = find_free_port(3001)
    assert port not in (5173, 8000)
    assert port >= 3001


def test_ide_cancel_and_docker_prompt_os_and_pipes(tmp_path: Path):
    from agent_service.agents.ide.graph import _build_system_prompt, request_ide_cancel
    from agent_service.config import settings

    with patch.object(settings, "sandbox_mode", "docker"):
        prompt = _build_system_prompt(str(tmp_path))
        assert "OS=Linux (Docker sandbox container)" in prompt
        assert "OS=Windows" not in prompt

    # Pipe command works in local run_command
    res = run_command(tmp_path, f"{sys.executable} -c \"print('abc')\" | {sys.executable} -c \"import sys; print(sys.stdin.read().strip().upper())\"")
    assert res.exit_code == 0
    assert "ABC" in res.stdout

    # Cancel endpoint works
    client = TestClient(app)
    r = client.post("/ide/sessions", json={"local_path": str(tmp_path)})
    sid = r.json()["session_id"]
    r_cancel = client.post(f"/ide/sessions/{sid}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "canceling"
    request_ide_cancel(sid)















