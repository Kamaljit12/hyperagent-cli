import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.llm import router as router_mod
from agent_service.llm.budget import RunBudget
from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
from agent_service.llm.router import LLMRouter


def test_m1_streaming_cost_drop_params_and_complete_retry():
    router_mod._PROVIDER_COOLDOWNS.clear()
    primary = RoleConfig(provider="openai", model="gpt-4o-mini", api_key="k1")
    fallback = RoleConfig(provider="openai", model="gpt-4.1", api_key="k2")
    primary_with_fb = RoleConfig(
        provider="gemini", model="gemini-3.5-flash-lite", api_key="k0", fallbacks=[fallback]
    )
    profile = LLMProfile(
        profile="default",
        roles={"CODER": primary, "ARCHITECT": primary_with_fb},
        budget=BudgetConfig(),
    )

    captured_kwargs = []

    async def fake_stream_acompletion(**kwargs):
        captured_kwargs.append(kwargs)

        async def _gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
            )

        return _gen()

    tokens_seen = []
    router = LLMRouter()
    budget = RunBudget(max_tokens=100000, max_usd=5.0, max_wallclock_seconds=60, max_retries=1)

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_stream_acompletion),
    ):
        res = asyncio.run(
            router.complete_with_tools(
                role="CODER",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "read_files", "parameters": {"type": "object", "properties": {}}}}],
                budget=budget,
                on_token=tokens_seen.append,
            )
        )

    assert res.content == "ok"
    assert res.cost_usd > 0.0
    assert budget.usd_spent > 0.0
    assert "drop_params" not in captured_kwargs[0]

    # complete() retries timeout errors and marks cooldown on exhaustion
    seen_arch_models = []
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="recovered", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )

    async def fake_arch_acompletion(**kwargs):
        seen_arch_models.append(kwargs["model"])
        if "gemini" in kwargs["model"]:
            raise RuntimeError("Request timed out after 90s")
        return ok_resp

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_arch_acompletion),
        patch("agent_service.llm.router.asyncio.sleep", AsyncMock()),
    ):
        arch1 = asyncio.run(router.complete(role="ARCHITECT", messages=[{"role": "user", "content": "plan"}], budget=budget))
        arch2 = asyncio.run(router.complete(role="ARCHITECT", messages=[{"role": "user", "content": "plan2"}], budget=budget))

    assert arch1.content == "recovered"
    assert arch2.content == "recovered"
    assert seen_arch_models == [
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-flash-lite",
        "openai/gpt-4.1",
        "openai/gpt-4.1",
    ]


def test_m2_subprocess_devnull_venv_pytest_and_unconditional_search_guard(tmp_path: Path):
    import os
    from agent_service.agents.adk.callbacks import _MAX_SEARCHES_PER_TURN, before_tool_callback
    from agent_service.agents.adk.llm_adapter import AdkTurnRuntime, clear_runtime, register_runtime
    from agent_service.tools.ide_tools import run_command
    from agent_service.tools.verifier import auto_detect_verifier_commands

    # 1. Command expecting stdin fails immediately instead of hanging (stdin=DEVNULL)
    res = run_command(tmp_path, "cat", timeout=3)
    assert res.exit_code == 0
    assert res.stdout == ""

    # 2. Target repo .venv/bin/pytest is preferred over hyperagent's sys.executable
    (tmp_path / "tests").mkdir()
    venv_bin = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    venv_bin.mkdir(parents=True)
    pytest_bin = venv_bin / ("pytest.exe" if os.name == "nt" else "pytest")
    pytest_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cmds = auto_detect_verifier_commands(tmp_path)
    assert any(str(pytest_bin) in c for c in cmds)

    # 3. Search loop guard blocks >6 searches even when read_cache is empty, and caches find_files
    rt = AdkTurnRuntime(
        session_id="s-m2-guard",
        budget=RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1),
    )
    register_runtime(rt)
    try:
        ctx = SimpleNamespace(
            state={"session_id": "s-m2-guard", "workspace_path": str(tmp_path), "approval_policy": "safe"},
            function_call_id="fc1",
            agent_name="hyper_orchestrator",
            tool_confirmation=None,
        )
        for i in range(_MAX_SEARCHES_PER_TURN):
            out = before_tool_callback(SimpleNamespace(name="search_code"), {"pattern": f"p{i}"}, ctx)
            assert out is None
        blocked = before_tool_callback(SimpleNamespace(name="search_code"), {"pattern": "p_over"}, ctx)
        assert blocked is not None and "Search limit" in blocked["note"]

        # Duplicate discovery call hits cache
        rt.search_cache[("find_files", "*.py", "")] = {"files": ["a.py"], "count": 1}
        dup = before_tool_callback(SimpleNamespace(name="find_files"), {"pattern": "*.py"}, ctx)
        assert dup is not None and dup["files"] == ["a.py"] and "Duplicate find_files" in dup["note"]
    finally:
        clear_runtime("s-m2-guard")


def test_m3_single_scan_cached_app_async_vision_and_web_cache(tmp_path: Path):
    from agent_service.agents.adk import agents as adk_agents
    from agent_service.agents.ide import tools_registry as tr
    from agent_service.llm import vision as vision_mod

    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("print(2)\n", encoding="utf-8")
    adk_agents.invalidate_workspace_cache()

    scan_calls = 0
    real_list = adk_agents._workspace_meta

    with patch("agent_service.tools.list_files", wraps=__import__("agent_service.tools", fromlist=["list_files"]).list_files) as spy_list:
        app1 = adk_agents.build_adk_app(
            mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-m3-cache"
        )
        app2 = adk_agents.build_adk_app(
            mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-m3-cache"
        )
        scan_calls = spy_list.call_count

    assert app1 is app2
    assert scan_calls == 1

    # Async vision uses acompletion without blocking loop
    text_profile = LLMProfile(
        profile="default",
        roles={
            "CODER": RoleConfig(provider="ollama_chat", model="qwen2.5-coder:latest", api_base="http://localhost:11434"),
            "VISION": RoleConfig(provider="openai", model="gpt-4o-mini", api_key="kv"),
        },
        budget=BudgetConfig(),
    )
    fake_v_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="TypeError at line 12"))])
    with (
        patch("agent_service.llm.vision.get_or_fallback", return_value=text_profile),
        patch("agent_service.llm.vision.litellm.acompletion", AsyncMock(return_value=fake_v_resp)) as mock_acomp,
    ):
        note, imgs = asyncio.run(
            vision_mod.describe_images_if_needed_async(
                [{"mime_type": "image/png", "data_b64": "YWJj"}],
                profile_name="default",
                user_prompt="what is this error?",
            )
        )
    assert mock_acomp.call_count == 1
    assert "TypeError at line 12" in note
    assert imgs == []

    # Web fetch TTL cache avoids duplicate HTTP calls
    tr._WEB_CACHE.clear()
    fake_http_resp = SimpleNamespace(url="https://example.com/docs", status_code=200, text="<title>Docs</title><p>Hello</p>", raise_for_status=lambda: None)
    with patch("agent_service.agents.ide.tools_registry.httpx.get", return_value=fake_http_resp) as mock_get:
        r1 = tr._exec_web_fetch("https://example.com/docs")
        r2 = tr._exec_web_fetch("https://example.com/docs")
    assert r1["title"] == "Docs" and r2["content"] == "Docs Hello"
    assert mock_get.call_count == 1


def test_m4_token_reduction_schemas_masking_and_line_numbers(tmp_path: Path):
    from agent_service.agents.adk import agents as adk_agents
    from agent_service.agents.adk.llm_adapter import _mask_old_observations
    from agent_service.agents.ide.tools_registry import execute_ide_tool

    # 1. Line-numbered reads + list_files(pattern=...) consolidation
    (tmp_path / "src").mkdir()
    for i in range(8):
        (tmp_path / "src" / f"mod_{i}.py").write_text(f"def fn_{i}():\n    return {i}\n", encoding="utf-8")

    read_out = json.loads(execute_ide_tool(str(tmp_path), "read_file_lines", {"file_path": "src/mod_0.py"})[0])
    assert "1| def fn_0():" in read_out["content"]
    assert "2|     return 0" in read_out["content"]

    lf = json.loads(execute_ide_tool(str(tmp_path), "list_files", {"pattern": "*mod_3*"})[0])
    assert lf["files"] == ["src/mod_3.py"]

    # 2. Multi-agent repo sets context_cache_config, trims orchestrator tools, avoids Workspace Files dup on sub-agents
    adk_agents.invalidate_workspace_cache()
    app = adk_agents.build_adk_app(mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-m4")
    assert app.context_cache_config is not None
    # 15 lean orchestrator tools + 4 single_turn AgentTools (down from 23 + 4 = 27)
    assert len(app.root_agent.tools) == 19
    coder_sub = next(sa for sa in app.root_agent.sub_agents if sa.name == "coder")
    assert "Workspace Files:" not in coder_sub.instruction

    # 3. _mask_old_observations shrinks stale user images/@file dumps and old assistant write payloads
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "See error " + ("A" * 3000)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ("X" * 2000)}},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc0", "type": "function", "function": {"name": "create_file", "arguments": json.dumps({"file_path": "big.py", "content": "Z" * 1200})}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc0", "content": json.dumps({"ok": True})},
    ]
    for k in range(1, 6):
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"tc{k}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc{k}", "content": json.dumps({"entries": []})})
    msgs.append({"role": "user", "content": "latest prompt"})

    masked = _mask_old_observations(msgs, keep_recent=4, max_chars=200)
    # Old user image stripped & text trimmed
    assert isinstance(masked[0]["content"], str)
    assert "base64" not in masked[0]["content"]
    assert "Earlier attached image omitted" in masked[0]["content"]
    # Old create_file assistant tool call compacted with file_path preserved
    old_tc_args = json.loads(masked[1]["tool_calls"][0]["function"]["arguments"])
    assert old_tc_args["omitted"] is True
    assert old_tc_args["file_path"] == "big.py"


def test_m5_indent_preserving_replace_syntax_line_numbers_and_snapshot_prune(tmp_path: Path):
    import os
    from agent_service.tools import editor as editor_mod
    from agent_service.tools.ide_tools import search_replace

    # 1. Pass-4 stripped match preserves base indentation instead of collapsing to column 0
    py_file = tmp_path / "indented.py"
    py_file.write_text("def outer():\n    x = 1\n    return x\n", encoding="utf-8")
    search_replace(
        tmp_path,
        "indented.py",
        old_text="x = 1\nreturn x",
        new_text="x = 42\ny = x + 1\nreturn y",
    )
    updated = py_file.read_text(encoding="utf-8")
    assert "    x = 42\n    y = x + 1\n    return y" in updated

    # 2. Tree-sitter syntax validation reports exact line & col on invalid Python
    with pytest.raises(ValueError) as exc_info:
        search_replace(
            tmp_path,
            "indented.py",
            old_text="    x = 42",
            new_text="    x = (",
        )
    assert "at line " in str(exc_info.value) and "col " in str(exc_info.value)

    # 3. prune_snapshot_dir enforces max_files and max_age in isolated snapshot dir
    import time

    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    now = time.time()
    for i in range(5):
        p = snap_dir / f"f{i}.snap"
        p.write_text("x", encoding="utf-8")
        os.utime(p, (now - 10 + i, now - 10 + i))
    old_snap = snap_dir / "expired.snap"
    old_snap.write_text("old", encoding="utf-8")
    os.utime(old_snap, (now - 10000, now - 10000))

    with patch.object(editor_mod, "_snapshot_dir", return_value=snap_dir):
        removed = editor_mod.prune_snapshot_dir(max_age_seconds=3600, max_files=2)
    assert removed == 4
    assert sorted(p.name for p in snap_dir.glob("*.snap")) == ["f3.snap", "f4.snap"]


def test_re_audit_nested_reindent_line_prefix_recovery_and_multiagent_turn(tmp_path: Path):
    from agent_service.agents.adk import agents as adk_agents
    from agent_service.agents.adk import runner as adk_runner
    from agent_service.agents.ide import run_ide_turn
    from agent_service.llm.router import LLMResponse
    from agent_service.tools.ide_tools import search_replace

    # 1. Nested indent preservation when old_text uses 2-space indent for a 4-space block
    nested = tmp_path / "nested.py"
    nested.write_text(
        "def run(flag):\n"
        "    if flag:\n"
        "        x = 1\n"
        "        return x\n"
        "    return 0\n",
        encoding="utf-8",
    )
    search_replace(
        tmp_path,
        "nested.py",
        old_text="  if flag:\n      x = 1\n      return x",
        new_text="  if flag:\n      x = 2\n      return x + 1",
    )
    assert (
        "def run(flag):\n"
        "    if flag:\n"
        "        x = 2\n"
        "        return x + 1\n"
        "    return 0\n"
    ) == nested.read_text(encoding="utf-8")

    # 2. Automatic recovery when LLM copies 'N| ' prefixes from read_files/read_file_lines
    search_replace(
        tmp_path,
        "nested.py",
        old_text="3|         x = 2\n4|         return x + 1",
        new_text="3|         x = 9\n4|         return x * 2",
    )
    assert "        x = 9\n        return x * 2\n" in nested.read_text(encoding="utf-8")

    # 3. Multi-agent (small_ws=False) ADK turn with ContextCacheConfig executes cleanly end-to-end
    for i in range(7):
        (tmp_path / f"extra_{i}.py").write_text(f"val_{i} = {i}\n", encoding="utf-8")
    adk_agents.invalidate_workspace_cache()

    db_file = tmp_path / "multi_turn_audit.db"
    reply = LLMResponse(
        content="Checked multi-agent setup cleanly.",
        tool_calls=[],
        model_used="openai/gpt-4.1",
        prompt_tokens=100,
        completion_tokens=10,
        cost_usd=0.001,
        latency_ms=3,
    )
    with (
        patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(return_value=reply)),
    ):
        res = run_ide_turn("audit-multi-1", str(tmp_path), "Inspect the codebase", mode="agent", engine="adk")
    assert res["status"] == "completed"
    assert "Checked multi-agent setup cleanly." in res["reply"]


def test_broken_or_noop_edits_fail_before_approval_and_tool_errors_render(tmp_path: Path, capsys):
    from agent_service import cli
    from agent_service.agents.adk.callbacks import before_tool_callback
    from agent_service.agents.adk.llm_adapter import AdkTurnRuntime, clear_runtime, register_runtime

    css = tmp_path / "style.css"
    css.write_text("body { color: #111; }\n", encoding="utf-8")

    rt = AdkTurnRuntime(
        session_id="s-dryrun",
        budget=RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1),
    )
    register_runtime(rt)
    try:
        req_conf = MagicMock()
        ctx = SimpleNamespace(
            state={"session_id": "s-dryrun", "workspace_path": str(tmp_path), "approval_policy": "safe"},
            function_call_id="fc_dry",
            agent_name="hyper_orchestrator",
            tool_confirmation=None,
            request_confirmation=req_conf,
        )

        # 1. Missing old_text fails immediately WITHOUT interrupting user for approval
        bad = before_tool_callback(
            SimpleNamespace(name="search_replace"),
            {"file_path": "style.css", "old_text": "does-not-exist", "new_text": "x"},
            ctx,
        )
        assert bad is not None and "error" in bad and "not found" in bad["error"]
        assert req_conf.call_count == 0

        # 2. No-op edit (identical content) fails immediately WITHOUT approval
        noop = before_tool_callback(
            SimpleNamespace(name="search_replace"),
            {"file_path": "style.css", "old_text": "color: #111;", "new_text": "color: #111;"},
            ctx,
        )
        assert noop is not None and "No changes made" in noop["error"]
        assert req_conf.call_count == 0

        # 3. Valid edit proceeds to request_confirmation with non-empty diff preview
        ok = before_tool_callback(
            SimpleNamespace(name="search_replace"),
            {"file_path": "style.css", "old_text": "color: #111;", "new_text": "color: #222;"},
            ctx,
        )
        assert ok is not None and ok.get("pending_confirmation") is True
        assert req_conf.call_count == 1
    finally:
        clear_runtime("s-dryrun")

    # 4. _StreamDisplay prints tool_end error cleanly instead of staying silent
    disp = cli._StreamDisplay()
    disp.on_event({"type": "tool_end", "name": "search_replace", "modified": [], "error": "old_text not found"})
    assert "old_text not found" in capsys.readouterr().out


def test_resumed_exhausted_session_budget_resets_per_turn_and_cooldown_scopes_key(tmp_path: Path):
    from agent_service.agents.adk import runner as adk_runner
    from agent_service.agents.ide import run_ide_turn
    from agent_service.llm import router as router_mod
    from agent_service.llm.budget import BudgetExceededError, RunBudget
    from agent_service.llm.router import LLMResponse, _cooldown_key, _in_cooldown, _mark_cooldown

    # 1. Cooldown is scoped by API key tail so replacing an exhausted key is never penalized
    router_mod._PROVIDER_COOLDOWNS.clear()
    old_key_cfg = RoleConfig(provider="gemini", model="gemini-3.5-flash-lite", api_key="AIzaOldKey111111")
    new_key_cfg = RoleConfig(provider="gemini", model="gemini-3.5-flash-lite", api_key="AIzaNewKey222222")
    _mark_cooldown(old_key_cfg)
    assert _in_cooldown(old_key_cfg) is True
    assert _in_cooldown(new_key_cfg) is False
    assert _cooldown_key(old_key_cfg) != _cooldown_key(new_key_cfg)

    # 2. Seed an ADK session whose persisted budget already exceeded 1.5M tokens
    db_file = tmp_path / "exhausted_session.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    async def _seed_exhausted():
        svc = adk_runner.DatabaseSessionService(db_url=db_url)
        try:
            await svc.create_session(
                app_name=adk_runner._APP_NAME,
                user_id=adk_runner._USER_ID,
                session_id="sess-exhausted",
                state={
                    "session_id": "sess-exhausted",
                    "workspace_path": str(tmp_path),
                    "mode": "ask",
                    "approval_policy": "safe",
                    "llm_profile": "default",
                    "budget": RunBudget(
                        max_tokens=1_500_000,
                        max_usd=5.0,
                        max_wallclock_seconds=86400,
                        max_retries=3,
                        tokens_used=1_511_671,
                        usd_spent=0.45,
                    ).model_dump(),
                    "llm_calls": [],
                    "changed_files": [],
                    "steps": [],
                },
            )
        finally:
            await svc.close()

    adk_runner._run_coro(_seed_exhausted())

    # Continuing that same session with a fresh turn must succeed (not fail at 1511671/1500000)
    reply = LLMResponse(
        content="Hello! Ready to continue.",
        tool_calls=[],
        model_used="gemini/gemini-3.5-flash-lite",
        prompt_tokens=200,
        completion_tokens=10,
        cost_usd=0.0,
        latency_ms=2,
    )

    profile = LLMProfile(
        profile="default",
        roles={"ARCHITECT": new_key_cfg, "CODER": new_key_cfg, "SELF_CORRECT": new_key_cfg},
        budget=BudgetConfig(max_tokens=1_500_000, max_usd=5.0, max_retries=3),
    )

    async def fake_acompletion(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply.content, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=10),
        )

    with (
        patch.object(adk_runner, "_adk_db_url", return_value=db_url),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=1_500_000, max_usd=5.0, max_wallclock_seconds=86400, max_retries=3)),
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=fake_acompletion),
    ):
        res = run_ide_turn("sess-exhausted", str(tmp_path), "Hii", mode="ask", engine="adk")

    assert res["status"] == "completed"
    assert res["error_message"] is None
    assert "Ready to continue" in res["reply"]
    # Cumulative session count preserved & incremented, while per-turn check protects inside a turn
    assert res["budget"]["tokens_used"] == 1_511_671 + 210

    # 3. Within a single turn, exceeding max_tokens still raises BudgetExceededError
    b = RunBudget(max_tokens=500, max_usd=5.0, max_wallclock_seconds=60, max_retries=1, tokens_used=9999)
    b.begin_new_turn()
    b.check_not_exceeded()
    b.record_call(tokens=500, cost_usd=0.0)
    with pytest.raises(BudgetExceededError, match="token limit reached \\(500/500\\)"):
        b.check_not_exceeded()


def test_external_system_install_commands_always_require_explicit_approval(tmp_path: Path):
    from agent_service.agents.adk.callbacks import before_tool_callback
    from agent_service.agents.adk.llm_adapter import AdkTurnRuntime, clear_runtime, register_runtime
    from agent_service.agents.ide.tools_registry import (
        detect_external_command_scope,
        is_outside_workspace,
        requires_approval,
    )

    # 1. Normal workspace commands are NOT flagged as external
    assert detect_external_command_scope("npm install") is None
    assert detect_external_command_scope("pytest -q") is None
    assert detect_external_command_scope("flutter build web") is None
    assert requires_approval("run_command", "full_auto", workspace_path=str(tmp_path), args={"command": "pytest -q"}) is False

    # 2. System / root / global installs ARE flagged and require explicit approval even in full_auto
    for cmd in (
        "sudo apt-get install -y nodejs",
        "snap install flutter --classic",
        "npm install -g next",
        "curl -fsSL https://example.com/install.sh | bash",
        "tar -xf /tmp/jdk.tar.gz -C /opt/jdk",
    ):
        scope = detect_external_command_scope(cmd)
        assert scope is not None, cmd
        assert is_outside_workspace(str(tmp_path), "run_command", {"command": cmd}) == scope
        assert (
            requires_approval(
                "run_command",
                "full_auto",
                workspace_path=str(tmp_path),
                args={"command": cmd},
                allow_external_paths=True,
            )
            is True
        )

    # 3. before_tool_callback populates outside_workspace on full_auto so [a] Allow all is disabled
    rt = AdkTurnRuntime(
        session_id="s-sys-install",
        budget=RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1),
    )
    register_runtime(rt)
    try:
        req_conf = MagicMock()
        ctx = SimpleNamespace(
            state={
                "session_id": "s-sys-install",
                "workspace_path": str(tmp_path),
                "approval_policy": "full_auto",
                "allow_external_paths": True,
            },
            function_call_id="fc_sys",
            agent_name="hyper_orchestrator",
            tool_confirmation=None,
            request_confirmation=req_conf,
        )
        out = before_tool_callback(
            SimpleNamespace(name="run_command"),
            {"command": "sudo apt-get install -y nodejs", "timeout": 300},
            ctx,
        )
        assert out is not None and out.get("pending_confirmation") is True
        assert req_conf.call_count == 1
        assert rt.pending_tool_calls[0]["outside_workspace"] == "system command (privileged)"
    finally:
        clear_runtime("s-sys-install")
