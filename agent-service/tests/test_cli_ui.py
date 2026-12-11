import asyncio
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
from agent_service.agents.ide import run_ide_turn
from agent_service.llm.budget import RunBudget
from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
from agent_service.llm.router import LLMResponse, LLMRouter


def test_preview_tool_diff_for_create_file_new_and_overwrite(tmp_path: Path):
    # New file preview
    diff_new = cli._preview_tool_diff(
        str(tmp_path),
        "create_file",
        {"file_path": "index.html", "content": "<h1>Hi</h1>\n<p>Body</p>\n"},
    )
    assert "+++ b/index.html" in diff_new
    assert "+<h1>Hi</h1>" in diff_new
    added, removed = cli._diff_stats(diff_new)
    assert added == 2
    assert removed == 0

    # Overwriting existing file shows real unified diff
    (tmp_path / "index.html").write_text("<h1>Hi</h1>\n<p>Old</p>\n", encoding="utf-8")
    diff_upd = cli._preview_tool_diff(
        str(tmp_path),
        "create_file",
        {"file_path": "index.html", "content": "<h1>Hi</h1>\n<p>New</p>\n"},
    )
    assert "-<p>Old</p>" in diff_upd
    assert "+<p>New</p>" in diff_upd
    added2, removed2 = cli._diff_stats(diff_upd)
    assert added2 == 1
    assert removed2 == 1


def test_render_approval_card_truncates_and_expands(tmp_path: Path, capsys):
    big_content = "\n".join(f"line {i}" for i in range(1, 50))
    tc = {
        "id": "tc1",
        "name": "create_file",
        "arguments": {"file_path": "big.txt", "content": big_content},
    }
    truncated = cli._render_approval_card(str(tmp_path), tc, full=False)
    assert truncated is True

    not_truncated = cli._render_approval_card(str(tmp_path), tc, full=True)
    assert not_truncated is False


def test_collect_workspace_file_diffs_git_and_snapshot_fallback(tmp_path: Path):
    # 1. Non-git folder uses .snap backup
    non_git = tmp_path / "plain"
    non_git.mkdir()
    (non_git / "a.py").write_text("x = 2\n", encoding="utf-8")
    (non_git / "a.py.snap").write_text("x = 1\n", encoding="utf-8")
    items = cli._collect_workspace_file_diffs(str(non_git))
    assert len(items) == 1
    assert items[0]["file"] == "a.py"
    assert items[0]["added"] == 1
    assert items[0]["removed"] == 1

    # 2. Git repo includes both modified tracked and new untracked files
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = git.Repo.init(repo_dir)
    (repo_dir / "tracked.py").write_text("v = 1\n", encoding="utf-8")
    with repo.config_writer() as w:
        w.set_value("user", "name", "Test")
        w.set_value("user", "email", "t@example.com")
    repo.git.add("-A")
    repo.index.commit("init")

    (repo_dir / "tracked.py").write_text("v = 2\n", encoding="utf-8")
    (repo_dir / "brand_new.html").write_text("<div>ok</div>\n", encoding="utf-8")
    git_items = cli._collect_workspace_file_diffs(str(repo_dir))
    by_name = {i["file"]: i for i in git_items}
    assert "tracked.py" in by_name
    assert by_name["tracked.py"]["added"] == 1 and by_name["tracked.py"]["removed"] == 1
    assert "brand_new.html" in by_name
    assert by_name["brand_new.html"]["status"] == "created"
    assert by_name["brand_new.html"]["added"] == 1


def test_handle_approval_allow_session_auto_approves_remaining_files(tmp_path: Path):
    db_file = tmp_path / "adk_allow_sess.db"
    calls = [
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_html",
                "type": "function",
                "function": {"name": "create_file", "arguments": '{"file_path": "index.html", "content": "<h1>Hi</h1>\\n"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=10,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_css",
                "type": "function",
                "function": {"name": "create_file", "arguments": '{"file_path": "style.css", "content": "body { margin: 0; }\\n"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=10,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=5,
        ),
        LLMResponse(
            content="Created index.html and style.css.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=15,
            completion_tokens=8,
            cost_usd=0.0,
            latency_ms=5,
        ),
    ]

    with (
        patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=2)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=calls)),
        patch("builtins.input", side_effect=["a"]),
    ):
        display = cli._StreamDisplay()
        turn = run_ide_turn(
            "cli-allow-sess",
            str(tmp_path),
            "Create index.html and style.css",
            approval_policy="safe",
            engine="adk",
            on_event=display.on_event,
        )
        assert turn["status"] == "approval_required"
        final_res, new_policy = cli._handle_approval(
            "cli-allow-sess",
            str(tmp_path),
            turn,
            display,
            policy="safe",
            engine="adk",
        )

    assert new_policy == "auto_edit"
    assert final_res["status"] == "completed"
    assert (tmp_path / "index.html").exists()
    assert (tmp_path / "style.css").exists()


def test_router_retries_transient_503_and_formats_cli_error():
    profile = LLMProfile(
        profile="default",
        roles={"CODER": RoleConfig(provider="gemini", model="gemini-2.5-flash", api_key="k")},
        budget=BudgetConfig(),
    )
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="recovered!", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )

    attempts = {"count": 0}

    async def flaky_acompletion(**kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError('503 {"error": {"code": 503, "status": "UNAVAILABLE"}}')
        return ok_resp

    router = LLMRouter()
    budget = RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", side_effect=flaky_acompletion),
        patch("agent_service.llm.router.asyncio.sleep", AsyncMock()),
    ):
        resp = asyncio.run(
            router.complete_with_tools(
                role="CODER",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                budget=budget,
            )
        )

    assert attempts["count"] == 2
    assert resp.content == "recovered!"
    assert "503 high demand" in cli._format_cli_error('ServiceUnavailableError: 503 {"status": "UNAVAILABLE"}').lower()


def test_adk_subagents_have_no_transfer_targets(tmp_path: Path):
    from google.adk.flows.llm_flows import agent_transfer
    from agent_service.agents.adk.agents import build_root_agent

    root = build_root_agent(mode="agent", profile_name="default", workspace_path=str(tmp_path), session_id="s-notransfer")
    assert agent_transfer._get_transfer_targets(root) == []
    for sa in root.sub_agents:
        assert agent_transfer._get_transfer_targets(sa) == []


def test_handle_approval_renders_key_hints_and_handles_feedback_prompt(tmp_path: Path, capsys):
    db_file = tmp_path / "adk_fb.db"
    calls = [
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_1",
                "type": "function",
                "function": {"name": "create_file", "arguments": '{"file_path": "a.txt", "content": "hi\\n"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.0,
            latency_ms=2,
        ),
        LLMResponse(
            content="Got feedback, skipped a.txt.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=12,
            completion_tokens=5,
            cost_usd=0.0,
            latency_ms=2,
        ),
    ]

    with (
        patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=calls)),
        # First enter an unrecognized typo '?', then choose 'f' and provide feedback
        patch("builtins.input", side_effect=["?", "f", "Use a.html instead"]),
    ):
        display = cli._StreamDisplay()
        turn = run_ide_turn("cli-fb-test", str(tmp_path), "Create a.txt", approval_policy="safe", engine="adk", on_event=display.on_event)
        res, pol = cli._handle_approval("cli-fb-test", str(tmp_path), turn, display, policy="safe", engine="adk")

    out = capsys.readouterr().out
    assert "[y]" in out and "[a]" in out and "[n]" in out and "[f]" in out
    assert "Unrecognized option" in out
    assert res["status"] == "completed"
    assert pol == "safe"
    assert not (tmp_path / "a.txt").exists()


def test_collapsed_approval_toggles_with_v_and_ptk_widget(tmp_path: Path, capsys):
    db_file = tmp_path / "adk_collapse.db"
    target = tmp_path / "script.js"
    target.write_text("const a = 1;\n", encoding="utf-8")

    calls = [
        LLMResponse(
            content="",
            tool_calls=[{
                "id": "tc_edit",
                "type": "function",
                "function": {"name": "search_replace", "arguments": '{"file_path": "script.js", "old_text": "const a = 1;", "new_text": "const a = 42;"}'},
            }],
            model_used="openai/gpt-4.1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.0,
            latency_ms=2,
        ),
        LLMResponse(
            content="Updated script.js.",
            tool_calls=[],
            model_used="openai/gpt-4.1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.0,
            latency_ms=2,
        ),
    ]

    with (
        patch.object(adk_runner, "_adk_db_url", return_value=f"sqlite+aiosqlite:///{db_file.as_posix()}"),
        patch("agent_service.agents.ide.graph._resolve_budget", return_value=RunBudget(max_tokens=10000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)),
        patch("agent_service.agents.ide.graph._router.complete_with_tools", AsyncMock(side_effect=calls)),
        # Starts collapsed -> press 'v' to view code -> press 'y' to approve
        patch("builtins.input", side_effect=["v", "y"]),
    ):
        display = cli._StreamDisplay()
        turn = run_ide_turn("cli-collapse", str(tmp_path), "Update script.js", approval_policy="safe", engine="adk", on_event=display.on_event)
        res, _ = cli._handle_approval("cli-collapse", str(tmp_path), turn, display, policy="safe", engine="adk")

    out = capsys.readouterr().out
    assert "Code hidden" in out
    assert "const a = 42;" in out
    assert res["status"] == "completed"
    assert "const a = 42;" in target.read_text(encoding="utf-8")

    # Verify interactive PTK inline Application handles Down arrow (expand) + 'y' cleanly
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    orig_app_cls = cli.Application
    captured_apps = []

    class PatchedApp(orig_app_cls):
        def __init__(self, *args, **kwargs):
            self._pipe_cm = create_pipe_input()
            self._pipe = self._pipe_cm.__enter__()
            kwargs["input"] = self._pipe
            kwargs["output"] = DummyOutput()
            super().__init__(*args, **kwargs)
            captured_apps.append(self)

        def run(self, *args, **kwargs):
            try:
                # Send Down arrow (\x1b[B) to expand, then 'y' to approve
                self._pipe.send_text("\x1b[By")
                return super().run(*args, **kwargs)
            finally:
                self._pipe_cm.__exit__(None, None, None)

    tc = {"id": "tc1", "name": "create_file", "arguments": {"file_path": "demo.js", "content": "console.log(1);\n"}}
    with patch.object(cli, "Application", PatchedApp):
        choice = cli._ptk_approval_prompt(str(tmp_path), [tc], has_outside=False, allow_label="Allow all file edits this session")
    assert choice == "y"
    assert len(captured_apps) == 1


def test_multiline_shift_enter_inserts_newline_and_enter_submits():
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    cli._register_multiline_newline_keys()
    kb = cli._build_prompt_key_bindings()

    with create_pipe_input() as pipe_in:
        session = cli.PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            key_bindings=kb,
            multiline=True,
        )
        # Shift+Enter via CSI-u (\x1b[13;2u), modifyOtherKeys (\x1b[27;2;13~), Ctrl+J (\n), then Enter (\r)
        pipe_in.send_text("first line\x1b[13;2usecond line\x1b[27;2;13~third line\nfourth line\r")
        result = session.prompt("❯ ")

    assert result == "first line\nsecond line\nthird line\nfourth line"


def test_alt_v_and_clipboard_image_paste_wayland_uri_and_fallback(tmp_path: Path):
    import base64
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    # 1. File URI decoding for copied image files (e.g. Nautilus/Dolphin Ctrl+C)
    img_path = tmp_path / "shot.png"
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-data"
    img_path.write_bytes(png_bytes)

    parsed = cli._image_dict_from_file_ref(f"file://{img_path.as_posix()}\n")
    assert parsed is not None
    assert parsed["mime_type"] == "image/png"
    assert base64.b64decode(parsed["data_b64"]) == png_bytes

    # 2. Toolkit clipboard fallback parses PNG output cleanly when wl-paste/xclip are absent
    fake_proc = SimpleNamespace(
        returncode=0,
        stdout="PNG:" + base64.b64encode(png_bytes).decode("ascii"),
        stderr="",
    )
    with (
        patch("agent_service.cli.os.name", "posix"),
        patch("agent_service.cli.shutil.which", return_value=None),
        patch("agent_service.cli.subprocess.run", return_value=fake_proc),
    ):
        grabbed, msg = cli._grab_clipboard_image_with_status()
    assert grabbed is not None
    assert grabbed["mime_type"] == "image/png"
    assert msg == ""

    # 3. Alt+v, Alt+Shift+V, and CSI-u Alt+V (\x1b[118;3u) all invoke on_paste_image in PromptSession
    cli._register_multiline_newline_keys()
    attached: list[int] = []

    def fake_paste_image(buf) -> bool:
        attached.append(len(attached) + 1)
        buf.insert_text(f"[Image #{len(attached)}] ")
        return True

    def fake_paste_text(buf, txt: str) -> bool:
        ref = cli._image_dict_from_file_ref(txt)
        if ref:
            attached.append(len(attached) + 1)
            buf.insert_text(f"[Image #{len(attached)}] ")
            return True
        return False

    kb = cli._build_prompt_key_bindings(
        on_paste_image=fake_paste_image,
        on_paste_text=fake_paste_text,
    )
    with create_pipe_input() as pipe_in:
        session = cli.PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            key_bindings=kb,
            multiline=True,
        )
        # Send Alt+v (\x1bv), CSI-u Alt+v (\x1b[118;3u), modifyOtherKeys Alt+V (\x1b[27;3;86~),
        # and bracketed paste of image path, then Enter (\r)
        pipe_in.send_text(
            f"\x1bv\x1b[118;3u\x1b[27;3;86~\x1b[200~{img_path.as_posix()}\x1b[201~check this\r"
        )
        res = session.prompt("❯ ")

    assert attached == [1, 2, 3, 4]
    assert res == "[Image #1] [Image #2] [Image #3] [Image #4] check this"


def test_version_display_in_banner_and_flag(tmp_path: Path, capsys):
    import subprocess
    from agent_service import __version__

    # 1. Banner renders current version cleanly
    cli._print_banner(str(tmp_path), "openai/gpt-4.1", "agent", "safe", engine="adk")
    banner_out = capsys.readouterr().out
    assert f"v{__version__}" in banner_out

    # 2. --version flag exits 0 quickly and prints hyperagent version
    proc = subprocess.run(
        [sys.executable, "-m", "agent_service.cli", "--version"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert proc.returncode == 0
    assert __version__ in (proc.stdout + proc.stderr)


def test_ctrl_v_no_crash_and_any_file_paste(tmp_path: Path):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    ws = tmp_path / "repo"
    ws.mkdir()
    code_file = ws / "app.py"
    code_file.write_text("print('hi')\n", encoding="utf-8")
    outside_file = tmp_path / "notes.txt"
    outside_file.write_text("external note\n", encoding="utf-8")

    # 1. File ref parsing & formatting inside vs outside workspace
    refs = cli._parse_file_refs(f"file://{code_file.as_posix()}\n{outside_file.as_posix()}\n")
    assert refs == [code_file, outside_file]
    formatted = cli._format_attached_file_tokens(refs, str(ws))
    assert "@app.py" in formatted
    assert str(outside_file.resolve()) in formatted

    # 2. Ctrl+V (\x16) when no image is attached does not crash with paste_clipboard AttributeError
    kb = cli._build_prompt_key_bindings(
        on_paste_image=lambda buf: False,
        on_paste_fallback=lambda buf: (buf.insert_text("pasted text "), True)[1],
    )
    with create_pipe_input() as pipe_in:
        session = cli.PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            key_bindings=kb,
            multiline=True,
        )
        pipe_in.send_text("\x16hello\r")
        out = session.prompt("❯ ")
    assert out == "pasted text hello"


def test_kitty_csiu_keys_backslash_newline_and_alt_enter():
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    cli._register_multiline_newline_keys()
    kb = cli._build_prompt_key_bindings()

    with create_pipe_input() as pipe_in:
        session = cli.PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            key_bindings=kb,
            multiline=True,
        )
        # Backslash + Enter (\r), Alt+Enter (\x1b\r), KP Shift+Enter (\x1b[57414;2u),
        # CSI-u Backspace (\x1b[127u) deleting 'X', then CSI-u Enter (\x1b[13u) submitting
        pipe_in.send_text("one\\\rtwo\x1b\rthree\x1b[57414;2ufourX\x1b[127u\x1b[13u")
        out = session.prompt("❯ ")

    assert out == "one\ntwo\nthree\nfour"


def test_configure_model_reuses_saved_api_key_when_skipped_and_updates_when_given(tmp_path: Path):
    from agent_service.llm import profile_store as ps

    local_cfg = tmp_path / "profiles.json"
    saved_store: dict[str, LLMProfile] = {}

    def fake_get(name: str):
        return saved_store.get(name)

    def fake_save(prof: LLMProfile) -> LLMProfile:
        saved_store[prof.profile] = ps.LLMProfile.model_validate(prof.model_dump())
        for rc in prof.roles.values():
            if rc.api_key:
                bucket = ps._provider_key_bucket(rc.provider, rc.api_base)
                saved_store[prof.profile].provider_keys[bucket] = rc.api_key
        return saved_store[prof.profile]

    # Seed initial Gemini profile with key AIzaOldKey1234
    fake_save(
        LLMProfile(
            profile="default",
            roles={
                "CODER": RoleConfig(provider="gemini", model="gemini-2.5-flash", api_key="AIzaOldKey1234"),
                "ARCHITECT": RoleConfig(provider="gemini", model="gemini-2.5-flash", api_key="AIzaOldKey1234"),
                "SELF_CORRECT": RoleConfig(provider="gemini", model="gemini-2.5-flash", api_key="AIzaOldKey1234"),
            },
        )
    )

    with (
        patch.object(ps, "_LOCAL_CONFIG_PATH", local_cfg),
        patch("agent_service.cli.get_profile", side_effect=fake_get),
        patch("agent_service.cli.save_profile", side_effect=fake_save),
    ):
        # 1. Switch Gemini model and press Enter on API key -> reuses AIzaOldKey1234
        with (
            patch("builtins.input", side_effect=["3", "gemini-3.5-flash-lite", "", "", ""]),
            patch("agent_service.cli.getpass.getpass", return_value=""),
        ):
            p1 = cli.configure_model_interactive("default")
        assert p1.roles["CODER"].model == "gemini-3.5-flash-lite"
        assert p1.roles["CODER"].api_key == "AIzaOldKey1234"

        # 2. Switch to local Ollama temporarily, then switch back to Gemini skipping key -> still has AIzaOldKey1234!
        with (
            patch("builtins.input", side_effect=["1", "http://localhost:11434", "qwen2.5-coder:latest", "", "", ""]),
            patch("agent_service.cli._fetch_ollama_models", return_value=[]),
        ):
            p_ollama = cli.configure_model_interactive("default")
        assert p_ollama.roles["CODER"].provider == "ollama_chat"
        assert p_ollama.provider_keys["gemini"] == "AIzaOldKey1234"

        with (
            patch("builtins.input", side_effect=["3", "gemini-2.5-pro", "", "", ""]),
            patch("agent_service.cli.getpass.getpass", return_value=""),
        ):
            p_back = cli.configure_model_interactive("default")
        assert p_back.roles["CODER"].model == "gemini-2.5-pro"
        assert p_back.roles["CODER"].api_key == "AIzaOldKey1234"

        # 3. Provide a new key explicitly -> replaces saved key
        with (
            patch("builtins.input", side_effect=["3", "gemini-2.5-pro", "", "", ""]),
            patch("agent_service.cli.getpass.getpass", return_value="AIzaBrandNewKey9999"),
        ):
            p_new = cli.configure_model_interactive("default")
        assert p_new.roles["CODER"].api_key == "AIzaBrandNewKey9999"
        assert p_new.provider_keys["gemini"] == "AIzaBrandNewKey9999"
        assert "BrandNewKey" not in p_new.masked().provider_keys["gemini"]
