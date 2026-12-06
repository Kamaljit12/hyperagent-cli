import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import git
import pytest
from fastapi import HTTPException
from pydantic import BaseModel


def _ensure_stub_modules():
    """Stub optional runtime packages not installed in local test env (e.g. litellm, langgraph-checkpoint-sqlite)."""
    if "litellm" not in sys.modules:
        litellm_stub = types.ModuleType("litellm")
        litellm_stub.set_verbose = False
        litellm_stub.drop_params = True
        litellm_stub.disable_cost_calc = True
        litellm_stub.acompletion = AsyncMock()
        litellm_stub.completion_cost = MagicMock(return_value=0.0)
        sys.modules["litellm"] = litellm_stub

    if "langgraph.checkpoint.sqlite" not in sys.modules:
        sqlite_mod = types.ModuleType("langgraph.checkpoint.sqlite")

        class _DummySqliteSaver:
            def __init__(self, conn):
                self.conn = conn

        sqlite_mod.SqliteSaver = _DummySqliteSaver
        sys.modules["langgraph.checkpoint.sqlite"] = sqlite_mod


_ensure_stub_modules()

from agent_service.llm.budget import RunBudget
from agent_service.llm.profile_store import BudgetConfig, LLMProfile, RoleConfig
from agent_service.llm.router import LLMRouter
from agent_service.llm.structured import supports_json_mode
from agent_service.routes.config import require_admin
from agent_service.schemas.state import get_budget
from agent_service.tools.editor import cleanup_snapshots
from agent_service.tools.git_ops import commit_all
from agent_service.tools.verifier import VerifyResult


def test_anthropic_not_in_json_mode():
    assert supports_json_mode("anthropic/claude-sonnet-4-5") is False
    assert supports_json_mode("openai/gpt-4.1") is True
    assert supports_json_mode("gemini/gemini-2.5-pro") is True


def test_router_reformat_accumulates_tokens():
    class SampleSchema(BaseModel):
        value: int

    profile = LLMProfile(
        profile="default",
        roles={
            "ARCHITECT": RoleConfig(provider="openai", model="gpt-4.1", api_key="test-key"),
        },
        budget=BudgetConfig(),
    )

    bad_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )
    good_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"value": 42}'))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
    )

    router = LLMRouter()
    budget = RunBudget(max_tokens=1000, max_usd=1.0, max_wallclock_seconds=60, max_retries=1)

    with (
        patch("agent_service.llm.router.get_or_fallback", return_value=profile),
        patch("agent_service.llm.router.litellm.acompletion", AsyncMock(side_effect=[bad_resp, good_resp])),
    ):
        resp = asyncio.run(
            router.complete(
                role="ARCHITECT",
                messages=[{"role": "user", "content": "hi"}],
                response_schema=SampleSchema,
                budget=budget,
            )
        )

    assert resp.parsed == SampleSchema(value=42)
    assert resp.prompt_tokens == 150
    assert resp.completion_tokens == 30
    assert budget.tokens_used == 180


def test_commit_all_cleans_snapshots_and_sets_identity(tmp_path: Path):
    repo = git.Repo.init(tmp_path)
    target = tmp_path / "app.py"
    snap = tmp_path / "app.py.snap"
    target.write_text("print('fixed')\n", encoding="utf-8")
    snap.write_text("print('old')\n", encoding="utf-8")

    sha = commit_all(tmp_path, "fix: update app")

    assert sha
    assert not snap.exists()
    committed_files = [item.path for item in repo.head.commit.tree.traverse()]
    assert "app.py" in committed_files
    assert "app.py.snap" not in committed_files


def test_cleanup_snapshots_skips_git_dir(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    git_snap = tmp_path / ".git" / "keep.snap"
    git_snap.write_text("keep", encoding="utf-8")
    repo_snap = tmp_path / "foo.py.snap"
    repo_snap.write_text("remove", encoding="utf-8")

    removed = cleanup_snapshots(tmp_path)

    assert removed == 1
    assert not repo_snap.exists()
    assert git_snap.exists()


def test_get_budget_coerces_dict():
    state = {
        "budget": {
            "max_tokens": 500,
            "max_usd": 2.0,
            "max_wallclock_seconds": 60,
            "max_retries": 2,
            "tokens_used": 10,
        }
    }
    b = get_budget(state)
    assert isinstance(b, RunBudget)
    assert b.tokens_used == 10
    assert isinstance(state["budget"], RunBudget)


def test_coder_path_traversal_blocked(tmp_path: Path):
    from agent_service.agents.coder.nodes import _safe_repo_path

    inside = _safe_repo_path(str(tmp_path), "src/main.py")
    assert inside == (tmp_path / "src/main.py").resolve()

    with pytest.raises(ValueError, match="Unsafe file path"):
        _safe_repo_path(str(tmp_path), "../outside.py")

    with pytest.raises(ValueError, match="Unsafe file path"):
        _safe_repo_path(str(tmp_path), str(tmp_path.parent / "abs.py"))


def test_coder_verification_ignores_skipped_commands():
    from agent_service.agents.coder.nodes import node_run_verification

    state = {
        "task_id": "t1",
        "workspace_path": "/tmp/repo",
        "technical_spec": {
            "task_id": "t1",
            "root_cause_summary": "bug",
            "confidence_score": 0.9,
            "affected_files": ["a.py"],
            "modification_plan": [],
            "verification_commands": ["echo not-allowed"],
        },
    }

    skipped = VerifyResult(command="echo not-allowed", exit_code=-2, stdout="", stderr="SKIPPED")
    with patch("agent_service.agents.coder.nodes.verify_all", return_value=[skipped]):
        out = node_run_verification(state)

    assert out["test_exit_code"] == 0


def test_self_correct_preserves_state_on_budget_exceeded():
    from agent_service.agents.coder.nodes import node_self_correct

    budget = RunBudget(max_tokens=100, max_usd=1.0, max_wallclock_seconds=60, max_retries=0)
    state = {
        "task_id": "t1",
        "repo_url": "https://github.com/org/repo.git",
        "callback_url": "http://localhost:3000/webhook",
        "workspace_path": "/tmp/repo",
        "technical_spec": {
            "task_id": "t1",
            "root_cause_summary": "bug",
            "confidence_score": 0.9,
            "affected_files": ["a.py"],
            "modification_plan": [],
            "verification_commands": [],
        },
        "budget": budget,
        "status": "verifying",
    }

    out = node_self_correct(state)
    assert out["status"] == "budget_exceeded"
    assert out["task_id"] == "t1"
    assert out["callback_url"] == "http://localhost:3000/webhook"


def test_require_admin_constant_time():
    with patch("agent_service.routes.config.settings.admin_api_key", "secret-123"):
        asyncio.run(require_admin("secret-123"))
        with pytest.raises(HTTPException) as exc:
            asyncio.run(require_admin("wrong-key"))
        assert exc.value.status_code == 401
