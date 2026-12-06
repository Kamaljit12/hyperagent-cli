# Agent Checkpointing & Session Management — Implementation Plan

## Goal

Resume agent jobs from the last completed node instead of starting from scratch on failure or stop.
Give the user explicit control via Resume / Restart from scratch buttons.

---

## Behaviour Matrix

| Agent State         | DB Status         | Checkpoint | Buttons Shown                          |
|---------------------|-------------------|------------|----------------------------------------|
| Never run           | —                 | None       | `Generate spec`                        |
| Running             | pending / coding  | Growing    | `In progress...` + `Stop`             |
| Failed / Stopped    | failed            | Kept       | `Resume` + `Restart from scratch`     |
| Completed           | completed         | Deleted    | `Regenerate spec`                      |

**Stop → Resume** = checkpoint kept, picks up from last completed node  
**Regenerate / Restart from scratch** = checkpoint deleted, full fresh run  
**Crash / timeout** = checkpoint kept automatically, same as Stop  

---

## Session ID Design

```
Spec agent (Architect):   thread_id = "analyze-{issue_id}"
Coder agent:              thread_id = "execute-{issue_id}"
```

- Each issue has two independent sessions (spec + coder)
- Sessions never share state across issues
- thread_id is stable — same issue always maps to same checkpoint key

---

## Checkpoint Storage

- **Engine:** `langgraph-checkpoint-sqlite` (official LangGraph package)
- **File:** `/workspaces/checkpoints/agent_checkpoints.db`
- **Volume:** existing `workspaces` Docker named volume → survives container restarts
- **Isolation:** LangGraph namespaces checkpoints by thread_id internally

---

## Implementation Steps

### Step 1 — Install dependency

**File:** `agent-service/requirements.txt`

```
langgraph-checkpoint-sqlite
```

---

### Step 2 — Checkpointer singleton

**New file:** `agent-service/agent_service/checkpointer.py`

```python
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver

_DB_PATH = Path("/workspaces/checkpoints/agent_checkpoints.db")

def get_checkpointer() -> SqliteSaver:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver.from_conn_string(str(_DB_PATH))

def delete_checkpoint(thread_id: str) -> None:
    """Delete checkpoint for a thread (fresh start)."""
    cp = get_checkpointer()
    # list and delete all tuples for this thread
    for config in cp.list(config={"configurable": {"thread_id": thread_id}}):
        cp.delete(config)
```

---

### Step 3 — Wire checkpointer into Architect graph

**File:** `agent-service/agent_service/agents/architect/graph.py`

```python
from ...checkpointer import get_checkpointer

# compile with checkpointer
_checkpointer = get_checkpointer()
_architect_graph = graph.compile(checkpointer=_checkpointer)

def run_architect_job(payload: dict, trace_id: str) -> None:
    state = build_initial_state(payload, trace_id)
    thread_id = f"analyze-{payload['task_id']}"
    config = {"configurable": {"thread_id": thread_id}}
    _architect_graph.invoke(state, config=config)
```

---

### Step 4 — Wire checkpointer into Coder graph

**File:** `agent-service/agent_service/agents/coder/graph.py`

```python
from ...checkpointer import get_checkpointer

_checkpointer = get_checkpointer()
_coder_graph = graph.compile(checkpointer=_checkpointer)

def run_coder_job(payload: dict, trace_id: str) -> None:
    state = build_initial_state(payload, trace_id)
    thread_id = f"execute-{payload['task_id']}"
    config = {"configurable": {"thread_id": thread_id}}
    _coder_graph.invoke(state, config=config)
```

---

### Step 5 — Add checkpoint delete endpoint to agent service

**File:** `agent-service/agent_service/main.py`

```python
@app.delete("/agent/checkpoints/{thread_id}", status_code=200)
async def delete_checkpoint_endpoint(thread_id: str):
    """Delete checkpoint for a thread (used for Restart from scratch)."""
    from .checkpointer import delete_checkpoint
    delete_checkpoint(thread_id)
    return {"thread_id": thread_id, "deleted": True}
```

Also call `delete_checkpoint` inside `cancel_job` endpoint when user cancels?
→ **No.** Stop keeps the checkpoint (user can Resume). Only explicit Restart deletes it.

---

### Step 6 — Bug-tracker API: cancel endpoint update

**File:** `bug-tracker/apps/api/src/routes/issues.ts`

Add `force_restart: boolean` query param to spec/code cancel routes:

```
DELETE /api/issues/:id/spec/cancel?force_restart=true   → cancel job + delete checkpoint
DELETE /api/issues/:id/spec/cancel                      → cancel job, keep checkpoint
DELETE /api/issues/:id/code/cancel?force_restart=true   → cancel job + delete checkpoint  
DELETE /api/issues/:id/code/cancel                      → cancel job, keep checkpoint
```

When `force_restart=true`:
1. Cancel the RQ job on agent service
2. Call `DELETE /agent/checkpoints/analyze-{issueId}` on agent service
3. Mark DB record as `failed` with `error_message = "Restarted by user"`

---

### Step 7 — Bug-tracker API: agentClient.ts

**File:** `bug-tracker/apps/api/src/lib/agentClient.ts`

Add:
```typescript
export async function deleteExternalCheckpoint(params: {
  agentServiceUrl: string;
  threadId: string;
}): Promise<void> {
  const url = `${params.agentServiceUrl}/agent/checkpoints/${encodeURIComponent(params.threadId)}`;
  await fetch(url, { method: 'DELETE' });
}
```

---

### Step 8 — Bug-tracker Web UI

**File:** `bug-tracker/apps/web/src/pages/shared/IssueDetailPage.tsx`

#### New mutations needed

```typescript
// Spec agent
const resumeSpecMutation     = useMutation(...)  // POST /api/issues/:id/spec/generate (same endpoint, checkpoint kept)
const restartSpecMutation    = useMutation(...)  // DELETE /api/issues/:id/spec/cancel?force_restart=true
                                                 // then POST /api/issues/:id/spec/generate

// Coder agent  
const resumeCoderMutation    = useMutation(...)  // POST /api/issues/:id/code/run (same endpoint)
const restartCoderMutation   = useMutation(...)  // DELETE /api/issues/:id/code/cancel?force_restart=true
                                                 // then POST /api/issues/:id/code/run
```

#### Button rendering logic

```
spec.status === undefined/null    → [ Generate spec ]
spec.status === 'pending'         → [ ⟳ In progress... ]  [ ■ Stop ]
spec.status === 'failed'          → [ ↩ Resume ]  [ ↺ Restart from scratch ]
spec.status === 'completed'       → [ ↺ Regenerate spec ]   ← always fresh start
```

Same pattern for `codingRun`.

#### Key detail: Resume vs Regenerate

- **Resume** calls the same `generate/run` endpoint — LangGraph picks up from checkpoint automatically
- **Restart from scratch** calls `cancel?force_restart=true` (deletes checkpoint) then `generate/run`
- **Regenerate** (from completed state) calls `cancel?force_restart=true` then `generate/run`

---

## Checkpoint Cleanup

| Event | Action |
|---|---|
| Job finishes successfully | `dispatch_spec` / `commit_and_push` node calls `delete_checkpoint(thread_id)` before returning |
| User clicks Restart from scratch | API route calls `DELETE /agent/checkpoints/{thread_id}` |
| User clicks Regenerate (completed run) | Same as Restart from scratch |
| Job fails / Stop | Checkpoint kept for Resume |

---

## File Change Summary

| File | Change |
|---|---|
| `agent-service/requirements.txt` | Add `langgraph-checkpoint-sqlite` |
| `agent-service/agent_service/checkpointer.py` | **New** — SqliteSaver singleton + delete helper |
| `agent-service/agent_service/main.py` | Add `DELETE /agent/checkpoints/{thread_id}` endpoint |
| `agent-service/agent_service/agents/architect/graph.py` | Compile graph with checkpointer, pass thread_id in invoke |
| `agent-service/agent_service/agents/architect/nodes.py` | `dispatch_spec` node deletes checkpoint on success |
| `agent-service/agent_service/agents/coder/graph.py` | Compile graph with checkpointer, pass thread_id in invoke |
| `agent-service/agent_service/agents/coder/nodes.py` | `commit_and_push` node deletes checkpoint on success |
| `bug-tracker/apps/api/src/lib/agentClient.ts` | Add `deleteExternalCheckpoint()` |
| `bug-tracker/apps/api/src/routes/issues.ts` | Update cancel routes with `force_restart` param |
| `bug-tracker/apps/web/src/pages/shared/IssueDetailPage.tsx` | Add Resume / Restart from scratch buttons, restartSpec/Coder mutations |

---

## Notes

- SQLite single-file DB is safe here because RQ uses one worker process (no concurrent writes)
- If multiple workers are added later, switch to `AsyncPostgresSaver` using the existing Supabase connection
- Checkpoint size is small (just the state dict JSON per node) — no storage concern
- LangGraph handles thread_id namespacing internally, no collision risk between issues
