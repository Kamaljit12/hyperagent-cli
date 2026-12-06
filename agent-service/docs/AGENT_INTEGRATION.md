# Agent Service — Integration Guide for the Bug-Tracker

This document explains how to connect your existing **Hono + TypeScript + Zod** bug-tracker to the standalone agent service. After following this guide your app will be able to:

1. Trigger the **Architect** agent to analyse a bug and return a `TechnicalSpec`.
2. Approve the spec and trigger the **Coder** agent to implement the fix on a new Git branch.
3. Receive signed webhook callbacks at every step and store/display the results.

---

## 1. How the two services talk

```
Bug-Tracker (Hono)                   Agent Service (FastAPI)
─────────────────                    ───────────────────────
POST /api/issues/:id/analyze  ──────▶  POST /agent/analyze
                                              │  (job queued)
                               ◀────── 202 { job_id, trace_id }

               ... agent runs in background ...

POST /api/webhooks/agent       ◀──────  POST {callback_url}
  X-Agent-Signature: sha256=…            event: SPEC_GENERATED
  body: WebhookPayload                   technical_spec: { … }


POST /api/issues/:id/execute   ──────▶  POST /agent/execute
                               ◀────── 202 { job_id, trace_id }

               ... coder runs in background ...

POST /api/webhooks/agent       ◀──────  POST {callback_url}
                                         event: PR_READY
                                         branch_name, commit_sha, diff_summary
```

The agent service never imports or knows about your app. Everything flows through two things:
- **`callback_url`** — the webhook endpoint you give per request.
- **`task_id`** — your issue ID, echoed back in every webhook so you can correlate.

---

## 2. First-time setup — configure your LLM profile

LLM provider credentials are **not stored in `.env`**. They are configured at runtime via the `/config/llm` API and stored in Redis. This means you can change models and keys without restarting the service.

### 2a. Create a profile (one-time setup)

```bash
curl -X POST http://localhost:8000/config/llm \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: <your-ADMIN_API_KEY>" \
  -d '{
    "profile": "default",
    "roles": {
      "ARCHITECT": {
        "provider": "gemini",
        "model": "gemini-2.0-flash",
        "api_key": "your-gemini-key"
      },
      "CODER": {
        "provider": "gemini",
        "model": "gemini-2.0-flash",
        "api_key": "your-gemini-key",
        "fallbacks": [
          { "provider": "groq", "model": "llama-3.3-70b-versatile", "api_key": "your-groq-key" }
        ]
      },
      "SELF_CORRECT": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key": "your-groq-key"
      },
      "EMBEDDER": {
        "provider": "ollama",
        "model": "nomic-embed-text",
        "api_base": "http://localhost:11434"
      }
    },
    "budget": {
      "max_tokens": 1500000,
      "max_usd": 5.0,
      "max_retries": 3
    }
  }'
```

### 2b. Test a model before saving

```bash
curl -X POST http://localhost:8000/config/llm/test \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: <your-ADMIN_API_KEY>" \
  -d '{
    "provider": "groq",
    "model": "llama-3.3-70b-versatile",
    "api_key": "your-groq-key"
  }'
# Returns: { "ok": true, "reply": "OK", "latency_ms": 312 }
```

### 2c. Config API reference

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/config/llm` | Create or update a profile |
| `GET` | `/config/llm` | List all profiles (keys masked) |
| `GET` | `/config/llm/{name}` | Get one profile (keys masked) |
| `DELETE` | `/config/llm/{name}` | Delete a profile |
| `POST` | `/config/llm/test` | Test a model + key combo |

All config endpoints require `X-Admin-Key: <ADMIN_API_KEY>` header.

> **Multiple profiles:** You can create profiles per project (e.g. `"profile": "client-a"`) and pass `"llm_profile": "client-a"` in your analyze/execute requests. Each project can use different providers.

---

## 3. Environment variables to add to your bug-tracker

```env
# URL where the agent service is running
AGENT_SERVICE_URL=http://localhost:8000

# Must match WEBHOOK_HMAC_SECRET in the agent service's .env
AGENT_WEBHOOK_SECRET=<same-value-as-agent-service>

# Your own public base URL (the agent posts webhooks here)
APP_BASE_URL=https://your-app.com
```

---

## 3. Zod schemas  
**`src/schemas/agent.schema.ts`**

```typescript
import { z } from "zod";

// ── Outgoing requests to the agent service ────────────────────────────────────

export const AnalyzeRequestSchema = z.object({
  task_id: z.string(),
  repo_url: z.string().url(),
  base_branch: z.string().default("main"),
  description: z.string(),
  callback_url: z.string().url(),
  llm_profile: z.string().default("default"),
  metadata: z.record(z.unknown()).default({}),
});

export const ExecuteRequestSchema = z.object({
  task_id: z.string(),
  repo_url: z.string().url(),
  base_branch: z.string().default("main"),
  technical_spec: z.object({
    task_id: z.string(),
    root_cause_summary: z.string(),
    confidence_score: z.number().min(0).max(1),
    affected_files: z.array(z.string()),
    modification_plan: z.array(
      z.object({
        file_path: z.string(),
        target_symbol: z.string().nullable(),
        change_type: z.enum(["modify", "create", "delete"]),
        rationale: z.string(),
        implementation_instructions: z.string(),
      })
    ),
    verification_commands: z.array(z.string()),
    risk_notes: z.string().nullable(),
  }),
  callback_url: z.string().url(),
  llm_profile: z.string().default("default"),
  metadata: z.record(z.unknown()).default({}),
});

// ── Incoming webhooks from the agent service ──────────────────────────────────

export const WebhookEventSchema = z.enum([
  "SPEC_GENERATED",
  "PATCH_APPLIED",
  "VERIFICATION_FAILED",
  "BUDGET_EXCEEDED",
  "PR_READY",
  "RUN_FAILED",
]);

export const WebhookPayloadSchema = z.object({
  event: WebhookEventSchema,
  task_id: z.string(),
  metadata: z.record(z.unknown()).default({}),

  // Architect output
  technical_spec: z
    .object({
      task_id: z.string(),
      root_cause_summary: z.string(),
      confidence_score: z.number(),
      affected_files: z.array(z.string()),
      modification_plan: z.array(z.unknown()),
      verification_commands: z.array(z.string()),
      risk_notes: z.string().nullable(),
    })
    .nullable()
    .optional(),

  // Coder output
  branch_name: z.string().nullable().optional(),
  commit_sha: z.string().nullable().optional(),
  diff_summary: z.string().nullable().optional(),
  test_report: z.string().nullable().optional(),

  // Failure info
  error_message: z.string().nullable().optional(),

  // Observability
  budget_report: z
    .object({
      tokens_used: z.number(),
      usd_spent: z.number(),
      elapsed_seconds: z.number(),
      retries_used: z.number(),
    })
    .nullable()
    .optional(),
  trace_id: z.string().nullable().optional(),
});

export type WebhookPayload = z.infer<typeof WebhookPayloadSchema>;
export type WebhookEvent = z.infer<typeof WebhookEventSchema>;
```

---

## 4. HMAC signature verification utility  
**`src/lib/agentWebhook.ts`**

```typescript
import { createHmac, timingSafeEqual } from "crypto";

const SECRET = process.env.AGENT_WEBHOOK_SECRET!;

/**
 * Verify the X-Agent-Signature header on every incoming webhook.
 * Returns true only if the signature matches.
 */
export function verifyAgentSignature(
  rawBody: Buffer,
  signatureHeader: string | null
): boolean {
  if (!signatureHeader) return false;

  const expected =
    "sha256=" + createHmac("sha256", SECRET).update(rawBody).digest("hex");

  try {
    return timingSafeEqual(
      Buffer.from(expected, "utf8"),
      Buffer.from(signatureHeader, "utf8")
    );
  } catch {
    return false;
  }
}
```

---

## 5. Agent dispatch helper  
**`src/lib/agentClient.ts`**

```typescript
const AGENT_URL = process.env.AGENT_SERVICE_URL!;
const APP_URL   = process.env.APP_BASE_URL!;

/** Fire-and-forget: trigger Architect analysis for an issue. */
export async function triggerAnalysis(issue: {
  id: string;
  title: string;
  description: string;
  repoUrl: string;
  baseBranch: string;
}) {
  const body = {
    task_id: issue.id,
    repo_url: issue.repoUrl,
    base_branch: issue.baseBranch,
    description: `${issue.title}\n\n${issue.description}`,
    callback_url: `${APP_URL}/api/webhooks/agent`,
    metadata: { issue_id: issue.id },
  };

  const res = await fetch(`${AGENT_URL}/agent/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) throw new Error(`Agent analyze failed: ${res.status}`);
  return res.json(); // { job_id, trace_id, status }
}

/** Trigger Coder execution after a spec has been approved. */
export async function triggerExecution(issue: {
  id: string;
  repoUrl: string;
  baseBranch: string;
  technicalSpec: unknown;
}) {
  const body = {
    task_id: issue.id,
    repo_url: issue.repoUrl,
    base_branch: issue.baseBranch,
    technical_spec: issue.technicalSpec,
    callback_url: `${APP_URL}/api/webhooks/agent`,
    metadata: { issue_id: issue.id },
  };

  const res = await fetch(`${AGENT_URL}/agent/execute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) throw new Error(`Agent execute failed: ${res.status}`);
  return res.json();
}
```

---

## 6. Hono routes

### 6a. Dispatch routes  
**`src/routes/agent.routes.ts`**

```typescript
import { Hono } from "hono";
import { zValidator } from "@hono/zod-validator";
import { z } from "zod";
import { triggerAnalysis, triggerExecution } from "../lib/agentClient";
import { db } from "../db";  // your database client

const app = new Hono();

// POST /api/issues/:id/analyze
// Tester or Developer triggers AI analysis of a bug report
app.post("/:id/analyze", async (c) => {
  const issueId = c.req.param("id");

  const issue = await db.issue.findUnique({ where: { id: issueId } });
  if (!issue) return c.json({ error: "Issue not found" }, 404);

  // Update status in your DB
  await db.issue.update({
    where: { id: issueId },
    data: { agentStatus: "ANALYZING" },
  });

  const job = await triggerAnalysis({
    id: issueId,
    title: issue.title,
    description: issue.description,
    repoUrl: issue.project.repoUrl,
    baseBranch: issue.project.baseBranch,
  });

  return c.json({ jobId: job.job_id, traceId: job.trace_id }, 202);
});

// POST /api/issues/:id/execute
// Developer approves the spec and triggers the Coder
app.post("/:id/execute", async (c) => {
  const issueId = c.req.param("id");

  const issue = await db.issue.findUnique({
    where: { id: issueId },
    include: { technicalSpec: true },
  });
  if (!issue?.technicalSpec) {
    return c.json({ error: "No approved spec found" }, 400);
  }

  await db.issue.update({
    where: { id: issueId },
    data: { agentStatus: "FIX_IN_PROGRESS" },
  });

  const job = await triggerExecution({
    id: issueId,
    repoUrl: issue.project.repoUrl,
    baseBranch: issue.project.baseBranch,
    technicalSpec: issue.technicalSpec.data,
  });

  return c.json({ jobId: job.job_id, traceId: job.trace_id }, 202);
});

export default app;
```

### 6b. Webhook receiver  
**`src/routes/webhooks.routes.ts`**

```typescript
import { Hono } from "hono";
import { verifyAgentSignature } from "../lib/agentWebhook";
import { WebhookPayloadSchema } from "../schemas/agent.schema";
import { db } from "../db";

const app = new Hono();

// POST /api/webhooks/agent
app.post("/agent", async (c) => {
  // 1. Read raw body for HMAC verification (must happen before any parsing)
  const rawBody = Buffer.from(await c.req.arrayBuffer());
  const signature = c.req.header("x-agent-signature") ?? null;

  if (!verifyAgentSignature(rawBody, signature)) {
    return c.json({ error: "Invalid signature" }, 401);
  }

  // 2. Parse and validate payload
  const json = JSON.parse(rawBody.toString("utf8"));
  const result = WebhookPayloadSchema.safeParse(json);
  if (!result.success) {
    return c.json({ error: "Invalid payload", issues: result.error.issues }, 400);
  }

  const payload = result.data;
  const issueId = payload.task_id;

  // 3. Handle each event
  switch (payload.event) {

    case "SPEC_GENERATED":
      // Store the spec; developer will review it in the portal
      await db.issue.update({
        where: { id: issueId },
        data: {
          agentStatus: "SPEC_READY",
          technicalSpec: {
            upsert: {
              create: { data: payload.technical_spec },
              update: { data: payload.technical_spec },
            },
          },
          agentTraceId: payload.trace_id,
          agentCost: payload.budget_report?.usd_spent,
        },
      });
      break;

    case "PR_READY":
      await db.issue.update({
        where: { id: issueId },
        data: {
          agentStatus: "PR_READY",
          branchName: payload.branch_name,
          commitSha: payload.commit_sha,
          diffSummary: payload.diff_summary,
          testReport: payload.test_report,
          agentCost: payload.budget_report?.usd_spent,
        },
      });
      break;

    case "RUN_FAILED":
    case "BUDGET_EXCEEDED":
    case "VERIFICATION_FAILED":
      await db.issue.update({
        where: { id: issueId },
        data: {
          agentStatus: "FAILED",
          agentError: payload.error_message,
        },
      });
      break;
  }

  return c.json({ ok: true });
});

export default app;
```

---

## 7. Database columns to add

Add these columns to your `Issue` model (Prisma example, adapt to your ORM):

```prisma
model Issue {
  // ... your existing fields ...

  // Agent status
  agentStatus   String?   // ANALYZING | SPEC_READY | FIX_IN_PROGRESS | PR_READY | FAILED
  agentError    String?
  agentTraceId  String?
  agentCost     Float?    // USD spent by the agent run

  // Architect output
  technicalSpec TechnicalSpec?

  // Coder output
  branchName    String?
  commitSha     String?
  diffSummary   String?
  testReport    String?
}

model TechnicalSpec {
  id      String   @id @default(cuid())
  issueId String   @unique
  issue   Issue    @relation(fields: [issueId], references: [id])
  data    Json     // the full TechnicalSpec object
  createdAt DateTime @default(now())
}
```

---

## 8. UI changes (portal views)

### Tester portal — issue detail
Add an **"Analyse with AI"** button that calls `POST /api/issues/:id/analyze`.  
Show a spinner and status badge driven by `issue.agentStatus`.

### Developer portal — issue detail

**When `agentStatus = SPEC_READY`:**
- Render the `technicalSpec` JSON in a readable card:
  - Root cause summary
  - Confidence score badge
  - Affected files list
  - Modification plan (expandable per file)
  - Estimated cost (`agentCost`)
- Show two buttons: **"Approve & Auto-Fix"** → calls `POST /api/issues/:id/execute`  
  and **"Reject Spec"** → resets status.

**When `agentStatus = PR_READY`:**
- Show: branch name, commit SHA, diff summary, test report.
- Link to the GitHub branch: `https://github.com/{org}/{repo}/tree/{branchName}`

**When `agentStatus = FAILED`:**
- Show `agentError` message with a **"Retry"** button.

---

## 9. End-to-end test (curl)

```bash
# 1. Trigger analysis (replace IDs with real values)
curl -X POST http://your-app.com/api/issues/issue-123/analyze \
  -H "Authorization: Bearer <dev-token>"

# 2. Watch webhook.site or your DB for SPEC_GENERATED
# 3. Developer approves in the portal, which calls:
curl -X POST http://your-app.com/api/issues/issue-123/execute \
  -H "Authorization: Bearer <dev-token>"

# 4. Watch for PR_READY webhook — branch is now on GitHub
```

---

## 10. Quick reference — agent service endpoints

| Method | Path | What it does |
|--------|------|--------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/agent/analyze` | Enqueue Architect (202) |
| `POST` | `/agent/execute` | Enqueue Coder (202) |

## 11. Quick reference — webhook events your app receives

| Event | When | Key fields |
|-------|------|-----------|
| `SPEC_GENERATED` | Architect finished | `technical_spec`, `budget_report` |
| `PR_READY` | Coder pushed branch | `branch_name`, `commit_sha`, `diff_summary`, `test_report` |
| `VERIFICATION_FAILED` | Tests failed, retries exhausted | `error_message`, `test_report` |
| `BUDGET_EXCEEDED` | Token/cost/time limit hit | `error_message`, `budget_report` |
| `RUN_FAILED` | Unexpected error | `error_message` |
