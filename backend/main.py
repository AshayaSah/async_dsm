"""
AI-Powered Async Standup Engine - FastAPI Backend
Capstone MVP — with Kanban Board
"""

import os
import json
from datetime import date, datetime
from typing import Optional, Literal
from contextlib import asynccontextmanager
from config import settings

import httpx
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import asyncpg

# ─── Config ───────────────────────────────────────────────────────────────────

DATABASE_URL = settings.DATABASE_URL
GROQ_API_KEY =settings.GROQ_API_KEY
GROQ_URL     = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"

# ─── Static Users (MVP) ───────────────────────────────────────────────────────

STATIC_USERS = {
    "lead@standup.dev": {
        "password": "lead123",
        "user_id": 1,
        "name": "Alex (Team Lead)",
        "role": "team_lead",
        "project_id": 1,
    },
    "member1@standup.dev": {
        "password": "member123",
        "user_id": 2,
        "name": "Jordan (Developer)",
        "role": "team_member",
        "project_id": 1,
    },
    "member2@standup.dev": {
        "password": "member456",
        "user_id": 3,
        "name": "Sam (Developer)",
        "role": "team_member",
        "project_id": 1,
    },
}

TOKEN_STORE: dict[str, str] = {}

# ─── DB Pool ──────────────────────────────────────────────────────────────────

db_pool: asyncpg.Pool = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_pool
    db_pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5, ssl="require")
    await init_db()
    yield
    await db_pool.close()


async def get_db():
    async with db_pool.acquire() as conn:
        yield conn


# ─── DB Init ──────────────────────────────────────────────────────────────────

async def init_db():
    async with db_pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id          SERIAL PRIMARY KEY,
                name        TEXT NOT NULL,
                description TEXT,
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS standup_responses (
                id            SERIAL PRIMARY KEY,
                user_id       INT NOT NULL,
                user_name     TEXT NOT NULL,
                role          TEXT NOT NULL,
                project_id    INT NOT NULL,
                response_date DATE NOT NULL DEFAULT CURRENT_DATE,
                questions     JSONB NOT NULL,
                answers       JSONB NOT NULL,
                created_at    TIMESTAMPTZ DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS daily_context (
                id               SERIAL PRIMARY KEY,
                project_id       INT NOT NULL,
                context_date     DATE NOT NULL DEFAULT CURRENT_DATE,
                summary          TEXT,
                blockers         JSONB DEFAULT '[]',
                tasks            JSONB DEFAULT '[]',
                unresolved_items JSONB DEFAULT '[]',
                team_mood        TEXT,
                created_at       TIMESTAMPTZ DEFAULT NOW(),
                UNIQUE(project_id, context_date)
            );

            CREATE TABLE IF NOT EXISTS kanban_tasks (
                id           SERIAL PRIMARY KEY,
                project_id   INT NOT NULL DEFAULT 1,
                title        TEXT NOT NULL,
                description  TEXT,
                assignee     TEXT,
                priority     TEXT NOT NULL DEFAULT 'medium'
                                 CHECK (priority IN ('high','medium','low')),
                status       TEXT NOT NULL DEFAULT 'todo'
                                 CHECK (status IN ('todo','in_progress','blocked','done')),
                source       TEXT DEFAULT 'manual',
                standup_date DATE,
                created_by   TEXT,
                created_at   TIMESTAMPTZ DEFAULT NOW(),
                updated_at   TIMESTAMPTZ DEFAULT NOW()
            );
        """)

        await conn.execute("""
            INSERT INTO projects (id, name, description)
            VALUES (1, 'Capstone Standup Engine', 'AI-powered async standup platform')
            ON CONFLICT DO NOTHING;
        """)


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Standup Engine API",
    description="Role-adaptive AI-powered async standup backend with Kanban board",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer(auto_error=False)


# ─── Auth Helpers ─────────────────────────────────────────────────────────────

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")
    email = TOKEN_STORE.get(credentials.credentials)
    if not email:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return STATIC_USERS[email]


def require_lead(user=Depends(get_current_user)):
    if user["role"] != "team_lead":
        raise HTTPException(status_code=403, detail="Team Lead access required")
    return user


# ─── Pydantic Models ──────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: str
    password: str


class SubmitAnswersRequest(BaseModel):
    answers: dict


class CreateTaskRequest(BaseModel):
    title: str
    description: Optional[str] = None
    assignee: Optional[str] = None
    priority: Literal["high", "medium", "low"] = "medium"
    status: Literal["todo", "in_progress", "blocked", "done"] = "todo"


class UpdateTaskRequest(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    assignee: Optional[str] = None
    priority: Optional[Literal["high", "medium", "low"]] = None
    status: Optional[Literal["todo", "in_progress", "blocked", "done"]] = None


class MoveTaskRequest(BaseModel):
    status: Literal["todo", "in_progress", "blocked", "done"]


# ─── Groq Helper ──────────────────────────────────────────────────────────────

async def call_groq(system: str, user_msg: str) -> str:
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ],
        "max_tokens": 1500,
        "temperature": 0.4,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(GROQ_URL, headers=headers, json=payload)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _parse_json(raw: str):
    clean = raw.strip()
    for fence in ["```json", "```"]:
        if clean.startswith(fence):
            clean = clean[len(fence):]
    return json.loads(clean.rstrip("```").strip())


# ─── Kanban Helper ────────────────────────────────────────────────────────────

async def create_kanban_task(
    db,
    title: str,
    assignee: str,
    priority: str,
    description: str = None,
    status: str = "todo",
    source: str = "standup",
    standup_date: date = None,
    created_by: str = None,
) -> int:
    priority = priority if priority in ("high", "medium", "low") else "medium"
    status   = status   if status   in ("todo", "in_progress", "blocked", "done") else "todo"
    row = await db.fetchrow(
        """INSERT INTO kanban_tasks
               (title, description, assignee, priority, status, source, standup_date, created_by)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
           RETURNING id""",
        title, description, assignee, priority, status,
        source, standup_date or date.today(), created_by,
    )
    return row["id"]


def _serialize_task(r) -> dict:
    return {
        "id":           r["id"],
        "title":        r["title"],
        "description":  r["description"],
        "assignee":     r["assignee"],
        "priority":     r["priority"],
        "status":       r["status"],
        "source":       r["source"],
        "standup_date": str(r["standup_date"]) if r["standup_date"] else None,
        "created_by":   r["created_by"],
        "created_at":   str(r["created_at"]),
        "updated_at":   str(r["updated_at"]),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

# ══ AUTH ══════════════════════════════════════════════════════════════════════

@app.post("/auth/login", tags=["Auth"])
async def login(body: LoginRequest):
    """Authenticate with static credentials. Returns a bearer token."""
    user = STATIC_USERS.get(body.email)
    if not user or user["password"] != body.password:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    import secrets
    token = secrets.token_hex(32)
    TOKEN_STORE[token] = body.email
    return {
        "token":      token,
        "user_id":    user["user_id"],
        "name":       user["name"],
        "role":       user["role"],
        "project_id": user["project_id"],
    }


@app.post("/auth/logout", tags=["Auth"])
async def logout(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials and credentials.credentials in TOKEN_STORE:
        del TOKEN_STORE[credentials.credentials]
    return {"message": "Logged out"}


# ══ STANDUP ═══════════════════════════════════════════════════════════════════

@app.get("/standup/questions", tags=["Standup"])
async def get_questions(db=Depends(get_db), user=Depends(get_current_user)):
    """AI-generated dynamic standup questions based on role + yesterday's context."""
    project_id = user["project_id"]
    today      = date.today()
    yesterday  = today.replace(day=today.day - 1) if today.day > 1 else today

    ctx_row = await db.fetchrow(
        "SELECT * FROM daily_context WHERE project_id=$1 AND context_date=$2",
        project_id, yesterday,
    )

    if ctx_row:
        yesterday_context = (
            f"Yesterday's Summary : {ctx_row['summary'] or 'N/A'}\n"
            f"Open Blockers       : {json.dumps(ctx_row['blockers'])}\n"
            f"Pending Tasks       : {json.dumps(ctx_row['tasks'])}\n"
            f"Unresolved Items    : {json.dumps(ctx_row['unresolved_items'])}\n"
            f"Team Mood           : {ctx_row['team_mood'] or 'N/A'}"
        )
    else:
        yesterday_context = "No previous standup data. This is the first standup."

    role = user["role"]

    if role == "team_lead":
        system = (
            "You are an AI standup facilitator for a software team.\n"
            "Generate 6 focused, context-aware questions for a TEAM LEAD's daily async standup.\n"
            "Cover: team health, sprint progress, resource blockers, strategic risks, "
            "cross-team dependencies, priorities to unblock members.\n"
            'Return ONLY a JSON array: [{"id":"q1","question":"...","type":"text|choice","options":[...]}]\n'
            "No markdown, no explanation."
        )
    else:
        system = (
            "You are an AI standup facilitator for a software team.\n"
            "Generate 6 focused, context-aware questions for a TEAM MEMBER's daily async standup.\n"
            "Cover: yesterday's completed work, today's plan, blockers, help needed, task confidence, risks.\n"
            'Return ONLY a JSON array: [{"id":"q1","question":"...","type":"text|choice","options":[...]}]\n'
            "No markdown, no explanation."
        )

    user_msg = (
        f"Date        : {today.strftime('%A, %B %d %Y')}\n"
        f"Team member : {user['name']} ({role.replace('_',' ').title()})\n"
        f"Project     : Capstone Standup Engine\n\n"
        f"Context from yesterday:\n{yesterday_context}\n\n"
        "Generate smart standup questions. Reference specific blockers or tasks from yesterday where relevant."
    )

    try:
        raw       = await call_groq(system, user_msg)
        questions = _parse_json(raw)
    except Exception:
        questions = _fallback_questions(role)

    return {
        "date":                        today.isoformat(),
        "role":                        role,
        "name":                        user["name"],
        "questions":                   questions,
        "yesterday_context_available": ctx_row is not None,
    }


@app.post("/standup/submit", tags=["Standup"])
async def submit_answers(
    body: SubmitAnswersRequest,
    db=Depends(get_db),
    user=Depends(get_current_user),
):
    """
    Submit standup answers.
    AI extracts tasks & blockers → auto-creates Kanban cards → saves context for tomorrow.
    """
    today      = date.today()
    project_id = user["project_id"]

    existing = await db.fetchrow(
        "SELECT id FROM standup_responses WHERE user_id=$1 AND response_date=$2",
        user["user_id"], today,
    )
    if existing:
        raise HTTPException(status_code=409, detail="You already submitted today's standup.")

    system = (
        "You are an AI that processes daily standup responses from software developers.\n"
        "Extract structured information and return ONLY valid JSON with this exact shape:\n"
        "{\n"
        '  "tasks": [\n'
        '    {\n'
        '      "title": "short action-oriented task title",\n'
        '      "description": "more detail if available, else null",\n'
        '      "assignee": "person\'s name who will do this",\n'
        '      "priority": "high|medium|low",\n'
        '      "status": "todo|in_progress|blocked"\n'
        "    }\n"
        "  ],\n"
        '  "blockers": [\n'
        '    {\n'
        '      "blocker": "description of the blocker",\n'
        '      "severity": "critical|moderate|minor",\n'
        '      "needs_help_from": "who can help, or null"\n'
        "    }\n"
        "  ],\n"
        '  "completed_yesterday": ["item1"],\n'
        '  "plan_today": ["item1"],\n'
        '  "mood": "positive|neutral|concerned|blocked",\n'
        '  "summary": "2-3 sentence summary of this team member\'s update"\n'
        "}\n"
        "Rules:\n"
        "- Extract every concrete action item as a separate task.\n"
        "- If a task is blocked, set its status to 'blocked'.\n"
        "- Keep task titles short and actionable (verb + object).\n"
        "- Only infer assignee from context; if unclear use the submitter's name.\n"
        "No markdown, no extra text."
    )

    user_msg = (
        f"Team member : {user['name']} ({user['role']})\n"
        f"Date        : {today.isoformat()}\n\n"
        f"Standup Q&A:\n{json.dumps(body.answers, indent=2)}\n\n"
        "Extract all tasks, blockers, and insights from this response."
    )

    try:
        raw       = await call_groq(system, user_msg)
        extracted = _parse_json(raw)
    except Exception:
        extracted = {
            "tasks": [], "blockers": [], "completed_yesterday": [],
            "plan_today": [], "mood": "neutral",
            "summary": "Response saved. AI extraction unavailable.",
        }

    # ── Save standup response ──
    await db.execute(
        """INSERT INTO standup_responses
               (user_id, user_name, role, project_id, response_date, questions, answers)
           VALUES ($1,$2,$3,$4,$5,$6,$7)""",
        user["user_id"], user["name"], user["role"], project_id, today,
        json.dumps(list(body.answers.keys())),
        json.dumps(body.answers),
    )

    # ── Auto-create Kanban tasks from AI extraction ──
    created_task_ids = []
    for t in extracted.get("tasks", []):
        task_id = await create_kanban_task(
            db,
            title        = t.get("title", "Untitled task"),
            description  = t.get("description"),
            assignee     = t.get("assignee") or user["name"],
            priority     = t.get("priority", "medium"),
            status       = t.get("status", "todo"),
            source       = "standup",
            standup_date = today,
            created_by   = user["name"],
        )
        created_task_ids.append(task_id)

    # ── Merge into daily_context ──
    ctx_row = await db.fetchrow(
        "SELECT * FROM daily_context WHERE project_id=$1 AND context_date=$2",
        project_id, today,
    )
    if ctx_row:
        merged_blockers = list(ctx_row["blockers"] or []) + extracted.get("blockers", [])
        merged_tasks    = list(ctx_row["tasks"]    or []) + extracted.get("tasks",    [])
        await db.execute(
            "UPDATE daily_context SET blockers=$1, tasks=$2 WHERE project_id=$3 AND context_date=$4",
            json.dumps(merged_blockers), json.dumps(merged_tasks), project_id, today,
        )
    else:
        await db.execute(
            """INSERT INTO daily_context
                   (project_id, context_date, blockers, tasks, unresolved_items, summary)
               VALUES ($1,$2,$3,$4,$5,$6)""",
            project_id, today,
            json.dumps(extracted.get("blockers", [])),
            json.dumps(extracted.get("tasks",    [])),
            json.dumps([]),
            extracted.get("summary", ""),
        )

    return {
        "message":               "Standup submitted successfully!",
        "extracted":             extracted,
        "kanban_tasks_created":  len(created_task_ids),
        "kanban_task_ids":       created_task_ids,
        "submitted_at":          datetime.now().isoformat(),
    }


@app.get("/standup/status", tags=["Standup"])
async def my_status(db=Depends(get_db), user=Depends(get_current_user)):
    """Check if the current user has already submitted today."""
    today = date.today()
    row   = await db.fetchrow(
        "SELECT id, created_at FROM standup_responses WHERE user_id=$1 AND response_date=$2",
        user["user_id"], today,
    )
    return {
        "submitted_today": row is not None,
        "submitted_at":    str(row["created_at"]) if row else None,
        "date":            today.isoformat(),
        "user":            user["name"],
        "role":            user["role"],
    }


# ══ TEAM LEAD ═════════════════════════════════════════════════════════════════

@app.get("/team/summary", tags=["Team Lead"])
async def get_team_summary(db=Depends(get_db), user=Depends(require_lead)):
    """[TEAM LEAD] AI-generated digest of all today's submissions."""
    today      = date.today()
    project_id = user["project_id"]

    rows = await db.fetch(
        "SELECT * FROM standup_responses WHERE project_id=$1 AND response_date=$2",
        project_id, today,
    )
    if not rows:
        return {
            "date": today.isoformat(), "submissions_count": 0,
            "message": "No standup submissions yet for today.", "summary": None,
        }

    all_updates = [
        {"member": r["user_name"], "role": r["role"], "answers": json.loads(r["answers"])}
        for r in rows
    ]

    system = (
        "You are a scrum master AI generating a team digest for the Team Lead.\n"
        "Analyze all standup submissions and return ONLY valid JSON:\n"
        "{\n"
        '  "overall_health": "green|yellow|red",\n'
        '  "summary": "3-4 sentence executive summary",\n'
        '  "key_achievements": ["..."],\n'
        '  "critical_blockers": [{"blocker":"...","raised_by":"...","suggested_action":"..."}],\n'
        '  "risks": ["..."],\n'
        '  "suggested_priorities": ["..."],\n'
        '  "members_needing_help": ["..."],\n'
        '  "team_mood": "positive|neutral|concerned|blocked"\n'
        "}\nNo markdown, no explanation."
    )

    user_msg = (
        f"Date    : {today.strftime('%A, %B %d %Y')}\n"
        f"Project : Capstone Standup Engine\n"
        f"Submissions ({len(all_updates)} members):\n\n"
        f"{json.dumps(all_updates, indent=2)}"
    )

    try:
        raw    = await call_groq(system, user_msg)
        digest = _parse_json(raw)
    except Exception:
        digest = {"summary": "AI digest unavailable. Review submissions manually."}

    await db.execute(
        """INSERT INTO daily_context (project_id, context_date, summary, team_mood)
           VALUES ($1,$2,$3,$4)
           ON CONFLICT (project_id, context_date)
           DO UPDATE SET summary=EXCLUDED.summary, team_mood=EXCLUDED.team_mood""",
        project_id, today,
        digest.get("summary", ""),
        digest.get("team_mood", "neutral"),
    )

    return {
        "date":              today.isoformat(),
        "submissions_count": len(rows),
        "digest":            digest,
        "submissions":       [{"member": r["user_name"], "submitted_at": str(r["created_at"])} for r in rows],
    }


@app.get("/team/responses", tags=["Team Lead"])
async def get_all_responses(
    db=Depends(get_db),
    user=Depends(require_lead),
    response_date: Optional[str] = None,
):
    """[TEAM LEAD] Raw standup responses for a given date (default: today)."""
    project_id  = user["project_id"]
    target_date = date.fromisoformat(response_date) if response_date else date.today()

    rows = await db.fetch(
        "SELECT * FROM standup_responses WHERE project_id=$1 AND response_date=$2 ORDER BY created_at",
        project_id, target_date,
    )
    return {
        "date":      target_date.isoformat(),
        "count":     len(rows),
        "responses": [
            {
                "member":       r["user_name"],
                "role":         r["role"],
                "answers":      json.loads(r["answers"]),
                "submitted_at": str(r["created_at"]),
            }
            for r in rows
        ],
    }


@app.get("/team/blockers", tags=["Team Lead"])
async def get_blockers(db=Depends(get_db), user=Depends(require_lead)):
    """[TEAM LEAD] Active blockers extracted from today's standup context."""
    today = date.today()
    ctx   = await db.fetchrow(
        "SELECT * FROM daily_context WHERE project_id=$1 AND context_date=$2",
        user["project_id"], today,
    )
    blockers = json.loads(ctx["blockers"]) if ctx and ctx["blockers"] else []
    return {"date": today.isoformat(), "total_blockers": len(blockers), "blockers": blockers}


# ══ KANBAN BOARD ══════════════════════════════════════════════════════════════

@app.get("/kanban/tasks", tags=["Kanban"])
async def list_kanban_tasks(
    db=Depends(get_db),
    user=Depends(get_current_user),
    status: Optional[str] = None,
    assignee: Optional[str] = None,
    priority: Optional[str] = None,
):
    """
    All Kanban tasks for the project — grouped by column for board rendering.
    Optional filters: ?status=todo  &assignee=Jordan  &priority=high
    """
    query  = "SELECT * FROM kanban_tasks WHERE project_id=$1"
    params: list = [user["project_id"]]

    if status:
        params.append(status)
        query += f" AND status=${len(params)}"
    if assignee:
        params.append(f"%{assignee}%")
        query += f" AND assignee ILIKE ${len(params)}"
    if priority:
        params.append(priority)
        query += f" AND priority=${len(params)}"

    query += " ORDER BY CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, created_at DESC"

    rows      = await db.fetch(query, *params)
    all_tasks = [_serialize_task(r) for r in rows]

    board = {
        "todo":        [t for t in all_tasks if t["status"] == "todo"],
        "in_progress": [t for t in all_tasks if t["status"] == "in_progress"],
        "blocked":     [t for t in all_tasks if t["status"] == "blocked"],
        "done":        [t for t in all_tasks if t["status"] == "done"],
    }

    return {"total": len(all_tasks), "board": board, "tasks": all_tasks}


@app.post("/kanban/tasks", tags=["Kanban"])
async def create_task(
    body: CreateTaskRequest,
    db=Depends(get_db),
    user=Depends(get_current_user),
):
    """Create a Kanban task manually."""
    task_id = await create_kanban_task(
        db,
        title       = body.title,
        description = body.description,
        assignee    = body.assignee or user["name"],
        priority    = body.priority,
        status      = body.status,
        source      = "manual",
        created_by  = user["name"],
    )
    row = await db.fetchrow("SELECT * FROM kanban_tasks WHERE id=$1", task_id)
    return {"message": "Task created", "task": _serialize_task(row)}


@app.get("/kanban/tasks/{task_id}", tags=["Kanban"])
async def get_task(task_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    """Get a single Kanban task by ID."""
    row = await db.fetchrow(
        "SELECT * FROM kanban_tasks WHERE id=$1 AND project_id=$2",
        task_id, user["project_id"],
    )
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")
    return _serialize_task(row)


@app.patch("/kanban/tasks/{task_id}", tags=["Kanban"])
async def update_task(
    task_id: int,
    body: UpdateTaskRequest,
    db=Depends(get_db),
    user=Depends(get_current_user),
):
    """Partial update — send only the fields you want to change."""
    row = await db.fetchrow(
        "SELECT * FROM kanban_tasks WHERE id=$1 AND project_id=$2",
        task_id, user["project_id"],
    )
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")

    updates = body.model_dump(exclude_none=True)
    if not updates:
        return {"message": "Nothing to update", "task": _serialize_task(row)}

    updates["updated_at"] = datetime.now()
    set_clause = ", ".join(f"{k}=${i+2}" for i, k in enumerate(updates.keys()))
    updated    = await db.fetchrow(
        f"UPDATE kanban_tasks SET {set_clause} WHERE id=$1 RETURNING *",
        task_id, *updates.values(),
    )
    return {"message": "Task updated", "task": _serialize_task(updated)}


@app.patch("/kanban/tasks/{task_id}/move", tags=["Kanban"])
async def move_task(
    task_id: int,
    body: MoveTaskRequest,
    db=Depends(get_db),
    user=Depends(get_current_user),
):
    """Move a task between Kanban columns (status only)."""
    row = await db.fetchrow(
        "SELECT * FROM kanban_tasks WHERE id=$1 AND project_id=$2",
        task_id, user["project_id"],
    )
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")

    updated = await db.fetchrow(
        "UPDATE kanban_tasks SET status=$1, updated_at=$2 WHERE id=$3 RETURNING *",
        body.status, datetime.now(), task_id,
    )
    return {
        "message":     f"Task moved to '{body.status}'",
        "prev_status": row["status"],
        "task":        _serialize_task(updated),
    }


@app.delete("/kanban/tasks/{task_id}", tags=["Kanban"])
async def delete_task(task_id: int, db=Depends(get_db), user=Depends(require_lead)):
    """[TEAM LEAD ONLY] Delete a Kanban task."""
    row = await db.fetchrow(
        "SELECT id FROM kanban_tasks WHERE id=$1 AND project_id=$2",
        task_id, user["project_id"],
    )
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")
    await db.execute("DELETE FROM kanban_tasks WHERE id=$1", task_id)
    return {"message": f"Task {task_id} deleted"}


@app.get("/kanban/board", tags=["Kanban"])
async def get_board_summary(db=Depends(get_db), user=Depends(get_current_user)):
    """Quick column counts + open high-priority items — perfect for a dashboard widget."""
    project_id = user["project_id"]

    counts = await db.fetch(
        "SELECT status, COUNT(*) as count FROM kanban_tasks WHERE project_id=$1 GROUP BY status",
        project_id,
    )
    high_priority = await db.fetch(
        """SELECT id, title, assignee, status, priority FROM kanban_tasks
           WHERE project_id=$1 AND priority='high' AND status != 'done'
           ORDER BY created_at DESC LIMIT 5""",
        project_id,
    )
    return {
        "column_counts":      {r["status"]: r["count"] for r in counts},
        "high_priority_open": [dict(r) for r in high_priority],
    }


# ══ SYSTEM ════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "service": "AI Standup Engine", "version": "2.0.0"}


# ─── Fallback Questions ───────────────────────────────────────────────────────

def _fallback_questions(role: str) -> list:
    if role == "team_lead":
        return [
            {"id": "q1", "question": "What is your top priority to unblock the team today?",  "type": "text"},
            {"id": "q2", "question": "Are there any team members who need immediate support?", "type": "text"},
            {"id": "q3", "question": "How is the sprint tracking against the goal?",
             "type": "choice", "options": ["On track", "At risk", "Behind", "Ahead"]},
            {"id": "q4", "question": "Any cross-team dependencies or escalations needed?",   "type": "text"},
            {"id": "q5", "question": "What decisions need to be made today?",                 "type": "text"},
            {"id": "q6", "question": "Overall team health check:",
             "type": "choice", "options": ["Green - All good", "Yellow - Some concerns", "Red - Needs immediate attention"]},
        ]
    else:
        return [
            {"id": "q1", "question": "What did you complete yesterday?",           "type": "text"},
            {"id": "q2", "question": "What are you working on today?",             "type": "text"},
            {"id": "q3", "question": "Do you have any blockers?",
             "type": "choice", "options": ["No blockers", "Minor blocker", "Major blocker - need help"]},
            {"id": "q4", "question": "If you have a blocker, please describe it:", "type": "text"},
            {"id": "q5", "question": "How confident are you about completing today's tasks?",
             "type": "choice", "options": ["Very confident", "Somewhat confident", "Not confident", "Need re-scoping"]},
            {"id": "q6", "question": "Anything else the team or lead should know?", "type": "text"},
        ]