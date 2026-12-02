import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Config

DEFAULT_KNOWLEDGE_ITEMS = [
    {
        "category": "course",
        "title": "Applied AI & LLM Engineering Bootcamp",
        "summary": "12-week hands-on program covering Python, prompt engineering, RAG pipelines, Gemini API, AI agents, and cloud deployment.",
        "details": "Duration: 12 weeks (live evening/weekend cohorts) | Format: Online live + mentor code reviews | Tuition: $1,499 (installment plans available) | Prerequisites: Basic Python familiarity | Outcome: 3 production portfolio projects & verified certificate.",
    },
    {
        "category": "course",
        "title": "Full-Stack Python & Cloud Architecture",
        "summary": "10-week intensive on Flask, FastAPI, SQL/SQLite/PostgreSQL, REST APIs, Docker, CI/CD, and cloud hosting on Render & AWS.",
        "details": "Duration: 10 weeks | Format: Live workshops + capstone | Tuition: $1,199 | Prerequisites: Programming fundamentals | Outcome: Deploy scalable SaaS backends end-to-end.",
    },
    {
        "category": "course",
        "title": "Data Analytics & Business Intelligence",
        "summary": "8-week practical track on SQL, Python pandas, forecasting, KPI dashboards, and executive storytelling.",
        "details": "Duration: 8 weeks | Format: Hybrid live + recorded labs | Tuition: $899 | Prerequisites: None (beginner-friendly) | Outcome: Build executive analytics dashboards and automated reporting workflows.",
    },
    {
        "category": "course",
        "title": "AI Automation & Product Leadership for Teams",
        "summary": "4-week executive & corporate upskilling program on workflow automation, AI ROI evaluation, and team enablement.",
        "details": "Duration: 4 weeks or custom 2-day onsite/virtual intensive | Tuition: $699 individual or custom team pricing starting at $4,500 for up to 15 seats | Outcome: Actionable AI roadmap and working internal automations.",
    },
    {
        "category": "service",
        "title": "Corporate Training & Custom Consulting",
        "summary": "Tailored AI adoption workshops, custom chatbot/automation builds, and upskilling cohorts for engineering and business teams.",
        "details": "We design custom syllabi for organizations of 10-500+ employees, provide hands-on advisory sprints, and deliver turnkey workflow automation prototypes. Contact our admissions & enterprise team via the lead form for a tailored proposal.",
    },
    {
        "category": "faq",
        "title": "Pricing, Scholarships & Payment Plans",
        "summary": "Flexible monthly installments (0% APR over 3-6 months), early-bird 15% discounts, and need-based scholarships up to 25%.",
        "details": "All individual courses include a 14-day money-back guarantee, lifetime access to session recordings, 1-on-1 career coaching, and employer tuition reimbursement invoices.",
    },
    {
        "category": "faq",
        "title": "Cohorts, Schedule & Admissions Process",
        "summary": "New cohorts launch the first Monday of every month with flexible weekday evening and weekend schedules.",
        "details": "To enroll or book a free 15-minute curriculum consultation, submit your name, email, and course interest in the Lead Capture form—our team responds within 2 business hours.",
    },
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_parent_dir(file_path: str) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_db(db_path: str | None = None):
    path = db_path or Config.DATABASE_PATH
    ensure_parent_dir(path)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> None:
    path = db_path or Config.DATABASE_PATH
    with get_db(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT DEFAULT '',
                company TEXT DEFAULT '',
                interest TEXT NOT NULL,
                message TEXT DEFAULT '',
                source TEXT DEFAULT 'web_form',
                status TEXT DEFAULT 'new',
                lead_score INTEGER DEFAULT 50,
                priority TEXT DEFAULT 'medium',
                ai_followup TEXT DEFAULT '',
                session_id TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model_used TEXT DEFAULT '',
                intent TEXT DEFAULT 'general',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS automation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_name TEXT NOT NULL,
                trigger_event TEXT NOT NULL,
                lead_id INTEGER,
                session_id TEXT DEFAULT '',
                status TEXT NOT NULL,
                details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (lead_id) REFERENCES leads(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_leads_status ON leads(status, created_at);
            CREATE INDEX IF NOT EXISTS idx_automation_created ON automation_logs(created_at);
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0]
        if count == 0:
            now = utc_now_iso()
            conn.executemany(
                """
                INSERT INTO knowledge_items (category, title, summary, details, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (item["category"], item["title"], item["summary"], item["details"], now)
                    for item in DEFAULT_KNOWLEDGE_ITEMS
                ],
            )


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]
