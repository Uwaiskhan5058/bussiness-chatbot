import csv
import io
import json
import logging
import os
import re
import smtplib
import sys
import urllib.request
import uuid
from email.message import EmailMessage
from functools import wraps
from pathlib import Path
from typing import Any

# Ensure the project directory is on sys.path even when invoked from a parent folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from markupsafe import escape

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from config import Config
from db import ensure_parent_dir, get_db, init_db, rows_to_dicts, utc_now_iso

logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VALID_LEAD_STATUSES = ("new", "contacted", "qualified", "converted")
VALID_KB_CATEGORIES = ("course", "service", "faq")

HIGH_INTENT_KEYWORDS = (
    "enroll",
    "register",
    "sign up",
    "signup",
    "join",
    "book",
    "demo",
    "consultation",
    "corporate",
    "team training",
    "quote",
    "proposal",
    "call me",
    "callback",
    "contact me",
    "apply",
    "tuition",
    "pricing",
    "price",
    "cost",
)


# ---------------------------------------------------------------------------
# AI & Intent Helpers (Gemini API + Knowledge-Base Fallback)
# ---------------------------------------------------------------------------

def detect_intent(message: str) -> str:
    text = message.lower()
    if any(k in text for k in ("corporate", "team", "enterprise", "company", "workshop")):
        return "corporate_inquiry"
    if any(k in text for k in ("enroll", "register", "sign up", "apply", "book", "callback", "call me", "consultation")):
        return "enrollment_ready"
    if any(k in text for k in ("price", "pricing", "cost", "tuition", "discount", "scholarship", "installment", "fee")):
        return "pricing_inquiry"
    if any(k in text for k in ("course", "bootcamp", "syllabus", "curriculum", "program", "schedule", "cohort", "duration")):
        return "course_inquiry"
    return "general"


def is_high_intent(message: str) -> bool:
    text = message.lower()
    return any(keyword in text for keyword in HIGH_INTENT_KEYWORDS)


def build_system_prompt(knowledge_items: list[dict[str, Any]], business_name: str) -> str:
    kb_lines = [
        f"- [{item['category'].upper()}] {item['title']}: {item['summary']} ({item['details']})"
        for item in knowledge_items
    ]
    kb_block = "\n".join(kb_lines) if kb_lines else "No catalog items configured yet."

    return (
        f"You are the official AI Business & Admissions Assistant for {business_name}.\n"
        "Your role is to answer business, corporate training, and course-related questions accurately, concisely, and helpfully.\n"
        "Guidelines:\n"
        "1. Ground your answers strictly in the Knowledge Base below. If a detail is not in the knowledge base, clearly state what you do know and invite the user to submit the Lead Capture Form for a tailored answer from our admissions team.\n"
        "2. Be friendly, structured, and consultative. Use short bullet points when comparing courses or listing details.\n"
        "3. When the user expresses interest in enrolling, pricing, corporate training, or personalized guidance, proactively encourage them to fill out the quick Lead Capture Form on the page (or click 'Request Callback') so an advisor can follow up.\n"
        "4. Never invent prices, dates, or guarantees outside the Knowledge Base.\n\n"
        f"Knowledge Base:\n{kb_block}"
    )


def _fallback_chat_reply(
    user_message: str,
    knowledge_items: list[dict[str, Any]],
    business_name: str,
    reason: str = "demo_fallback",
) -> dict[str, Any]:
    """Deterministic knowledge-grounded fallback when GEMINI_API_KEY is unset or unavailable."""
    query = user_message.lower()
    scored_items: list[tuple[int, dict[str, Any]]] = []
    query_words = [w.strip("?,!.:;") for w in query.split() if len(w.strip("?,!.:;")) > 2]

    for item in knowledge_items:
        haystack = f"{item['category']} {item['title']} {item['summary']} {item['details']}".lower()
        score = sum(2 if w in item["title"].lower() else 1 for w in query_words if w in haystack)
        if score > 0:
            scored_items.append((score, item))

    scored_items.sort(key=lambda pair: pair[0], reverse=True)
    top_items = [item for _, item in scored_items[:2]]

    if not top_items:
        courses = [i["title"] for i in knowledge_items if i["category"] == "course"][:4]
        course_list = ", ".join(courses) if courses else "AI & Business programs"
        reply = (
            f"Welcome to **{business_name}**! I can help you explore our programs ({course_list}), "
            "tuition & scholarships, cohort schedules, and corporate team training.\n\n"
            "Ask about any specific course or pricing, or submit your details in the **Lead Capture Form** "
            "for a personalized curriculum consultation."
        )
    else:
        bullets = "\n".join(
            f"• **{item['title']}** — {item['summary']} ({item['details']})" for item in top_items
        )
        reply = (
            f"Here is what I found from **{business_name}**'s catalog:\n\n"
            f"{bullets}\n\n"
            "Would you like a syllabus or personalized guidance? Submit the **Lead Capture Form** on this page "
            "and our admissions team will follow up right away."
        )

    return {
        "reply": reply,
        "model_used": f"fallback:{reason}",
        "mode": "fallback",
        "intent": detect_intent(user_message),
        "high_intent": is_high_intent(user_message),
    }


def generate_chat_response(
    user_message: str,
    history: list[dict[str, str]],
    knowledge_items: list[dict[str, Any]],
    api_key: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate a response via Gemini API (`google-genai`), falling back gracefully if unconfigured."""
    key = (api_key if api_key is not None else Config.GEMINI_API_KEY).strip()
    model = model_name or Config.GEMINI_MODEL
    intent = detect_intent(user_message)
    high_intent = is_high_intent(user_message)

    if not key:
        return _fallback_chat_reply(user_message, knowledge_items, Config.BUSINESS_NAME, "no_api_key")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        system_instruction = build_system_prompt(knowledge_items, Config.BUSINESS_NAME)

        contents: list[types.Content] = []
        for msg in history[-10:]:
            role = "user" if msg.get("role") == "user" else "model"
            text = (msg.get("content") or "").strip()
            if text:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
                max_output_tokens=600,
            ),
        )

        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise ValueError("Empty response returned by Gemini API")

        return {
            "reply": reply_text,
            "model_used": model,
            "mode": "gemini",
            "intent": intent,
            "high_intent": high_intent,
        }
    except Exception as exc:
        logger.warning("Gemini API call failed (%s); using knowledge-base fallback.", exc)
        return _fallback_chat_reply(user_message, knowledge_items, Config.BUSINESS_NAME, "api_error")


def generate_lead_followup(
    lead: dict[str, Any],
    knowledge_items: list[dict[str, Any]],
    api_key: str | None = None,
    model_name: str | None = None,
) -> tuple[str, str]:
    """Generate a personalized follow-up email/message draft for a newly captured lead."""
    key = (api_key if api_key is not None else Config.GEMINI_API_KEY).strip()
    model = model_name or Config.GEMINI_MODEL

    matched = next(
        (
            item
            for item in knowledge_items
            if lead.get("interest", "").lower() in item["title"].lower()
        ),
        None,
    )
    matched_context = (
        f"{matched['title']}: {matched['summary']} ({matched['details']})"
        if matched
        else "General programs & advisory services"
    )

    if key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)
            prompt = (
                f"Draft a concise, warm, professional 3-4 sentence welcome follow-up message from {Config.BUSINESS_NAME} "
                f"to a prospective lead.\n"
                f"Lead Name: {lead.get('name')}\n"
                f"Company/Role: {lead.get('company') or 'Not specified'}\n"
                f"Interest: {lead.get('interest')}\n"
                f"Lead Message: {lead.get('message') or 'None'}\n"
                f"Program Info: {matched_context}\n"
                "Include a clear next step (scheduling a 15-minute consultation or reviewing the syllabus)."
            )
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.5, max_output_tokens=220),
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text, model
        except Exception as exc:
            logger.warning("Gemini follow-up generation failed (%s); using template.", exc)

    first_name = (lead.get("name") or "there").strip().split()[0]
    company_note = f" for {lead['company']}" if lead.get("company") else ""
    fallback_msg = (
        f"Hi {first_name}, thank you for contacting {Config.BUSINESS_NAME} regarding "
        f"{lead.get('interest', 'our programs')}{company_note}! "
        f"Key highlights: {matched_context}. "
        "Our admissions advisor will reach out within 2 business hours with the full syllabus and next cohort dates."
    )
    return fallback_msg, "template_fallback"


# ---------------------------------------------------------------------------
# Automation Workflows
# ---------------------------------------------------------------------------

def score_lead(lead_data: dict[str, Any], chat_count: int = 0) -> tuple[int, str, list[str]]:
    """Compute an automated lead score (0-100), priority tier, and scoring reasons."""
    score = 40
    reasons: list[str] = ["Base inquiry (+40)"]

    if lead_data.get("phone"):
        score += 15
        reasons.append("Phone provided (+15)")
    if lead_data.get("company"):
        score += 15
        reasons.append("Company/organization provided (+15)")

    interest = (lead_data.get("interest") or "").lower()
    if "corporate" in interest or "consulting" in interest or "team" in interest:
        score += 15
        reasons.append("High-value corporate/consulting interest (+15)")

    message = (lead_data.get("message") or "").lower()
    if len(message) >= 25:
        score += 5
        reasons.append("Detailed inquiry message (+5)")
    if any(k in message for k in ("urgent", "asap", "this week", "team", "budget", "enroll", "ready")):
        score += 10
        reasons.append("Action-oriented intent signal (+10)")

    if chat_count > 0:
        bonus = min(chat_count * 5, 15)
        score += bonus
        reasons.append(f"Engaged in {chat_count} AI chat turn(s) (+{bonus})")

    score = min(score, 100)
    if score >= 80:
        priority = "high"
    elif score >= 60:
        priority = "medium"
    else:
        priority = "standard"

    return score, priority, reasons


def log_automation(
    workflow_name: str,
    trigger_event: str,
    status: str,
    details: dict[str, Any] | str,
    lead_id: int | None = None,
    session_id: str = "",
    db_path: str | None = None,
) -> int:
    serialized = details if isinstance(details, str) else json.dumps(details, ensure_ascii=False)
    with get_db(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO automation_logs (workflow_name, trigger_event, lead_id, session_id, status, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (workflow_name, trigger_event, lead_id, session_id, status, serialized, utc_now_iso()),
        )
        return int(cursor.lastrowid)


def append_lead_to_csv(lead: dict[str, Any], csv_path: str | None = None) -> str:
    target = csv_path or Config.CSV_EXPORT_PATH
    ensure_parent_dir(target)
    file_exists = Path(target).exists() and Path(target).stat().st_size > 0
    fieldnames = [
        "id",
        "name",
        "email",
        "phone",
        "company",
        "interest",
        "status",
        "lead_score",
        "priority",
        "source",
        "created_at",
    ]
    with open(target, mode="a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: lead.get(key, "") for key in fieldnames})
    return target


def send_email_notification(lead: dict[str, Any], followup_draft: str) -> dict[str, Any]:
    """Send an SMTP notification email if configured; otherwise record a structured notification."""
    recipient = Config.NOTIFY_TO_EMAIL or Config.SUPPORT_EMAIL
    subject = f"[New {lead.get('priority', 'standard').upper()} Lead] {lead['name']} — {lead['interest']}"
    body = (
        f"New lead captured on {Config.BUSINESS_NAME}\n"
        f"{'-' * 48}\n"
        f"Lead ID: {lead['id']}\n"
        f"Name: {lead['name']}\n"
        f"Email: {lead['email']}\n"
        f"Phone: {lead.get('phone') or 'N/A'}\n"
        f"Company: {lead.get('company') or 'N/A'}\n"
        f"Interest: {lead['interest']}\n"
        f"Score: {lead.get('lead_score')}/100 ({lead.get('priority')})\n"
        f"Message: {lead.get('message') or 'N/A'}\n\n"
        f"AI-Drafted Welcome Follow-up:\n{followup_draft}\n"
    )

    if Config.SMTP_HOST and Config.SMTP_USER and Config.SMTP_PASS:
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = Config.SMTP_USER
            msg["To"] = recipient
            msg.set_content(body)

            with smtplib.SMTP(Config.SMTP_HOST, Config.SMTP_PORT, timeout=10) as server:
                server.starttls()
                server.login(Config.SMTP_USER, Config.SMTP_PASS)
                server.send_message(msg)

            return {
                "channel": "smtp",
                "delivered": True,
                "recipient": recipient,
                "subject": subject,
            }
        except Exception as exc:
            logger.warning("SMTP delivery failed (%s)", exc)
            return {
                "channel": "smtp",
                "delivered": False,
                "recipient": recipient,
                "subject": subject,
                "error": str(exc),
            }

    return {
        "channel": "simulated_email",
        "delivered": True,
        "recipient": recipient,
        "subject": subject,
        "note": "SMTP credentials not configured; notification payload logged to SQLite.",
    }


def dispatch_webhook(event_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not Config.WEBHOOK_URL:
        return None
    try:
        data = json.dumps({"event": event_name, "payload": payload}).encode("utf-8")
        req = urllib.request.Request(
            Config.WEBHOOK_URL,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return {"status_code": resp.status, "url": Config.WEBHOOK_URL}
    except Exception as exc:
        logger.warning("Webhook dispatch failed (%s)", exc)
        return {"error": str(exc), "url": Config.WEBHOOK_URL}


def run_lead_captured_workflows(
    lead: dict[str, Any],
    knowledge_items: list[dict[str, Any]],
    chat_count: int = 0,
    db_path: str | None = None,
    csv_path: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Execute automated lead scoring, AI follow-up drafting, CSV sync, and notification workflows."""
    executed: list[dict[str, Any]] = []
    lead_id = int(lead["id"])
    session_id = lead.get("session_id", "")

    score, priority, reasons = score_lead(lead, chat_count=chat_count)
    lead["lead_score"] = score
    lead["priority"] = priority

    followup_text, followup_model = generate_lead_followup(
        lead, knowledge_items, api_key=api_key, model_name=model_name
    )
    lead["ai_followup"] = followup_text

    with get_db(db_path) as conn:
        conn.execute(
            """
            UPDATE leads
            SET lead_score = ?, priority = ?, ai_followup = ?, updated_at = ?
            WHERE id = ?
            """,
            (score, priority, followup_text, utc_now_iso(), lead_id),
        )

    log_automation(
        workflow_name="lead_scoring_and_qualification",
        trigger_event="lead_submitted",
        status="success",
        details={"lead_score": score, "priority": priority, "reasons": reasons},
        lead_id=lead_id,
        session_id=session_id,
        db_path=db_path,
    )
    executed.append({"workflow": "lead_scoring_and_qualification", "status": "success", "score": score, "priority": priority})

    log_automation(
        workflow_name="ai_followup_generation",
        trigger_event="lead_submitted",
        status="success",
        details={"model": followup_model, "preview": followup_text[:180]},
        lead_id=lead_id,
        session_id=session_id,
        db_path=db_path,
    )
    executed.append({"workflow": "ai_followup_generation", "status": "success", "model": followup_model})

    written_csv = append_lead_to_csv(lead, csv_path=csv_path)
    log_automation(
        workflow_name="lead_csv_data_logging",
        trigger_event="lead_submitted",
        status="success",
        details={"csv_path": str(written_csv), "email": lead["email"]},
        lead_id=lead_id,
        session_id=session_id,
        db_path=db_path,
    )
    executed.append({"workflow": "lead_csv_data_logging", "status": "success"})

    email_result = send_email_notification(lead, followup_text)
    email_status = "success" if email_result.get("delivered") else "failed"
    log_automation(
        workflow_name="email_notification_dispatch",
        trigger_event="lead_submitted",
        status=email_status,
        details=email_result,
        lead_id=lead_id,
        session_id=session_id,
        db_path=db_path,
    )
    executed.append({"workflow": "email_notification_dispatch", "status": email_status, "channel": email_result["channel"]})

    webhook_result = dispatch_webhook("lead.created", lead)
    if webhook_result is not None:
        wh_status = "failed" if "error" in webhook_result else "success"
        log_automation(
            workflow_name="external_webhook_dispatch",
            trigger_event="lead_submitted",
            status=wh_status,
            details=webhook_result,
            lead_id=lead_id,
            session_id=session_id,
            db_path=db_path,
        )
        executed.append({"workflow": "external_webhook_dispatch", "status": wh_status})

    return executed


# ---------------------------------------------------------------------------
# Flask Application Factory & Routes
# ---------------------------------------------------------------------------

def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    init_db(app.config["DATABASE_PATH"])

    @app.errorhandler(500)
    def handle_500(exc):
        app.logger.exception("Unhandled 500 error: %s", exc)
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error", "detail": str(exc)}), 500
        return (
            f"<h1>Internal Server Error</h1><p>Check Render logs for details: {escape(str(exc))}</p>",
            500,
        )

    def db_path() -> str:
        return app.config["DATABASE_PATH"]

    def csv_path() -> str:
        return app.config["CSV_EXPORT_PATH"]

    def admin_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not session.get("is_admin"):
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required"}), 401
                return redirect(url_for("admin_login"))
            return fn(*args, **kwargs)

        return wrapper

    def fetch_knowledge_items() -> list[dict[str, Any]]:
        with get_db(db_path()) as conn:
            rows = conn.execute(
                "SELECT id, category, title, summary, details, created_at FROM knowledge_items ORDER BY id ASC"
            ).fetchall()
        return rows_to_dicts(rows)

    @app.get("/health")
    def health():
        with get_db(db_path()) as conn:
            conn.execute("SELECT 1").fetchone()
        return jsonify(
            {
                "status": "ok",
                "database": "sqlite",
                "gemini_configured": bool(app.config.get("GEMINI_API_KEY")),
            }
        )

    @app.get("/")
    def index():
        knowledge = fetch_knowledge_items()
        courses = [item for item in knowledge if item["category"] == "course"]
        services = [item for item in knowledge if item["category"] == "service"]
        return render_template(
            "index.html",
            business_name=app.config["BUSINESS_NAME"],
            courses=courses,
            services=services,
            knowledge=knowledge,
            gemini_configured=bool(app.config.get("GEMINI_API_KEY")),
        )

    @app.get("/api/knowledge")
    def api_knowledge():
        return jsonify({"items": fetch_knowledge_items()})

    @app.post("/api/chat")
    def api_chat():
        payload = request.get_json(silent=True) or {}
        message = (payload.get("message") or "").strip()
        session_id = (payload.get("session_id") or "").strip() or str(uuid.uuid4())

        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400
        if len(message) > 2000:
            return jsonify({"error": "Message is too long (max 2000 characters)."}), 400

        with get_db(db_path()) as conn:
            history_rows = conn.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        history = rows_to_dicts(history_rows)

        knowledge = fetch_knowledge_items()
        ai_result = generate_chat_response(
            user_message=message,
            history=history,
            knowledge_items=knowledge,
            api_key=app.config.get("GEMINI_API_KEY"),
            model_name=app.config.get("GEMINI_MODEL"),
        )

        now = utc_now_iso()
        with get_db(db_path()) as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, model_used, intent, created_at)
                VALUES (?, 'user', ?, '', ?, ?)
                """,
                (session_id, message, ai_result["intent"], now),
            )
            conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, model_used, intent, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ai_result["reply"],
                    ai_result["model_used"],
                    ai_result["intent"],
                    now,
                ),
            )

        log_automation(
            workflow_name="chatbot_auto_response",
            trigger_event="chat_message_received",
            status="success",
            details={
                "mode": ai_result["mode"],
                "model": ai_result["model_used"],
                "intent": ai_result["intent"],
                "high_intent": ai_result["high_intent"],
            },
            session_id=session_id,
            db_path=db_path(),
        )

        if ai_result["high_intent"]:
            log_automation(
                workflow_name="high_intent_lead_alert",
                trigger_event="intent_detected",
                status="success",
                details={
                    "intent": ai_result["intent"],
                    "message_preview": message[:140],
                    "action": "Prompted user to submit lead capture form",
                },
                session_id=session_id,
                db_path=db_path(),
            )

        return jsonify(
            {
                "session_id": session_id,
                "reply": ai_result["reply"],
                "intent": ai_result["intent"],
                "high_intent": ai_result["high_intent"],
                "model_used": ai_result["model_used"],
                "mode": ai_result["mode"],
            }
        )

    @app.get("/api/chat/history")
    def api_chat_history():
        session_id = (request.args.get("session_id") or "").strip()
        if not session_id:
            return jsonify({"messages": []})
        with get_db(db_path()) as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, model_used, intent, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return jsonify({"session_id": session_id, "messages": rows_to_dicts(rows)})

    @app.post("/api/leads")
    def api_create_lead():
        data = request.get_json(silent=True)
        if data is None:
            data = request.form.to_dict()

        name = (data.get("name") or "").strip()
        email = (data.get("email") or "").strip()
        phone = (data.get("phone") or "").strip()
        company = (data.get("company") or "").strip()
        interest = (data.get("interest") or "").strip()
        message = (data.get("message") or "").strip()
        source = (data.get("source") or "web_form").strip()
        session_id = (data.get("session_id") or "").strip()

        errors = {}
        if len(name) < 2:
            errors["name"] = "Please enter your full name."
        if not EMAIL_REGEX.match(email):
            errors["email"] = "Please enter a valid email address."
        if not interest:
            errors["interest"] = "Please select a program or inquiry topic."

        if errors:
            return jsonify({"error": "Validation failed", "fields": errors}), 400

        now = utc_now_iso()
        with get_db(db_path()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO leads (
                    name, email, phone, company, interest, message,
                    source, status, session_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'new', ?, ?, ?)
                """,
                (name, email, phone, company, interest, message, source, session_id, now, now),
            )
            lead_id = int(cursor.lastrowid)

            chat_count = 0
            if session_id:
                chat_count = conn.execute(
                    "SELECT COUNT(*) FROM chat_messages WHERE session_id = ? AND role = 'user'",
                    (session_id,),
                ).fetchone()[0]

            lead_row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()

        lead = dict(lead_row)
        knowledge = fetch_knowledge_items()
        workflows = run_lead_captured_workflows(
            lead=lead,
            knowledge_items=knowledge,
            chat_count=chat_count,
            db_path=db_path(),
            csv_path=csv_path(),
            api_key=app.config.get("GEMINI_API_KEY"),
            model_name=app.config.get("GEMINI_MODEL"),
        )

        with get_db(db_path()) as conn:
            updated_row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()

        return (
            jsonify(
                {
                    "message": "Thank you! Your inquiry has been recorded and our automated workflows have been triggered.",
                    "lead": dict(updated_row),
                    "workflows": workflows,
                }
            ),
            201,
        )

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        if session.get("is_admin"):
            return redirect(url_for("admin_dashboard"))

        error = None
        if request.method == "POST":
            password = request.form.get("password") or ""
            if password == app.config["ADMIN_PASSWORD"]:
                session["is_admin"] = True
                return redirect(url_for("admin_dashboard"))
            error = "Invalid admin password."

        return render_template(
            "admin_login.html",
            business_name=app.config["BUSINESS_NAME"],
            error=error,
            using_default_password=(app.config["ADMIN_PASSWORD"] == "admin123"),
        )

    @app.post("/admin/logout")
    def admin_logout():
        session.pop("is_admin", None)
        return redirect(url_for("admin_login"))

    @app.get("/admin")
    @admin_required
    def admin_dashboard():
        return render_template(
            "admin.html",
            business_name=app.config["BUSINESS_NAME"],
            gemini_configured=bool(app.config.get("GEMINI_API_KEY")),
        )

    @app.get("/api/admin/overview")
    @admin_required
    def api_admin_overview():
        status_filter = (request.args.get("status") or "").strip().lower()
        search_q = (request.args.get("q") or "").strip().lower()

        with get_db(db_path()) as conn:
            lead_query = "SELECT * FROM leads WHERE 1=1"
            params: list[Any] = []
            if status_filter and status_filter in VALID_LEAD_STATUSES:
                lead_query += " AND status = ?"
                params.append(status_filter)
            if search_q:
                lead_query += " AND (LOWER(name) LIKE ? OR LOWER(email) LIKE ? OR LOWER(interest) LIKE ? OR LOWER(company) LIKE ?)"
                like_q = f"%{search_q}%"
                params.extend([like_q, like_q, like_q, like_q])
            lead_query += " ORDER BY id DESC"

            leads = rows_to_dicts(conn.execute(lead_query, params).fetchall())
            all_leads = rows_to_dicts(conn.execute("SELECT status, lead_score FROM leads").fetchall())
            automations = rows_to_dicts(
                conn.execute("SELECT * FROM automation_logs ORDER BY id DESC LIMIT 100").fetchall()
            )
            chat_sessions = rows_to_dicts(
                conn.execute(
                    """
                    SELECT
                        session_id,
                        COUNT(*) AS message_count,
                        MAX(intent) AS latest_intent,
                        MIN(created_at) AS started_at,
                        MAX(created_at) AS last_activity
                    FROM chat_messages
                    GROUP BY session_id
                    ORDER BY MAX(id) DESC
                    LIMIT 40
                    """
                ).fetchall()
            )
            knowledge = rows_to_dicts(
                conn.execute("SELECT * FROM knowledge_items ORDER BY id ASC").fetchall()
            )

        total_leads = len(all_leads)
        new_leads = sum(1 for l in all_leads if l["status"] == "new")
        converted = sum(1 for l in all_leads if l["status"] == "converted")
        avg_score = round(sum(l["lead_score"] for l in all_leads) / total_leads, 1) if total_leads else 0

        return jsonify(
            {
                "stats": {
                    "total_leads": total_leads,
                    "new_leads": new_leads,
                    "converted_leads": converted,
                    "conversion_rate": round((converted / total_leads) * 100, 1) if total_leads else 0,
                    "avg_lead_score": avg_score,
                    "chat_sessions": len(chat_sessions),
                    "automation_runs": len(automations),
                },
                "leads": leads,
                "automations": automations,
                "chat_sessions": chat_sessions,
                "knowledge": knowledge,
            }
        )

    @app.get("/api/admin/leads/<int:lead_id>")
    @admin_required
    def api_admin_lead_detail(lead_id: int):
        with get_db(db_path()) as conn:
            row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
            if not row:
                return jsonify({"error": "Lead not found"}), 404
            lead = dict(row)

            logs = rows_to_dicts(
                conn.execute(
                    "SELECT * FROM automation_logs WHERE lead_id = ? ORDER BY id DESC",
                    (lead_id,),
                ).fetchall()
            )
            messages = []
            if lead.get("session_id"):
                messages = rows_to_dicts(
                    conn.execute(
                        "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                        (lead["session_id"],),
                    ).fetchall()
                )
        return jsonify({"lead": lead, "logs": logs, "chat_messages": messages})

    @app.patch("/api/admin/leads/<int:lead_id>")
    @admin_required
    def api_admin_update_lead(lead_id: int):
        payload = request.get_json(silent=True) or {}
        new_status = (payload.get("status") or "").strip().lower()
        if new_status not in VALID_LEAD_STATUSES:
            return jsonify({"error": f"Invalid status. Must be one of: {', '.join(VALID_LEAD_STATUSES)}"}), 400

        with get_db(db_path()) as conn:
            existing = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
            if not existing:
                return jsonify({"error": "Lead not found"}), 404
            old_status = existing["status"]
            conn.execute(
                "UPDATE leads SET status = ?, updated_at = ? WHERE id = ?",
                (new_status, utc_now_iso(), lead_id),
            )
            updated = dict(conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone())

        log_automation(
            workflow_name="lead_status_updated",
            trigger_event="admin_status_change",
            status="success",
            details={"old_status": old_status, "new_status": new_status, "email": updated["email"]},
            lead_id=lead_id,
            session_id=updated.get("session_id", ""),
            db_path=db_path(),
        )
        return jsonify({"lead": updated})

    @app.post("/api/admin/knowledge")
    @admin_required
    def api_admin_add_knowledge():
        payload = request.get_json(silent=True) or {}
        category = (payload.get("category") or "course").strip().lower()
        title = (payload.get("title") or "").strip()
        summary = (payload.get("summary") or "").strip()
        details = (payload.get("details") or "").strip()

        if category not in VALID_KB_CATEGORIES:
            return jsonify({"error": f"Category must be one of: {', '.join(VALID_KB_CATEGORIES)}"}), 400
        if not title or not summary or not details:
            return jsonify({"error": "Title, summary, and details are required."}), 400

        with get_db(db_path()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO knowledge_items (category, title, summary, details, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (category, title, summary, details, utc_now_iso()),
            )
            item_id = int(cursor.lastrowid)
            item = dict(conn.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone())

        log_automation(
            workflow_name="knowledge_base_updated",
            trigger_event="admin_kb_create",
            status="success",
            details={"item_id": item_id, "category": category, "title": title},
            db_path=db_path(),
        )
        return jsonify({"item": item}), 201

    @app.delete("/api/admin/knowledge/<int:item_id>")
    @admin_required
    def api_admin_delete_knowledge(item_id: int):
        with get_db(db_path()) as conn:
            row = conn.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return jsonify({"error": "Knowledge item not found"}), 404
            conn.execute("DELETE FROM knowledge_items WHERE id = ?", (item_id,))
        return jsonify({"deleted": item_id})

    @app.get("/admin/export.csv")
    @admin_required
    def admin_export_csv():
        with get_db(db_path()) as conn:
            leads = rows_to_dicts(conn.execute("SELECT * FROM leads ORDER BY id DESC").fetchall())

        output = io.StringIO()
        fieldnames = [
            "id",
            "name",
            "email",
            "phone",
            "company",
            "interest",
            "status",
            "lead_score",
            "priority",
            "source",
            "message",
            "ai_followup",
            "created_at",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for lead in leads:
            writer.writerow({k: lead.get(k, "") for k in fieldnames})

        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=leads_export.csv"},
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
