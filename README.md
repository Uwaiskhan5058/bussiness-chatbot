# AI Business Assistant & Lead Capture System

An end-to-end **Python + Flask + SQLite + Google Gemini API** web application for handling customer inquiries, capturing qualified leads, running automated follow-up workflows, and managing operations through an Admin Dashboard — pre-configured for deployment on **Render**.

## Key Features

- **AI Assistant / Chatbot (`POST /api/chat`)**: Powered by the official `google-genai` SDK (`gemini-3.5-flash-lite`), grounded in a live SQLite Knowledge Base of courses, services, pricing, and FAQs. Automatically detects user intent (`course_inquiry`, `pricing_inquiry`, `corporate_inquiry`, `enrollment_ready`) and gracefully falls back to knowledge-base matching if `GEMINI_API_KEY` is not yet configured.
- **Lead Capture Form (`POST /api/leads`)**: Captures name, email, phone, company/role, program interest, and inquiry message, linking each lead to their active chat session transcript.
- **SQLite Persistence (`db.py`)**: Stores `leads`, `chat_messages`, `automation_logs`, and `knowledge_items` in SQLite (`data/assistant.db`).
- **Working Automation Workflows (`app.py`)**:
  1. **Lead Scoring & Qualification**: Scores each lead (`0–100`) and assigns priority (`high`, `medium`, `standard`) based on profile completeness, intent, and chat engagement.
  2. **AI-Drafted Welcome Follow-up**: Generates a tailored welcome message using Gemini (or structured template fallback) and saves it with the lead.
  3. **CSV Data Logging**: Automatically appends every new lead to `data/leads_export.csv`.
  4. **Email Notification (& Optional Webhook)**: Sends SMTP email when `SMTP_*` env vars are set (or records a structured notification payload in `automation_logs` when running locally without SMTP), plus optional JSON webhook dispatch (`WEBHOOK_URL`).
  5. **High-Intent Chat Alert**: Flags high-intent chat turns (`enroll`, `pricing`, `corporate`, etc.) in `automation_logs`.
- **Admin Dashboard (`/admin`)**: Session-authenticated interface to view KPIs, search/filter leads, update lead status (`new` → `contacted` → `qualified` → `converted`), inspect linked chat transcripts and automation logs, manage the live Knowledge Base, and download CSV exports (`/admin/export.csv`).

## Project Structure

```text
ai-business-assistant/
├── app.py                        # Flask app, Gemini AI, automation workflows & routes
├── config.py                     # Environment-driven configuration
├── db.py                         # SQLite schema, connection & seed catalog
├── templates/                    # Jinja2 HTML templates (index, admin, login)
├── static/                       # CSS & vanilla JS frontend
├── tests/test_app.py             # Pytest suite
├── requirements.txt
├── Procfile
├── render.yaml                   # Render Blueprint specification
└── .env.example
```

## Local Setup

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` (from Google AI Studio) and `ADMIN_PASSWORD` in `.env`.
4. **Run the app**:
   ```bash
   python app.py
   ```
   Open `http://localhost:5000` for the AI Assistant & Lead Form, and `http://localhost:5000/admin` for the Admin Dashboard (default dev password: `admin123` unless `ADMIN_PASSWORD` is set).

## Running Tests

```bash
pytest -v
```

## Deploying on Render

1. Push the `ai-business-assistant/` directory as its own GitHub/GitLab repository (or set **Root Directory** to `ai-business-assistant` in Render if deploying from a monorepo).
2. On Render, choose **New → Blueprint** (uses `render.yaml`) or **New → Web Service**:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120`
   - **Health Check Path**: `/health`
3. Add environment variables in the Render Dashboard:
   - `GEMINI_API_KEY`: Your Google Gemini API key
   - `ADMIN_PASSWORD`: A strong password for `/admin`
   - Optional: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `NOTIFY_TO_EMAIL`, `WEBHOOK_URL`
4. **Note on SQLite persistence on Render**: Render's free tier uses an ephemeral filesystem (data resets on redeploy/spin-down). For persistent SQLite across redeploys on Render, attach a **Render Persistent Disk** (e.g., mounted at `/var/data`) and set `DATABASE_PATH=/var/data/assistant.db` and `CSV_EXPORT_PATH=/var/data/leads_export.csv`.
