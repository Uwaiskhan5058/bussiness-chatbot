import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration loaded from environment variables."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-in-production")
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

    # Gemini API configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # SQLite & CSV storage paths (set DATABASE_PATH=/var/data/assistant.db on Render Disk)
    DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    DATABASE_PATH = os.getenv("DATABASE_PATH", str(DATA_DIR / "assistant.db"))
    CSV_EXPORT_PATH = os.getenv("CSV_EXPORT_PATH", str(DATA_DIR / "leads_export.csv"))

    # Business branding
    BUSINESS_NAME = os.getenv("BUSINESS_NAME", "Apex Tech & Business Academy")
    SUPPORT_EMAIL = os.getenv("SUPPORT_EMAIL", "admissions@apexacademy.example.com")

    # Optional SMTP email notification settings
    SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
    SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER = os.getenv("SMTP_USER", "").strip()
    SMTP_PASS = os.getenv("SMTP_PASS", "").strip()
    NOTIFY_TO_EMAIL = os.getenv("NOTIFY_TO_EMAIL", "").strip()

    # Optional Webhook URL (e.g., Zapier, Make, Slack, Discord)
    WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").strip()
