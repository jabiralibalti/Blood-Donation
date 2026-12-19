"""
BloodConnect AI – Pakistan
AI-powered blood donation & donor matching platform
Stack: Python, Streamlit, Groq API (tool calling), Supabase (PostgreSQL), Pandas

Run locally:   streamlit run app.py
Secrets (Streamlit Cloud -> App settings -> Secrets, or .streamlit/secrets.toml):
    GROQ_API_KEY   = "gsk_..."
    DATABASE_URL   = "postgresql://postgres.xxxx:PASSWORD@aws-0-xx.pooler.supabase.com:5432/postgres"
    APP_URL        = "https://your-app-name.streamlit.app"   # used in the verification email link
    SMTP_HOST      = "smtp.gmail.com"
    SMTP_PORT      = "587"
    SMTP_USER      = "yourname@gmail.com"
    SMTP_PASSWORD  = "gmail-app-password"
    # optional: SMTP_FROM, ADMIN_ALLOWED_EMAILS = "a@gmail.com,b@gmail.com", GROQ_MODEL
"""

import hashlib
import hmac
import html
import json
import os
import re
import secrets as pysecrets
import smtplib
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from email.message import EmailMessage

import pandas as pd
import psycopg2
import streamlit as st
from psycopg2 import pool as pg_pool

try:
    from groq import Groq
except ImportError:  # app still runs; AI page shows a friendly message
    Groq = None

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="BloodConnect AI – Pakistan",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
DEFAULT_MODEL = "openai/gpt-oss-20b"

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
CITIES = [
    "Faisalabad", "Lahore", "Karachi", "Islamabad", "Rawalpindi", "Multan",
    "Peshawar", "Quetta", "Gujranwala", "Sialkot", "Hyderabad", "Bahawalpur",
    "Sargodha", "Sahiwal", "Jhang", "Sukkur", "Abbottabad", "Mardan", "Other",
]
URGENCY = ["Normal", "Urgent", "Critical"]
STATUSES = ["Pending", "Donor Contacted", "Accepted", "Completed", "Cancelled"]
ACTIVE_STATUSES = ("Pending", "Donor Contacted", "Accepted")

# Standard red-cell compatibility (recipient -> groups it can receive from).
# Informational only: must be confirmed by qualified blood bank staff.
RECIPIENT_CAN_RECEIVE_FROM = {
    "O-": ["O-"],
    "O+": ["O+", "O-"],
    "A-": ["A-", "O-"],
    "A+": ["A+", "A-", "O+", "O-"],
    "B-": ["B-", "O-"],
    "B+": ["B+", "B-", "O+", "O-"],
    "AB-": ["AB-", "A-", "B-", "O-"],
    "AB+": ["AB+", "AB-", "A+", "A-", "B+", "B-", "O+", "O-"],
}

MEDICAL_NOTE = (
    "Blood compatibility and donor eligibility must always be confirmed by qualified "
    "doctors or blood bank staff. Registered donors do not guarantee blood availability."
)

# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
e = html.escape


def get_secret(key, default=None):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, default)


def now_dt():
    if ZoneInfo:
        try:
            return datetime.now(ZoneInfo("Asia/Karachi"))
        except Exception:
            pass
    return datetime.now()


def now_str():
    return now_dt().strftime("%Y-%m-%d %H:%M")


def today_date():
    return now_dt().date()


def normalize_phone(raw):
    """Return Pakistani mobile number as 03XXXXXXXXX or None."""
    digits = re.sub(r"[^\d+]", "", raw or "")
    digits = re.sub(r"^(\+92|0092|92)", "0", digits)
    if re.fullmatch(r"3\d{9}", digits):
        digits = "0" + digits
    return digits if re.fullmatch(r"03\d{9}", digits) else None


def looks_fake_phone(phone):
    """True for obviously made-up numbers such as 03000000001 or 03123456789."""
    tail = (phone or "")[2:]
    if len(set(tail)) <= 3:
        return True
    return any(seq in tail for seq in ("1234567", "2345678", "3456789", "9876543", "0000000", "1111111"))


FAKE_NAMES = {"test", "testing", "abc", "abcd", "xyz", "asdf", "qwerty", "demo", "fake", "name", "user", "admin"}


def valid_person_name(name):
    n = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF .'\-]{2,59}", n):
        return False
    return n.lower() not in FAKE_NAMES


def mask_phone(phone):
    return f"{phone[:4]}-•••••{phone[-2:]}" if phone and len(phone) >= 6 else "•••••"


def normalize_bg(value):
    if not value:
        return None
    s = str(value).strip().upper().replace(" ", "")
    s = (s.replace("POSITIVE", "+").replace("NEGATIVE", "-")
          .replace("POS", "+").replace("NEG", "-")
          .replace("+VE", "+").replace("-VE", "-").replace("0", "O"))
    return s if s in BLOOD_GROUPS else None


def donor_groups_for(recipient_bg, include_compatible):
    if include_compatible:
        return RECIPIENT_CAN_RECEIVE_FROM.get(recipient_bg, [recipient_bg])
    return [recipient_bg]


def hash_pin(pin, salt=None):
    salt = salt or pysecrets.token_hex(8)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${digest}"


def verify_pin(pin, stored):
    try:
        salt, _ = stored.split("$", 1)
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(hash_pin(pin, salt), stored)


# ----------------------------------------------------------------------------
# DATABASE  (Supabase = PostgreSQL, accessed with psycopg2 + connection pool)
# ----------------------------------------------------------------------------
@st.cache_resource
def get_pool():
    """One shared connection pool for the whole app (re-used across reruns)."""
    return pg_pool.ThreadedConnectionPool(
        1, 5,
        dsn=str(get_secret("DATABASE_URL")),
        sslmode="require",
        connect_timeout=10,
        keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=5,
    )


_last_used = {}


def _checkout(pool):
    """Take a connection from the pool; replace it if it went stale."""
    conn = pool.getconn()
    try:
        if conn.closed:
            raise psycopg2.InterfaceError("closed")
        if time.time() - _last_used.get(id(conn), 0) > 30:  # idle for a while: ping it
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            conn.rollback()
    except Exception:
        pool.putconn(conn, close=True)
        conn = pool.getconn()
    return conn


class _Conn:
    """Small wrapper so the rest of the app can keep writing '?' placeholders."""

    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql, params=None):
        cur = self.raw.cursor()
        cur.execute(sql.replace("?", "%s"), tuple(params) if params else None)
        return cur


@contextmanager
def db():
    pool = get_pool()
    raw = _checkout(pool)
    try:
        yield _Conn(raw)
        raw.commit()
    except Exception:
        try:
            raw.rollback()
        except Exception:
            pass
        raise
    finally:
        _last_used[id(raw)] = time.time()
        try:
            pool.putconn(raw)
        except Exception:
            pass


def rows(sql, params=()):
    with db() as c:
        cur = c.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def one(sql, params=()):
    with db() as c:
        cur = c.execute(sql, params)
        r = cur.fetchone()
        if not r:
            return None
        return dict(zip([d[0] for d in cur.description], r))


@st.cache_resource
def init_db():
    with db() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS donors (
                id SERIAL PRIMARY KEY,
                full_name TEXT NOT NULL,
                blood_group TEXT NOT NULL,
                city TEXT NOT NULL,
                area TEXT,
                phone TEXT NOT NULL UNIQUE,
                last_donation TEXT,
                available INTEGER NOT NULL DEFAULT 1,
                consent_data INTEGER NOT NULL DEFAULT 0,
                consent_contact INTEGER NOT NULL DEFAULT 0,
                pin_hash TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                blood_group TEXT NOT NULL,
                hospital TEXT NOT NULL,
                city TEXT NOT NULL,
                area TEXT,
                units INTEGER NOT NULL DEFAULT 1,
                urgency TEXT NOT NULL DEFAULT 'Normal',
                contact TEXT NOT NULL,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'Pending',
                flagged INTEGER NOT NULL DEFAULT 0,
                created_at TEXT,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS admins (
                id SERIAL PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                pw_hash TEXT NOT NULL,
                created_at TEXT,
                email TEXT UNIQUE,
                verified INTEGER NOT NULL DEFAULT 1,
                verify_hash TEXT,
                verify_expires TEXT
            );
            CREATE TABLE IF NOT EXISTS responses (
                id SERIAL PRIMARY KEY,
                request_id TEXT NOT NULL,
                donor_id INTEGER NOT NULL,
                response TEXT NOT NULL,
                created_at TEXT,
                UNIQUE(request_id, donor_id)
            );
            CREATE INDEX IF NOT EXISTS idx_donors_bg_city ON donors(blood_group, city);
            CREATE INDEX IF NOT EXISTS idx_requests_status ON requests(status);
            CREATE INDEX IF NOT EXISTS idx_requests_contact ON requests(contact);
            CREATE INDEX IF NOT EXISTS idx_admins_verify ON admins(verify_hash);

            -- Security: block Supabase's public REST API (anon key) from reading these tables.
            -- This app connects with the database password, which is not affected by RLS.
            ALTER TABLE donors    ENABLE ROW LEVEL SECURITY;
            ALTER TABLE requests  ENABLE ROW LEVEL SECURITY;
            ALTER TABLE admins    ENABLE ROW LEVEL SECURITY;
            ALTER TABLE responses ENABLE ROW LEVEL SECURITY;
            """
        )
    return True


# ---- donors ---------------------------------------------------------------
def register_donor(name, bg, city, area, phone, last_donation, available, consent_contact, pin):
    try:
        with db() as c:
            cur = c.execute(
                "INSERT INTO donors(full_name,blood_group,city,area,phone,last_donation,available,"
                "consent_data,consent_contact,pin_hash,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?) RETURNING id",
                (name, bg, city, area, phone, last_donation, int(available), 1,
                 int(consent_contact), hash_pin(pin), now_str()),
            )
            return cur.fetchone()[0], None
    except psycopg2.IntegrityError:
        return None, "This mobile number is already registered as a donor."


def get_donor(donor_id):
    return one("SELECT * FROM donors WHERE id=?", (donor_id,))


def login_donor(phone, pin):
    d = one("SELECT * FROM donors WHERE phone=?", (phone,))
    if d and verify_pin(pin, d["pin_hash"]):
        return d
    return None


def search_donors_db(blood_group, city="", area="", include_compatible=False, limit=30):
    groups = donor_groups_for(blood_group, include_compatible)
    ph = ",".join("?" * len(groups))
    sql = f"SELECT * FROM donors WHERE available=1 AND consent_data=1 AND blood_group IN ({ph})"
    params = list(groups)
    if (city or "").strip():
        sql += " AND LOWER(city)=LOWER(?)"
        params.append(city.strip())
    found = rows(sql, tuple(params))
    area_l = (area or "").strip().lower()
    for d in found:
        d["same_area"] = bool(area_l and area_l in (d["area"] or "").lower())
    found.sort(key=lambda d: (not d["same_area"], d["blood_group"] != blood_group, d["city"], d["full_name"]))
    return found[:limit]


# ---- requests -------------------------------------------------------------
def create_request(name, bg, hospital, city, area, units, urgency, contact, notes):
    with db() as c:
        while True:
            rid = "BC-" + pysecrets.token_hex(3).upper()
            if not c.execute("SELECT 1 FROM requests WHERE request_id=?", (rid,)).fetchone():
                break
        repeat = c.execute(
            "SELECT COUNT(*) FROM requests WHERE contact=? AND status IN ('Pending','Donor Contacted','Accepted')",
            (contact,),
        ).fetchone()[0]
        flagged = 1 if (units > 6 or repeat >= 3) else 0  # simple suspicious-request rule
        ts = now_str()
        c.execute(
            "INSERT INTO requests(request_id,patient_name,blood_group,hospital,city,area,units,urgency,"
            "contact,notes,status,flagged,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, name, bg, hospital, city, area, units, urgency, contact, notes, "Pending", flagged, ts, ts),
        )
    return rid


def get_request(rid):
    return one("SELECT * FROM requests WHERE request_id=?", ((rid or "").strip().upper(),))


def set_request_status(rid, status):
    with db() as c:
        c.execute("UPDATE requests SET status=?, updated_at=? WHERE request_id=?", (status, now_str(), rid))


def respond_to_request(rid, donor_id, response):
    with db() as c:
        c.execute(
            "INSERT INTO responses(request_id,donor_id,response,created_at) VALUES (?,?,?,?) "
            "ON CONFLICT (request_id, donor_id) DO UPDATE SET response=EXCLUDED.response, created_at=EXCLUDED.created_at",
            (rid, donor_id, response, now_str()),
        )
        if response == "Accepted":
            c.execute(
                "UPDATE requests SET status='Accepted', updated_at=? WHERE request_id=? "
                "AND status IN ('Pending','Donor Contacted')",
                (now_str(), rid),
            )


def get_stats():
    with db() as c:
        total = c.execute("SELECT COUNT(*) FROM donors").fetchone()[0]
        avail = c.execute("SELECT COUNT(*) FROM donors WHERE available=1").fetchone()[0]
        active = c.execute(
            "SELECT COUNT(*) FROM requests WHERE status IN ('Pending','Donor Contacted','Accepted')"
        ).fetchone()[0]
        done = c.execute("SELECT COUNT(*) FROM requests WHERE status='Completed'").fetchone()[0]
        groups = {r[0]: r[1] for r in c.execute("SELECT blood_group, COUNT(*) FROM donors GROUP BY blood_group").fetchall()}
        by_status = {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM requests GROUP BY status").fetchall()}
    return {
        "total": total, "available": avail, "active": active, "completed": done,
        "groups": {g: groups.get(g, 0) for g in BLOOD_GROUPS},
        "by_status": {s: by_status.get(s, 0) for s in STATUSES},
    }


# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
CSS = """
:root{
  --red:#C62828; --red-dark:#8E1B1B; --ink:#1F2937; --muted:#4B5563;
  --bg:#F4F6FA; --card:#FFFFFF; --line:#E5E7EB; --soft:#FDECEC;
}
html, body, .stApp{background:var(--bg) !important; font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;}
#MainMenu, footer{visibility:hidden;}
[data-testid="stHeader"]{background:rgba(244,246,250,.94) !important; backdrop-filter:blur(8px);
  border-bottom:1px solid #E5E7EB; min-height:3.4rem;}
/* right-side toolbar (Deploy, ⋮ menu): dark and visible */
[data-testid="stToolbar"] button, [data-testid="stMainMenu"] button, [data-testid="stAppDeployButton"] button{
  color:#1F2937 !important; -webkit-text-fill-color:#1F2937 !important; border-radius:10px !important;}
[data-testid="stToolbar"] button svg, [data-testid="stMainMenu"] button svg{fill:#1F2937 !important; color:#1F2937 !important;}
[data-testid="stToolbar"] button:hover{background:#FDECEC !important;}
/* "open menu" button shown when the sidebar is closed */
[data-testid="stToolbar"] [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button, button[data-testid="stExpandSidebarButton"]{
  background:linear-gradient(135deg,#D32F2F,#8E1B1B) !important; border:none !important; border-radius:12px !important;
  padding:8px 16px 8px 12px !important; display:inline-flex !important; align-items:center; gap:8px;
  box-shadow:0 6px 16px rgba(198,40,40,.35) !important; opacity:1 !important; cursor:pointer;}
[data-testid="stToolbar"] [data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *,
[data-testid="collapsedControl"] button *, button[data-testid="stExpandSidebarButton"] *{
  color:#FFFFFF !important; fill:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important;}
[data-testid="stExpandSidebarButton"]::after, [data-testid="stSidebarCollapsedControl"] button::after,
[data-testid="collapsedControl"] button::after{
  content:"Menu"; color:#FFFFFF; font-weight:800; font-size:.98rem; letter-spacing:.02em;}
[data-testid="stExpandSidebarButton"]:hover, [data-testid="stSidebarCollapsedControl"] button:hover{filter:brightness(1.1);}
/* close-menu button inside the red sidebar */
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"]{
  background:rgba(255,255,255,.16) !important; border-radius:10px !important;}
[data-testid="stSidebarCollapseButton"] *{color:#FFFFFF !important; fill:#FFFFFF !important;}
.block-container, [data-testid="stMainBlockContainer"]{padding-top:5.5rem !important; padding-bottom:3rem; max-width:1200px;}

/* ---------- readable text in main area ---------- */
[data-testid="stMain"] :is(h1,h2,h3,h4,h5,h6,p,li,label,legend){color:var(--ink);}
[data-testid="stMain"] [data-testid="stCaptionContainer"] *{color:var(--muted) !important;}
[data-testid="stMain"] h3{font-weight:800; letter-spacing:-.01em;}

/* ---------- inputs: dark fields, WHITE text ---------- */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="textarea"],
div[data-baseweb="select"] > div, div[data-baseweb="datepicker"]{
  background:#1F2937 !important; border-radius:10px !important;}
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="select"] > div{
  border:1px solid #374151 !important;}
div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within,
div[data-baseweb="select"] > div:focus-within{
  border-color:#EF4444 !important; box-shadow:0 0 0 3px rgba(239,68,68,.25) !important;}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input, [data-testid="stSelectbox"] input, [data-testid="stChatInput"] textarea,
input:not([type="checkbox"]):not([type="radio"]), textarea{
  background:#1F2937 !important; color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;
  caret-color:#FFFFFF !important; opacity:1 !important;}
input:-webkit-autofill{-webkit-box-shadow:0 0 0 1000px #1F2937 inset !important; -webkit-text-fill-color:#FFFFFF !important;}
input::placeholder, textarea::placeholder{color:#9CA3AF !important; -webkit-text-fill-color:#9CA3AF !important;}
[data-testid="stSelectbox"] div[data-baseweb="select"] *{color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;}
[data-testid="stSelectbox"] svg, [data-testid="stTextInput"] button svg, [data-testid="stNumberInput"] button svg,
[data-testid="stDateInput"] svg{fill:#FFFFFF !important; color:#FFFFFF !important;}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]{background:#374151 !important;}
[data-testid="stTextInput"] button, [data-testid="stTextInput"] button:hover{background:transparent !important;}
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, div[data-baseweb="menu"], ul[role="listbox"],
div[data-baseweb="calendar"]{background:#1F2937 !important; color:#FFFFFF !important;}
li[role="option"], li[role="option"] *, div[data-baseweb="popover"] li{color:#FFFFFF !important; background:transparent;}
li[role="option"]:hover, li[aria-selected="true"]{background:#B91C1C !important;}
div[data-baseweb="calendar"] *{color:#FFFFFF !important;}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] div[data-baseweb]{
  background:#1F2937 !important; border-radius:14px !important;}
[data-testid="stChatInput"] button svg{fill:#FFFFFF !important; color:#FFFFFF !important;}
[data-testid="stBottom"], [data-testid="stBottom"] > div{background:#F4F6FA !important;}

/* ---------- buttons (main) ---------- */
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondaryFormSubmit"]{
  background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; font-weight:600;}
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--red);}
[data-testid="stMain"] button[data-testid^="stBaseButton-primary"]{
  background:linear-gradient(135deg,#D32F2F,#A31717); border:none; border-radius:10px; font-weight:700;
  box-shadow:0 6px 16px rgba(198,40,40,.28);}
[data-testid="stMain"] button[data-testid^="stBaseButton-primary"] p{color:#FFFFFF !important;}
[data-testid="stMain"] button[data-testid^="stBaseButton-primary"]:hover{filter:brightness(1.06);}

/* ---------- forms, tabs, expanders, alerts ---------- */
[data-testid="stForm"]{background:var(--card); border:1px solid var(--line); border-radius:18px; padding:1.4rem 1.4rem .6rem;
  box-shadow:0 8px 24px rgba(17,24,39,.05);}
button[data-baseweb="tab"] p{font-weight:600;}
[data-testid="stMain"] button[aria-selected="true"] p{color:var(--red) !important;}
[data-testid="stExpander"]{background:var(--card); border:1px solid var(--line) !important; border-radius:14px;}
[data-testid="stAlert"]{border-radius:12px;}
[data-testid="stChatMessage"]{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:.8rem 1rem;}
[data-testid="stChatInput"]{background:#FFFFFF; border-radius:14px;}

/* ---------- success / error / warning / info messages: solid colour, WHITE text ---------- */
[data-testid="stAlert"], [data-testid="stAlert"] [data-testid="stAlertContainer"]{
  background:#1F2937 !important; border:none !important; border-radius:12px !important;}
[data-testid="stAlert"]:has([data-testid*="Success" i]), [data-testid="stAlert"]:has([data-testid*="Success" i]) [data-testid="stAlertContainer"]{background:#15803D !important;}
[data-testid="stAlert"]:has([data-testid*="Error" i]), [data-testid="stAlert"]:has([data-testid*="Error" i]) [data-testid="stAlertContainer"]{background:#B91C1C !important;}
[data-testid="stAlert"]:has([data-testid*="Warning" i]), [data-testid="stAlert"]:has([data-testid*="Warning" i]) [data-testid="stAlertContainer"]{background:#B45309 !important;}
[data-testid="stAlert"]:has([data-testid*="Info" i]), [data-testid="stAlert"]:has([data-testid*="Info" i]) [data-testid="stAlertContainer"]{background:#1D4ED8 !important;}
[data-testid="stAlert"] *{color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; fill:#FFFFFF !important;
  font-weight:600;}
[data-testid="stAlert"] a{text-decoration:underline;}
[data-testid="stAlert"] code{background:rgba(255,255,255,.2) !important; padding:1px 6px; border-radius:6px;}

/* ---------- AI chat answers: always dark text ---------- */
[data-testid="stChatMessage"], [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"] :is(p, li, span, div, strong, em, b, i, h1, h2, h3, h4, h5, h6, td, th, label){
  color:#111827 !important; -webkit-text-fill-color:#111827 !important;}
[data-testid="stChatMessage"] a{color:#B91C1C !important; -webkit-text-fill-color:#B91C1C !important;}
[data-testid="stChatMessage"] code{background:#F3F4F6 !important; color:#111827 !important; padding:2px 6px; border-radius:6px;}
[data-testid="stChatMessage"] pre{background:#F3F4F6 !important;}
[data-testid="stChatMessage"] pre *{color:#111827 !important;}

/* ---------- hero ---------- */
.hero{background:linear-gradient(120deg,#7F1D1D 0%,#B91C1C 55%,#DC2626 100%); border-radius:22px; padding:34px 38px;
  margin-bottom:22px; box-shadow:0 14px 34px rgba(153,27,27,.28); position:relative; overflow:hidden;}
.hero:after{content:"🩸"; position:absolute; right:30px; top:10px; font-size:140px; opacity:.13;}
.hero, .hero div{color:#FFFFFF !important;}
.hero .hero-title{font-size:2.1rem; font-weight:800; letter-spacing:-.02em; line-height:1.15;}
.hero .hero-sub{font-size:1.05rem; margin-top:10px; max-width:640px; opacity:.95; line-height:1.5;}
.hero .hero-tag{display:inline-block; margin-top:16px; padding:6px 14px; border-radius:999px;
  background:rgba(255,255,255,.18); font-weight:600; font-size:.88rem;}

.page-head{display:flex; align-items:center; gap:16px; margin-bottom:18px;}
.page-head .ph-ic{width:54px; height:54px; border-radius:16px; background:var(--soft); display:flex; align-items:center;
  justify-content:center; font-size:26px; border:1px solid #F8CACA;}
.page-head .ph-t{font-size:1.65rem; font-weight:800; color:#111827 !important; letter-spacing:-.015em; line-height:1.2;}
.page-head .ph-s{font-size:.98rem; color:#4B5563 !important; margin-top:2px;}

/* ---------- cards ---------- */
.mcard{background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px 20px;
  box-shadow:0 6px 18px rgba(17,24,39,.05); display:flex; align-items:center; gap:14px;}
.mcard .ic{width:50px; height:50px; border-radius:14px; background:var(--soft); display:flex; align-items:center;
  justify-content:center; font-size:24px;}
.mcard .val{font-size:1.9rem; font-weight:800; color:#111827 !important; line-height:1;}
.mcard .lbl{font-size:.88rem; color:#4B5563 !important; margin-top:4px;}

.step{background:var(--card); border:1px solid var(--line); border-left:5px solid var(--red); border-radius:14px;
  padding:14px 16px; margin-bottom:12px;}
.step .st-t{font-weight:700; color:#111827 !important;}
.step .st-d{font-size:.92rem; color:#4B5563 !important; margin-top:3px;}

.note{background:#FFF7ED; border:1px solid #FED7AA; color:#7C2D12 !important; border-radius:12px; padding:12px 16px;
  font-size:.9rem; margin:10px 0 16px;}
.note b{color:#7C2D12 !important;}

.grid{display:grid; grid-template-columns:repeat(auto-fill,minmax(310px,1fr)); gap:14px; margin-top:8px;}
.dcard{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px; display:flex; gap:14px;
  align-items:flex-start; box-shadow:0 6px 16px rgba(17,24,39,.05);}
.dcard .bgbadge{min-width:56px; height:56px; border-radius:14px; background:linear-gradient(135deg,#D32F2F,#8E1B1B);
  color:#FFFFFF !important; font-weight:800; font-size:1.2rem; display:flex; align-items:center; justify-content:center;}
.dcard .nm{font-weight:700; font-size:1.05rem; color:#111827 !important;}
.dcard .meta{font-size:.88rem; color:#4B5563 !important; margin-top:3px; line-height:1.5;}
.dcard .contact{margin-top:8px; font-size:.92rem; color:#1F2937 !important; font-weight:600;}
.dcard a{color:#B91C1C !important; text-decoration:none; font-weight:700; margin-right:12px;}

.badge{display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:700; margin:6px 6px 0 0;}
.b-ok{background:#DCFCE7; color:#166534 !important;}
.b-warn{background:#FEF3C7; color:#92400E !important;}
.b-crit{background:#FEE2E2; color:#991B1B !important;}
.b-info{background:#DBEAFE; color:#1E40AF !important;}
.b-gray{background:#E5E7EB; color:#374151 !important;}

.rid-card{background:linear-gradient(135deg,#FFFFFF,#FFF5F5); border:2px dashed #E57373; border-radius:18px;
  padding:20px 24px; margin:14px 0;}
.rid-card .r1{font-size:.95rem; color:#4B5563 !important;}
.rid-card .r2{font-size:2rem; font-weight:800; color:#B91C1C !important; letter-spacing:.06em;}
.rid-card .r3{font-size:.9rem; color:#4B5563 !important;}

.reqbox{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px 18px; margin-bottom:12px;}
.reqbox .rt{font-weight:700; color:#111827 !important; font-size:1.02rem;}
.reqbox .rm{font-size:.9rem; color:#4B5563 !important; margin-top:4px; line-height:1.6;}

.timeline{display:flex; gap:0; margin:18px 0 8px;}
.timeline .tstep{flex:1; text-align:center; position:relative;}
.timeline .tstep:not(:last-child):after{content:""; position:absolute; top:17px; left:50%; width:100%; height:3px; background:#E5E7EB; z-index:0;}
.timeline .tstep.done:not(:last-child):after{background:#C62828;}
.timeline .dot{width:36px; height:36px; border-radius:50%; background:#E5E7EB; color:#6B7280 !important; font-weight:800;
  display:flex; align-items:center; justify-content:center; margin:0 auto; position:relative; z-index:1;}
.timeline .tstep.done .dot{background:#C62828; color:#FFFFFF !important;}
.timeline .tl{font-size:.85rem; margin-top:8px; color:#4B5563 !important; font-weight:600;}
.timeline .tstep.done .tl{color:#111827 !important;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(185deg,#6B1414 0%,#9B1C1C 48%,#7F1D1D 100%);}
[data-testid="stSidebar"] > div{padding-top:.5rem;}
[data-testid="stSidebar"] :is(p,span,div,label,h1,h2,h3){color:#FFFFFF;}
.brand{display:flex; align-items:center; gap:12px; padding:14px 6px 6px;}
.brand .logo{width:46px; height:46px; border-radius:14px; background:#FFFFFF; display:flex; align-items:center;
  justify-content:center; font-size:24px; box-shadow:0 6px 14px rgba(0,0,0,.25);}
.brand .bt{font-size:1.25rem; font-weight:800; color:#FFFFFF !important; line-height:1.1;}
.brand .bs{font-size:.78rem; color:#FECACA !important;}
.side-label{font-size:.78rem; font-weight:700; color:#FECACA !important; margin:20px 4px 8px; letter-spacing:.02em;}
.side-foot{font-size:.8rem; color:#FECACA !important; margin-top:26px; padding:12px 14px; border-radius:12px;
  background:rgba(0,0,0,.18); line-height:1.5;}

[data-testid="stSidebar"] .stButton, [data-testid="stSidebar"] .stButton > button{width:100%;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]{
  background:rgba(255,255,255,.10) !important; border:1px solid rgba(255,255,255,.28) !important; border-radius:12px;
  justify-content:flex-start; padding:.6rem 1rem; min-height:46px;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p{color:#FFFFFF !important; font-weight:600; font-size:.98rem;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover{background:rgba(255,255,255,.22) !important;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]{
  background:#FFFFFF !important; border:1px solid #FFFFFF !important; border-radius:12px; justify-content:flex-start;
  padding:.6rem 1rem; min-height:46px; box-shadow:0 6px 16px rgba(0,0,0,.22) !important;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p{color:#991B1B !important; font-weight:800; font-size:.98rem;}

/* two quick-action buttons */
[data-testid="stSidebar"] .st-key-cta_request button{
  background:#FFFFFF !important; border:none !important; min-height:54px; justify-content:center;
  box-shadow:0 8px 20px rgba(0,0,0,.28) !important;}
[data-testid="stSidebar"] .st-key-cta_request button p{color:#B91C1C !important; font-weight:800; font-size:1.05rem;}
[data-testid="stSidebar"] .st-key-cta_donate button{
  background:linear-gradient(135deg,#FBBF24,#F59E0B) !important; border:none !important; min-height:54px; justify-content:center;
  box-shadow:0 8px 20px rgba(0,0,0,.28) !important;}
[data-testid="stSidebar"] .st-key-cta_donate button p{color:#451A03 !important; font-weight:800; font-size:1.05rem;}
[data-testid="stSidebar"] .st-key-cta_request, [data-testid="stSidebar"] .st-key-cta_donate{margin-bottom:10px;}
"""


def inject_css():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def page_header(icon, title, subtitle):
    st.markdown(
        f'<div class="page-head"><div class="ph-ic">{icon}</div><div><div class="ph-t">{e(title)}</div>'
        f'<div class="ph-s">{e(subtitle)}</div></div></div>',
        unsafe_allow_html=True,
    )


def note_box(text=MEDICAL_NOTE):
    st.markdown(f'<div class="note"><b>Important:</b> {e(text)}</div>', unsafe_allow_html=True)


def urgency_badge(u):
    cls = {"Critical": "b-crit", "Urgent": "b-warn"}.get(u, "b-info")
    return f'<span class="badge {cls}">{e(u)}</span>'


def status_badge(s):
    cls = {"Completed": "b-ok", "Accepted": "b-ok", "Cancelled": "b-gray", "Donor Contacted": "b-info"}.get(s, "b-warn")
    return f'<span class="badge {cls}">{e(s)}</span>'


def status_timeline(status):
    if status == "Cancelled":
        return '<span class="badge b-gray">This request was cancelled</span>'
    steps = ["Pending", "Donor Contacted", "Accepted", "Completed"]
    idx = steps.index(status) if status in steps else 0
    parts = []
    for i, s in enumerate(steps):
        done = "done" if i <= idx else ""
        mark = "✓" if i <= idx else str(i + 1)
        parts.append(f'<div class="tstep {done}"><div class="dot">{mark}</div><div class="tl">{e(s)}</div></div>')
    return '<div class="timeline">' + "".join(parts) + "</div>"


def donor_cards_html(donors, reveal, requested_bg=None):
    cards = []
    for d in donors:
        badges = '<span class="badge b-ok">Available</span>'
        if d.get("same_area"):
            badges += '<span class="badge b-info">Same area</span>'
        if requested_bg and d["blood_group"] != requested_bg:
            badges += '<span class="badge b-warn">Compatible group – verify at blood bank</span>'
        if reveal and d["consent_contact"]:
            wa = "https://wa.me/92" + d["phone"][1:]
            contact = (f'<a href="tel:{e(d["phone"])}">📞 {e(d["phone"])}</a>'
                       f'<a href="{wa}" target="_blank">💬 WhatsApp</a>')
        elif reveal and not d["consent_contact"]:
            contact = "🔒 Donor has not shared contact details"
        else:
            contact = f'🔒 {e(mask_phone(d["phone"]))} (enter a Request ID to view)'
        last = d["last_donation"] or "Not provided"
        loc = e(d["city"]) + (f', {e(d["area"])}' if d["area"] else "")
        cards.append(
            f'<div class="dcard"><div class="bgbadge">{e(d["blood_group"])}</div><div>'
            f'<div class="nm">{e(d["full_name"])}</div>'
            f'<div class="meta">📍 {loc}<br>🗓️ Last donation: {e(last)}</div>'
            f'<div>{badges}</div><div class="contact">{contact}</div></div></div>'
        )
    return '<div class="grid">' + "".join(cards) + "</div>"


def request_box_html(r, show_contact=False):
    loc = e(r["city"]) + (f', {e(r["area"])}' if r["area"] else "")
    extra = f"<br>📞 {e(r['contact'])}" if show_contact else ""
    notes = f"<br>📝 {e(r['notes'])}" if r.get("notes") else ""
    flag_badge = '<span class="badge b-crit">⚠ Needs review</span>' if r.get("flagged") else ""
    return (
        f'<div class="reqbox"><div class="rt">{e(r["blood_group"])} needed · {e(r["request_id"])}</div>'
        f'<div>{urgency_badge(r["urgency"])}{status_badge(r["status"])}{flag_badge}</div>'
        f'<div class="rm">🏥 {e(r["hospital"])} — {loc}<br>🩸 Units required: {r["units"]}'
        f'<br>👤 {e(r["patient_name"])}{extra}{notes}<br>🕒 {e(r["created_at"] or "")}</div></div>'
    )


def resolve_city(selected, other):
    if selected == "Other":
        return (other or "").strip().title()
    return selected or ""


def go(page):
    if "verify" in st.query_params:
        st.query_params.clear()
    st.session_state.page = page


# ----------------------------------------------------------------------------
# PAGES
# ----------------------------------------------------------------------------
def page_home():
    s = get_stats()
    st.markdown(
        '<div class="hero"><div class="hero-title">BloodConnect AI – Pakistan</div>'
        '<div class="hero-sub">Find blood donors faster. Register as a donor, post a blood request, '
        'or simply tell our AI assistant what you need.</div>'
        '<div class="hero-tag">Connecting Donors, Supporting Patients, Saving Lives.</div></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    for col, (icon, label, val) in zip(cols, [
        ("🩸", "Registered Donors", s["total"]),
        ("✅", "Available Donors", s["available"]),
        ("🚨", "Active Requests", s["active"]),
        ("🏁", "Completed Requests", s["completed"]),
    ]):
        col.markdown(
            f'<div class="mcard"><div class="ic">{icon}</div><div><div class="val">{val}</div>'
            f'<div class="lbl">{label}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Donors by blood group")
        chart_df = pd.DataFrame({"Donors": list(s["groups"].values())}, index=list(s["groups"].keys()))
        st.bar_chart(chart_df, color="#C62828", height=280)
    with right:
        st.markdown("### How it works")
        for t, d in [
            ("Request or register", "Patients post a request. Donors create a profile and set availability."),
            ("Match", "Search by blood group and city, or ask the AI assistant in plain language."),
            ("Connect and track", "Contact consenting donors and follow your request status."),
        ]:
            st.markdown(f'<div class="step"><div class="st-t">{t}</div><div class="st-d">{d}</div></div>',
                        unsafe_allow_html=True)
    st.markdown("### Recent blood requests")
    recent = rows("SELECT request_id,blood_group,hospital,city,urgency,status,created_at FROM requests "
                  "ORDER BY created_at DESC LIMIT 8")
    if recent:
        df = pd.DataFrame(recent).rename(columns={
            "request_id": "Request ID", "blood_group": "Blood Group", "hospital": "Hospital", "city": "City",
            "urgency": "Urgency", "status": "Status", "created_at": "Created"})
        st.dataframe(df, hide_index=True)
    else:
        st.info("No requests yet. Use **Request Blood** in the sidebar to post the first one.")
    note_box()


def page_request():
    page_header("🩸", "Request Blood", "Fill in the details and receive a Request ID to track your request.")
    with st.form("request_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Patient or representative name *", placeholder="Full name")
        bg = c2.selectbox("Required blood group *", BLOOD_GROUPS, index=None, placeholder="Select blood group")
        hospital = st.text_input("Hospital name *", placeholder="e.g. Allied Hospital")
        c3, c4, c5 = st.columns(3)
        city_sel = c3.selectbox("City *", CITIES, index=0)
        city_other = c4.text_input("If city is 'Other'", placeholder="City name")
        area = c5.text_input("Area / locality", placeholder="e.g. Madina Town")
        c6, c7, c8 = st.columns(3)
        units = c6.number_input("Units required *", min_value=1, max_value=20, value=1, step=1)
        urgency = c7.selectbox("Urgency *", URGENCY, index=1)
        contact = c8.text_input("Contact number *", placeholder="03XXXXXXXXX")
        notes = st.text_area("Additional notes (optional)", placeholder="Ward, bed number, preferred timing...", height=90)
        ok = st.checkbox("I confirm that the information provided is correct.")
        submit = st.form_submit_button("Submit blood request", type="primary")

    if submit:
        errors = []
        phone = normalize_phone(contact)
        city = resolve_city(city_sel, city_other)
        if not valid_person_name(name):
            errors.append("Enter the real patient or representative name (letters only).")
        if not bg:
            errors.append("Select the required blood group.")
        if len((hospital or "").strip()) < 3:
            errors.append("Enter the hospital name.")
        if not city:
            errors.append("Enter the city name.")
        if not phone:
            errors.append("Enter a valid Pakistani mobile number, e.g. 03XXXXXXXXX.")
        elif looks_fake_phone(phone):
            errors.append("This contact number looks invalid. Please enter a real number.")
        if not ok:
            errors.append("Please confirm that the information is correct.")
        if errors:
            for msg in errors:
                st.error(msg)
        else:
            rid = create_request(name.strip(), bg, hospital.strip(), city, area.strip(), int(units),
                                 urgency, phone, notes.strip())
            st.session_state.last_request = rid

    rid = st.session_state.get("last_request")
    req = get_request(rid) if rid else None
    if req:
        st.markdown(
            f'<div class="rid-card"><div class="r1">Your request has been submitted</div>'
            f'<div class="r2">{e(req["request_id"])}</div>'
            f'<div class="r3">Save this Request ID. Use it on the <b>Track Request</b> page and to view donor contacts.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Matching donors")
        inc = st.checkbox("Also show compatible blood groups (verify with blood bank)", key="req_inc")
        donors = search_donors_db(req["blood_group"], req["city"], req["area"] or "", inc)
        if donors:
            st.markdown(donor_cards_html(donors, True, req["blood_group"]), unsafe_allow_html=True)
        else:
            st.info("No available donors found yet in this city. Please also contact nearby hospitals and blood banks.")
        note_box()


def page_donate():
    page_header("🤝", "Become a Donor", "Register once, update your availability anytime, and help patients in need.")
    with st.form("donor_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Full name *", placeholder="Your full name")
        bg = c2.selectbox("Blood group *", BLOOD_GROUPS, index=None, placeholder="Select blood group")
        c3, c4, c5 = st.columns(3)
        city_sel = c3.selectbox("City *", CITIES, index=0)
        city_other = c4.text_input("If city is 'Other'", placeholder="City name")
        area = c5.text_input("Area / locality", placeholder="e.g. Peoples Colony")
        c6, c7 = st.columns(2)
        phone = c6.text_input("Mobile number *", placeholder="03XXXXXXXXX")
        last = c7.date_input("Last donation date", value=None, min_value=date(2000, 1, 1), max_value=today_date())
        never = st.checkbox("I have never donated blood before")
        c8, c9 = st.columns(2)
        pin = c8.text_input("Create a 4–6 digit PIN *", type="password", help="Used to log in to the Donor Portal.")
        pin2 = c9.text_input("Confirm PIN *", type="password")
        available = st.toggle("I am currently available to donate", value=True)
        consent_data = st.checkbox("I consent to BloodConnect AI using my information to match me with patients. *")
        consent_contact = st.checkbox("I allow my phone number to be shown to patients with a valid blood request.")
        submit = st.form_submit_button("Register as donor", type="primary")

    if submit:
        errors = []
        norm = normalize_phone(phone)
        city = resolve_city(city_sel, city_other)
        if not valid_person_name(name):
            errors.append("Enter your real full name (letters only).")
        if not bg:
            errors.append("Select your blood group.")
        if not city:
            errors.append("Enter your city.")
        if not norm:
            errors.append("Enter a valid Pakistani mobile number, e.g. 03XXXXXXXXX.")
        elif looks_fake_phone(norm):
            errors.append("This mobile number looks invalid. Please enter your real number.")
        if not re.fullmatch(r"\d{4,6}", pin or ""):
            errors.append("PIN must be 4 to 6 digits.")
        elif pin != pin2:
            errors.append("PINs do not match.")
        if not consent_data:
            errors.append("Your consent is required to register.")
        if errors:
            for msg in errors:
                st.error(msg)
        else:
            ld = None if (never or not last) else last.isoformat()
            donor_id, err = register_donor(name.strip(), bg, city, area.strip(), norm, ld,
                                           available, consent_contact, pin)
            if err:
                st.error(err)
            else:
                st.success("Registration complete. Thank you for volunteering! "
                           "Use the **Donor Portal** (phone + PIN) to update your profile or respond to requests.")
                st.balloons()
    note_box()


def page_find():
    page_header("🔍", "Find Donors", "Choose a blood group and see matching available donors right away.")
    known = {r["city"] for r in rows("SELECT DISTINCT city FROM donors")}
    city_list = ["All cities"] + sorted(known | {c for c in CITIES if c != "Other"})
    c1, c2, c3 = st.columns(3)
    bg = c1.selectbox("Blood group *", BLOOD_GROUPS, index=None, placeholder="Select blood group", key="find_bg")
    city_sel = c2.selectbox("City", city_list, key="find_city")
    area = c3.text_input("Area (optional)", placeholder="Show donors from this area first", key="find_area")
    c4, c5 = st.columns([2, 2])
    rid_in = c4.text_input("Request ID (to view contact numbers)", placeholder="BC-XXXXXX", key="find_rid",
                           help="Contact numbers are shown only with a valid, open Request ID.")
    c5.write("")
    inc = c5.checkbox("Include compatible blood groups (verify at a blood bank)", key="find_inc")

    if not bg:
        s = get_stats()
        chips = "".join(
            f'<span class="badge b-info">{g}: {n}</span>' for g, n in s["groups"].items())
        st.info("Select a blood group above and the matching donors will appear here.")
        st.markdown(f'<div><b>Registered donors by blood group</b><br>{chips}</div>', unsafe_allow_html=True)
        note_box()
        return

    city = "" if city_sel == "All cities" else city_sel
    req = get_request(rid_in) if rid_in.strip() else None
    reveal = bool(req and req["status"] in ACTIVE_STATUSES)
    if rid_in.strip() and not req:
        st.warning("Request ID not found. Contact numbers will stay hidden.")
    elif req and not reveal:
        st.warning("This request is closed. Contact numbers will stay hidden.")

    donors = search_donors_db(bg, city, area, inc, limit=60)
    exact = [d for d in donors if d["blood_group"] == bg]
    where = f" in {city}" if city else " across Pakistan"
    cols = st.columns(3)
    for col, (icon, label, val) in zip(cols, [
        ("🩸", f"{bg} donors found", len(exact)),
        ("📍", "Cities covered", len({d["city"] for d in donors})),
        ("🔁", "Compatible group donors", len(donors) - len(exact)),
    ]):
        col.markdown(f'<div class="mcard"><div class="ic">{icon}</div><div><div class="val">{val}</div>'
                     f'<div class="lbl">{label}</div></div></div>', unsafe_allow_html=True)
    st.write("")
    if donors:
        st.markdown(f"### Available donors{where}")
        st.markdown(donor_cards_html(donors, reveal, bg), unsafe_allow_html=True)
        if not reveal:
            st.markdown('<div class="note"><b>Contact numbers:</b> enter your <b>Request ID</b> above to view the '
                        'phone numbers of donors who agreed to share them. No Request ID yet? Use '
                        '<b>Request Blood</b> in the sidebar.</div>', unsafe_allow_html=True)
    else:
        st.info(f"No available {bg} donors{where} right now. Try **All cities**, tick compatible groups, "
                "or contact hospitals and blood banks directly.")
    note_box()


# ---------------------------- AI ASSISTANT -----------------------------------
SYSTEM_PROMPT = """You are BloodConnect AI, the assistant of "BloodConnect AI – Pakistan", a blood donor matching platform.

Rules:
- Reply in the same language and script the user writes in (English, Urdu, or Roman Urdu). Roman Urdu hints: khoon = blood, chahiye = needed, donor/donors = blood donors, shehar = city.
- Blood groups can be written as "B positive", "B pos", "b+", "bee positive", "O negative" etc. Convert them to A+, A-, B+, B-, AB+, AB-, O+, O-.
- If the user gives a blood group AND a city in one message, call search_donors immediately. Do not ask extra questions first.
- If a search returns zero donors, say so clearly and suggest: trying compatible groups (include_compatible, to be verified by a blood bank), a nearby city, creating a blood request, and contacting hospitals/blood banks. Do not repeat the same search.
- Use the tools for every donor lookup, request creation and request tracking. Never invent donors, request IDs or statuses.
- To search donors you need blood group and city. If either is missing, ask for it briefly.
- To create a request you need: patient name, blood group, hospital, city, units, urgency (Normal/Urgent/Critical) and a contact number. Ask for missing items; never guess them.
- create_blood_request only PREPARES a request. The user must press the Confirm button shown in the app. Tell the user to press it. Never say the request is submitted until the user confirms.
- Search results are shown to the user as a table automatically. Summarise briefly; do not repeat every row.
- You never see phone numbers. Contact details appear on the Find Donors page after entering a valid Request ID, only for donors who consented.
- You are not a doctor: no diagnoses, no eligibility decisions. Compatibility and eligibility must be verified by a doctor or blood bank. Registered donors do not guarantee availability.
- In emergencies, remind the user to also contact the hospital and local blood banks directly.
- For general blood donation questions, give short, reliable, general information and suggest consulting a medical professional.
- Be concise and friendly. Today's date is {today}."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_donors",
        "description": "Search available, consenting donors by blood group and city (optionally area).",
        "parameters": {"type": "object", "properties": {
            "blood_group": {"type": "string", "enum": BLOOD_GROUPS, "description": "Required blood group, e.g. B+"},
            "city": {"type": "string", "description": "City, e.g. Faisalabad"},
            "area": {"type": "string", "description": "Optional area/locality"},
            "include_compatible": {"type": "boolean", "description": "Also include medically compatible groups"},
        }, "required": ["blood_group", "city"]}}},
    {"type": "function", "function": {
        "name": "find_donors_by_city",
        "description": "List available donors in a city, optionally filtered by blood group. Use when blood group is not specified.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "blood_group": {"type": "string", "enum": BLOOD_GROUPS},
        }, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "create_blood_request",
        "description": "Prepare a new blood request. The user must confirm in the UI before it is saved.",
        "parameters": {"type": "object", "properties": {
            "patient_name": {"type": "string"},
            "blood_group": {"type": "string", "enum": BLOOD_GROUPS},
            "hospital": {"type": "string"},
            "city": {"type": "string"},
            "area": {"type": "string"},
            "units": {"type": "integer", "minimum": 1, "maximum": 20},
            "urgency": {"type": "string", "enum": URGENCY},
            "contact": {"type": "string", "description": "Pakistani mobile number"},
            "notes": {"type": "string"},
        }, "required": ["patient_name", "blood_group", "hospital", "city", "units", "urgency", "contact"]}}},
    {"type": "function", "function": {
        "name": "track_request",
        "description": "Get the status of a blood request by Request ID (format BC-XXXXXX).",
        "parameters": {"type": "object", "properties": {"request_id": {"type": "string"}},
                       "required": ["request_id"]}}},
]


def donor_public_view(d):
    return {
        "name": d["full_name"], "blood_group": d["blood_group"], "city": d["city"],
        "area": d["area"] or "", "last_donation": d["last_donation"] or "not provided",
        "same_area": d.get("same_area", False),
    }


def donor_table_rows(donors):
    return [{"Name": d["full_name"], "Blood Group": d["blood_group"], "City": d["city"], "Area": d["area"] or "-",
             "Last Donation": d["last_donation"] or "-", "Contact": "Hidden (use Request ID)"} for d in donors]


def execute_tool(name, raw_args, ctx):
    name = (name or "").split(".")[-1].strip()
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
    except json.JSONDecodeError:
        return {"error": "Tool arguments were not valid JSON."}
    try:
        if name == "search_donors":
            bg = normalize_bg(args.get("blood_group"))
            city = (args.get("city") or "").strip()
            if not bg or not city:
                return {"error": "A valid blood group and city are required."}
            donors = search_donors_db(bg, city, args.get("area") or "", bool(args.get("include_compatible")))
            if donors:
                ctx["tables"].append(donor_table_rows(donors))
            return {"count": len(donors), "blood_group": bg, "city": city,
                    "donors": [donor_public_view(d) for d in donors[:10]],
                    "note": "Compatibility and eligibility must be verified by a blood bank/doctor."}

        if name == "find_donors_by_city":
            city = (args.get("city") or "").strip()
            if not city:
                return {"error": "City is required."}
            bg = normalize_bg(args.get("blood_group"))
            if bg:
                donors = search_donors_db(bg, city)
            else:
                donors = rows("SELECT * FROM donors WHERE available=1 AND consent_data=1 AND LOWER(city)=LOWER(?) "
                              "ORDER BY blood_group, full_name LIMIT 30", (city,))
            if donors:
                ctx["tables"].append(donor_table_rows(donors))
            counts = {}
            for d in donors:
                counts[d["blood_group"]] = counts.get(d["blood_group"], 0) + 1
            return {"city": city, "count": len(donors), "by_blood_group": counts,
                    "donors": [donor_public_view(d) for d in donors[:10]]}

        if name == "create_blood_request":
            bg = normalize_bg(args.get("blood_group"))
            phone = normalize_phone(args.get("contact", ""))
            urgency = (args.get("urgency") or "Normal").strip().capitalize()
            try:
                units = int(args.get("units", 1))
            except (TypeError, ValueError):
                units = 0
            problems = []
            if not valid_person_name(args.get("patient_name")):
                problems.append("patient_name (real name, letters only)")
            if not bg:
                problems.append("blood_group")
            if len((args.get("hospital") or "").strip()) < 3:
                problems.append("hospital")
            if not (args.get("city") or "").strip():
                problems.append("city")
            if not phone or looks_fake_phone(phone):
                problems.append("contact (must be a real Pakistani mobile number like 03XXXXXXXXX)")
            if urgency not in URGENCY:
                problems.append("urgency (Normal/Urgent/Critical)")
            if not 1 <= units <= 20:
                problems.append("units (1-20)")
            if problems:
                return {"status": "missing_or_invalid", "fields": problems}
            st.session_state.pending_request = {
                "patient_name": args["patient_name"].strip(), "blood_group": bg,
                "hospital": args["hospital"].strip(), "city": args["city"].strip().title(),
                "area": (args.get("area") or "").strip(), "units": units, "urgency": urgency,
                "contact": phone, "notes": (args.get("notes") or "").strip(),
            }
            return {"status": "awaiting_user_confirmation",
                    "message": "Request prepared. Ask the user to press the Confirm button in the app. Not submitted yet."}

        if name == "track_request":
            req = get_request(args.get("request_id", ""))
            if not req:
                return {"found": False, "message": "No request found with this ID."}
            accepted = one("SELECT COUNT(*) AS n FROM responses WHERE request_id=? AND response='Accepted'",
                           (req["request_id"],))["n"]
            return {"found": True, "request_id": req["request_id"], "status": req["status"],
                    "blood_group": req["blood_group"], "hospital": req["hospital"], "city": req["city"],
                    "units": req["units"], "urgency": req["urgency"], "donors_accepted": accepted,
                    "created_at": req["created_at"]}
        return {"error": f"Unknown tool {name}"}
    except Exception as exc:  # keep the agent alive on tool errors
        return {"error": f"Tool failed: {exc}"}


def run_agent(history, user_text):
    api_key = get_secret("GROQ_API_KEY")
    if Groq is None:
        return "The `groq` package is not installed. Add it to requirements.txt.", []
    if not api_key:
        return ("The AI assistant is not configured yet. Add `GROQ_API_KEY` to Streamlit Secrets "
                "(or the environment) and reload."), []

    client = Groq(api_key=api_key)
    model = get_secret("GROQ_MODEL", DEFAULT_MODEL)
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(today=today_date().isoformat())}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-12:]]
    messages.append({"role": "user", "content": user_text})
    ctx = {"tables": []}

    for _ in range(5):
        resp = None
        for attempt in range(3):
            kwargs = dict(model=model, messages=messages, tools=TOOLS, tool_choice="auto",
                          temperature=0.2, max_tokens=2000)
            if "gpt-oss" in model:
                kwargs["extra_body"] = {"reasoning_effort": "low"}
            try:
                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                if type(exc).__name__ == "NotFoundError" and model != DEFAULT_MODEL:
                    model = DEFAULT_MODEL  # configured model no longer exists: fall back
                    continue
                if attempt == 2:
                    detail = str(exc).replace("\n", " ")[:220]
                    return (f"Sorry, the AI service had a problem ({type(exc).__name__}): {detail}", ctx["tables"])
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return (msg.content or "I could not generate a reply. Please rephrase.").strip(), ctx["tables"]
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:
            result = execute_tool(tc.function.name, tc.function.arguments, ctx)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name,
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
    return "I could not finish that request. Please try again with more details.", ctx["tables"]


def render_pending_request():
    p = st.session_state.get("pending_request")
    if not p:
        return
    loc = e(p["city"]) + (f', {e(p["area"])}' if p["area"] else "")
    st.markdown(
        f'<div class="reqbox"><div class="rt">Please confirm this blood request</div>'
        f'<div class="rm">👤 {e(p["patient_name"])}<br>🩸 {e(p["blood_group"])} · {p["units"]} unit(s) · {e(p["urgency"])}'
        f'<br>🏥 {e(p["hospital"])} — {loc}<br>📞 {e(p["contact"])}'
        f'{"<br>📝 " + e(p["notes"]) if p["notes"] else ""}</div></div>',
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1.3, 1, 3])
    if c1.button("✅ Confirm and submit", key="pend_ok", type="primary"):
        rid = create_request(p["patient_name"], p["blood_group"], p["hospital"], p["city"], p["area"],
                             p["units"], p["urgency"], p["contact"], p["notes"])
        st.session_state.pending_request = None
        st.session_state.chat.append({"role": "assistant", "tables": [],
                                      "content": f"✅ Your blood request has been submitted. **Request ID: {rid}**. "
                                                 "Use it on the Track Request page, and in Find Donors to view contacts."})
        st.rerun()
    if c2.button("✖ Cancel", key="pend_cancel"):
        st.session_state.pending_request = None
        st.session_state.chat.append({"role": "assistant", "tables": [],
                                      "content": "The request was cancelled. Nothing was saved."})
        st.rerun()


def queue_prompt(text):
    st.session_state.queued_prompt = text


def page_ai():
    page_header("🤖", "AI Blood Donation Assistant",
                "Ask in English, Urdu or Roman Urdu. Example: “I need B positive blood in Faisalabad.”")
    if "chat" not in st.session_state:
        st.session_state.chat = [{
            "role": "assistant", "tables": [],
            "content": "Assalam o Alaikum! 👋 I can search donors, prepare a blood request, or track a Request ID. "
                       "What do you need today?"}]
    if not get_secret("GROQ_API_KEY"):
        st.warning("AI is not configured: add `GROQ_API_KEY` in Streamlit Secrets to enable the assistant.")

    q1, q2, q3, q4 = st.columns(4)
    q1.button("B+ in Faisalabad", on_click=queue_prompt, args=("I need B positive blood in Faisalabad.",), key="q1")
    q2.button("O- donors in Lahore", on_click=queue_prompt, args=("Find O negative donors in Lahore.",), key="q2")
    q3.button("Create a request", on_click=queue_prompt, args=("I want to create a blood request.",), key="q3")
    q4.button("Clear chat", on_click=lambda: st.session_state.pop("chat", None), key="q4")

    for m in st.session_state.get("chat", []):
        with st.chat_message(m["role"], avatar="🩸" if m["role"] == "assistant" else "🧑"):
            st.markdown(m["content"])
            for tbl in m.get("tables", []):
                st.dataframe(pd.DataFrame(tbl), hide_index=True)

    render_pending_request()

    prompt = st.chat_input("Type your message...")
    if st.session_state.get("queued_prompt"):
        prompt = st.session_state.pop("queued_prompt")
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt, "tables": []})
        with st.spinner("BloodConnect AI is working..."):
            reply, tables = run_agent(st.session_state.chat[:-1], prompt)
        st.session_state.chat.append({"role": "assistant", "content": reply, "tables": tables})
        st.rerun()
    note_box()


# ---------------------------- TRACK -------------------------------------------
def page_track():
    page_header("📍", "Track Request", "Enter your Request ID to see the current status.")
    with st.form("track_form"):
        rid_in = st.text_input("Request ID", value=st.session_state.get("track_id", ""), placeholder="e.g. BC-3F9A2C")
        go_btn = st.form_submit_button("Track request", type="primary")
    if go_btn:
        st.session_state.track_id = rid_in.strip().upper()
    rid = st.session_state.get("track_id")
    if not rid:
        st.info("Enter the Request ID you received after submitting your request.")
        return
    req = get_request(rid)
    if not req:
        st.error("No request found with this ID. Please check it and try again.")
        return
    accepted = one("SELECT COUNT(*) AS n FROM responses WHERE request_id=? AND response='Accepted'", (req["request_id"],))["n"]
    st.markdown(request_box_html(req, show_contact=True), unsafe_allow_html=True)
    st.markdown(status_timeline(req["status"]), unsafe_allow_html=True)
    if accepted:
        st.success(f"{accepted} donor(s) have accepted this request. Open Find Donors with your Request ID to view contacts.")
    if req["status"] in ACTIVE_STATUSES:
        st.markdown("### Update status")
        with st.form("status_form"):
            new = st.selectbox("New status", ["Donor Contacted", "Completed", "Cancelled"])
            upd = st.form_submit_button("Update status", type="primary")
        if upd:
            set_request_status(req["request_id"], new)
            st.rerun()
    note_box()


# ---------------------------- DONOR PORTAL ------------------------------------
def page_portal():
    page_header("👤", "Donor Portal", "Manage your profile and respond to blood requests.")
    donor_id = st.session_state.get("donor_id")
    if not donor_id:
        with st.form("portal_login"):
            phone = st.text_input("Registered mobile number", placeholder="03XXXXXXXXX")
            pin = st.text_input("PIN", type="password")
            ok = st.form_submit_button("Log in", type="primary")
        if ok:
            if st.session_state.get("login_fail", 0) >= 5:
                st.error("Too many failed attempts. Please reload the page and try again later.")
            else:
                d = login_donor(normalize_phone(phone) or "", pin)
                if d:
                    st.session_state.donor_id = d["id"]
                    st.session_state.login_fail = 0
                    st.rerun()
                else:
                    st.session_state.login_fail = st.session_state.get("login_fail", 0) + 1
                    st.error("Incorrect mobile number or PIN.")
        st.caption("Not registered yet? Use **Become a Donor** in the sidebar.")
        return

    donor = get_donor(donor_id)
    if not donor:
        st.session_state.pop("donor_id", None)
        st.rerun()
    top1, top2 = st.columns([4, 1])
    top1.markdown(
        f'<div class="reqbox"><div class="rt">Welcome, {e(donor["full_name"])}</div>'
        f'<div class="rm">🩸 {e(donor["blood_group"])} · 📍 {e(donor["city"])}'
        f'{", " + e(donor["area"]) if donor["area"] else ""} · '
        f'{"Available" if donor["available"] else "Not available"}</div></div>',
        unsafe_allow_html=True,
    )
    if top2.button("Log out", key="logout"):
        st.session_state.pop("donor_id", None)
        st.rerun()

    tab1, tab2 = st.tabs(["Requests for me", "My profile"])
    with tab1:
        recipients = [r for r, can in RECIPIENT_CAN_RECEIVE_FROM.items() if donor["blood_group"] in can]
        ph = ",".join("?" * len(recipients))
        open_reqs = rows(
            f"SELECT * FROM requests WHERE status IN ('Pending','Donor Contacted') AND blood_group IN ({ph}) "
            f"AND LOWER(city)=LOWER(?) ORDER BY created_at DESC",
            (*recipients, donor["city"]),
        )
        done = {r["request_id"]: r["response"] for r in
                rows("SELECT request_id, response FROM responses WHERE donor_id=?", (donor["id"],))}
        todo = [r for r in open_reqs if r["request_id"] not in done]
        if not donor["available"]:
            st.info("You are marked as not available. Turn availability on in **My profile** to be listed in searches.")
        if not todo:
            st.info("No new requests match your blood group and city right now.")
        for r in todo:
            st.markdown(request_box_html(r, show_contact=False), unsafe_allow_html=True)
            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("✅ Accept", key=f"acc_{r['request_id']}", type="primary"):
                respond_to_request(r["request_id"], donor["id"], "Accepted")
                st.rerun()
            if c2.button("Decline", key=f"dec_{r['request_id']}"):
                respond_to_request(r["request_id"], donor["id"], "Declined")
                st.rerun()
        accepted_ids = [rid for rid, resp in done.items() if resp == "Accepted"]
        if accepted_ids:
            st.markdown("### Requests you accepted")
            for rid in accepted_ids:
                r = get_request(rid)
                if r:
                    st.markdown(request_box_html(r, show_contact=True), unsafe_allow_html=True)
        note_box("Please coordinate directly with the hospital. Your eligibility to donate must be confirmed by medical staff.")

    with tab2:
        with st.form("profile_form"):
            c1, c2 = st.columns(2)
            area = c1.text_input("Area / locality", value=donor["area"] or "")
            last_val = date.fromisoformat(donor["last_donation"]) if donor["last_donation"] else None
            last = c2.date_input("Last donation date", value=last_val, min_value=date(2000, 1, 1),
                                 max_value=today_date())
            avail = st.toggle("I am currently available to donate", value=bool(donor["available"]))
            cc = st.checkbox("Show my phone number to patients with a valid request",
                             value=bool(donor["consent_contact"]))
            save = st.form_submit_button("Save profile", type="primary")
        if save:
            with db() as c:
                c.execute("UPDATE donors SET area=?, last_donation=?, available=?, consent_contact=? WHERE id=?",
                          (area.strip(), last.isoformat() if last else None, int(avail), int(cc), donor["id"]))
            st.success("Profile updated.")
            st.rerun()
        with st.expander("Delete my donor profile"):
            st.caption("This permanently removes your data from BloodConnect AI.")
            sure = st.checkbox("I understand and want to delete my profile", key="del_sure")
            if st.button("Delete my profile", key="del_btn", disabled=not sure):
                with db() as c:
                    c.execute("DELETE FROM responses WHERE donor_id=?", (donor["id"],))
                    c.execute("DELETE FROM donors WHERE id=?", (donor["id"],))
                st.session_state.pop("donor_id", None)
                st.rerun()


# ---------------------------- ADMIN -------------------------------------------
ADMIN_USER_RE = re.compile(r"^[a-z0-9_]{3,30}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
VERIFY_HOURS = 24
TS_FMT = "%Y-%m-%d %H:%M:%S"


def mask_email(addr):
    try:
        local, dom = addr.split("@", 1)
    except (ValueError, AttributeError):
        return "•••"
    return f"{local[:1]}•••@{dom}"


def get_admin(identifier):
    ident = (identifier or "").strip().lower()
    return one("SELECT * FROM admins WHERE username=? OR email=?", (ident, ident))


def allowed_admin_emails():
    raw = str(get_secret("ADMIN_ALLOWED_EMAILS") or "")
    return {x.strip().lower() for x in raw.split(",") if x.strip()}


def app_base_url():
    url = get_secret("APP_URL")
    if url:
        return str(url).rstrip("/")
    try:
        u = st.context.url
        if u:
            return str(u).split("?")[0].rstrip("/")
    except Exception:
        pass
    return ""


def smtp_ready():
    return all(get_secret(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"))


def send_verification_email(to_email, full_name, token):
    """Returns None on success, or a readable error string."""
    if not smtp_ready():
        return "Email service is not configured. Add SMTP_HOST, SMTP_USER and SMTP_PASSWORD in Streamlit Secrets."
    base = app_base_url()
    if not base:
        return "App link is not set. Add APP_URL (your app's https link) in Streamlit Secrets."
    link = f"{base}/?verify={token}"
    host, user, pw = get_secret("SMTP_HOST"), get_secret("SMTP_USER"), get_secret("SMTP_PASSWORD")
    sender = get_secret("SMTP_FROM", user)
    try:
        port = int(get_secret("SMTP_PORT", 587))
    except (TypeError, ValueError):
        port = 587
    msg = EmailMessage()
    msg["Subject"] = "Verify your BloodConnect AI admin account"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        f"Hello {full_name},\n\nPlease verify your BloodConnect AI admin account by opening this link:\n{link}\n\n"
        f"The link expires in {VERIFY_HOURS} hours. If you did not create this account, ignore this email.\n"
    )
    msg.add_alternative(
        f'<div style="font-family:Segoe UI,Arial,sans-serif;max-width:520px;margin:auto;padding:24px;'
        f'border:1px solid #E5E7EB;border-radius:16px;color:#1F2937">'
        f'<div style="font-size:22px;font-weight:800;color:#B91C1C">🩸 BloodConnect AI</div>'
        f'<p style="font-size:16px">Hello {e(full_name)},</p>'
        f'<p style="font-size:15px">Please confirm your email address to activate your admin account.</p>'
        f'<p style="text-align:center;margin:28px 0"><a href="{link}" style="background:#C62828;color:#FFFFFF;'
        f'padding:14px 28px;border-radius:10px;text-decoration:none;font-weight:700;font-size:16px">'
        f'Verify my email</a></p>'
        f'<p style="font-size:13px;color:#6B7280">This link expires in {VERIFY_HOURS} hours. '
        f'If you did not create this account, you can ignore this email.</p></div>',
        subtype="html",
    )
    try:
        server = smtplib.SMTP_SSL(host, port, timeout=20) if port == 465 else smtplib.SMTP(host, port, timeout=20)
        with server:
            if port != 465:
                server.starttls()
            server.login(user, pw)
            server.send_message(msg)
        return None
    except Exception as exc:
        return f"Could not send the verification email ({type(exc).__name__}). Check the SMTP settings in Secrets."


def _new_token():
    token = pysecrets.token_urlsafe(32)
    expires = (now_dt() + timedelta(hours=VERIFY_HOURS)).strftime(TS_FMT)
    return token, hashlib.sha256(token.encode()).hexdigest(), expires


def start_admin_verification(email, full_name, username, password):
    """Create a pending admin account and email a verification link. Returns an error string or None."""
    with db() as c:
        taken = c.execute("SELECT 1 FROM admins WHERE verified=1 AND (username=? OR email=?)",
                          (username, email)).fetchone()
        if taken:
            return "This username or email is already registered. Try logging in instead."
        c.execute("DELETE FROM admins WHERE verified=0 AND (username=? OR email=?)", (username, email))
        token, token_hash, expires = _new_token()
        c.execute("INSERT INTO admins(username,full_name,pw_hash,created_at,email,verified,verify_hash,verify_expires) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  (username, full_name, hash_pin(password), now_str(), email, 0, token_hash, expires))
    err = send_verification_email(email, full_name, token)
    if err:
        with db() as c:
            c.execute("DELETE FROM admins WHERE username=? AND verified=0", (username,))
    return err


def resend_verification(username):
    adm = get_admin(username)
    if not adm or adm["verified"] or not adm.get("email"):
        return "No pending account found."
    token, token_hash, expires = _new_token()
    with db() as c:
        c.execute("UPDATE admins SET verify_hash=?, verify_expires=? WHERE id=?", (token_hash, expires, adm["id"]))
    return send_verification_email(adm["email"], adm["full_name"], token)


def verify_admin_token(token):
    """Returns (result, admin) where result is ok | already | expired | invalid."""
    th = hashlib.sha256((token or "").encode()).hexdigest()
    adm = one("SELECT * FROM admins WHERE verify_hash=?", (th,))
    if not adm:
        return "invalid", None
    if adm["verified"]:
        return "already", adm
    if (adm["verify_expires"] or "") < now_dt().strftime(TS_FMT):
        return "expired", adm
    with db() as c:
        c.execute("UPDATE admins SET verified=1 WHERE id=?", (adm["id"],))
    return "ok", adm


def leave_verify_page():
    st.query_params.clear()
    st.session_state.page = "admin"


def page_verify(token):
    page_header("✉️", "Email Verification", "Confirming your BloodConnect AI admin account.")
    result, adm = verify_admin_token(token)
    if result in ("ok", "already"):
        st.markdown(
            f'<div class="rid-card"><div class="r1">Hello {e(adm["full_name"])}</div>'
            f'<div class="r2">Verification completed ✅</div>'
            f'<div class="r3">Your email is verified. Open the Admin Portal and log in with your username and password.</div></div>',
            unsafe_allow_html=True)
        st.button("Go to Admin Portal login", type="primary", on_click=leave_verify_page)
    elif result == "expired":
        st.error("This verification link has expired. Go to the Admin Portal, try to log in, and choose "
                 "**Resend verification email**.")
        st.button("Go to Admin Portal", on_click=leave_verify_page)
    else:
        st.error("This verification link is not valid. Please request a new one from the Admin Portal.")
        st.button("Go to Admin Portal", on_click=leave_verify_page)


@st.fragment(run_every=4)
def verification_status():
    """Waits (auto-refreshing) until the emailed link has been clicked."""
    uname = st.session_state.get("pending_admin")
    adm = get_admin(uname) if uname else None
    if adm and adm["verified"]:
        st.session_state.pending_verified = True
        st.rerun()
    if not adm:
        st.session_state.pop("pending_admin", None)
        st.rerun()
    st.markdown(
        f'<div class="rid-card"><div class="r1">Verification email sent</div>'
        f'<div class="r2" style="font-size:1.3rem">{e(mask_email(adm["email"]))}</div>'
        f'<div class="r3">Open the email and click <b>Verify my email</b>. This page updates automatically.</div></div>',
        unsafe_allow_html=True)
    c1, c2, _ = st.columns([1.4, 1.4, 2])
    if c1.button("Resend email", key="resend_signup"):
        err = resend_verification(uname)
        st.error(err) if err else st.success("Verification email sent again.")
    if c2.button("Use another email", key="cancel_signup"):
        with db() as c:
            c.execute("DELETE FROM admins WHERE username=? AND verified=0", (uname,))
        st.session_state.pop("pending_admin", None)
        st.rerun()


def admin_auth_view():
    tab_in, tab_up = st.tabs(["Log in", "Create admin account"])

    with tab_in:
        with st.form("admin_login"):
            user = st.text_input("Username or email", placeholder="your admin username")
            pw = st.text_input("Password", type="password")
            ok = st.form_submit_button("Log in", type="primary")
        if ok:
            if st.session_state.get("admin_fail", 0) >= 5:
                st.error("Too many failed attempts. Reload the page to try again.")
            else:
                adm = get_admin(user)
                if adm and verify_pin(pw, adm["pw_hash"]):
                    if adm["verified"]:
                        st.session_state.admin_user = adm["username"]
                        st.session_state.admin_fail = 0
                        st.session_state.pop("unverified_user", None)
                        st.rerun()
                    else:
                        st.session_state.unverified_user = adm["username"]
                else:
                    st.session_state.admin_fail = st.session_state.get("admin_fail", 0) + 1
                    st.error("Incorrect username or password.")
        if st.session_state.get("unverified_user"):
            st.warning("Your email is not verified yet. Open the verification email we sent and click the button.")
            if st.button("Resend verification email", key="resend_login"):
                err = resend_verification(st.session_state.unverified_user)
                st.error(err) if err else st.success("Verification email sent. Check your inbox (and spam folder).")
        st.caption("No account yet? Open the **Create admin account** tab.")

    with tab_up:
        if st.session_state.get("pending_verified"):
            st.success("✅ Verification completed. Open the **Log in** tab and sign in with your username and password.")
        elif st.session_state.get("pending_admin"):
            verification_status()
        else:
            with st.form("admin_signup"):
                fname = st.text_input("Full name", placeholder="e.g. Jabir Ali")
                email = st.text_input("Email address", placeholder="name@example.com",
                                      help="We send a verification link to this address.")
                uname = st.text_input("Username", placeholder="letters, numbers, underscore (3-30)")
                pw1 = st.text_input("Password (min 8 characters)", type="password")
                pw2 = st.text_input("Confirm password", type="password")
                create = st.form_submit_button("Create account", type="primary")
            if allowed_admin_emails():
                st.caption("Admin accounts are limited to approved email addresses.")
            if create:
                errors = []
                u, em = (uname or "").strip().lower(), (email or "").strip().lower()
                if len((fname or "").strip()) < 3:
                    errors.append("Enter your full name.")
                if not EMAIL_RE.match(em):
                    errors.append("Enter a valid email address.")
                elif allowed_admin_emails() and em not in allowed_admin_emails():
                    errors.append("This email address is not approved for admin access.")
                if not ADMIN_USER_RE.match(u):
                    errors.append("Username must be 3-30 characters: lowercase letters, numbers or underscore.")
                if len(pw1 or "") < 8:
                    errors.append("Password must be at least 8 characters.")
                elif pw1 != pw2:
                    errors.append("Passwords do not match.")
                if errors:
                    for msg in errors:
                        st.error(msg)
                else:
                    with st.spinner("Sending verification email..."):
                        err = start_admin_verification(em, fname.strip(), u, pw1)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.pending_admin = u
                        st.rerun()


def admin_donor_cards_html(donors, show_phone):
    cards = []
    for d in donors:
        phone = e(d["phone"]) if show_phone else e(mask_phone(d["phone"]))
        avail = ('<span class="badge b-ok">Available</span>' if d["available"]
                 else '<span class="badge b-gray">Not available</span>')
        share = ('<span class="badge b-info">Contact shareable</span>' if d["consent_contact"]
                 else '<span class="badge b-gray">Contact private</span>')
        loc = e(d["city"]) + (f', {e(d["area"])}' if d["area"] else "")
        cards.append(
            f'<div class="dcard"><div class="bgbadge">{e(d["blood_group"])}</div><div>'
            f'<div class="nm">{e(d["full_name"])}</div>'
            f'<div class="meta">📍 {loc}<br>🗓️ Last donation: {e(d["last_donation"] or "Not provided")}'
            f'<br>📞 {phone}<br>🕒 Registered: {e(d["created_at"] or "")}</div>'
            f'<div>{avail}{share}</div></div></div>')
    return '<div class="grid">' + "".join(cards) + "</div>"


def page_admin():
    page_header("🛡️", "Admin Portal", "Review donors, blood requests and platform activity.")
    if not st.session_state.get("admin_user"):
        admin_auth_view()
        return
    me = get_admin(st.session_state.admin_user)
    if not me:
        st.session_state.pop("admin_user", None)
        st.rerun()
    h1, h2, h3 = st.columns([4, 1.6, 1])
    h1.markdown(f'<div class="reqbox"><div class="rt">Signed in as {e(me["full_name"])}</div>'
                f'<div class="rm">@{e(me["username"])}</div></div>', unsafe_allow_html=True)
    show_phone = h2.toggle("Show full phone numbers", value=False, key="adm_show_phone")
    if h3.button("Log out", key="admin_logout"):
        st.session_state.pop("admin_user", None)
        st.rerun()

    s = get_stats()
    cols = st.columns(4)
    for col, (icon, label, val) in zip(cols, [
        ("🩸", "Total donors", s["total"]), ("✅", "Available donors", s["available"]),
        ("🚨", "Active requests", s["active"]), ("🏁", "Completed", s["completed"])]):
        col.markdown(f'<div class="mcard"><div class="ic">{icon}</div><div><div class="val">{val}</div>'
                     f'<div class="lbl">{label}</div></div></div>', unsafe_allow_html=True)
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Blood requests", "Donors", "Statistics", "Admin team"])

    # ---------------- requests ----------------
    with t1:
        f1, f2, f3 = st.columns([1.2, 1.2, 2])
        f_status = f1.selectbox("Status", ["All"] + STATUSES, key="f_req_status")
        f_bg = f2.selectbox("Blood group", ["All"] + BLOOD_GROUPS, key="f_req_bg")
        f_q = f3.text_input("Search", placeholder="Request ID, name, hospital or city", key="f_req_q")
        reqs = rows("SELECT * FROM requests ORDER BY flagged DESC, created_at DESC")
        if f_status != "All":
            reqs = [r for r in reqs if r["status"] == f_status]
        if f_bg != "All":
            reqs = [r for r in reqs if r["blood_group"] == f_bg]
        if f_q.strip():
            q = f_q.strip().lower()
            reqs = [r for r in reqs if q in " ".join(str(r[k]) for k in
                    ("request_id", "patient_name", "hospital", "city", "area")).lower()]
        st.caption(f"{len(reqs)} request(s)")
        limit = st.session_state.get("adm_req_n", 20)
        if not reqs:
            st.info("No blood requests match these filters.")
        for r in reqs[:limit]:
            r2 = dict(r)
            if not show_phone:
                r2["contact"] = mask_phone(r["contact"])
            st.markdown(request_box_html(r2, show_contact=True), unsafe_allow_html=True)
        if len(reqs) > limit:
            st.button("Show more requests", key="more_req",
                      on_click=lambda: st.session_state.update(adm_req_n=limit + 20))
        if reqs:
            labels = {r["request_id"]: f'{r["request_id"]} · {r["blood_group"]} · {r["hospital"]}' for r in reqs}
            with st.form("admin_req_form"):
                st.markdown("**Update a request**")
                c1, c2, c3 = st.columns(3)
                rid = c1.selectbox("Request", list(labels.keys()), format_func=lambda k: labels[k])
                status = c2.selectbox("New status", STATUSES)
                flag = c3.selectbox("Review flag", ["Keep as is", "Flag for review", "Clear flag"])
                confirm_del = st.checkbox("I want to delete this request permanently")
                a1, a2 = st.columns(2)
                save = a1.form_submit_button("Save changes", type="primary")
                delete = a2.form_submit_button("Delete request")
            if save:
                with db() as c:
                    c.execute("UPDATE requests SET status=?, updated_at=? WHERE request_id=?", (status, now_str(), rid))
                    if flag != "Keep as is":
                        c.execute("UPDATE requests SET flagged=? WHERE request_id=?", (1 if flag.startswith("Flag") else 0, rid))
                st.rerun()
            if delete:
                if confirm_del:
                    with db() as c:
                        c.execute("DELETE FROM responses WHERE request_id=?", (rid,))
                        c.execute("DELETE FROM requests WHERE request_id=?", (rid,))
                    st.rerun()
                else:
                    st.warning("Tick the confirmation box to delete.")

    # ---------------- donors ----------------
    with t2:
        all_donors = rows("SELECT * FROM donors ORDER BY created_at DESC")
        cities = sorted({d["city"] for d in all_donors})
        f1, f2, f3, f4 = st.columns([1.1, 1.3, 1.2, 1.6])
        d_bg = f1.selectbox("Blood group", ["All"] + BLOOD_GROUPS, key="f_don_bg")
        d_city = f2.selectbox("City", ["All"] + cities, key="f_don_city")
        d_av = f3.selectbox("Availability", ["All", "Available", "Not available"], key="f_don_av")
        d_q = f4.text_input("Search name", key="f_don_q", placeholder="Donor name")
        donors = all_donors
        if d_bg != "All":
            donors = [d for d in donors if d["blood_group"] == d_bg]
        if d_city != "All":
            donors = [d for d in donors if d["city"] == d_city]
        if d_av != "All":
            donors = [d for d in donors if bool(d["available"]) == (d_av == "Available")]
        if d_q.strip():
            donors = [d for d in donors if d_q.strip().lower() in d["full_name"].lower()]
        st.caption(f"{len(donors)} donor(s)")
        dlimit = st.session_state.get("adm_don_n", 24)
        if donors:
            st.markdown(admin_donor_cards_html(donors[:dlimit], show_phone), unsafe_allow_html=True)
        else:
            st.info("No donors match these filters.")
        if len(donors) > dlimit:
            st.button("Show more donors", key="more_don",
                      on_click=lambda: st.session_state.update(adm_don_n=dlimit + 24))
        if donors:
            dl = {d["id"]: f'{d["full_name"]} · {d["blood_group"]} · {d["city"]}' for d in donors}
            with st.form("admin_donor_form"):
                st.markdown("**Manage a donor**")
                c1, c2 = st.columns(2)
                did = c1.selectbox("Donor", list(dl.keys()), format_func=lambda k: dl[k])
                act = c2.selectbox("Action", ["Mark available", "Mark unavailable", "Delete donor"])
                sure = st.checkbox("I confirm this action")
                go_btn = st.form_submit_button("Apply", type="primary")
            if go_btn:
                if not sure:
                    st.warning("Tick the confirmation box first.")
                else:
                    with db() as c:
                        if act == "Delete donor":
                            c.execute("DELETE FROM responses WHERE donor_id=?", (did,))
                            c.execute("DELETE FROM donors WHERE id=?", (did,))
                        else:
                            c.execute("UPDATE donors SET available=? WHERE id=?", (1 if act == "Mark available" else 0, did))
                    st.rerun()

    # ---------------- statistics ----------------
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Donors by blood group**")
            st.bar_chart(pd.DataFrame({"Donors": list(s["groups"].values())}, index=list(s["groups"].keys())),
                         color="#C62828", height=260)
        with c2:
            st.markdown("**Requests by status**")
            st.bar_chart(pd.DataFrame({"Requests": list(s["by_status"].values())}, index=list(s["by_status"].keys())),
                         color="#1E40AF", height=260)

    # ---------------- admin team ----------------
    with t4:
        admins = rows("SELECT * FROM admins ORDER BY id")
        cards = []
        for a in admins:
            badge = ('<span class="badge b-ok">Verified</span>' if a["verified"]
                     else '<span class="badge b-warn">Awaiting verification</span>')
            you = '<span class="badge b-info">You</span>' if a["id"] == me["id"] else ""
            cards.append(f'<div class="dcard"><div class="bgbadge">👤</div><div><div class="nm">{e(a["full_name"])}</div>'
                         f'<div class="meta">@{e(a["username"])}<br>✉️ {e(mask_email(a["email"])) if a.get("email") else "No email"}'
                         f'</div><div>{badge}{you}</div></div></div>')
        st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            with st.form("admin_pw_form"):
                st.markdown("**Change my password**")
                cur = st.text_input("Current password", type="password")
                n1 = st.text_input("New password (min 8 characters)", type="password")
                n2 = st.text_input("Confirm new password", type="password")
                chg = st.form_submit_button("Change password", type="primary")
            if chg:
                if not verify_pin(cur, me["pw_hash"]):
                    st.error("Current password is incorrect.")
                elif len(n1) < 8 or n1 != n2:
                    st.error("New password must be at least 8 characters and match the confirmation.")
                else:
                    with db() as c:
                        c.execute("UPDATE admins SET pw_hash=? WHERE id=?", (hash_pin(n1), me["id"]))
                    st.success("Password changed.")
        with c2:
            others = {a["id"]: f'{a["full_name"]} (@{a["username"]})' for a in admins if a["id"] != me["id"]}
            with st.form("admin_del_form"):
                st.markdown("**Remove another admin**")
                if others:
                    target = st.selectbox("Admin", list(others.keys()), format_func=lambda k: others[k])
                else:
                    target = None
                    st.caption("No other admin accounts.")
                rm = st.form_submit_button("Remove admin", disabled=not others)
            if rm and target:
                with db() as c:
                    c.execute("DELETE FROM admins WHERE id=?", (target,))
                st.rerun()


# ----------------------------------------------------------------------------
# SIDEBAR + ROUTER
# ----------------------------------------------------------------------------
NAV = {
    "home": "🏠  Home Dashboard",
    "find": "🔍  Find Donors",
    "ai": "🤖  AI Assistant",
    "track": "📍  Track Request",
    "portal": "👤  Donor Portal",
    "admin": "🛡️  Admin Portal",
}
ROUTES = {
    "home": page_home, "request": page_request, "donate": page_donate, "find": page_find,
    "ai": page_ai, "track": page_track, "portal": page_portal, "admin": page_admin,
}


def sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="logo">🩸</div><div><div class="bt">BloodConnect AI</div>'
            '<div class="bs">Pakistan</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-label">QUICK ACTIONS</div>', unsafe_allow_html=True)
        with st.container(key="cta_request"):
            st.button("🩸  Request Blood", key="btn_request", on_click=go, args=("request",))
        with st.container(key="cta_donate"):
            st.button("🤝  Become a Donor", key="btn_donate", on_click=go, args=("donate",))
        st.markdown('<div class="side-label">MENU</div>', unsafe_allow_html=True)
        for key, label in NAV.items():
            st.button(label, key=f"nav_{key}", on_click=go, args=(key,),
                      type="primary" if st.session_state.page == key else "secondary")
        st.markdown(
            '<div class="side-foot">In an emergency, also contact the hospital or nearest blood bank directly. '
            'This platform does not guarantee blood availability.</div>',
            unsafe_allow_html=True,
        )


def main():
    inject_css()
    if not get_secret("DATABASE_URL"):
        st.error("Database is not configured. Add `DATABASE_URL` (your Supabase connection string) "
                 "in Streamlit Secrets, then reboot the app.")
        st.stop()
    try:
        init_db()
    except Exception as exc:
        st.error(f"Could not connect to the Supabase database ({type(exc).__name__}). "
                 "Check `DATABASE_URL` in Secrets (use the Session pooler string and a correctly encoded password).")
        st.stop()
    if "page" not in st.session_state:
        st.session_state.page = "home"
    sidebar()
    token = st.query_params.get("verify")
    if token:
        page_verify(token)
        return
    ROUTES.get(st.session_state.page, page_home)()


main()
