"""
DataStore AI — Streamlit Edition
Natural-language → SQL → results, with self-healing and GitHub Copilot backend.
Deployable for free on Streamlit Community Cloud.
"""

import re
import sqlite3
import time
import os

import pandas as pd
import requests
import streamlit as st
from openai import OpenAI

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataStore AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Tighten chat spacing */
.stChatMessage { padding: 0.5rem 0; }
/* SQL code block */
.sql-block {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-family: monospace;
    font-size: 0.82rem;
    color: #93c5fd;
    white-space: pre-wrap;
    word-break: break-all;
    margin-bottom: 0.5rem;
}
/* Self-heal amber box */
.heal-box {
    background: rgba(120,80,0,0.2);
    border: 1px solid rgba(180,120,0,0.4);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    font-size: 0.82rem;
    color: #fcd34d;
    margin-bottom: 0.5rem;
}
/* Success badge */
.fixed-badge {
    color: #34d399;
    font-size: 0.78rem;
    margin-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)

# ── DB path ────────────────────────────────────────────────────────────────────
_DB_PATH = os.path.join(os.path.dirname(__file__), "demo.db")

# ── GitHub Copilot token (auto-refresh) ───────────────────────────────────────
def _load_token() -> str:
    """Read GITHUB_TOKEN from Streamlit secrets or environment."""
    try:
        return st.secrets["GITHUB_TOKEN"]
    except Exception:
        return os.getenv("GITHUB_TOKEN", "")


@st.cache_data(ttl=1500)   # refresh ~25 min (token lifetime ~30 min)
def _get_copilot_token(github_token: str) -> str:
    resp = requests.get(
        "https://api.github.com/copilot_internal/v2/token",
        headers={
            "Authorization":        f"token {github_token}",
            "Editor-Version":        "vscode/1.90.0",
            "Editor-Plugin-Version": "copilot-chat/0.16.0",
            "User-Agent":            "DataStoreAI-Streamlit/1.0",
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["token"]


def _llm_client(github_token: str) -> OpenAI:
    token = _get_copilot_token(github_token)
    return OpenAI(
        base_url="https://api.githubcopilot.com",
        api_key=token,
        default_headers={
            "Copilot-Integration-Id": "vscode-chat",
            "Editor-Version":          "vscode/1.90.0",
        },
    )


# ── Database helpers ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_schema() -> dict:
    conn = sqlite3.connect(_DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cur.fetchall()]
    schema = {}
    for t in tables:
        cur.execute(f"PRAGMA table_info({t})")
        schema[t] = [
            {"field": row[1], "type": row[2], "key": "PRI" if row[5] else ""}
            for row in cur.fetchall()
        ]
    conn.close()
    return schema


def run_sql(sql: str, limit: int = 500) -> pd.DataFrame:
    conn = sqlite3.connect(_DB_PATH)
    df   = pd.read_sql_query(sql, conn)
    conn.close()
    return df.head(limit)


# ── AI helpers ────────────────────────────────────────────────────────────────
_SQLITE_RULES = """
DIALECT: SQLite (STRICT)
- Row limit:      LIMIT N
- Month grouping: STRFTIME('%Y-%m', date_col) AS month
- Year grouping:  STRFTIME('%Y', date_col)    AS year
- Date filter:    WHERE date_col >= date('now', '-30 days')
- FORBIDDEN:      DATE_TRUNC, EXTRACT, TO_CHAR, NOW(), GETDATE, DATEADD, DATEDIFF, INTERVAL, ILIKE, FIELD()
- Window filter:  Use CTE — NEVER reference window alias in same SELECT WHERE clause
  e.g.  WITH cte AS (SELECT ..., RANK() OVER (...) AS rnk FROM ...)
        SELECT * FROM cte WHERE rnk <= 3
- Float division: CAST(x AS REAL) / y
- Custom order:   CASE col WHEN 'a' THEN 1 WHEN 'b' THEN 2 END
"""

_SYSTEM_PROMPT = f"""You are an expert SQLite data analyst. Generate precise, efficient SELECT queries.

{_SQLITE_RULES}

RULES:
1. Return ONLY raw SQL — no markdown fences, no explanation.
2. Only SELECT queries (never INSERT, UPDATE, DELETE, DROP, etc.).
3. Use JOINs when spanning tables. Add LIMIT 50 for list/top-N requests.
4. Every non-aggregated SELECT column must be in GROUP BY.
"""

_ERROR_HINTS = {
    "misuse of aliased window function": (
        "Wrap in CTE:\n  WITH cte AS (SELECT ..., RANK() OVER (...) AS rnk FROM ...)\n"
        "  SELECT * FROM cte WHERE rnk <= N"
    ),
    "no such function": "Only use SQLite built-ins: STRFTIME, DATE, SUBSTR, CAST, ROUND, COALESCE, etc.",
    "syntax error": "Use STRFTIME('%Y-%m', col) for month grouping. Ensure GROUP BY covers all non-agg columns.",
    "ambiguous column name": "Qualify all columns with table aliases: o.status, c.country, p.name, etc.",
    "no such column": "Use only column names that appear in the schema.",
    "no such table": "Use only table names from the schema.",
}

def _sqlite_fixup(sql: str) -> str:
    """Translate common PostgreSQL-isms to SQLite equivalents."""
    # DATE_TRUNC('month', col) → STRFTIME('%Y-%m', col)
    sql = re.sub(
        r"DATE_TRUNC\s*\(\s*'month'\s*,\s*(\w+)\s*\)",
        lambda m: f"STRFTIME('%Y-%m', {m.group(1)})",
        sql, flags=re.IGNORECASE,
    )
    # DATE_TRUNC('year', col) → STRFTIME('%Y', col)
    sql = re.sub(
        r"DATE_TRUNC\s*\(\s*'year'\s*,\s*(\w+)\s*\)",
        lambda m: f"STRFTIME('%Y', {m.group(1)})",
        sql, flags=re.IGNORECASE,
    )
    # EXTRACT(YEAR FROM col) → CAST(STRFTIME('%Y', col) AS INTEGER)
    sql = re.sub(
        r"EXTRACT\s*\(\s*YEAR\s+FROM\s+(\w+)\s*\)",
        lambda m: f"CAST(STRFTIME('%Y', {m.group(1)}) AS INTEGER)",
        sql, flags=re.IGNORECASE,
    )
    # EXTRACT(MONTH FROM col) → CAST(STRFTIME('%m', col) AS INTEGER)
    sql = re.sub(
        r"EXTRACT\s*\(\s*MONTH\s+FROM\s+(\w+)\s*\)",
        lambda m: f"CAST(STRFTIME('%m', {m.group(1)}) AS INTEGER)",
        sql, flags=re.IGNORECASE,
    )
    # NOW() → datetime('now'), CURRENT_DATE → date('now')
    sql = re.sub(r"\bNOW\s*\(\s*\)", "datetime('now')", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bCURRENT_DATE\b", "date('now')", sql, flags=re.IGNORECASE)
    # INTERVAL 'N days' → (handled via date arithmetic context — best effort strip)
    sql = re.sub(r"- INTERVAL\s+'(\d+)\s+days?'", r"- \1", sql, flags=re.IGNORECASE)
    # ILIKE → LIKE
    sql = re.sub(r"\bILIKE\b", "LIKE", sql, flags=re.IGNORECASE)
    # Strip markdown fences if LLM slipped them in
    sql = re.sub(r"^```(?:sql|sqlite)?\s*\n?", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\n?```\s*$", "", sql)
    return sql.strip()


def _schema_text(schema: dict) -> str:
    parts = []
    for table, cols in schema.items():
        col_lines = [f"  - {c['field']} {c['type']}" + (" [PK]" if c["key"] == "PRI" else "") for c in cols]
        parts.append(f"Table `{table}`:\n" + "\n".join(col_lines))
    return "\n\n".join(parts)


def generate_sql(question: str, schema: dict, context: str, client: OpenAI) -> str:
    full_q = question
    if context.strip():
        full_q = f"{question}\n\nAdditional context:\n{context}"

    resp = client.chat.completions.create(
        model=os.getenv("GITHUB_MODEL", "gpt-4o"),
        max_tokens=2048,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": f"Schema:\n{_schema_text(schema)}\n\nQuestion: {full_q}\n\nReturn ONLY the SQL."},
        ],
    )
    return _sqlite_fixup(resp.choices[0].message.content.strip())


def fix_sql(sql: str, error: str, question: str, schema: dict, attempt: int, client: OpenAI) -> str:
    hint = next((h for pat, h in _ERROR_HINTS.items() if pat.lower() in error.lower()), "")
    resp = client.chat.completions.create(
        model=os.getenv("GITHUB_MODEL", "gpt-4o"),
        max_tokens=2048,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": (
                f"Schema:\n{_schema_text(schema)}\n\n"
                f"Original question: {question}\n\n"
                f"SQL attempt {attempt} (FAILED):\n{sql}\n\n"
                f"SQLite error:\n  {error}\n"
                + (f"\nHINT:\n{hint}\n" if hint else "")
                + "\nRewrite the SQL to fix this error. Return ONLY the corrected SQL."
            )},
        ],
    )
    return _sqlite_fixup(resp.choices[0].message.content.strip())


# ── Session state init ────────────────────────────────────────────────────────
if "messages"   not in st.session_state: st.session_state.messages   = []
if "stop"       not in st.session_state: st.session_state.stop       = False
if "schema"     not in st.session_state: st.session_state.schema     = None
if "processing" not in st.session_state: st.session_state.processing = False

# ── Load schema once ──────────────────────────────────────────────────────────
if st.session_state.schema is None:
    st.session_state.schema = load_schema()

schema = st.session_state.schema

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ DataStore AI")
    st.caption("Natural language → SQL → Results")
    st.divider()

    # Token status
    github_token = _load_token()
    if github_token:
        st.success("✓ GitHub Copilot connected", icon="🤖")
        st.caption(f"Model: `{os.getenv('GITHUB_MODEL','gpt-4o')}`")
    else:
        st.error("GITHUB_TOKEN not set", icon="🔑")
        st.info("Add it to `.streamlit/secrets.toml`:\n```\nGITHUB_TOKEN = 'gho_...'\n```")

    st.divider()

    # Schema browser
    st.markdown(f"**Database** — `demo.db`")
    st.caption(f"{len(schema)} tables · SQLite")
    for table, cols in schema.items():
        with st.expander(f"📋 {table} ({len(cols)} cols)"):
            for c in cols:
                badge = " 🔑" if c["key"] == "PRI" else ""
                st.caption(f"`{c['field']}` {c['type']}{badge}")

    st.divider()

    # New chat
    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages   = []
        st.session_state.processing = False
        st.rerun()

    # Example questions
    st.markdown("**Try asking:**")
    examples = [
        "Top 10 customers by total spent",
        "Revenue by category per year",
        "Monthly order trend for 2024",
        "Which customers never ordered?",
        "Top 3 customers per country by spend",
    ]
    for ex in examples:
        if st.button(f'"{ex}"', use_container_width=True, key=f"ex_{ex}"):
            st.session_state.messages.append({"role": "user", "content": ex})
            st.session_state.processing = True
            st.rerun()


# ── Render message history ────────────────────────────────────────────────────
def render_message(msg: dict):
    role = msg["role"]
    with st.chat_message(role, avatar="🧑" if role == "user" else "⚡"):
        if role == "user":
            st.markdown(msg["content"])
            return

        # Assistant messages have structured content
        if msg.get("error") and not msg.get("sql"):
            st.error(msg["error"])
            return

        if msg.get("healing"):
            st.markdown(
                f'<div class="heal-box">🔄 Self-healing attempt {msg["healing"]["attempt"]} — '
                f'{msg["healing"]["reason"][:100]}...</div>',
                unsafe_allow_html=True,
            )

        if msg.get("sql"):
            with st.expander("🗒️ Generated SQL", expanded=True):
                st.code(msg["sql"], language="sql")

        if msg.get("retried") and not msg.get("error"):
            st.markdown('<div class="fixed-badge">✅ Auto-fixed and rerun successfully</div>', unsafe_allow_html=True)

        if msg.get("result") is not None:
            df = msg["result"]
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(f"{len(df)} rows returned")

                # CSV download
                csv = df.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download CSV", csv,
                    file_name="query_result.csv", mime="text/csv",
                    key=f"dl_{id(msg)}",
                )
            elif isinstance(df, pd.DataFrame) and df.empty:
                st.info("Query returned no rows.")

        if msg.get("error"):
            st.error(f"{'❌ Self-healing failed — ' if msg.get('retried') else ''}{msg['error']}")


for msg in st.session_state.messages:
    render_message(msg)


# ── Stop button (visible when processing) ─────────────────────────────────────
stop_placeholder = st.empty()
if st.session_state.processing:
    with stop_placeholder.container():
        col1, col2 = st.columns([5, 1])
        with col2:
            if st.button("⬛ Stop", type="secondary", use_container_width=True):
                st.session_state.stop       = True
                st.session_state.processing = False
                st.rerun()


# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input(
    "Ask about your data…",
    disabled=not github_token or st.session_state.processing,
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.processing = True
    st.rerun()


# ── Process last question ─────────────────────────────────────────────────────
if st.session_state.processing and not st.session_state.stop:
    # Find the last user message that has no following assistant reply
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "user":
        question = messages[-1]["content"]

        with st.chat_message("assistant", avatar="⚡"):
            if not github_token:
                st.error("GITHUB_TOKEN not configured. Add it to `.streamlit/secrets.toml`.")
                st.session_state.processing = False
                st.stop()

            try:
                client = _llm_client(github_token)
            except Exception as e:
                st.error(f"Failed to connect to GitHub Copilot: {e}")
                st.session_state.processing = False
                st.stop()

            # 1. Generate SQL
            with st.spinner("Generating SQL…"):
                try:
                    sql = generate_sql(question, schema, "", client)
                except Exception as e:
                    err = str(e)
                    st.error(f"AI error: {err}")
                    st.session_state.messages.append({"role": "assistant", "error": err, "sql": None, "result": None})
                    st.session_state.processing = False
                    st.stop()

            st.code(sql, language="sql")

            # 2. Execute with self-healing
            MAX_RETRIES = 2
            last_error  = None
            retried     = False
            df_result   = None

            for attempt in range(1, MAX_RETRIES + 2):
                if st.session_state.stop:
                    break
                try:
                    df_result  = run_sql(sql)
                    last_error = None
                    break
                except Exception as exec_err:
                    last_error = str(exec_err)
                    if attempt > MAX_RETRIES:
                        break

                    # Self-heal
                    retried = True
                    st.markdown(
                        f'<div class="heal-box">🔄 Self-healing attempt {attempt} — {last_error[:100]}…</div>',
                        unsafe_allow_html=True,
                    )
                    with st.spinner(f"AI correcting SQL (attempt {attempt})…"):
                        try:
                            sql = fix_sql(sql, last_error, question, schema, attempt, client)
                        except Exception:
                            break

            # 3. Store result in session
            if st.session_state.stop:
                st.session_state.stop = False
            elif last_error:
                if retried:
                    st.markdown('<div class="fixed-badge">❌ Self-healing exhausted</div>', unsafe_allow_html=True)
                st.error(last_error)
                st.session_state.messages.append({
                    "role": "assistant", "sql": sql,
                    "error": last_error, "result": None, "retried": retried,
                })
            else:
                if retried:
                    st.markdown('<div class="fixed-badge">✅ Auto-fixed and rerun successfully</div>', unsafe_allow_html=True)

                st.dataframe(df_result, use_container_width=True, hide_index=True)
                st.caption(f"{len(df_result)} rows returned")

                csv = df_result.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download CSV", csv,
                    file_name="query_result.csv", mime="text/csv",
                )

                st.session_state.messages.append({
                    "role": "assistant", "sql": sql,
                    "result": df_result, "error": None, "retried": retried,
                })

        st.session_state.processing = False
        st.rerun()
