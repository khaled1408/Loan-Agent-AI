"""SQLite persistence layer for loan applications, documents, history, reviews, and reports.

Works alongside LangGraph's `checkpoints.db` to provide structured relational storage
for the dashboard, audit trail, policy configuration, and report exports.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from models import (
    GraphState,
    HumanReview,
    LoanApplication,
    PolicyEvaluationResult,
)
from policy_engine import PolicyConfig

DEFAULT_DB_PATH = "loan_app.db"


def get_db_path(db_path: str | Path | None = None) -> str:
    """Resolve SQLite database path."""
    if db_path is not None:
        return str(db_path)
    return os.getenv("LOAN_DB_PATH", DEFAULT_DB_PATH)


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(get_db_path(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """Create database tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS applications (
                application_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                applicant_name TEXT NOT NULL,
                ssn_last4 TEXT,
                email TEXT,
                phone TEXT,
                annual_income REAL NOT NULL,
                employment_status TEXT NOT NULL,
                employer_name TEXT,
                years_employed REAL DEFAULT 0,
                loan_amount REAL NOT NULL,
                loan_purpose TEXT NOT NULL,
                term_months INTEGER NOT NULL,
                property_value REAL DEFAULT 0,
                current_stage TEXT NOT NULL,
                is_paused INTEGER DEFAULT 0,
                policy_outcome TEXT DEFAULT '',
                final_decision TEXT DEFAULT '',
                llm_provider TEXT DEFAULT 'ollama',
                state_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                ocr_used INTEGER DEFAULT 0,
                raw_text TEXT,
                extracted_fields_json TEXT,
                missing_fields_json TEXT,
                detected_doc_types_json TEXT,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (application_id) REFERENCES applications(application_id)
            );

            CREATE TABLE IF NOT EXISTS processing_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (application_id) REFERENCES applications(application_id)
            );

            CREATE TABLE IF NOT EXISTS review_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id TEXT NOT NULL,
                reviewer_name TEXT NOT NULL,
                action TEXT NOT NULL,
                comments TEXT,
                override_decision TEXT,
                reviewed_at TEXT NOT NULL,
                FOREIGN KEY (application_id) REFERENCES applications(application_id)
            );

            CREATE TABLE IF NOT EXISTS assessment_reports (
                application_id TEXT PRIMARY KEY,
                policy_outcome TEXT,
                policy_rules_json TEXT,
                risk_score REAL,
                risk_tier TEXT,
                credit_score INTEGER,
                dti_ratio REAL,
                ai_explanation TEXT,
                final_decision_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (application_id) REFERENCES applications(application_id)
            );

            CREATE TABLE IF NOT EXISTS policy_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )


def _to_json(obj: Any) -> str:
    if hasattr(obj, "model_dump"):
        return json.dumps(obj.model_dump())
    return json.dumps(obj, default=str)


def save_application(
    application: LoanApplication,
    thread_id: str,
    current_stage: str = "intake",
    is_paused: bool = False,
    llm_provider: str = "ollama",
    state: dict | GraphState | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Insert or update a loan application record."""
    init_db(db_path)
    now = datetime.now().isoformat()

    policy_outcome = ""
    final_decision = ""
    if state is not None:
        st_dict = state.model_dump() if hasattr(state, "model_dump") else dict(state)
        pe = st_dict.get("policy_evaluation")
        if isinstance(pe, dict):
            policy_outcome = pe.get("outcome", "")
        elif hasattr(pe, "outcome"):
            policy_outcome = pe.outcome
        dec = st_dict.get("decision")
        if isinstance(dec, dict):
            final_decision = dec.get("decision", "")
        elif hasattr(dec, "decision"):
            final_decision = dec.decision
        state_json = _to_json(st_dict)
    else:
        state_json = None

    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT created_at FROM applications WHERE application_id = ?",
            (application.application_id,),
        ).fetchone()
        created_at = existing["created_at"] if existing else now

        conn.execute(
            """
            INSERT OR REPLACE INTO applications (
                application_id, thread_id, applicant_name, ssn_last4, email, phone,
                annual_income, employment_status, employer_name, years_employed,
                loan_amount, loan_purpose, term_months, property_value,
                current_stage, is_paused, policy_outcome, final_decision,
                llm_provider, state_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                application.application_id,
                thread_id,
                application.applicant.name,
                application.applicant.ssn_last4,
                application.applicant.email,
                application.applicant.phone,
                application.applicant.annual_income,
                application.applicant.employment_status,
                application.applicant.employer_name,
                application.applicant.years_employed,
                application.loan.amount,
                application.loan.purpose,
                application.loan.term_months,
                application.loan.property_value,
                current_stage,
                1 if is_paused else 0,
                policy_outcome,
                final_decision,
                llm_provider,
                state_json,
                created_at,
                now,
            ),
        )


def sync_state_to_db(state: dict | GraphState, db_path: str | Path | None = None) -> None:
    """Persist full pipeline state, assessment report, and review decision to SQLite."""
    init_db(db_path)
    st = state.model_dump() if hasattr(state, "model_dump") else dict(state)
    app_raw = st.get("application")
    if not app_raw:
        return
    app = app_raw if isinstance(app_raw, LoanApplication) else LoanApplication(**app_raw)
    thread_id = st.get("thread_id") or f"loan_{app.application_id}"

    save_application(
        application=app,
        thread_id=thread_id,
        current_stage=st.get("current_stage", "intake"),
        is_paused=bool(st.get("is_paused", False)),
        llm_provider=st.get("llm_provider", "ollama"),
        state=st,
        db_path=db_path,
    )

    # Save assessment report if policy/credit/risk/decision exists
    pe = st.get("policy_evaluation")
    rs = st.get("risk_score")
    ca = st.get("credit_analysis")
    dec = st.get("decision")
    if pe or rs or ca or dec:
        save_assessment_report(
            application_id=app.application_id,
            policy_eval=pe,
            risk_score=rs,
            credit_analysis=ca,
            ai_explanation=st.get("ai_explanation", ""),
            decision=dec,
            db_path=db_path,
        )


def get_application(application_id: str, db_path: str | Path | None = None) -> dict | None:
    """Fetch a single application record by ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM applications WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        return dict(row) if row else None


def get_application_by_thread(thread_id: str, db_path: str | Path | None = None) -> dict | None:
    """Fetch a single application record by LangGraph thread_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM applications WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return dict(row) if row else None


def list_applications(limit: int = 100, db_path: str | Path | None = None) -> list[dict]:
    """List applications ordered by most recently updated."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM applications ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_document(
    application_id: str,
    filename: str,
    file_type: str,
    raw_text: str,
    extracted_fields: dict,
    missing_fields: list[str],
    detected_doc_types: list[str] | None = None,
    ocr_used: bool = False,
    db_path: str | Path | None = None,
) -> int:
    """Save an uploaded document and its extracted metadata."""
    init_db(db_path)
    now = datetime.now().isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (
                application_id, filename, file_type, ocr_used, raw_text,
                extracted_fields_json, missing_fields_json, detected_doc_types_json, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                application_id,
                filename,
                file_type,
                1 if ocr_used else 0,
                raw_text,
                json.dumps(extracted_fields),
                json.dumps(missing_fields),
                json.dumps(detected_doc_types or []),
                now,
            ),
        )
        return int(cur.lastrowid)


def get_documents(application_id: str, db_path: str | Path | None = None) -> list[dict]:
    """Get all documents associated with an application."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE application_id = ? ORDER BY id ASC",
            (application_id,),
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["extracted_fields"] = json.loads(d.get("extracted_fields_json") or "{}")
            d["missing_fields"] = json.loads(d.get("missing_fields_json") or "[]")
            d["detected_doc_types"] = json.loads(d.get("detected_doc_types_json") or "[]")
            results.append(d)
        return results


def add_history_event(
    application_id: str,
    stage: str,
    event_type: str,
    message: str,
    details: dict | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Append an event to the application processing history."""
    init_db(db_path)
    now = datetime.now().isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO processing_history (application_id, stage, event_type, message, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (application_id, stage, event_type, message, json.dumps(details or {}), now),
        )


def get_history(application_id: str, db_path: str | Path | None = None) -> list[dict]:
    """Get chronological processing history for an application."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM processing_history WHERE application_id = ? ORDER BY id ASC",
            (application_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_review_decision(
    application_id: str,
    review: HumanReview,
    db_path: str | Path | None = None,
) -> None:
    """Persist a human reviewer's decision."""
    init_db(db_path)
    reviewed_at = review.reviewed_at or datetime.now().isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO review_decisions (
                application_id, reviewer_name, action, comments, override_decision, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                application_id,
                review.reviewer_name or "Reviewer",
                review.action,
                review.comments,
                review.override_decision,
                reviewed_at,
            ),
        )


def get_review_decisions(application_id: str, db_path: str | Path | None = None) -> list[dict]:
    """Get all human review decisions for an application."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM review_decisions WHERE application_id = ? ORDER BY id ASC",
            (application_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_assessment_report(
    application_id: str,
    policy_eval: dict | PolicyEvaluationResult | None = None,
    risk_score: dict | Any | None = None,
    credit_analysis: dict | Any | None = None,
    ai_explanation: str = "",
    decision: dict | Any | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Save or update the structured assessment report for an application."""
    init_db(db_path)
    now = datetime.now().isoformat()

    pe_dict = policy_eval.model_dump() if hasattr(policy_eval, "model_dump") else (policy_eval or {})
    rs_dict = risk_score.model_dump() if hasattr(risk_score, "model_dump") else (risk_score or {})
    ca_dict = credit_analysis.model_dump() if hasattr(credit_analysis, "model_dump") else (credit_analysis or {})
    dec_dict = decision.model_dump() if hasattr(decision, "model_dump") else (decision or {})

    credit_report = ca_dict.get("credit_report") or {}

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO assessment_reports (
                application_id, policy_outcome, policy_rules_json,
                risk_score, risk_tier, credit_score, dti_ratio,
                ai_explanation, final_decision_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                application_id,
                pe_dict.get("outcome", ""),
                json.dumps(pe_dict.get("rules", [])),
                rs_dict.get("overall_score"),
                rs_dict.get("risk_tier", ""),
                credit_report.get("credit_score"),
                ca_dict.get("debt_to_income_ratio"),
                ai_explanation,
                json.dumps(dec_dict),
                now,
            ),
        )


def get_assessment_report(application_id: str, db_path: str | Path | None = None) -> dict | None:
    """Retrieve the assessment report for an application."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM assessment_reports WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["policy_rules"] = json.loads(d.get("policy_rules_json") or "[]")
        d["final_decision"] = json.loads(d.get("final_decision_json") or "{}")
        return d


def save_policy_config(config: PolicyConfig, db_path: str | Path | None = None) -> None:
    """Persist bank policy configuration to SQLite."""
    init_db(db_path)
    now = datetime.now().isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO policy_settings (id, config_json, updated_at) VALUES (1, ?, ?)",
            (json.dumps(config.model_dump()), now),
        )


def load_policy_config(db_path: str | Path | None = None) -> PolicyConfig:
    """Load persisted bank policy configuration or return defaults."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT config_json FROM policy_settings WHERE id = 1").fetchone()
        if row and row["config_json"]:
            return PolicyConfig(**json.loads(row["config_json"]))
        return PolicyConfig()
