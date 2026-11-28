"""Comprehensive tests for AI Loan Application Processor."""

from __future__ import annotations

import io
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from agent import build_graph, get_application_state, resume_with_review, start_application
from database import (
    add_history_event,
    get_application,
    get_assessment_report,
    get_documents,
    get_history,
    get_review_decisions,
    init_db,
    list_applications,
    load_policy_config,
    save_document,
    save_policy_config,
)
from document_processor import (
    detect_missing_fields,
    extract_application_fields,
    process_uploaded_document,
)
from exporter import generate_csv_report, generate_pdf_report
from llm_provider import get_llm, invoke_structured_json, is_ollama_available
from models import (
    Applicant,
    CreditAnalysisResult,
    CreditReport,
    DocumentCheck,
    DocumentVerificationResult,
    HumanReview,
    LoanApplication,
    LoanRequest,
)
from policy_engine import (
    PROTECTED_CHARACTERISTICS,
    PolicyConfig,
    calculate_dti,
    evaluate_policy,
)
from prompts import AI_EXPLANATION_PROMPT

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _make_sample_application(
    app_id: str = "LOAN-TEST-001",
    income: float = 100000.0,
    amount: float = 250000.0,
    employment_status: str = "employed",
    monthly_debt: float = 1000.0,
    credit_score: int = 750,
    missing_fields: list[str] | None = None,
) -> LoanApplication:
    return LoanApplication(
        application_id=app_id,
        applicant=Applicant(
            name="Alice Johnson",
            ssn_last4="8821",
            email="alice@example.com",
            annual_income=income,
            employment_status=employment_status,
            employer_name="Horizon Tech",
            years_employed=5.0,
            existing_monthly_debt=monthly_debt,
            stated_credit_score=credit_score,
        ),
        loan=LoanRequest(
            amount=amount,
            purpose="home_purchase",
            term_months=360,
            property_value=350000.0,
        ),
        missing_fields=missing_fields or [],
    )


# ─── 1. Document Processing & Local OCR ──────────────────────────────

def test_pdf_extraction():
    pdf_path = SAMPLES_DIR / "sample_approved_application.pdf"
    proc = process_uploaded_document(pdf_path)
    assert proc.file_type == "pdf"
    assert proc.extracted_fields.name == "Alice Johnson"
    assert proc.extracted_fields.annual_income == 115000.0
    assert proc.extracted_fields.loan_amount == 300000.0
    assert proc.extracted_fields.term_months == 360
    assert proc.extracted_fields.loan_purpose == "home_purchase"
    assert proc.missing_fields == []


def test_docx_extraction():
    docx_path = SAMPLES_DIR / "sample_conditional_application.docx"
    proc = process_uploaded_document(docx_path)
    assert proc.file_type == "docx"
    assert proc.extracted_fields.name == "Marcus Vance"
    assert proc.extracted_fields.employment_status == "self_employed"
    assert proc.extracted_fields.annual_income == 72000.0
    assert proc.extracted_fields.existing_monthly_debt == 2300.0
    assert proc.extracted_fields.loan_amount == 90000.0
    assert proc.extracted_fields.term_months == 60
    assert proc.extracted_fields.loan_purpose == "business"


def test_image_ocr_extraction():
    png_path = SAMPLES_DIR / "sample_scanned_application.png"
    proc = process_uploaded_document(png_path)
    assert proc.file_type == "png"
    assert proc.ocr_used is True
    assert "Elena" in proc.raw_text or "Rostova" in proc.raw_text
    assert proc.extracted_fields.loan_amount == 35000.0
    assert proc.extracted_fields.term_months == 60


def test_scanned_pdf_ocr_fallback(tmp_path):
    # Create an image-only PDF (no embedded text)
    img = Image.new("RGB", (900, 300), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text((30, 30), "Applicant Name: Carla Mendez", fill="black", font=font)
    draw.text((30, 80), "Annual Income: $84,000", fill="black", font=font)
    draw.text((30, 130), "Requested Loan Amount: $24,000", fill="black", font=font)
    draw.text((30, 180), "Loan Term: 48 months", fill="black", font=font)

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    pdf_path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=900, height=300)
    page.insert_image(page.rect, stream=img_buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    proc = process_uploaded_document(pdf_path)
    assert proc.ocr_used is True
    assert "Carla" in proc.raw_text
    assert proc.extracted_fields.loan_amount == 24000.0


def test_missing_fields_detection():
    txt_path = SAMPLES_DIR / "sample_incomplete_application.txt"
    proc = process_uploaded_document(txt_path)
    assert "annual_income" in proc.missing_fields
    assert "term_months" in proc.missing_fields
    assert "employment_status" in proc.missing_fields


def test_structured_extraction_monthly_to_annual_and_years_to_months():
    raw = """
    Full Name: Robert Chen
    Employment Status: Employed
    Monthly Income: $6,000
    Loan Purpose: auto
    Loan Amount: $28,000
    Loan Duration: 5 years
    """
    fields = extract_application_fields(raw)
    assert fields.annual_income == 72000.0
    assert fields.term_months == 60
    assert detect_missing_fields(fields) == []


# ─── 2. Bank Policy Engine & DTI ─────────────────────────────────────

def test_dti_calculation():
    assert calculate_dti(2000.0, 120000.0) == 20.0
    assert calculate_dti(1000.0, 0.0) == 100.0


def test_policy_engine_outcomes():
    cfg = PolicyConfig()
    verified_docs = DocumentVerificationResult(
        checks=[DocumentCheck(document_type="pay_stubs_3mo", status="verified")],
        all_verified=True,
        missing_documents=[],
    )

    # 1. Meets requirements
    good_app = _make_sample_application(income=120000, amount=250000, monthly_debt=1500, credit_score=760)
    good_credit = CreditAnalysisResult(
        credit_report=CreditReport(
            credit_score=760, total_debt=18000, monthly_debt_payments=1500,
            credit_utilization_pct=15, delinquencies_last_2y=0, bankruptcies=0,
            open_accounts=5, credit_history_years=10,
        ),
        debt_to_income_ratio=15.0,
        credit_tier="excellent",
    )
    res_meet = evaluate_policy(good_app, good_credit, verified_docs, cfg)
    assert res_meet.outcome == "Meets requirements"

    # 2. Does not meet requirements (low credit + high DTI)
    bad_credit = CreditAnalysisResult(
        credit_report=CreditReport(
            credit_score=540, total_debt=80000, monthly_debt_payments=4500,
            credit_utilization_pct=85, delinquencies_last_2y=4, bankruptcies=1,
            open_accounts=8, credit_history_years=4,
        ),
        debt_to_income_ratio=55.0,
        credit_tier="very_poor",
    )
    res_fail = evaluate_policy(good_app, bad_credit, verified_docs, cfg)
    assert res_fail.outcome == "Does not meet requirements"
    assert len(res_fail.hard_failures) >= 2

    # 3. Requires additional information (missing fields)
    inc_app = _make_sample_application(missing_fields=["annual_income"])
    res_info = evaluate_policy(inc_app, good_credit, verified_docs, cfg)
    assert res_info.outcome == "Requires additional information"

    # 4. Requires manual review (soft flags: DTI 38% & score 660)
    border_credit = CreditAnalysisResult(
        credit_report=CreditReport(
            credit_score=660, total_debt=35000, monthly_debt_payments=3800,
            credit_utilization_pct=40, delinquencies_last_2y=0, bankruptcies=0,
            open_accounts=4, credit_history_years=7,
        ),
        debt_to_income_ratio=38.0,
        credit_tier="fair",
    )
    res_rev = evaluate_policy(good_app, border_credit, verified_docs, cfg)
    assert res_rev.outcome == "Requires manual review"


def test_policy_engine_excludes_protected_characteristics():
    policy_fields = set(PolicyConfig.model_fields.keys())
    applicant_fields = set(Applicant.model_fields.keys())
    assert policy_fields.isdisjoint(PROTECTED_CHARACTERISTICS)
    assert applicant_fields.isdisjoint(PROTECTED_CHARACTERISTICS)


# ─── 3. Ollama-Unavailable Graceful Fallback ─────────────────────────

def test_ollama_unavailable_fallback(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:59999")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert is_ollama_available() is False

    with pytest.raises(RuntimeError):
        get_llm(preferred_provider="ollama", allow_fallback=False)

    data, used_llm = invoke_structured_json(
        AI_EXPLANATION_PROMPT,
        {
            "app_id": "X", "applicant_name": "Y", "loan_amount": 1000,
            "loan_purpose": "personal", "term_months": 12, "income": 50000,
            "credit_score": 700, "dti": 20, "policy_outcome": "Meets requirements",
            "policy_flags": "None", "risk_score": 25, "risk_tier": "low", "doc_status": "All verified",
        },
        preferred_provider="ollama",
        fallback_fn=lambda: {"summary": "Fallback explanation active"},
    )
    assert used_llm is False
    assert data["summary"] == "Fallback explanation active"


# ─── 4. LangGraph Workflow, Pause/Resume & Restart Recovery ──────────

def test_workflow_human_approval_and_restart_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:59999")
    ckpt_db = str(tmp_path / "checkpoints.db")
    app_db = str(tmp_path / "loan_app.db")

    app = _make_sample_application("LOAN-REC-01", income=120000, amount=240000, credit_score=760)
    thread_id = "thread_rec_01"

    paused_state = start_application(
        app,
        thread_id=thread_id,
        llm_provider="ollama",
        checkpoint_db=ckpt_db,
        db_path=app_db,
    )
    assert paused_state["current_stage"] == "human_review"
    assert paused_state["is_paused"] is True
    assert paused_state["policy_evaluation"] is not None
    assert paused_state["ai_explanation"] != ""

    # Simulate process restart: read checkpoint with a brand-new graph instance
    recovered = get_application_state(thread_id, checkpoint_db=ckpt_db)
    assert recovered is not None
    assert recovered["current_stage"] == "human_review"
    assert recovered["is_paused"] is True

    # Resume with human approval
    review = HumanReview(
        reviewer_name="Jane Underwriter",
        action="approve",
        comments="Verified income and collateral.",
    )
    final_state = resume_with_review(
        thread_id,
        review,
        checkpoint_db=ckpt_db,
        db_path=app_db,
    )
    assert final_state["current_stage"] == "complete"
    assert final_state["is_paused"] is False
    assert final_state["decision"].decision in ("approved", "conditionally_approved")

    # Verify SQLite persistence
    db_row = get_application("LOAN-REC-01", db_path=app_db)
    assert db_row is not None
    assert db_row["current_stage"] == "complete"
    assert len(get_review_decisions("LOAN-REC-01", db_path=app_db)) == 1
    assert get_assessment_report("LOAN-REC-01", db_path=app_db) is not None
    assert len(get_history("LOAN-REC-01", db_path=app_db)) >= 2


def test_workflow_human_rejection(tmp_path):
    ckpt_db = str(tmp_path / "checkpoints_rej.db")
    app_db = str(tmp_path / "loan_app_rej.db")

    app = _make_sample_application("LOAN-REJ-01")
    thread_id = "thread_rej_01"

    start_application(app, thread_id=thread_id, llm_provider="fallback", checkpoint_db=ckpt_db, db_path=app_db)
    final_state = resume_with_review(
        thread_id,
        HumanReview(reviewer_name="Bob Reviewer", action="reject", comments="Insufficient reserves."),
        checkpoint_db=ckpt_db,
        db_path=app_db,
    )
    assert final_state["current_stage"] == "complete"
    assert final_state["decision"].decision == "denied"
    assert final_state["decision"].approved_amount == 0


# ─── 5. SQLite Persistence & PDF/CSV Exports ─────────────────────────

def test_database_crud_and_exports(tmp_path):
    app_db = str(tmp_path / "crud.db")
    ckpt_db = str(tmp_path / "crud_ckpt.db")
    init_db(app_db)

    cfg = PolicyConfig(min_annual_income=45000.0, min_credit_score=650)
    save_policy_config(cfg, db_path=app_db)
    loaded_cfg = load_policy_config(db_path=app_db)
    assert loaded_cfg.min_annual_income == 45000.0
    assert loaded_cfg.min_credit_score == 650

    app = _make_sample_application("LOAN-EXP-01")
    state = start_application(app, thread_id="t_exp", llm_provider="fallback", checkpoint_db=ckpt_db, db_path=app_db)

    doc_id = save_document(
        application_id="LOAN-EXP-01",
        filename="app.pdf",
        file_type="pdf",
        raw_text="Sample text",
        extracted_fields={"name": "Alice Johnson"},
        missing_fields=[],
        db_path=app_db,
    )
    assert doc_id > 0
    assert len(get_documents("LOAN-EXP-01", db_path=app_db)) == 1
    add_history_event("LOAN-EXP-01", "intake", "note", "Checked", db_path=app_db)
    assert len(list_applications(db_path=app_db)) == 1

    # PDF & CSV export
    pdf_bytes = generate_pdf_report(state)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500

    csv_text = generate_csv_report([state])
    assert "LOAN-EXP-01" in csv_text
    assert "Alice Johnson" in csv_text
