"""PDF (fpdf2) and CSV report exporters for loan application assessments."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _safe_latin1(text: Any) -> str:
    """Sanitize text for core PDF fonts (Latin-1 safe)."""
    s = str(text if text is not None else "")
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _to_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return {}


def generate_pdf_report(state: dict | Any) -> bytes:
    """Generate a formatted PDF assessment report for a loan application."""
    st = _to_dict(state)
    app = _to_dict(st.get("application"))
    applicant = _to_dict(app.get("applicant"))
    loan = _to_dict(app.get("loan"))
    doc_v = _to_dict(st.get("doc_verification"))
    credit = _to_dict(st.get("credit_analysis"))
    credit_rep = _to_dict(credit.get("credit_report"))
    policy = _to_dict(st.get("policy_evaluation"))
    risk = _to_dict(st.get("risk_score"))
    human = _to_dict(st.get("human_review"))
    decision = _to_dict(st.get("decision"))

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _safe_latin1("Loan Application Assessment Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _safe_latin1(
            f"Application ID: {app.get('application_id', 'N/A')} | "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Stage: {st.get('current_stage', 'N/A')}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    def section(title: str):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_fill_color(240, 244, 248)
        pdf.cell(0, 8, _safe_latin1(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.ln(1)

    def row(label: str, value: Any):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(55, 6, _safe_latin1(f"{label}:"), new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _safe_latin1(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Applicant & Loan
    section("1. Applicant & Loan Request")
    row("Applicant Name", applicant.get("name", "N/A"))
    row("Employment", f"{applicant.get('employment_status', 'N/A')} ({applicant.get('employer_name', '') or 'N/A'}, {applicant.get('years_employed', 0)} yrs)")
    row("Annual Income", f"${float(applicant.get('annual_income', 0) or 0):,.2f}")
    row("Requested Amount", f"${float(loan.get('amount', 0) or 0):,.2f}")
    row("Loan Purpose", str(loan.get("purpose", "N/A")).replace("_", " ").title())
    row("Loan Term", f"{loan.get('term_months', 0)} months")
    pdf.ln(2)

    # Document Verification
    section("2. Document Verification")
    checks = doc_v.get("checks", [])
    row("All Verified", "Yes" if doc_v.get("all_verified") else "No")
    row("Missing Documents", ", ".join(doc_v.get("missing_documents", [])) or "None")
    if doc_v.get("verification_notes"):
        row("Notes", doc_v.get("verification_notes"))
    for chk in checks:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, _safe_latin1(f"  - {chk.get('document_type')}: {chk.get('status')} ({chk.get('details', '')})"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Financial & Credit Analysis
    section("3. Financial & Credit Analysis")
    row("Credit Score", f"{credit_rep.get('credit_score', 'N/A')} ({credit.get('credit_tier', 'N/A')})")
    row("DTI Ratio", f"{credit.get('debt_to_income_ratio', 'N/A')}%")
    row("Total Debt", f"${float(credit_rep.get('total_debt', 0) or 0):,.2f}")
    row("Monthly Debt", f"${float(credit_rep.get('monthly_debt_payments', 0) or 0):,.2f}")
    row("Utilization", f"{credit_rep.get('credit_utilization_pct', 'N/A')}%")
    if risk:
        row("Risk Score", f"{risk.get('overall_score', 'N/A')}/100 ({risk.get('risk_tier', 'N/A')})")
        row("Recommended Rate", f"{risk.get('recommended_rate', 'N/A')}%")
    pdf.ln(2)

    # Policy Evaluation
    if policy:
        section("4. Bank Policy Evaluation")
        row("Policy Outcome", policy.get("outcome", "N/A"))
        row("Summary", policy.get("summary", ""))
        for rule in policy.get("rules", []):
            status_str = "PASS" if rule.get("passed") else "FAIL"
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                0,
                5,
                _safe_latin1(f"  [{status_str}] {rule.get('rule_name')}: {rule.get('actual_value')} (Threshold: {rule.get('threshold')})"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        pdf.ln(2)

    # AI Explanation
    if st.get("ai_explanation"):
        section("5. AI Assessment Explanation")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, _safe_latin1(st.get("ai_explanation")), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

    # Human Review & Final Decision
    section("6. Human Review & Final Decision")
    if human:
        row("Reviewer", human.get("reviewer_name", "Pending"))
        row("Review Action", str(human.get("action", "pending")).upper())
        row("Review Comments", human.get("comments", ""))
    if decision:
        row("Final Decision", str(decision.get("decision", "N/A")).replace("_", " ").upper())
        row("Approved Amount", f"${float(decision.get('approved_amount', 0) or 0):,.2f}")
        row("Approved Rate", f"{decision.get('approved_rate', 0)}%")
        row("Approved Term", f"{decision.get('approved_term_months', 0)} months")
        row("Decision Summary", decision.get("decision_summary", ""))

    output = pdf.output()
    if isinstance(output, str):
        return output.encode("latin-1")
    return bytes(output)


def generate_csv_report(records: list[dict[str, Any]]) -> str:
    """Generate a CSV string from a list of application records or GraphState dicts."""
    buf = io.StringIO()
    fieldnames = [
        "application_id",
        "applicant_name",
        "annual_income",
        "employment_status",
        "loan_amount",
        "loan_purpose",
        "term_months",
        "current_stage",
        "policy_outcome",
        "final_decision",
        "updated_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    for rec in records:
        r = _to_dict(rec)
        # Support both flat DB rows and GraphState dicts
        if "application" in r and isinstance(r["application"], (dict, object)):
            app = _to_dict(r.get("application"))
            applicant = _to_dict(app.get("applicant"))
            loan = _to_dict(app.get("loan"))
            policy = _to_dict(r.get("policy_evaluation"))
            dec = _to_dict(r.get("decision"))
            row = {
                "application_id": app.get("application_id", ""),
                "applicant_name": applicant.get("name", ""),
                "annual_income": applicant.get("annual_income", ""),
                "employment_status": applicant.get("employment_status", ""),
                "loan_amount": loan.get("amount", ""),
                "loan_purpose": loan.get("purpose", ""),
                "term_months": loan.get("term_months", ""),
                "current_stage": r.get("current_stage", ""),
                "policy_outcome": policy.get("outcome", ""),
                "final_decision": dec.get("decision", ""),
                "updated_at": datetime.now().isoformat(),
            }
        else:
            row = {k: r.get(k, "") for k in fieldnames}
        writer.writerow(row)

    return buf.getvalue()
