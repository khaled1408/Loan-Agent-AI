"""Multi-tabbed Streamlit Dashboard for AI Loan Application Processor.

Run: streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from agent import get_application_state, resume_with_review, start_application
from database import (
    get_application,
    get_documents,
    get_history,
    init_db,
    list_applications,
    load_policy_config,
    save_document,
    save_policy_config,
)
from document_processor import process_uploaded_document
from exporter import generate_csv_report, generate_pdf_report
from llm_provider import get_available_ollama_models, get_ollama_config, is_ollama_available
from models import (
    Applicant,
    CreditAnalysisResult,
    DocumentVerificationResult,
    HumanReview,
    LoanApplication,
    LoanDecision,
    LoanRequest,
    PolicyEvaluationResult,
    RiskScore,
)
from policy_engine import PolicyConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
init_db()

# ─── Page Config ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Loan Application Processor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stage-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.78em;
        font-weight: 600;
        text-align: center;
        width: 100%;
    }
    .stage-complete { background: rgba(0,204,150,0.15); color: #00cc96; border: 1px solid #00cc96; }
    .stage-active { background: rgba(99,102,241,0.15); color: #818cf8; border: 1px solid #818cf8; }
    .stage-pending { background: rgba(100,100,100,0.15); color: #888; border: 1px solid #555; }
    .stage-paused { background: rgba(255,166,0,0.15); color: #ffa600; border: 1px solid #ffa600; }
</style>
""",
    unsafe_allow_html=True,
)


# ─── Session State Init ─────────────────────────────────────────────

if "app_state" not in st.session_state:
    st.session_state.app_state = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "ollama"
if "extracted_form_defaults" not in st.session_state:
    st.session_state.extracted_form_defaults = {}
if "uploaded_doc_records" not in st.session_state:
    st.session_state.uploaded_doc_records = []


# ─── Helpers ─────────────────────────────────────────────────────────

def _get_field(state, field, default=None):
    if state is None:
        return default
    if isinstance(state, dict):
        return state.get(field, default)
    return getattr(state, field, default)


def _coerce_model(val, cls):
    if val is None:
        return None
    if isinstance(val, cls):
        return val
    if isinstance(val, dict):
        return cls(**val)
    return val


def render_pipeline_stages(current_stage: str, is_paused: bool):
    stages = [
        ("intake", "Intake"),
        ("document_verification", "Documents"),
        ("credit_analysis", "Credit/Fin"),
        ("policy_evaluation", "Policy/Risk"),
        ("ai_explanation", "AI Explain"),
        ("human_review", "Human Review"),
        ("decision", "Decision"),
        ("complete", "Complete"),
    ]
    stage_order = [s[0] for s in stages]
    current_idx = stage_order.index(current_stage) if current_stage in stage_order else -1

    cols = st.columns(len(stages))
    for i, (stage_key, label) in enumerate(stages):
        with cols[i]:
            if i < current_idx or (current_stage == "complete" and i == len(stages) - 1):
                st.markdown(f'<div class="stage-badge stage-complete">{label}</div>', unsafe_allow_html=True)
            elif i == current_idx:
                css = "stage-paused" if is_paused else "stage-active"
                prefix = "PAUSED: " if is_paused else ""
                st.markdown(f'<div class="stage-badge {css}">{prefix}{label}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="stage-badge stage-pending">{label}</div>', unsafe_allow_html=True)


def _load_application_into_session(app_record: dict):
    thread_id = app_record["thread_id"]
    ckpt_state = get_application_state(thread_id)
    if ckpt_state:
        st.session_state.app_state = ckpt_state
    elif app_record.get("state_json"):
        st.session_state.app_state = json.loads(app_record["state_json"])
    st.session_state.thread_id = thread_id


# ─── Sidebar ─────────────────────────────────────────────────────────

st.sidebar.title("🏦 Loan Processor")
ollama_url, ollama_model = get_ollama_config()
ollama_up = is_ollama_available(ollama_url)
st.sidebar.markdown(
    f"**Local AI (Ollama):** {'🟢 Online' if ollama_up else '🟡 Offline (Fallback Ready)'}"
)
st.sidebar.caption(f"Endpoint: `{ollama_url}` | Model: `{ollama_model}`")

provider_choice = st.sidebar.selectbox(
    "AI Mode",
    ["ollama", "fallback", "gemini"],
    index=0 if ollama_up else 1,
    help="Ollama uses local LLM; Fallback uses deterministic rules/templates with zero external dependencies.",
)
st.session_state.llm_provider = provider_choice

if st.session_state.thread_id:
    st.sidebar.info(f"Active Thread: `{st.session_state.thread_id}`")

st.sidebar.markdown("---")
st.sidebar.markdown("### Architecture")
st.sidebar.markdown(
    "- **LangGraph** + `SqliteSaver` (`checkpoints.db`)\n"
    "- **interrupt_before** `human_review`\n"
    "- **RapidOCR** + PyMuPDF + python-docx\n"
    "- **SQLite** relational store (`loan_app.db`)"
)


# ─── Main Title & Tabs ───────────────────────────────────────────────

st.title("🏦 AI Loan Application Processor")
st.caption("Local-first LangGraph + SQLite checkpointing + Bank Policy Engine + Mandatory Human-in-the-Loop")

tabs = st.tabs([
    "📊 Application Overview",
    "📝 New Application",
    "⚙️ Application Processing",
    "📄 Document Verification",
    "💳 Financial Analysis",
    "👤 Human Review",
    "📚 Application History",
    "🛡️ Policy Settings",
])

apps_list = list_applications(limit=200)
active_state = st.session_state.app_state
active_app = _coerce_model(_get_field(active_state, "application"), LoanApplication)


# ─── Tab 1: Application Overview ─────────────────────────────────────

with tabs[0]:
    st.subheader("Portfolio & Pipeline Overview")
    total_apps = len(apps_list)
    paused_apps = [a for a in apps_list if a.get("is_paused")]
    approved_apps = [a for a in apps_list if a.get("final_decision") in ("approved", "conditionally_approved")]
    denied_apps = [a for a in apps_list if a.get("final_decision") == "denied"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Applications", total_apps)
    c2.metric("Awaiting Human Review", len(paused_apps))
    c3.metric("Approved / Conditional", len(approved_apps))
    c4.metric("Denied", len(denied_apps))

    st.markdown(
        """
        ```
        intake -> doc_verify -> credit_check -> policy_eval -> ai_explanation -> [PAUSE: human_review] -> decision -> END
                                                                                        |
                                                                            SQLite checkpoint (checkpoints.db)
        ```
        """
    )

    if apps_list:
        st.markdown("#### Recent Applications")
        st.dataframe(
            [
                {
                    "Application ID": a["application_id"],
                    "Applicant": a["applicant_name"],
                    "Amount ($)": f"${a['loan_amount']:,.0f}",
                    "Purpose": a["loan_purpose"],
                    "Stage": a["current_stage"],
                    "Paused": bool(a["is_paused"]),
                    "Policy Outcome": a.get("policy_outcome", ""),
                    "Final Decision": a.get("final_decision", ""),
                }
                for a in apps_list[:10]
            ],
            use_container_width=True,
        )
    else:
        st.info("No applications processed yet. Go to the **New Application** tab to submit or upload one.")


# ─── Tab 2: New Application ──────────────────────────────────────────

with tabs[1]:
    st.subheader("Submit New Loan Application")
    st.markdown("Upload supporting documents (PDF, DOCX, PNG/JPG/JPEG, TXT) to auto-extract fields via local OCR/parsing, or enter details manually.")

    uploaded_files = st.file_uploader(
        "Upload Loan Documents (PDF, DOCX, PNG, JPG, TXT)",
        type=["pdf", "docx", "png", "jpg", "jpeg", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("🔍 Extract & Analyze Uploaded Documents"):
        extracted_records = []
        merged_defaults: dict = {}
        all_missing: set[str] = set()

        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            proc = process_uploaded_document(
                raw_bytes,
                filename=uf.name,
                use_llm=(provider_choice == "ollama" and ollama_up),
                llm_provider=provider_choice,
            )
            extracted_records.append(proc.model_dump())
            for k, v in proc.extracted_fields.model_dump().items():
                if v is not None and k not in merged_defaults:
                    merged_defaults[k] = v
            all_missing.update(proc.missing_fields)

        st.session_state.uploaded_doc_records = extracted_records
        st.session_state.extracted_form_defaults = merged_defaults

        if merged_defaults:
            st.success(f"Extracted {len(merged_defaults)} field(s) from {len(uploaded_files)} document(s).")
        if all_missing:
            st.warning(f"Missing fields detected: {', '.join(sorted(all_missing))}")

    defaults = st.session_state.extracted_form_defaults

    with st.form("new_loan_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Applicant Information")
            name = st.text_input("Full Name", value=defaults.get("name") or "Jane Doe")
            ssn4 = st.text_input("SSN (Last 4)", value=defaults.get("ssn_last4") or "4532", max_chars=4)
            email = st.text_input("Email", value=defaults.get("email") or "jane.doe@example.com")
            phone = st.text_input("Phone", value=defaults.get("phone") or "555-0142")
            income = st.number_input("Annual Income ($)", value=float(defaults.get("annual_income") or 85000.0), min_value=0.0, step=1000.0)
            emp_options = ["employed", "self_employed", "unemployed", "retired"]
            emp_default = defaults.get("employment_status") if defaults.get("employment_status") in emp_options else "employed"
            employment = st.selectbox("Employment Status", emp_options, index=emp_options.index(emp_default))
            employer = st.text_input("Employer Name", value=defaults.get("employer_name") or "Acme Corp")
            years_emp = st.number_input("Years Employed", value=float(defaults.get("years_employed") or 4.0), min_value=0.0, step=0.5)

        with col_b:
            st.markdown("#### Loan & Debt Details")
            amount = st.number_input("Requested Loan Amount ($)", value=float(defaults.get("loan_amount") or 200000.0), min_value=500.0, step=5000.0)
            purpose_options = ["home_purchase", "refinance", "auto", "personal", "business", "education", "debt_consolidation"]
            purpose_default = defaults.get("loan_purpose") if defaults.get("loan_purpose") in purpose_options else "home_purchase"
            purpose = st.selectbox("Loan Purpose", purpose_options, index=purpose_options.index(purpose_default))
            term = st.number_input("Loan Term (Months)", value=int(defaults.get("term_months") or 240), min_value=6, max_value=360, step=12)
            property_val = st.number_input("Property / Collateral Value ($)", value=float(defaults.get("property_value") or 280000.0), min_value=0.0, step=5000.0)
            existing_monthly_debt = st.number_input("Existing Monthly Debt ($)", value=float(defaults.get("existing_monthly_debt") or 0.0), min_value=0.0, step=100.0)
            existing_total_debt = st.number_input("Existing Total Debt ($)", value=float(defaults.get("existing_total_debt") or 0.0), min_value=0.0, step=1000.0)
            stated_score = st.number_input("Stated Credit Score (0 = pull from bureau)", value=int(defaults.get("credit_score") or 0), min_value=0, max_value=850, step=10)

        submitted = st.form_submit_button("🚀 Submit & Run Pipeline", use_container_width=True)

    if submitted:
        app_id = f"LOAN-{uuid.uuid4().hex[:8].upper()}"
        thread_id = f"loan_{app_id}"
        doc_records = st.session_state.uploaded_doc_records
        missing_fields = []
        if doc_records:
            # Re-check missing fields against submitted form values
            if not name.strip():
                missing_fields.append("name")
            if income <= 0:
                missing_fields.append("annual_income")

        application = LoanApplication(
            application_id=app_id,
            applicant=Applicant(
                name=name,
                ssn_last4=ssn4 or "0000",
                email=email,
                phone=phone,
                annual_income=income,
                employment_status=employment,
                employer_name=employer,
                years_employed=years_emp,
                existing_monthly_debt=existing_monthly_debt,
                existing_total_debt=existing_total_debt,
                stated_credit_score=stated_score if stated_score >= 300 else None,
            ),
            loan=LoanRequest(
                amount=amount,
                purpose=purpose,
                term_months=int(term),
                property_value=property_val,
            ),
            uploaded_documents=doc_records,
            missing_fields=missing_fields,
        )

        with st.status("Running LangGraph Loan Pipeline...", expanded=True) as status:
            t0 = time.time()
            result = start_application(application, thread_id=thread_id, llm_provider=provider_choice)
            for doc in doc_records:
                save_document(
                    application_id=app_id,
                    filename=doc["filename"],
                    file_type=doc["file_type"],
                    raw_text=doc["raw_text"],
                    extracted_fields=doc["extracted_fields"],
                    missing_fields=doc["missing_fields"],
                    detected_doc_types=doc.get("detected_doc_types", []),
                    ocr_used=doc.get("ocr_used", False),
                )
            elapsed = time.time() - t0
            st.session_state.app_state = result
            st.session_state.thread_id = thread_id
            status.update(label=f"Pipeline paused at Human Review ({elapsed:.1f}s)", state="complete")
        st.success(f"Application `{app_id}` processed and checkpointed! Switch to **Application Processing**, **Financial Analysis**, or **Human Review**.")


# ─── Tab 3: Application Processing ───────────────────────────────────

with tabs[2]:
    st.subheader("Application Processing & Checkpoint State")
    col_r1, col_r2 = st.columns([3, 1])
    with col_r1:
        resume_tid = st.text_input("Load / Resume by Thread ID", value=st.session_state.thread_id or "")
    with col_r2:
        st.write("")
        if st.button("🔄 Load Thread", use_container_width=True) and resume_tid.strip():
            loaded = get_application_state(resume_tid.strip())
            if loaded:
                st.session_state.app_state = loaded
                st.session_state.thread_id = resume_tid.strip()
                st.rerun()
            else:
                st.error(f"No checkpoint found for thread `{resume_tid}`.")

    if active_state and active_app:
        curr_stage = _get_field(active_state, "current_stage", "intake")
        is_paused = bool(_get_field(active_state, "is_paused", False))
        render_pipeline_stages(curr_stage, is_paused)
        st.markdown("---")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Application ID", active_app.application_id)
        m2.metric("Applicant", active_app.applicant.name)
        m3.metric("Loan Amount", f"${active_app.loan.amount:,.0f}")
        m4.metric("Checkpoints", _get_field(active_state, "checkpoint_count", 0))
        m5.metric("Paused", "Yes" if is_paused else "No")

        log = _get_field(active_state, "processing_log", [])
        if log:
            st.markdown("#### Processing Timeline")
            for entry in log:
                st.code(entry, language=None)
    else:
        st.info("No active application loaded. Submit one in **New Application** or load one from **Application History**.")


# ─── Tab 4: Document Verification ────────────────────────────────────

with tabs[3]:
    st.subheader("Document Verification & OCR Results")
    if active_state and active_app:
        doc_v = _coerce_model(_get_field(active_state, "doc_verification"), DocumentVerificationResult)
        if doc_v:
            c1, c2, c3 = st.columns(3)
            verified_cnt = sum(1 for c in doc_v.checks if c.status == "verified")
            c1.metric("Verified Checks", f"{verified_cnt}/{len(doc_v.checks)}")
            c2.metric("Missing Documents", len(doc_v.missing_documents))
            c3.metric("All Verified", "Yes" if doc_v.all_verified else "No")

            for chk in doc_v.checks:
                icon = {"verified": "✅", "missing": "❌", "needs_review": "⚠️", "invalid": "🚫"}.get(chk.status, "❓")
                st.markdown(f"{icon} **{chk.document_type}** (`{chk.status}`): {chk.details}")

        db_docs = get_documents(active_app.application_id)
        if db_docs:
            st.markdown("#### Uploaded Documents & Extracted Text")
            for d in db_docs:
                with st.expander(f"📎 {d['filename']} ({d['file_type'].upper()} | OCR: {'Yes' if d['ocr_used'] else 'No'})"):
                    st.json(d["extracted_fields"])
                    if d["missing_fields"]:
                        st.warning(f"Missing fields: {', '.join(d['missing_fields'])}")
                    st.text_area("Extracted Text", value=d["raw_text"], height=160, key=f"doc_txt_{d['id']}")
    else:
        st.info("No active application selected.")


# ─── Tab 5: Financial Analysis ───────────────────────────────────────

with tabs[4]:
    st.subheader("Financial, Credit, Policy & Risk Analysis")
    if active_state and active_app:
        credit = _coerce_model(_get_field(active_state, "credit_analysis"), CreditAnalysisResult)
        policy = _coerce_model(_get_field(active_state, "policy_evaluation"), PolicyEvaluationResult)
        risk = _coerce_model(_get_field(active_state, "risk_score"), RiskScore)
        ai_exp = _get_field(active_state, "ai_explanation", "")

        if credit:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Credit Score", credit.credit_report.credit_score)
            c2.metric("Credit Tier", credit.credit_tier.title())
            c3.metric("DTI Ratio", f"{credit.debt_to_income_ratio:.1f}%")
            c4.metric("Monthly Debt", f"${credit.credit_report.monthly_debt_payments:,.2f}")

        if policy:
            st.markdown("#### 🛡️ Bank Policy Evaluation")
            outcome_color = {
                "Meets requirements": "success",
                "Requires manual review": "warning",
                "Requires additional information": "info",
                "Does not meet requirements": "error",
            }.get(policy.outcome, "info")
            getattr(st, outcome_color)(f"**Policy Outcome:** {policy.outcome} — {policy.summary}")
            st.dataframe(
                [
                    {
                        "Rule": r.rule_name,
                        "Status": "✅ Pass" if r.passed else "❌ Flag/Fail",
                        "Actual": r.actual_value,
                        "Threshold": r.threshold,
                        "Severity": r.severity,
                        "Message": r.message,
                    }
                    for r in policy.rules
                ],
                use_container_width=True,
            )

        if risk:
            st.markdown("#### ⚠️ Risk Breakdown")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Overall Risk", f"{risk.overall_score}/100")
            r2.metric("Risk Tier", risk.risk_tier.title())
            r3.metric("Recommended Rate", f"{risk.recommended_rate}%")
            r4.metric("Max Approved", f"${risk.max_approved_amount:,.0f}")

            fig = go.Figure(
                go.Bar(
                    x=[risk.credit_risk, risk.income_risk, risk.collateral_risk, risk.fraud_risk],
                    y=["Credit", "Income", "Collateral", "Fraud"],
                    orientation="h",
                    marker_color=["#ef4444" if v > 60 else "#ffa600" if v > 35 else "#00cc96"
                                  for v in [risk.credit_risk, risk.income_risk, risk.collateral_risk, risk.fraud_risk]],
                )
            )
            fig.update_layout(height=240, xaxis_range=[0, 100], title="Risk Dimensions (0-100)")
            st.plotly_chart(fig, use_container_width=True)

        if ai_exp:
            st.markdown("#### 🤖 AI Assessment Explanation")
            st.info(ai_exp)
    else:
        st.info("No active application selected.")


# ─── Tab 6: Human Review ─────────────────────────────────────────────

with tabs[5]:
    st.subheader("Mandatory Human-in-the-Loop Review")
    paused_list = [a for a in apps_list if a.get("is_paused")]
    if paused_list:
        st.markdown(f"**{len(paused_list)} application(s) awaiting human review:**")
        selected_pause = st.selectbox(
            "Select Paused Application",
            paused_list,
            format_func=lambda a: f"{a['application_id']} — {a['applicant_name']} (${a['loan_amount']:,.0f})",
        )
        if st.button("Load Selected Paused Application"):
            _load_application_into_session(selected_pause)
            st.rerun()

    if active_state and active_app:
        curr_stage = _get_field(active_state, "current_stage", "")
        is_paused = bool(_get_field(active_state, "is_paused", False))
        decision = _coerce_model(_get_field(active_state, "decision"), LoanDecision)

        if is_paused and curr_stage == "human_review":
            st.warning(f"⏸️ Application `{active_app.application_id}` is PAUSED for human decision.")
            with st.form("human_review_form"):
                reviewer_name = st.text_input("Reviewer Name", value="Senior Underwriter")
                action = st.radio(
                    "Decision",
                    ["approve", "reject", "request_changes"],
                    format_func=lambda x: {
                        "approve": "✅ Approve — proceed to final recorded decision",
                        "reject": "❌ Reject — deny application",
                        "request_changes": "🔄 Request Changes / Additional Info",
                    }[x],
                )
                comments = st.text_area("Reviewer Comments", placeholder="Enter underwriting rationale...")
                override = st.selectbox(
                    "Override Final Decision (Optional)",
                    ["", "approved", "conditionally_approved", "denied", "referred_to_underwriter"],
                )
                submit_rev = st.form_submit_button("📝 Submit Human Decision & Resume", use_container_width=True)

            if submit_rev:
                review = HumanReview(
                    reviewer_name=reviewer_name,
                    action=action,
                    comments=comments,
                    reviewed_at=datetime.now().isoformat(),
                    override_decision=override,
                )
                resumed = resume_with_review(st.session_state.thread_id, review)
                st.session_state.app_state = resumed
                st.success("Human review recorded and pipeline resumed!")
                st.rerun()
        elif decision:
            st.success(f"Final Decision Recorded: **{decision.decision.replace('_', ' ').upper()}**")
            st.write(decision.decision_summary)
        else:
            st.info(f"Current stage is `{curr_stage}` (paused={is_paused}).")
    else:
        st.info("No active application loaded.")


# ─── Tab 7: Application History & Exports ────────────────────────────

with tabs[6]:
    st.subheader("Application History & Report Exports")
    if apps_list:
        csv_all = generate_csv_report(apps_list)
        st.download_button(
            "📥 Export All Applications (CSV)",
            data=csv_all,
            file_name="loan_applications_history.csv",
            mime="text/csv",
        )

        selected_hist = st.selectbox(
            "Select Application to Inspect or Export",
            apps_list,
            format_func=lambda a: f"{a['application_id']} | {a['applicant_name']} | {a['current_stage']} | {a.get('final_decision') or 'Pending'}",
        )
        col_h1, col_h2, col_h3 = st.columns(3)
        with col_h1:
            if st.button("Load into Active View", use_container_width=True):
                _load_application_into_session(selected_hist)
                st.success(f"Loaded `{selected_hist['application_id']}`")
                st.rerun()

        rec_state = json.loads(selected_hist["state_json"]) if selected_hist.get("state_json") else None
        if rec_state:
            with col_h2:
                pdf_bytes = generate_pdf_report(rec_state)
                st.download_button(
                    "📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"{selected_hist['application_id']}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with col_h3:
                csv_single = generate_csv_report([rec_state])
                st.download_button(
                    "📊 Download CSV Report",
                    data=csv_single,
                    file_name=f"{selected_hist['application_id']}_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        hist_events = get_history(selected_hist["application_id"])
        if hist_events:
            st.markdown("#### Audit & Processing History")
            st.dataframe(hist_events, use_container_width=True)
    else:
        st.info("No application history in SQLite yet.")


# ─── Tab 8: Policy Settings ──────────────────────────────────────────

with tabs[7]:
    st.subheader("Bank Policy Engine Configuration")
    st.caption("Fair-lending compliant: strictly financial, credit, employment, and documentation rules. Protected characteristics are never used.")
    current_cfg = load_policy_config()

    with st.form("policy_settings_form"):
        p1, p2 = st.columns(2)
        with p1:
            min_income = st.number_input("Minimum Annual Income ($)", value=float(current_cfg.min_annual_income), min_value=0.0, step=5000.0)
            max_dti = st.slider("Max DTI Ratio (%)", min_value=10.0, max_value=80.0, value=float(current_cfg.max_dti_ratio), step=1.0)
            manual_dti = st.slider("Manual Review DTI Threshold (%)", min_value=10.0, max_value=70.0, value=float(current_cfg.manual_review_dti_threshold), step=1.0)
            min_score = st.slider("Minimum Credit Score", min_value=300, max_value=850, value=int(current_cfg.min_credit_score), step=10)
            pref_score = st.slider("Preferred Credit Score", min_value=300, max_value=850, value=int(current_cfg.preferred_credit_score), step=10)
        with p2:
            max_loan = st.number_input("Maximum Loan Amount ($)", value=float(current_cfg.max_loan_amount), min_value=1000.0, step=25000.0)
            max_lti = st.number_input("Max Loan-to-Income Ratio (x)", value=float(current_cfg.max_loan_to_income_ratio), min_value=1.0, step=0.5)
            min_emp_yrs = st.number_input("Min Employment Tenure (Years)", value=float(current_cfg.min_employment_years), min_value=0.0, step=0.5)
            allow_unemp = st.checkbox("Allow Unemployed Applicants", value=bool(current_cfg.allow_unemployed))
            require_docs = st.checkbox("Require All Documents", value=bool(current_cfg.require_all_documents))

        save_btn = st.form_submit_button("💾 Save Policy Settings", use_container_width=True)

    if save_btn:
        new_cfg = PolicyConfig(
            min_annual_income=min_income,
            max_dti_ratio=max_dti,
            manual_review_dti_threshold=manual_dti,
            min_credit_score=min_score,
            preferred_credit_score=pref_score,
            max_loan_amount=max_loan,
            max_loan_to_income_ratio=max_lti,
            min_employment_years=min_emp_yrs,
            allow_unemployed=allow_unemp,
            require_all_documents=require_docs,
        )
        save_policy_config(new_cfg)
        st.success("Policy settings saved to SQLite!")
