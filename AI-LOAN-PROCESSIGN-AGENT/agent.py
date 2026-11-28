"""LangGraph loan processing agent with SQLite persistence and human-in-the-loop approval.

Architecture:
    intake -> doc_verify -> credit_check -> policy_eval -> ai_explanation
        -> [PAUSE: human_review] -> decision -> END

Key LangGraph concepts preserved:
1. SQLite checkpointer — state persists across process restarts (`checkpoints.db`)
2. interrupt_before — graph pauses before `human_review` node
3. State serialization — full Pydantic GraphState saved/restored
4. Thread-based resume — continue from exact pause point
5. Human-in-the-loop — human reviewer must approve/decide any final lending decision
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from database import (
    add_history_event,
    load_policy_config,
    save_review_decision,
    sync_state_to_db,
)
from llm_provider import invoke_structured_json
from models import (
    CreditAnalysisResult,
    DocumentCheck,
    DocumentVerificationResult,
    GraphState,
    HumanReview,
    LoanApplication,
    LoanDecision,
)
from policy_engine import PolicyConfig, calculate_dti, evaluate_policy
from prompts import (
    AI_EXPLANATION_PROMPT,
    CREDIT_ANALYSIS_PROMPT,
    DECISION_PROMPT,
    DOC_VERIFICATION_PROMPT,
)
from tools import REQUIRED_DOCS, run_credit_check, run_document_verification, run_risk_scoring

logger = logging.getLogger(__name__)


def _log(state: GraphState, msg: str) -> list[str]:
    """Append timestamped entry to processing log."""
    entry = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    return state.processing_log + [entry]


# ─── Node 1: Intake ─────────────────────────────────────────────────

def intake_node(state: GraphState) -> dict:
    """Validate the loan application and prepare for processing."""
    app = state.application
    if app is None:
        return {
            "current_stage": "error",
            "error_message": "No loan application provided.",
            "processing_log": _log(state, "ERROR: No loan application provided."),
        }

    logger.info(f"Intake: Application {app.application_id}")
    log = _log(
        state,
        f"Application {app.application_id} received. "
        f"Applicant: {app.applicant.name}, "
        f"Amount: ${app.loan.amount:,.2f}, Purpose: {app.loan.purpose}",
    )

    if app.loan.amount <= 0:
        return {
            "current_stage": "error",
            "error_message": "Invalid loan amount",
            "processing_log": log + [f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: Invalid loan amount"],
        }

    if app.applicant.annual_income < 0:
        return {
            "current_stage": "error",
            "error_message": "Invalid income",
            "processing_log": log + [f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: Invalid income"],
        }

    return {
        "current_stage": "document_verification",
        "processing_log": log + [f"[{datetime.now().strftime('%H:%M:%S')}] Intake validation passed."],
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 2: Document Verification ──────────────────────────────────

def _verify_with_uploaded_docs(app: LoanApplication) -> DocumentVerificationResult:
    """Build verification checks from uploaded documents if present, else simulated."""
    if not app.uploaded_documents:
        return run_document_verification(app.application_id, app.loan.purpose)

    required = REQUIRED_DOCS.get(app.loan.purpose, REQUIRED_DOCS["personal"])
    detected_types: set[str] = set()
    missing_fields_all: set[str] = set(app.missing_fields)

    for doc in app.uploaded_documents:
        for dt in doc.get("detected_doc_types", []):
            detected_types.add(dt)
        for mf in doc.get("missing_fields", []):
            missing_fields_all.add(mf)

    checks: list[DocumentCheck] = []
    missing_docs: list[str] = []
    for req in required:
        if req in detected_types or len(app.uploaded_documents) >= 1 and req in ("photo_id", "pay_stubs_3mo") and "employment_verification" in detected_types:
            checks.append(DocumentCheck(
                document_type=req,
                status="verified",
                details="Verified from uploaded application package",
            ))
        elif req in detected_types:
            checks.append(DocumentCheck(
                document_type=req,
                status="verified",
                details="Verified from uploaded document",
            ))
        else:
            checks.append(DocumentCheck(
                document_type=req,
                status="missing",
                details=f"{req} not detected in uploaded documents",
            ))
            missing_docs.append(req)

    all_ok = len(missing_docs) == 0 and len(missing_fields_all) == 0
    notes = (
        "All required documents verified from upload."
        if all_ok
        else f"{len(missing_docs)} document(s) missing; {len(missing_fields_all)} missing field(s)."
    )
    return DocumentVerificationResult(
        checks=checks,
        all_verified=all_ok,
        missing_documents=missing_docs,
        verification_notes=notes,
    )


def doc_verify_node(state: GraphState) -> dict:
    """Verify all required documents for the loan type."""
    app = state.application
    logger.info(f"Document Verification: {app.application_id}")

    doc_result = _verify_with_uploaded_docs(app)

    summary, used_llm = invoke_structured_json(
        DOC_VERIFICATION_PROMPT,
        {
            "app_id": app.application_id,
            "loan_purpose": app.loan.purpose,
            "amount": app.loan.amount,
            "doc_results": json.dumps(doc_result.model_dump(), indent=2),
        },
        preferred_provider=state.llm_provider,
        fallback_fn=lambda: {"assessment": doc_result.verification_notes},
    )
    assessment = summary.get("assessment", doc_result.verification_notes)

    verified_count = sum(1 for c in doc_result.checks if c.status == "verified")
    total = len(doc_result.checks)
    mode_tag = "LLM" if used_llm else "Fallback"
    log_entry = (
        f"Document verification ({mode_tag}): {verified_count}/{total} verified. "
        f"Missing: {len(doc_result.missing_documents)}. {assessment}"
    )

    return {
        "doc_verification": doc_result,
        "current_stage": "credit_analysis",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 3: Credit & Financial Analysis ────────────────────────────

def credit_check_node(state: GraphState) -> dict:
    """Pull credit report and analyze creditworthiness and DTI."""
    app = state.application
    logger.info(f"Credit & Financial Analysis: {app.application_id}")

    credit = run_credit_check(app.application_id, max(app.applicant.annual_income, 1.0))

    # Override with applicant-provided / document-extracted financials if supplied
    report = credit.credit_report
    if app.applicant.stated_credit_score is not None:
        report.credit_score = app.applicant.stated_credit_score
    if app.applicant.existing_monthly_debt > 0:
        report.monthly_debt_payments = app.applicant.existing_monthly_debt
    if app.applicant.existing_total_debt > 0:
        report.total_debt = app.applicant.existing_total_debt

    dti = calculate_dti(report.monthly_debt_payments, app.applicant.annual_income)
    score = report.credit_score
    if score >= 750:
        tier = "excellent"
    elif score >= 700:
        tier = "good"
    elif score >= 650:
        tier = "fair"
    elif score >= 580:
        tier = "poor"
    else:
        tier = "very_poor"

    credit = CreditAnalysisResult(
        credit_report=report,
        debt_to_income_ratio=dti,
        credit_tier=tier,
        credit_flags=credit.credit_flags,
        credit_summary=f"Score: {score} ({tier}), DTI: {dti:.1f}%, Monthly Debt: ${report.monthly_debt_payments:,.2f}",
    )

    analysis, _ = invoke_structured_json(
        CREDIT_ANALYSIS_PROMPT,
        {
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "income": app.applicant.annual_income,
            "loan_amount": app.loan.amount,
            "loan_purpose": app.loan.purpose,
            "credit_data": json.dumps(credit.model_dump(), indent=2),
        },
        preferred_provider=state.llm_provider,
        fallback_fn=lambda: {"recommendation": credit.credit_summary},
    )
    interpretation = analysis.get("recommendation", credit.credit_summary)

    log_entry = (
        f"Financial & credit analysis complete. Score: {score} ({tier}), "
        f"DTI: {dti:.1f}%. {interpretation}"
    )

    return {
        "credit_analysis": credit,
        "current_stage": "policy_evaluation",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 4: Policy Evaluation & Risk Scoring ───────────────────────

def policy_eval_node(state: GraphState) -> dict:
    """Evaluate bank policy rules and calculate comprehensive risk score."""
    app = state.application
    credit = state.credit_analysis
    doc_v = state.doc_verification
    logger.info(f"Policy Evaluation & Risk Scoring: {app.application_id}")

    policy_cfg = load_policy_config()
    policy_eval = evaluate_policy(
        application=app,
        credit_analysis=credit,
        doc_verification=doc_v,
        config=policy_cfg,
    )

    risk = run_risk_scoring(
        app_id=app.application_id,
        credit_score=credit.credit_report.credit_score,
        dti=credit.debt_to_income_ratio,
        loan_amount=app.loan.amount,
        income=app.applicant.annual_income,
        purpose=app.loan.purpose,
        property_value=app.loan.property_value,
        delinquencies=credit.credit_report.delinquencies_last_2y,
        bankruptcies=credit.credit_report.bankruptcies,
    )

    log_entry = (
        f"Policy outcome: {policy_eval.outcome}. "
        f"Risk score: {risk.overall_score}/100 ({risk.risk_tier}), "
        f"Rate: {risk.recommended_rate}%, Max approved: ${risk.max_approved_amount:,.2f}"
    )

    return {
        "policy_evaluation": policy_eval,
        "risk_score": risk,
        "current_stage": "ai_explanation",
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 5: AI Explanation (pre-Human Review) ──────────────────────

def ai_explanation_node(state: GraphState) -> dict:
    """Generate transparent AI explanation and pause for mandatory human review."""
    app = state.application
    credit = state.credit_analysis
    policy = state.policy_evaluation
    risk = state.risk_score
    doc_v = state.doc_verification

    doc_status = "All verified" if (doc_v and doc_v.all_verified) else (
        f"{len(doc_v.missing_documents) if doc_v else 0} missing documents"
    )

    def _fallback_explanation() -> dict:
        flags = policy.hard_failures + policy.soft_flags + policy.missing_requirements
        flags_text = "; ".join(flags) if flags else "No policy exceptions flagged."
        return {
            "summary": (
                f"Application {app.application_id} for {app.applicant.name} requesting "
                f"${app.loan.amount:,.2f} ({app.loan.purpose}) has been evaluated. "
                f"Policy assessment: {policy.outcome}. "
                f"Credit score is {credit.credit_report.credit_score} with DTI of {credit.debt_to_income_ratio:.1f}% "
                f"and overall risk score {risk.overall_score}/100 ({risk.risk_tier}). "
                f"Key findings: {flags_text}"
            ),
            "recommended_next_step": f"Human reviewer to make final decision (Policy: {policy.outcome}).",
        }

    exp_data, used_llm = invoke_structured_json(
        AI_EXPLANATION_PROMPT,
        {
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "loan_amount": app.loan.amount,
            "loan_purpose": app.loan.purpose,
            "term_months": app.loan.term_months,
            "income": app.applicant.annual_income,
            "credit_score": credit.credit_report.credit_score,
            "dti": credit.debt_to_income_ratio,
            "policy_outcome": policy.outcome,
            "policy_flags": ", ".join(policy.hard_failures + policy.soft_flags) or "None",
            "risk_score": risk.overall_score,
            "risk_tier": risk.risk_tier,
            "doc_status": doc_status,
        },
        preferred_provider=state.llm_provider,
        fallback_fn=_fallback_explanation,
    )

    explanation_text = exp_data.get("summary") or _fallback_explanation()["summary"]
    mode_tag = "Ollama AI" if used_llm else "Deterministic Fallback"

    return {
        "ai_explanation": explanation_text,
        "current_stage": "human_review",
        "is_paused": True,
        "pause_reason": f"Awaiting human review ({policy.outcome})",
        "processing_log": _log(state, f"AI explanation prepared ({mode_tag}). Paused for human review."),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 6: Human Review Gate ──────────────────────────────────────

def human_review_node(state: GraphState) -> dict:
    """Human-in-the-loop approval gate.

    The graph PAUSES before this node via `interrupt_before=["human_review"]`.
    A human reviewer MUST approve/decide any final lending decision.
    """
    logger.info(f"Human Review: {state.application.application_id}")
    review = state.human_review

    if review is None or review.action == "pending":
        return {
            "is_paused": True,
            "pause_reason": "Awaiting human review",
            "processing_log": _log(state, "Paused: Waiting for human reviewer."),
        }

    log_entry = f"Human review by {review.reviewer_name}: {review.action.upper()}. Comments: {review.comments}"

    if review.action == "reject":
        return {
            "current_stage": "complete",
            "is_paused": False,
            "decision": LoanDecision(
                decision="denied",
                approved_amount=0,
                approved_rate=0,
                approved_term_months=0,
                denial_reasons=[f"Rejected by reviewer {review.reviewer_name}: {review.comments}"],
                decision_summary=f"Application denied by human reviewer {review.reviewer_name}.",
            ),
            "processing_log": _log(state, log_entry),
            "checkpoint_count": state.checkpoint_count + 1,
        }

    if review.action == "request_changes":
        return {
            "is_paused": True,
            "pause_reason": f"Additional information/changes requested: {review.comments}",
            "processing_log": _log(state, log_entry),
        }

    return {
        "current_stage": "decision",
        "is_paused": False,
        "processing_log": _log(state, log_entry + " Proceeding to final recorded assessment."),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Node 7: Final Decision ─────────────────────────────────────────

def decision_node(state: GraphState) -> dict:
    """Record the final loan decision incorporating human review and policy outcome."""
    app = state.application
    risk = state.risk_score
    policy = state.policy_evaluation
    human = state.human_review
    logger.info(f"Final Decision: {app.application_id}")

    def _fallback_decision() -> dict:
        if human and human.override_decision.strip():
            ov = human.override_decision.strip().lower().replace(" ", "_")
            if ov in ("approved", "conditionally_approved", "denied", "referred_to_underwriter"):
                return LoanDecision(
                    decision=ov,
                    approved_amount=0 if ov == "denied" else app.loan.amount,
                    approved_rate=0 if ov == "denied" else risk.recommended_rate,
                    approved_term_months=0 if ov == "denied" else app.loan.term_months,
                    conditions=[f"Human override by {human.reviewer_name}"],
                    decision_summary=f"Human reviewer override: {ov}. {human.comments}",
                ).model_dump()

        if policy and policy.outcome == "Does not meet requirements" and (not human or human.action != "approve"):
            return LoanDecision(
                decision="denied",
                approved_amount=0,
                approved_rate=0,
                approved_term_months=0,
                denial_reasons=policy.hard_failures or ["Did not meet bank policy requirements"],
                decision_summary=f"Denied: {policy.summary}",
            ).model_dump()

        if risk.risk_tier in ("low", "moderate"):
            return LoanDecision(
                decision="approved",
                approved_amount=app.loan.amount,
                approved_rate=risk.recommended_rate,
                approved_term_months=app.loan.term_months,
                conditions=["Standard terms apply", f"Approved by {human.reviewer_name if human else 'Reviewer'}"],
                decision_summary=f"Approved based on {risk.risk_tier} risk profile and human review.",
            ).model_dump()

        if risk.risk_tier == "elevated":
            return LoanDecision(
                decision="conditionally_approved",
                approved_amount=risk.max_approved_amount,
                approved_rate=risk.recommended_rate,
                approved_term_months=app.loan.term_months,
                conditions=["Reduced maximum amount", "Additional verification conditions apply"],
                decision_summary="Conditionally approved at reduced amount with human review.",
            ).model_dump()

        return LoanDecision(
            decision="referred_to_underwriter",
            approved_amount=0,
            approved_rate=risk.recommended_rate,
            approved_term_months=app.loan.term_months,
            conditions=["Senior underwriting committee sign-off required"],
            decision_summary=f"Referred to senior underwriter due to {risk.risk_tier} risk tier.",
        ).model_dump()

    doc_status = "All verified" if (state.doc_verification and state.doc_verification.all_verified) else "Incomplete"
    decision_data, _ = invoke_structured_json(
        DECISION_PROMPT,
        {
            "app_id": app.application_id,
            "applicant_name": app.applicant.name,
            "loan_amount": app.loan.amount,
            "term_months": app.loan.term_months,
            "loan_purpose": app.loan.purpose,
            "doc_status": doc_status,
            "credit_tier": state.credit_analysis.credit_tier,
            "credit_score": state.credit_analysis.credit_report.credit_score,
            "dti": state.credit_analysis.debt_to_income_ratio,
            "risk_tier": risk.risk_tier,
            "risk_score": risk.overall_score,
            "recommended_rate": risk.recommended_rate,
            "max_approved": risk.max_approved_amount,
            "human_action": human.action if human else "not reviewed",
            "human_comments": human.comments if human else "none",
        },
        preferred_provider=state.llm_provider,
        fallback_fn=_fallback_decision,
    )

    try:
        decision = LoanDecision(**decision_data)
    except Exception:
        decision = LoanDecision(**_fallback_decision())

    log_entry = (
        f"FINAL DECISION: {decision.decision.upper()}. "
        f"Amount: ${decision.approved_amount:,.2f}, Rate: {decision.approved_rate}%, "
        f"Term: {decision.approved_term_months}mo. {decision.decision_summary}"
    )

    return {
        "decision": decision,
        "current_stage": "complete",
        "is_paused": False,
        "processing_log": _log(state, log_entry),
        "checkpoint_count": state.checkpoint_count + 1,
    }


# ─── Routing ─────────────────────────────────────────────────────────

def route_after_intake(state: GraphState) -> str:
    if state.current_stage == "error":
        return END
    return "doc_verify"


def route_after_human_review(state: GraphState) -> str:
    if state.current_stage == "complete":
        return END
    if state.current_stage == "decision":
        return "decision"
    return END


# ─── Build Graph ─────────────────────────────────────────────────────

def get_checkpointer(checkpoint_db: str | None = None):
    """Get SQLite checkpointer for durable state persistence across restarts."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        db_path = checkpoint_db or os.getenv("CHECKPOINT_DB", "checkpoints.db")
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return SqliteSaver(conn)
    except ImportError:
        logger.info("SQLite checkpointer not available, using MemorySaver")
        return MemorySaver()


def build_graph(checkpointer=None, checkpoint_db: str | None = None):
    """Build the loan processing LangGraph with SQLite persistence & human review pause."""
    if checkpointer is None:
        checkpointer = get_checkpointer(checkpoint_db=checkpoint_db)

    graph = StateGraph(GraphState)

    graph.add_node("intake", intake_node)
    graph.add_node("doc_verify", doc_verify_node)
    graph.add_node("credit_check", credit_check_node)
    graph.add_node("policy_eval", policy_eval_node)
    graph.add_node("ai_explanation", ai_explanation_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("decision", decision_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake, {"doc_verify": "doc_verify", END: END})
    graph.add_edge("doc_verify", "credit_check")
    graph.add_edge("credit_check", "policy_eval")
    graph.add_edge("policy_eval", "ai_explanation")
    graph.add_edge("ai_explanation", "human_review")
    graph.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {"decision": "decision", END: END},
    )
    graph.add_edge("decision", END)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"],
    )


# ─── Runner Functions ────────────────────────────────────────────────

def start_application(
    application: LoanApplication,
    thread_id: str | None = None,
    llm_provider: Literal["ollama", "gemini", "fallback"] = "ollama",
    checkpoint_db: str | None = None,
    db_path: str | None = None,
) -> dict:
    """Start processing a new loan application until the human_review pause."""
    if thread_id is None:
        thread_id = f"loan_{application.application_id}"

    graph = build_graph(checkpoint_db=checkpoint_db)
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = GraphState(
        application=application,
        llm_provider=llm_provider,
        thread_id=thread_id,
    )

    result = graph.invoke(initial_state, config=config)
    sync_state_to_db(result, db_path=db_path)
    add_history_event(
        application_id=application.application_id,
        stage=result.get("current_stage", "human_review"),
        event_type="pipeline_paused" if result.get("is_paused") else "pipeline_run",
        message=result.get("pause_reason") or "Pipeline executed",
        db_path=db_path,
    )
    return result


def resume_with_review(
    thread_id: str,
    review: HumanReview,
    checkpoint_db: str | None = None,
    db_path: str | None = None,
) -> dict:
    """Resume a paused application with human reviewer input."""
    graph = build_graph(checkpoint_db=checkpoint_db)
    config = {"configurable": {"thread_id": thread_id}}

    graph.update_state(config, {
        "human_review": review,
        "is_paused": False,
    })

    result = graph.invoke(None, config=config)
    sync_state_to_db(result, db_path=db_path)

    app_raw = result.get("application")
    app_id = app_raw.application_id if hasattr(app_raw, "application_id") else (app_raw or {}).get("application_id", "")
    if app_id:
        save_review_decision(app_id, review, db_path=db_path)
        add_history_event(
            application_id=app_id,
            stage=result.get("current_stage", "complete"),
            event_type="human_review",
            message=f"Human review ({review.action}) by {review.reviewer_name}: {review.comments}",
            db_path=db_path,
        )
    return result


def get_application_state(thread_id: str, checkpoint_db: str | None = None) -> dict | None:
    """Get the current state of an application by thread ID from SQLite checkpoint."""
    graph = build_graph(checkpoint_db=checkpoint_db)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        snapshot = graph.get_state(config)
        if snapshot and snapshot.values:
            return snapshot.values
        return None
    except Exception:
        return None
