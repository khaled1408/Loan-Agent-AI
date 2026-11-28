"""Data models for the loan application processor.

Every piece of data flowing through the LangGraph has a typed shape.
All models are Pydantic BaseModel — fully serializable for SQLite checkpointing.
This is critical: LangGraph persistence requires JSON-serializable state.
"""

from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field
from datetime import datetime


# ─── Loan Application ────────────────────────────────────────────────

class Applicant(BaseModel):
    """Loan applicant personal information."""
    name: str
    ssn_last4: str = Field(default="0000", description="Last 4 digits of SSN for identification")
    email: str = ""
    phone: str = ""
    annual_income: float = Field(ge=0, description="Annual income in USD")
    employment_status: Literal["employed", "self_employed", "unemployed", "retired"] = "employed"
    employer_name: str = ""
    years_employed: float = Field(ge=0, default=0)
    existing_monthly_debt: float = Field(ge=0, default=0.0, description="Existing monthly debt payments in USD")
    existing_total_debt: float = Field(ge=0, default=0.0, description="Existing total debt balance in USD")
    stated_credit_score: int | None = Field(default=None, ge=300, le=850, description="Credit score if provided in documents")


class LoanRequest(BaseModel):
    """The loan being requested."""
    amount: float = Field(gt=0, description="Loan amount in USD")
    purpose: Literal[
        "home_purchase", "refinance", "auto", "personal",
        "business", "education", "debt_consolidation"
    ] = "personal"
    term_months: int = Field(gt=0, le=360, description="Loan term in months")
    property_value: float = Field(ge=0, default=0, description="For home/auto loans")


class LoanApplication(BaseModel):
    """Complete loan application submitted by a borrower."""
    application_id: str
    applicant: Applicant
    loan: LoanRequest
    uploaded_documents: list[dict] = Field(default_factory=list, description="Metadata/extracted fields of uploaded documents")
    missing_fields: list[str] = Field(default_factory=list, description="Missing required fields detected during extraction")
    submitted_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ─── Document Verification ───────────────────────────────────────────

class DocumentCheck(BaseModel):
    """Result of verifying a single document."""
    document_type: str  # e.g. "pay_stub", "tax_return", "bank_statement"
    status: Literal["verified", "missing", "invalid", "needs_review"]
    details: str = ""


class DocumentVerificationResult(BaseModel):
    """Aggregated document verification outcome."""
    checks: list[DocumentCheck] = Field(default_factory=list)
    all_verified: bool = False
    missing_documents: list[str] = Field(default_factory=list)
    verification_notes: str = ""


# ─── Credit Analysis ─────────────────────────────────────────────────

class CreditReport(BaseModel):
    """Simulated credit report data."""
    credit_score: int = Field(ge=300, le=850)
    total_debt: float = Field(ge=0)
    monthly_debt_payments: float = Field(ge=0)
    credit_utilization_pct: float = Field(ge=0, le=100)
    delinquencies_last_2y: int = Field(ge=0)
    bankruptcies: int = Field(ge=0)
    open_accounts: int = Field(ge=0)
    credit_history_years: float = Field(ge=0)


class CreditAnalysisResult(BaseModel):
    """LLM-generated credit analysis."""
    credit_report: CreditReport
    debt_to_income_ratio: float = Field(ge=0, description="DTI ratio as percentage")
    credit_tier: Literal["excellent", "good", "fair", "poor", "very_poor"] = "fair"
    credit_flags: list[str] = Field(default_factory=list)
    credit_summary: str = ""


# ─── Risk Scoring ────────────────────────────────────────────────────

class RiskScore(BaseModel):
    """Comprehensive risk assessment."""
    overall_score: float = Field(ge=0, le=100, description="0=lowest risk, 100=highest risk")
    credit_risk: float = Field(ge=0, le=100)
    income_risk: float = Field(ge=0, le=100)
    collateral_risk: float = Field(ge=0, le=100)
    fraud_risk: float = Field(ge=0, le=100)
    risk_tier: Literal["low", "moderate", "elevated", "high", "critical"] = "moderate"
    risk_factors: list[str] = Field(default_factory=list)
    recommended_rate: float = Field(ge=0, description="Suggested interest rate %")
    max_approved_amount: float = Field(ge=0)
    risk_summary: str = ""


# ─── Decision ────────────────────────────────────────────────────────

class LoanDecision(BaseModel):
    """Final loan decision."""
    decision: Literal["approved", "conditionally_approved", "denied", "referred_to_underwriter"]
    approved_amount: float = Field(ge=0)
    approved_rate: float = Field(ge=0)
    approved_term_months: int = Field(ge=0)
    conditions: list[str] = Field(default_factory=list)
    denial_reasons: list[str] = Field(default_factory=list)
    decision_summary: str = ""


# ─── Human Review ────────────────────────────────────────────────────

class HumanReview(BaseModel):
    """Human reviewer's input at approval gate."""
    reviewer_name: str = ""
    action: Literal["approve", "reject", "request_changes", "pending"] = "pending"
    comments: str = ""
    reviewed_at: str = ""
    override_decision: str = ""  # If human overrides the AI decision


# ─── Policy Engine Models ────────────────────────────────────────────

PolicyOutcome = Literal[
    "Meets requirements",
    "Does not meet requirements",
    "Requires additional information",
    "Requires manual review",
]


class PolicyRuleResult(BaseModel):
    """Single policy rule evaluation result."""
    rule_name: str
    passed: bool
    actual_value: str
    threshold: str
    severity: Literal["hard_fail", "soft_flag", "info"] = "info"
    message: str = ""


class PolicyEvaluationResult(BaseModel):
    """Aggregated bank policy evaluation outcome."""
    outcome: PolicyOutcome
    rules: list[PolicyRuleResult] = Field(default_factory=list)
    hard_failures: list[str] = Field(default_factory=list)
    soft_flags: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    dti_ratio: float = 0.0
    loan_to_income_ratio: float = 0.0
    summary: str = ""


# ─── LangGraph State ─────────────────────────────────────────────────

class GraphState(BaseModel):
    """Master state for the loan processing pipeline.

    This state is FULLY SERIALIZABLE — every field is a Pydantic model
    or a primitive. This is what gets checkpointed to SQLite.

    When the graph pauses at a human approval gate, this entire state
    is serialized and stored. When resumed, it's deserialized and the
    graph continues from exactly where it stopped.
    """
    # Input
    application: LoanApplication | None = None
    llm_provider: Literal["ollama", "gemini", "fallback"] = "ollama"

    # Pipeline stage tracking
    current_stage: Literal[
        "intake",
        "document_verification",
        "credit_analysis",
        "policy_evaluation",
        "risk_scoring",
        "ai_explanation",
        "human_review",
        "decision",
        "complete",
        "error"
    ] = "intake"

    # Stage results (populated as pipeline progresses)
    doc_verification: DocumentVerificationResult | None = None
    credit_analysis: CreditAnalysisResult | None = None
    policy_evaluation: PolicyEvaluationResult | None = None
    risk_score: RiskScore | None = None
    ai_explanation: str = ""
    human_review: HumanReview | None = None
    decision: LoanDecision | None = None

    # Metadata
    processing_log: list[str] = Field(default_factory=list)
    error_message: str = ""
    is_paused: bool = False
    pause_reason: str = ""

    # Checkpoint tracking
    thread_id: str = ""
    checkpoint_count: int = 0
