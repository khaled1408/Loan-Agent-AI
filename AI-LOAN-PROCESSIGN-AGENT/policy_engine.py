"""Configurable Bank Policy Engine for fair, transparent loan evaluation.

Fair-lending compliance:
- Evaluates strictly financial, employment, credit, and documentation criteria.
- NEVER uses protected characteristics (gender, race, ethnicity, religion, age,
  marital status, national origin, disability, sexual orientation).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from models import (
    CreditAnalysisResult,
    DocumentVerificationResult,
    LoanApplication,
    PolicyEvaluationResult,
    PolicyOutcome,
    PolicyRuleResult,
)

# Explicitly prohibited attributes — never referenced in policy rules or scoring
PROTECTED_CHARACTERISTICS = frozenset({
    "gender",
    "sex",
    "race",
    "ethnicity",
    "religion",
    "age",
    "marital_status",
    "national_origin",
    "disability",
    "sexual_orientation",
})


class PolicyConfig(BaseModel):
    """Configurable bank underwriting policy thresholds."""
    min_annual_income: float = Field(default=30000.0, ge=0)
    max_dti_ratio: float = Field(default=43.0, ge=0, le=100)
    manual_review_dti_threshold: float = Field(default=36.0, ge=0, le=100)
    min_credit_score: int = Field(default=620, ge=300, le=850)
    preferred_credit_score: int = Field(default=700, ge=300, le=850)
    max_loan_amount: float = Field(default=1_000_000.0, gt=0)
    max_loan_to_income_ratio: float = Field(default=5.0, gt=0)
    min_employment_years: float = Field(default=0.5, ge=0)
    allow_unemployed: bool = False
    max_delinquencies_2y: int = Field(default=2, ge=0)
    allow_bankruptcies: bool = False
    require_all_documents: bool = True


def calculate_dti(monthly_debt: float, annual_income: float) -> float:
    """Compute Debt-to-Income (DTI) ratio as a percentage."""
    if annual_income <= 0:
        return 100.0
    monthly_income = annual_income / 12.0
    return round((monthly_debt / monthly_income) * 100.0, 2)


def evaluate_policy(
    application: LoanApplication,
    credit_analysis: CreditAnalysisResult | None = None,
    doc_verification: DocumentVerificationResult | None = None,
    config: PolicyConfig | None = None,
) -> PolicyEvaluationResult:
    """Evaluate a loan application against bank policy rules."""
    cfg = config or PolicyConfig()
    rules: list[PolicyRuleResult] = []
    hard_failures: list[str] = []
    soft_flags: list[str] = []
    missing_reqs: list[str] = list(application.missing_fields)

    income = application.applicant.annual_income
    loan_amount = application.loan.amount
    lti_ratio = round(loan_amount / income, 2) if income > 0 else 999.0

    # Determine DTI
    if credit_analysis is not None:
        dti = credit_analysis.debt_to_income_ratio
    else:
        dti = calculate_dti(application.applicant.existing_monthly_debt, income)

    # 1. Missing Application Fields
    if application.missing_fields:
        msg = f"Missing required application fields: {', '.join(application.missing_fields)}"
        rules.append(PolicyRuleResult(
            rule_name="Required Application Fields",
            passed=False,
            actual_value=f"{len(application.missing_fields)} missing",
            threshold="0 missing",
            severity="info",
            message=msg,
        ))
    else:
        rules.append(PolicyRuleResult(
            rule_name="Required Application Fields",
            passed=True,
            actual_value="Complete",
            threshold="0 missing",
            severity="info",
            message="All required application fields provided.",
        ))

    # 2. Required Documents
    if doc_verification is not None:
        if doc_verification.missing_documents:
            missing_reqs.extend(
                d for d in doc_verification.missing_documents if d not in missing_reqs
            )
            doc_ok = not cfg.require_all_documents
            rules.append(PolicyRuleResult(
                rule_name="Required Documents",
                passed=doc_ok,
                actual_value=f"{len(doc_verification.missing_documents)} missing",
                threshold="All required documents" if cfg.require_all_documents else "Optional",
                severity="info" if cfg.require_all_documents else "soft_flag",
                message=f"Missing documents: {', '.join(doc_verification.missing_documents)}",
            ))
            if not cfg.require_all_documents:
                soft_flags.append("Some required documents are missing")
        else:
            needs_rev = [c.document_type for c in doc_verification.checks if c.status in ("needs_review", "invalid")]
            if needs_rev:
                soft_flags.append(f"Documents need manual review: {', '.join(needs_rev)}")
                rules.append(PolicyRuleResult(
                    rule_name="Required Documents",
                    passed=False,
                    actual_value=f"{len(needs_rev)} flagged",
                    threshold="All verified",
                    severity="soft_flag",
                    message=f"Documents flagged for review: {', '.join(needs_rev)}",
                ))
            else:
                rules.append(PolicyRuleResult(
                    rule_name="Required Documents",
                    passed=True,
                    actual_value="All verified",
                    threshold="All verified",
                    severity="info",
                    message="All required documents verified.",
                ))

    # 3. Minimum Annual Income
    income_ok = income >= cfg.min_annual_income
    if not income_ok:
        msg = f"Annual income ${income:,.2f} is below minimum ${cfg.min_annual_income:,.2f}"
        hard_failures.append(msg)
    else:
        msg = f"Annual income ${income:,.2f} meets minimum ${cfg.min_annual_income:,.2f}"
    rules.append(PolicyRuleResult(
        rule_name="Minimum Annual Income",
        passed=income_ok,
        actual_value=f"${income:,.2f}",
        threshold=f">= ${cfg.min_annual_income:,.2f}",
        severity="hard_fail" if not income_ok else "info",
        message=msg,
    ))

    # 4. Employment Status & Tenure
    emp_status = application.applicant.employment_status
    emp_ok = cfg.allow_unemployed or emp_status != "unemployed"
    if not emp_ok:
        msg = "Applicant is currently unemployed"
        hard_failures.append(msg)
    else:
        msg = f"Employment status '{emp_status}' is acceptable"
    rules.append(PolicyRuleResult(
        rule_name="Employment Status",
        passed=emp_ok,
        actual_value=emp_status,
        threshold="Employed / Self-Employed / Retired",
        severity="hard_fail" if not emp_ok else "info",
        message=msg,
    ))

    if emp_status in ("employed", "self_employed"):
        tenure = application.applicant.years_employed
        tenure_ok = tenure >= cfg.min_employment_years
        if not tenure_ok:
            msg = f"Employment tenure ({tenure} yrs) is below {cfg.min_employment_years} yrs"
            soft_flags.append(msg)
        else:
            msg = f"Employment tenure ({tenure} yrs) meets minimum"
        rules.append(PolicyRuleResult(
            rule_name="Employment Tenure",
            passed=tenure_ok,
            actual_value=f"{tenure} yrs",
            threshold=f">= {cfg.min_employment_years} yrs",
            severity="soft_flag" if not tenure_ok else "info",
            message=msg,
        ))

    # 5. Loan Amount Limit
    amount_ok = loan_amount <= cfg.max_loan_amount
    if not amount_ok:
        msg = f"Requested amount ${loan_amount:,.2f} exceeds policy cap ${cfg.max_loan_amount:,.2f}"
        hard_failures.append(msg)
    else:
        msg = f"Requested amount ${loan_amount:,.2f} is within policy cap"
    rules.append(PolicyRuleResult(
        rule_name="Maximum Loan Amount",
        passed=amount_ok,
        actual_value=f"${loan_amount:,.2f}",
        threshold=f"<= ${cfg.max_loan_amount:,.2f}",
        severity="hard_fail" if not amount_ok else "info",
        message=msg,
    ))

    # 6. Loan-to-Income Ratio
    lti_ok = lti_ratio <= cfg.max_loan_to_income_ratio
    if not lti_ok:
        msg = f"Loan-to-income ratio {lti_ratio:.2f}x exceeds {cfg.max_loan_to_income_ratio:.1f}x"
        hard_failures.append(msg)
    else:
        msg = f"Loan-to-income ratio {lti_ratio:.2f}x is within limit"
    rules.append(PolicyRuleResult(
        rule_name="Loan-to-Income Ratio",
        passed=lti_ok,
        actual_value=f"{lti_ratio:.2f}x",
        threshold=f"<= {cfg.max_loan_to_income_ratio:.1f}x",
        severity="hard_fail" if not lti_ok else "info",
        message=msg,
    ))

    # 7. Debt-to-Income (DTI)
    dti_hard_ok = dti <= cfg.max_dti_ratio
    if not dti_hard_ok:
        msg = f"DTI ratio {dti:.1f}% exceeds maximum {cfg.max_dti_ratio:.1f}%"
        hard_failures.append(msg)
        rules.append(PolicyRuleResult(
            rule_name="Debt-to-Income (DTI) Limit",
            passed=False,
            actual_value=f"{dti:.1f}%",
            threshold=f"<= {cfg.max_dti_ratio:.1f}%",
            severity="hard_fail",
            message=msg,
        ))
    elif dti > cfg.manual_review_dti_threshold:
        msg = f"DTI ratio {dti:.1f}% is elevated (above {cfg.manual_review_dti_threshold:.1f}%)"
        soft_flags.append(msg)
        rules.append(PolicyRuleResult(
            rule_name="Debt-to-Income (DTI) Limit",
            passed=False,
            actual_value=f"{dti:.1f}%",
            threshold=f"<= {cfg.manual_review_dti_threshold:.1f}% (preferred)",
            severity="soft_flag",
            message=msg,
        ))
    else:
        rules.append(PolicyRuleResult(
            rule_name="Debt-to-Income (DTI) Limit",
            passed=True,
            actual_value=f"{dti:.1f}%",
            threshold=f"<= {cfg.max_dti_ratio:.1f}%",
            severity="info",
            message=f"DTI ratio {dti:.1f}% is within healthy limits.",
        ))

    # 8. Credit Score, Delinquencies & Bankruptcies
    score = None
    if credit_analysis is not None:
        score = credit_analysis.credit_report.credit_score
        delinq = credit_analysis.credit_report.delinquencies_last_2y
        bankruptcies = credit_analysis.credit_report.bankruptcies
    else:
        score = application.applicant.stated_credit_score
        delinq = 0
        bankruptcies = 0

    if score is not None:
        if score < cfg.min_credit_score:
            msg = f"Credit score {score} is below minimum {cfg.min_credit_score}"
            hard_failures.append(msg)
            rules.append(PolicyRuleResult(
                rule_name="Minimum Credit Score",
                passed=False,
                actual_value=str(score),
                threshold=f">= {cfg.min_credit_score}",
                severity="hard_fail",
                message=msg,
            ))
        elif score < cfg.preferred_credit_score:
            msg = f"Credit score {score} is below preferred {cfg.preferred_credit_score}"
            soft_flags.append(msg)
            rules.append(PolicyRuleResult(
                rule_name="Minimum Credit Score",
                passed=False,
                actual_value=str(score),
                threshold=f">= {cfg.preferred_credit_score} (preferred)",
                severity="soft_flag",
                message=msg,
            ))
        else:
            rules.append(PolicyRuleResult(
                rule_name="Minimum Credit Score",
                passed=True,
                actual_value=str(score),
                threshold=f">= {cfg.min_credit_score}",
                severity="info",
                message=f"Credit score {score} meets policy requirements.",
            ))

    if credit_analysis is not None:
        delinq_ok = delinq <= cfg.max_delinquencies_2y
        if not delinq_ok:
            msg = f"{delinq} delinquencies in last 2 years exceeds max {cfg.max_delinquencies_2y}"
            hard_failures.append(msg)
        rules.append(PolicyRuleResult(
            rule_name="Recent Delinquencies",
            passed=delinq_ok,
            actual_value=str(delinq),
            threshold=f"<= {cfg.max_delinquencies_2y}",
            severity="hard_fail" if not delinq_ok else "info",
            message=f"{delinq} delinquencies in last 2 years.",
        ))

        bk_ok = cfg.allow_bankruptcies or bankruptcies == 0
        if not bk_ok:
            msg = f"Bankruptcy on record ({bankruptcies})"
            hard_failures.append(msg)
        rules.append(PolicyRuleResult(
            rule_name="Bankruptcy History",
            passed=bk_ok,
            actual_value=str(bankruptcies),
            threshold="0" if not cfg.allow_bankruptcies else "Allowed",
            severity="hard_fail" if not bk_ok else "info",
            message="No bankruptcies on record." if bk_ok else f"Bankruptcy on record ({bankruptcies}).",
        ))

    # Determine final policy outcome
    outcome: PolicyOutcome
    if missing_reqs and (application.missing_fields or cfg.require_all_documents):
        outcome = "Requires additional information"
    elif hard_failures:
        outcome = "Does not meet requirements"
    elif soft_flags:
        outcome = "Requires manual review"
    else:
        outcome = "Meets requirements"

    summary = (
        f"Policy Outcome: {outcome}. "
        f"DTI: {dti:.1f}%, LTI: {lti_ratio:.2f}x, "
        f"Hard Failures: {len(hard_failures)}, Soft Flags: {len(soft_flags)}, "
        f"Missing Info: {len(missing_reqs)}."
    )

    return PolicyEvaluationResult(
        outcome=outcome,
        rules=rules,
        hard_failures=hard_failures,
        soft_flags=soft_flags,
        missing_requirements=missing_reqs,
        dti_ratio=dti,
        loan_to_income_ratio=lti_ratio,
        summary=summary,
    )
