# 🏦 Loan Application Processor Agent

Agentic AI Engineer Blueprint

> A production-grade LLM-powered loan review pipeline with **human-in-the-loop approval gates** and **SQLite state persistence**. Submit an application, it auto-processes through 5 AI stages, pauses for human review, then continues to a final decision — all without losing state if the server crashes.

---

## 🎯 **What This Does (In Plain English)**

You submit a loan application. The AI:

1. ✅ **Checks documents** → "Do we have pay stubs, tax returns, ID?"
2. 💳 **Pulls credit** → "Credit score is 720, DTI is 28%"
3. 📊 **Calculates risk** → "Overall risk: 35/100 (moderate), recommend 6.5% rate"
4. ⏸️ **Pauses** → "Jane, please review this application"
5. 👤 **Human decides** → "Approved. Set to $200k at 6.25%"
6. ✍️ **Finalizes** → "Loan approved. $200,000 at 6.25% for 360 months"

**The Magic:** If your server crashes during step 3, restart it later → it picks up exactly where it left off.

---

## 🏗️ **Architecture at a Glance**

```
Loan Application
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  INTAKE (Validate application structure)                │
│  ✓ Check: Applicant name, income, loan amount exist     │
└─────────────────────────────────────────────────────────┘
       │ checkpoint saved to SQLite
       ▼
┌─────────────────────────────────────────────────────────┐
│  DOCUMENT VERIFICATION (Simulated service)              │
│  ✓ Check: Pay stubs, tax returns, bank statements, ID   │
│  ← LLM: "Summarize document status"                     │
└─────────────────────────────────────────────────────────┘
       │ checkpoint saved to SQLite
       ▼
┌─────────────────────────────────────────────────────────┐
│  CREDIT ANALYSIS (Simulated credit bureau)              │
│  ✓ Pull: Credit score, debt, utilization, delinquencies │
│  ← LLM: "Is this applicant creditworthy?"               │
└─────────────────────────────────────────────────────────┘
       │ checkpoint saved to SQLite
       ▼
┌─────────────────────────────────────────────────────────┐
│  RISK SCORING (Simulated risk model)                    │
│  ✓ Calculate: Credit risk, income risk, collateral risk │
│  ← LLM: "Explain this applicant's risk profile"         │
└─────────────────────────────────────────────────────────┘
       │ checkpoint saved to SQLite
       ▼
┌─────────────────────────────────────────────────────────┐
│  ⏸️ HUMAN REVIEW (PAUSED - WAITING FOR HUMAN)           │
│  ✓ State: Entire application + all analysis saved       │
│  ✓ Waiting: Jane logs in, reads analysis, clicks OK     │
└─────────────────────────────────────────────────────────┘
       │ checkpoint saved to SQLite + human decision
       ▼
┌─────────────────────────────────────────────────────────┐
│  DECISION (Make final loan decision)                    │
│  ← LLM: "Given all this + human approval, approve loan" │
│  ✓ Output: Loan approved, $200k at 6.25%, 360 months    │
└─────────────────────────────────────────────────────────┘
       │
       ▼
    COMPLETE
```

Every step saves state to SQLite so you can stop, restart, and pick up exactly where you left off.

---

## 🧠 **Key Concepts Explained**

### **1. State Serialization**
Every piece of data flowing through the pipeline is a **Pydantic model** — fully JSON-serializable:

```python
# Example: GraphState (what gets saved to SQLite)
{
  "application": {
    "application_id": "LOAN-123",
    "applicant": {"name": "Jane", "ssn_last4": "5678", "annual_income": 90000},
    "loan": {"amount": 250000, "purpose": "home_purchase", "term_months": 360}
  },
  "doc_verification": {
    "all_verified": false,
    "missing_documents": ["employment_verification"],
    "checks": [...]
  },
  "credit_analysis": {
    "credit_report": {...},
    "debt_to_income_ratio": 28.5,
    "credit_tier": "good",
    "credit_flags": ["High credit utilization above 50%"]
  },
  "risk_score": {
    "overall_score": 35.7,
    "risk_tier": "moderate",
    "recommended_rate": 6.5,
    "max_approved_amount": 250000
  },
  "current_stage": "human_review",
  "is_paused": true
}
```

When paused, this entire object is serialized to JSON and saved to `checkpoints.db` (SQLite). When resumed hours later, it's deserialized back and the pipeline continues.

### **2. interrupt_before Pattern**
LangGraph feature that auto-pauses the graph:

```python
graph = workflow.compile(
    checkpointer=SqliteSaver(db_connection),
    interrupt_before=["human_review"]  # Pause HERE
)

# When you call graph.invoke(...):
# - Runs: intake → doc_verify → credit → risk
# - Stops: Before human_review
# - Saves: Entire state to SQLite
# - Waits: For you to call graph.invoke(None) again
```

### **3. Thread-Based Isolation**
Each loan application is a separate "thread":

```python
config = {"configurable": {"thread_id": "loan_ABC123"}}
result = graph.invoke(application, config=config)
# This application's state is saved to checkpoints.db under thread "loan_ABC123"

# Later, resume this specific application:
result = graph.invoke(None, config={"configurable": {"thread_id": "loan_ABC123"}})
```

Multiple loans can be in-flight simultaneously, each with its own checkpoint.

### **4. LLM Provider Fallback**
Smart detection of available LLM:

```python
get_llm() attempts:
  1. Ollama (http://localhost:11434)
     ✓ Local, free, no API key needed
     ✓ Download: ollama pull llama3.1:8b
  2. Google Gemini (cloud fallback)
     ✓ Free tier available
     ✓ Requires: GOOGLE_API_KEY in .env
```

---

## 📁 **Project Structure & File Purposes**

```
Market-Intelligence-Agent/
│
├── src/                          ← Core application code
│   ├── __init__.py               ← Package metadata
│   │   └─ Version: 1.0.0
│   │
│   ├── models.py  ⭐             ← Pydantic models (DATA CONTRACTS)
│   │   ├─ Applicant              ← Personal info (name, SSN, income, employment)
│   │   ├─ LoanRequest            ← Loan details (amount, purpose, term, property)
│   │   ├─ LoanApplication        ← Full app (Applicant + LoanRequest)
│   │   ├─ DocumentVerificationResult
│   │   ├─ CreditReport & CreditAnalysisResult
│   │   ├─ RiskScore
│   │   ├─ LoanDecision
│   │   ├─ HumanReview
│   │   └─ GraphState             ← MASTER STATE (everything, gets checkpointed)
│   │
│   ├── llm_provider.py           ← LLM Factory (Ollama → Gemini fallback)
│   │   └─ get_llm()              ← Returns ChatOllama or ChatGoogleGenerativeAI
│   │
│   ├── tools.py  ⭐              ← Simulated APIs
│   │   ├─ verify_documents()     ← Check required docs
│   │   ├─ pull_credit_report()   ← Simulate credit bureau
│   │   └─ calculate_risk_score() ← Simulate risk model
│   │
│   ├── prompts.py  ⭐            ← LLM Prompt Templates
│   │   ├─ DOC_VERIFICATION_PROMPT
│   │   ├─ CREDIT_ANALYSIS_PROMPT
│   │   ├─ RISK_ASSESSMENT_PROMPT
│   │   └─ DECISION_PROMPT
│   │
│   └── agent.py                  ← LangGraph Workflow [MISSING - build this]
│       └─ build_graph()
│       └─ start_application()
│       └─ resume_with_review()
│
├── tests/
│   └── test_processor.py         ← Unit + Integration Tests
│       ├─ TestModels            ← Pydantic serialization
│       ├─ TestTools             ← Tool determinism & output shape
│       └─ TestIntegration       ← Full pipeline (requires LLM)
│
├── app.py                        ← Streamlit Dashboard [MISSING - build this]
│   ├─ Submit loan form
│   ├─ Show pipeline status
│   ├─ Display analysis (docs, credit, risk)
│   ├─ "Pause at Review" button
│   ├─ Human approve/reject
│   └─ Resume + show final decision
│
├── .env                          ← Configuration (NOT in git)
│   ├─ LLM_PROVIDER=ollama
│   ├─ OLLAMA_BASE_URL=http://localhost:11434
│   ├─ OLLAMA_MODEL=llama3.1:8b
│   ├─ GOOGLE_API_KEY=...         ← Optional fallback
│   └─ DATABASE_PATH=checkpoints.db
│
├── .env.example                  ← Template (check into git)
├── requirements.txt              ← Dependencies
├── pyproject.toml                ← Pytest config
├── _gitignore (.gitignore)       ← Git ignore patterns
└── README.md                     ← This file
```

---

## 🔑 **File-by-File Breakdown**

### **models.py** (160 lines)
Defines Pydantic models — typed data contracts for every stage.

**Why Pydantic?**
- Every field is typed (no `any`)
- Automatic validation (e.g., `credit_score: int = Field(ge=300, le=850)`)
- Serializes to JSON automatically (critical for SQLite checkpoints)
- Deserializes from JSON automatically (critical for resuming)

**Key Classes:**
```python
Applicant              ← name, ssn_last4, annual_income, employment_status, employer_name
LoanRequest           ← amount, purpose, term_months, property_value
LoanApplication       ← application_id, applicant, loan, submitted_at

DocumentCheck         ← document_type, status (verified|missing|invalid), details
DocumentVerificationResult ← checks[], all_verified, missing_documents[], notes

CreditReport          ← credit_score, total_debt, monthly_debt_payments, utilization, delinquencies
CreditAnalysisResult  ← credit_report, dti_ratio, credit_tier, credit_flags[]

RiskScore             ← overall_score (0-100), 4 risk dimensions, risk_tier, recommended_rate
LoanDecision          ← decision, approved_amount, approved_rate, approved_term, conditions[]

HumanReview           ← reviewer_name, action (approve|reject|request_changes), comments

GraphState ⭐          ← MASTER (all above + processing_log, is_paused, current_stage)
```

### **llm_provider.py** (70 lines)
Factory pattern for LLM selection.

**How it works:**
```python
from src.llm_provider import get_llm

llm = get_llm()  # Automatically:
                 # 1. Tries http://localhost:11434 (Ollama)
                 #    If running: ChatOllama(model="llama3.1:8b")
                 # 2. Falls back to GOOGLE_API_KEY (Gemini)
                 #    If set: ChatGoogleGenerativeAI(model="gemini-2.0-flash")
                 # 3. Raises RuntimeError if neither available

response = llm.invoke([HumanMessage("Analyze this credit report...")])
```

**Setup:**
```bash
# Option 1: Ollama (Recommended)
ollama serve                  # Terminal 1 (leaves running)
ollama pull llama3.1:8b       # Download model (~6GB)
# Terminal 2: streamlit run app.py  ← Will auto-detect

# Option 2: Gemini (Fallback)
export GOOGLE_API_KEY="your_key_here"
streamlit run app.py          ← Will use Gemini if Ollama unavailable
```

### **tools.py** (280 lines)
3 simulated APIs that the graph calls.

**Tool 1: verify_documents(app_id, loan_purpose)**
```python
# Input:  application_id="LOAN-123", loan_purpose="home_purchase"
# Output: DocumentVerificationResult
#   ├─ checks[] = [
#   │    {document_type: "pay_stubs_3mo", status: "verified", details: "..."},
#   │    {document_type: "tax_returns_2y", status: "verified", details: "..."},
#   │    {document_type: "employment_verification", status: "missing", details: "..."},
#   │    ...
#   │  ]
#   ├─ all_verified = false
#   └─ missing_documents = ["employment_verification"]

# Key feature: DETERMINISTIC per app_id
# Same input → Always same output (good for testing)
```

**Tool 2: pull_credit_report(app_id, annual_income)**
```python
# Input:  application_id="LOAN-123", annual_income=90000
# Output: CreditAnalysisResult
#   ├─ credit_report = {
#   │    credit_score: 720,          ← Generated from Gaussian(μ=700, σ=80)
#   │    total_debt: 42500,
#   │    monthly_debt_payments: 1200,
#   │    credit_utilization_pct: 35,
#   │    delinquencies_last_2y: 0,
#   │    bankruptcies: 0,
#   │    open_accounts: 8,
#   │    credit_history_years: 12
#   │  }
#   ├─ debt_to_income_ratio: 16.0%  ← (monthly_debt / monthly_income) * 100
#   ├─ credit_tier: "good"          ← Derived from score
#   └─ credit_flags: [...]          ← Derived from DTI, utilization, delinquencies

# Correlation: Credit score and debt/delinquencies are realistic
# (Higher score → Lower debt → Fewer delinquencies)
```

**Tool 3: calculate_risk_score(...7 params...)**
```python
# Input:
#   - credit_score: 720
#   - dti_ratio: 16.0
#   - loan_amount: 250000
#   - annual_income: 90000
#   - loan_purpose: "home_purchase"
#   - property_value: 320000
#   - delinquencies: 0
#   - bankruptcies: 0
#
# Output: RiskScore
#   ├─ credit_risk: 28.6       ← (850 - 720) / 5.5
#   ├─ income_risk: 15.2       ← Based on DTI thresholds
#   ├─ collateral_risk: 12.4   ← Based on LTV (loan/property)
#   ├─ fraud_risk: 3.8         ← Base + adjustments
#   ├─ overall_score: 35.7     ← Weighted average
#   ├─ risk_tier: "moderate"   ← Derived from overall_score
#   ├─ recommended_rate: 6.5%  ← Base (5.5%) + risk premium
#   ├─ max_approved_amount: 250000  ← Full amount for moderate risk
#   └─ risk_factors: ["No significant risk factors identified"]
```

### **prompts.py** (150 lines)
4 LangChain prompt templates — one per LLM stage.

**Pattern:** Each prompt:
1. Has a **system message** defining the LLM's role
2. Requests **JSON-only output** (no markdown, no explanations)
3. Specifies exact JSON schema for parsing

**Template 1: DOC_VERIFICATION_PROMPT**
```python
system: """You are a loan document specialist. Given document verification results,
provide a clear assessment of the application's documentation status.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{
    "assessment": "<2 sentence summary>",
    "can_proceed": <true/false>,
    "conditions": ["<any conditions needed to proceed>"],
    "risk_notes": "<any documentation-related risk concerns>"
}"""

human: """Application {app_id} ({loan_purpose} loan for ${amount:,.2f}):

Document verification results:
{doc_results}

Provide your assessment as JSON only."""
```

**Template 2: CREDIT_ANALYSIS_PROMPT**
```python
# LLM analyzes credit tier, flags, creditworthiness
# Input: Credit score, DTI, payment history, utilization
# Output JSON: creditworthiness, strengths, concerns, recommendation
```

**Template 3: RISK_ASSESSMENT_PROMPT**
```python
# LLM explains risk profile, mitigating factors, preliminary decision
# Input: All prior scores (credit/income/collateral/fraud)
# Output JSON: risk_explanation, preliminary_decision, needs_human_review
```

**Template 4: DECISION_PROMPT**
```python
# LLM makes FINAL decision: approve/deny/conditional
# Input: Everything above + human review decision (if any)
# Output JSON: decision, approved_amount, approved_rate, conditions, denial_reasons
```

### **test_processor.py** (280 lines)
Tests organized in 3 classes.

**TestModels** (10 tests)
- Validates Pydantic models accept valid data
- Validates models reject invalid data (e.g., credit_score > 850)
- Tests serialization/deserialization round-trip
- Tests full GraphState serialization (this is critical for checkpointing)

**TestTools** (6 tests)
- Verifies each tool returns correct structure
- Verifies tools are deterministic (same input → same output)
- Verifies tool output varies by input (e.g., more docs for home purchase)

**TestIntegration** (2 tests, marked `@pytest.mark.integration`)
- Tests full pipeline end-to-end with real LLM
- Tests pause/resume flow: start → pause at human_review → resume with approval → complete

**How to run:**
```bash
# Unit tests only (no LLM needed, ~5 seconds)
pytest tests/ -v -m "not integration"

# All tests including integration (requires Ollama/Gemini, ~30 seconds)
pytest tests/ -v -m integration

# Specific test class
pytest tests/test_processor.py::TestModels -v
```

### **app.py** (MISSING - You Need to Build This)
Streamlit dashboard for the pipeline.

**Basic structure:**
```python
import streamlit as st
from src.models import LoanApplication, Applicant, LoanRequest, HumanReview
from src.agent import build_graph, start_application, resume_with_review

st.title("🏦 Loan Application Processor")

# 1. Sidebar: Configuration
st.sidebar.header("Configuration")
llm_provider = st.sidebar.radio("LLM Provider", ["ollama", "gemini"])
thread_id = st.sidebar.text_input("Thread ID (for resuming)", value="default_thread")

# 2. Main: Loan Application Form
st.header("Submit Loan Application")
with st.form("loan_form"):
    # Applicant Section
    st.subheader("Applicant Information")
    name = st.text_input("Full Name", value="Jane Doe")
    ssn_last4 = st.text_input("SSN (Last 4 digits)", value="1234")
    annual_income = st.number_input("Annual Income ($)", value=90000, min_value=1)
    employment = st.selectbox("Employment Status", ["employed", "self_employed", "retired"])
    
    # Loan Section
    st.subheader("Loan Request")
    loan_amount = st.number_input("Loan Amount ($)", value=250000, min_value=1)
    loan_purpose = st.selectbox("Loan Purpose", 
        ["home_purchase", "refinance", "auto", "personal", "business", "education"])
    term_months = st.number_input("Term (months)", value=360, min_value=12, max_value=360)
    property_value = st.number_input("Property Value ($, if applicable)", value=320000, min_value=0)
    
    submitted = st.form_submit_button("▶ Start Processing", use_container_width=True)

# 3. Pipeline Execution
if submitted:
    st.subheader("Processing Pipeline")
    progress_bar = st.progress(0)
    status_container = st.container()
    
    # Create application object
    applicant = Applicant(
        name=name,
        ssn_last4=ssn_last4,
        annual_income=annual_income,
        employment_status=employment
    )
    loan = LoanRequest(
        amount=loan_amount,
        purpose=loan_purpose,
        term_months=term_months,
        property_value=property_value
    )
    application = LoanApplication(
        application_id=f"LOAN-{thread_id}",
        applicant=applicant,
        loan=loan
    )
    
    # Start pipeline
    try:
        result = start_application(application, thread_id=thread_id, llm_provider=llm_provider)
        
        # Display results
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Stage", result.get("current_stage", "unknown"))
        with col2:
            st.metric("Is Paused", "Yes" if result.get("is_paused") else "No")
        with col3:
            st.metric("Checkpoints Saved", result.get("checkpoint_count", 0))
        
        # Document Verification Results
        if result.get("doc_verification"):
            st.subheader("📋 Document Verification")
            doc_result = result["doc_verification"]
            if doc_result["all_verified"]:
                st.success("✓ All documents verified")
            else:
                st.warning(f"⚠ {len(doc_result['missing_documents'])} documents missing")
                for doc in doc_result["missing_documents"]:
                    st.write(f"  - {doc}")
        
        # Credit Analysis Results
        if result.get("credit_analysis"):
            st.subheader("💳 Credit Analysis")
            credit = result["credit_analysis"]
            credit_report = credit["credit_report"]
            st.metric("Credit Score", credit_report["credit_score"])
            st.metric("Credit Tier", credit.get("credit_tier", "unknown"))
            st.metric("Debt-to-Income Ratio", f"{credit.get('debt_to_income_ratio', 0):.1f}%")
            if credit.get("credit_flags"):
                st.warning("Flags: " + ", ".join(credit["credit_flags"]))
        
        # Risk Score Results
        if result.get("risk_score"):
            st.subheader("📊 Risk Scoring")
            risk = result["risk_score"]
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Overall Risk", f"{risk['overall_score']}/100")
            with col2:
                st.metric("Risk Tier", risk["risk_tier"])
            with col3:
                st.metric("Recommended Rate", f"{risk['recommended_rate']}%")
            with col4:
                st.metric("Max Approved", f"${risk['max_approved_amount']:,.0f}")
        
        # Human Review (if paused)
        if result.get("current_stage") == "human_review":
            st.subheader("⏸️ Awaiting Human Review")
            with st.form("human_review_form"):
                action = st.radio("Decision", ["approve", "reject", "request_changes"])
                comments = st.text_area("Comments", value="Application reviewed and approved.")
                reviewer = st.text_input("Reviewer Name", value="System Admin")
                
                if st.form_submit_button("✓ Submit Review", use_container_width=True):
                    review = HumanReview(
                        reviewer_name=reviewer,
                        action=action,
                        comments=comments,
                        reviewed_at=datetime.now().isoformat()
                    )
                    
                    # Resume pipeline
                    final_result = resume_with_review(thread_id, review, llm_provider=llm_provider)
                    st.success("Pipeline resumed!")
                    st.json(final_result)  # Show final result
        
        # Final Decision (if complete)
        if result.get("current_stage") == "complete" and result.get("decision"):
            st.subheader("✅ Final Decision")
            decision = result["decision"]
            if decision["decision"] == "approved":
                st.success(f"✓ Loan Approved: ${decision['approved_amount']:,.0f} at {decision['approved_rate']}%")
            else:
                st.error(f"✗ Loan {decision['decision'].title()}")
            st.info(decision.get("decision_summary", ""))
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.exception(e)

# 4. Resume Existing Application
st.divider()
st.subheader("Resume Existing Application")
col1, col2 = st.columns(2)
with col1:
    resume_thread_id = st.text_input("Thread ID to Resume", value="")
with col2:
    if st.button("🔄 Resume", use_container_width=True):
        if resume_thread_id:
            try:
                result = start_application(None, thread_id=resume_thread_id)
                st.json(result)
            except Exception as e:
                st.error(f"Error: {str(e)}")
```

### **agent.py** (MISSING - You Need to Build This)
LangGraph workflow definition.

**Basic structure:**
```python
from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from src.models import GraphState, HumanReview
from src.llm_provider import get_llm
from src.tools import run_document_verification, run_credit_check, run_risk_scoring
from src.prompts import (
    DOC_VERIFICATION_PROMPT, CREDIT_ANALYSIS_PROMPT,
    RISK_ASSESSMENT_PROMPT, DECISION_PROMPT
)

def build_graph(checkpointer=None, llm_provider="ollama"):
    """Build the LangGraph workflow."""
    
    graph = StateGraph(GraphState)
    llm = get_llm(preferred_provider=llm_provider)
    
    # Define nodes
    def intake_node(state: GraphState) -> GraphState:
        """Validate application structure."""
        if not state.application:
            state.error_message = "No application provided"
            state.current_stage = "error"
        else:
            state.current_stage = "document_verification"
            state.processing_log.append("✓ Intake validated")
        return state
    
    def doc_verify_node(state: GraphState) -> GraphState:
        """Verify documents."""
        app = state.application
        result = run_document_verification(app.application_id, app.loan.purpose)
        state.doc_verification = result
        state.processing_log.append("✓ Document verification complete")
        state.current_stage = "credit_analysis"
        return state
    
    def credit_check_node(state: GraphState) -> GraphState:
        """Analyze credit."""
        app = state.application
        result = run_credit_check(app.application_id, app.applicant.annual_income)
        state.credit_analysis = result
        state.processing_log.append("✓ Credit analysis complete")
        state.current_stage = "risk_scoring"
        return state
    
    def risk_score_node(state: GraphState) -> GraphState:
        """Calculate risk."""
        app = state.application
        credit = state.credit_analysis
        result = run_risk_scoring(
            app.application_id,
            credit.credit_report.credit_score,
            credit.debt_to_income_ratio,
            app.loan.amount,
            app.applicant.annual_income,
            app.loan.purpose,
            app.loan.property_value,
            credit.credit_report.delinquencies_last_2y,
            credit.credit_report.bankruptcies,
        )
        state.risk_score = result
        state.processing_log.append("✓ Risk scoring complete")
        state.current_stage = "human_review"
        state.is_paused = True
        state.pause_reason = "Awaiting human review"
        return state
    
    def human_review_node(state: GraphState) -> GraphState:
        """Wait for human review (no-op, gets injected)."""
        # This node is called AFTER state is updated with human decision
        state.current_stage = "decision"
        state.is_paused = False
        return state
    
    def decision_node(state: GraphState) -> GraphState:
        """Make final decision."""
        from src.models import LoanDecision
        
        app = state.application
        credit = state.credit_analysis
        risk = state.risk_score
        human = state.human_review
        
        # Format prompt
        prompt = DECISION_PROMPT.format_prompt(
            app_id=app.application_id,
            applicant_name=app.applicant.name,
            loan_amount=app.loan.amount,
            term_months=app.loan.term_months,
            loan_purpose=app.loan.purpose,
            doc_status="Verified" if state.doc_verification.all_verified else "Incomplete",
            credit_tier=credit.credit_tier,
            credit_score=credit.credit_report.credit_score,
            dti=credit.debt_to_income_ratio,
            risk_tier=risk.risk_tier,
            risk_score=risk.overall_score,
            recommended_rate=risk.recommended_rate,
            max_approved=risk.max_approved_amount,
            human_action=human.action if human else "pending",
            human_comments=human.comments if human else ""
        ).to_messages()
        
        # Get LLM response
        response = llm.invoke(prompt)
        
        # Parse JSON response
        import json
        decision_json = json.loads(response.content)
        decision = LoanDecision(**decision_json)
        
        state.decision = decision
        state.current_stage = "complete"
        state.processing_log.append("✓ Final decision made")
        state.checkpoint_count += 1
        
        return state
    
    # Add nodes
    graph.add_node("intake", intake_node)
    graph.add_node("doc_verify", doc_verify_node)
    graph.add_node("credit_check", credit_check_node)
    graph.add_node("risk_score", risk_score_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("decision", decision_node)
    
    # Add edges
    graph.add_edge("intake", "doc_verify")
    graph.add_edge("doc_verify", "credit_check")
    graph.add_edge("credit_check", "risk_score")
    graph.add_edge("risk_score", "human_review")
    graph.add_edge("human_review", "decision")
    
    # Set entry point
    graph.set_entry_point("intake")
    
    # Compile with checkpointer
    if not checkpointer:
        checkpointer = SqliteSaver(sqlite3.connect("checkpoints.db"))
    
    compiled = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"]  # Pause HERE
    )
    
    return compiled

def start_application(application, thread_id="default", llm_provider="ollama"):
    """Start processing a new application."""
    graph = build_graph(llm_provider=llm_provider)
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"application": application, "llm_provider": llm_provider}, config=config)
    return result.model_dump()

def resume_with_review(thread_id, review: HumanReview, llm_provider="ollama"):
    """Resume processing after human review."""
    graph = build_graph(llm_provider=llm_provider)
    config = {"configurable": {"thread_id": thread_id}}
    
    # Inject human review into state
    graph.update_state(config, {"human_review": review})
    
    # Resume from checkpoint
    result = graph.invoke(None, config=config)
    return result.model_dump()
```

---

## 🚀 **Quick Start**

### **1. Prerequisites**
```bash
# Check Python version (need 3.11+)
python --version

# Install dependencies
pip install -r requirements.txt
```

### **2. Set Up LLM**

**Option A: Ollama (Recommended)**
```bash
# Terminal 1: Start Ollama server
ollama serve

# Terminal 2: Download model (~6GB, one-time)
ollama pull llama3.1:8b
```

**Option B: Gemini (Fallback)**
```bash
# Get free API key from https://ai.google.dev
# Create .env file:
echo "GOOGLE_API_KEY=your_key_here" > .env
```

### **3. Configuration**
```bash
# Copy example to .env
cp .env.example .env

# Edit .env with your settings:
# LLM_PROVIDER=ollama
# OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_MODEL=llama3.1:8b
```

### **4. Run Tests**
```bash
# Unit tests (no LLM needed)
python -m pytest tests/ -v -m "not integration"

# Full tests (requires Ollama/Gemini)
python -m pytest tests/ -v
```

### **5. Run Dashboard**
```bash
streamlit run app.py
# Opens http://localhost:8501 in browser
```

### **6. Try It Out**
- Fill the form with sample applicant data
- Click "Start Processing"
- Watch it pause at "Human Review"
- Click "Approve" in the review form
- See final decision

---

## 📊 **Data Flow Example**

**Input Application:**
```json
{
  "application_id": "LOAN-123",
  "applicant": {
    "name": "Jane Doe",
    "ssn_last4": "5678",
    "annual_income": 90000
  },
  "loan": {
    "amount": 250000,
    "purpose": "home_purchase",
    "term_months": 360,
    "property_value": 320000
  }
}
```

**After Intake:**
```
current_stage: "document_verification"
processing_log: ["✓ Intake validated"]
```

**After Doc Verification:**
```
current_stage: "credit_analysis"
doc_verification: {
  "all_verified": false,
  "missing_documents": ["employment_verification"],
  "checks": [...]
}
```

**After Credit Analysis:**
```
current_stage: "risk_scoring"
credit_analysis: {
  "credit_score": 720,
  "credit_tier": "good",
  "debt_to_income_ratio": 16.0,
  "credit_flags": []
}
```

**After Risk Scoring (PAUSED):**
```
current_stage: "human_review"
is_paused: true
risk_score: {
  "overall_score": 35.7,
  "risk_tier": "moderate",
  "recommended_rate": 6.5,
  "max_approved_amount": 250000
}
[ENTIRE STATE SAVED TO SQLite]
```

**Human Reviews & Approves:**
```json
{
  "reviewer_name": "Jane",
  "action": "approve",
  "comments": "Approved. Missing employment verification acceptable.",
  "reviewed_at": "2026-07-30T14:23:45.123456"
}
```

**After Decision:**
```
current_stage: "complete"
is_paused: false
decision: {
  "decision": "approved",
  "approved_amount": 250000,
  "approved_rate": 6.25,
  "approved_term_months": 360,
  "conditions": ["Provide employment verification within 10 days"],
  "decision_summary": "Application approved for $250,000 at 6.25% for 360 months..."
}
```

---

## 🔧 **What's Missing (You Build This)**

This project is **70% complete**. You need to add:

1. **agent.py** — LangGraph workflow definition (see template above)
2. **app.py** — Streamlit dashboard (see template above)
3. **.env.example** — Configuration template

The rest (models, tools, prompts, tests) are production-ready.

---

## 📚 **Key Dependencies Explained**

| Package | Purpose |
|---------|---------|
| **langgraph** | Stateful graph orchestration + checkpointing |
| **langchain** | LLM chaining, prompts, tools |
| **langchain-ollama** | Integration with local Ollama |
| **langchain-google-genai** | Integration with Google Gemini |
| **pydantic** | Data validation + serialization |
| **streamlit** | Web dashboard |
| **plotly** | Data visualization (risk charts) |
| **python-dotenv** | .env file loading |

---

## 🛠️ **Development Tips**

### **Local Development Workflow**
```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Run Streamlit
streamlit run app.py --logger.level=debug

# Terminal 3: Run tests (if making changes)
pytest tests/ -v --watch
```

### **Debugging**
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Inspect GraphState at any point
print(state.model_dump(indent=2))

# Query checkpoints manually
import sqlite3
conn = sqlite3.connect("checkpoints.db")
cursor = conn.cursor()
cursor.execute("SELECT * FROM checkpoints")
print(cursor.fetchall())
```

### **Common Issues**

**Issue: "Ollama unavailable"**
```bash
# Make sure Ollama is running
ollama serve    # Terminal 1

# Check connection
curl http://localhost:11434/api/tags
```

**Issue: "Model not found"**
```bash
# Download model
ollama pull llama3.1:8b

# Verify
ollama list
```

**Issue: Tests fail with "model not found"**
```bash
# Skip integration tests
pytest tests/ -m "not integration"
```

---

## 📈 **Next Steps**

1. **Build agent.py** — Wire up LangGraph workflow
2. **Build app.py** — Create Streamlit dashboard
3. **Test end-to-end** — Run full pipeline with real LLM
4. **Deploy** — Push to GitHub, then deploy (Hugging Face Spaces, Railway, etc.)

---

## 📄 **License**

MIT — Fork, modify, use freely.

---

## 🤝 **Contributing**

PRs welcome. For major changes, open an issue first.

---

**Ready to build? Start with `agent.py`.**
