# Project A — AI-Powered Loan Application Processing Agent (Standalone Submission)

## Contents
- `AI-LOAN-PROCESSIGN-AGENT/` — Complete Python application (Streamlit UI, LangGraph + SQLite checkpointing, PyMuPDF/DOCX/RapidOCR extraction, local Ollama integration, deterministic bank policy engine, PDF/CSV exports, synthetic samples, and `pytest` suite).
- `ethical_evaluation/` — Controlled evaluation of `llama3.2:3b` vs. `qwen2.5:3b` via Ollama, metrics, charts, and RLHF analysis.
- `REPORT/` — `LOAN_AGENT_REPORT.docx` and `LOAN_AGENT_REPORT.pdf` (~2,000-word academic report).
- `PRESENTATION/` — `LOAN_AGENT_PRESENTATION.pptx` (12 slides) and `LOAN_AGENT_SPEAKER_NOTES.docx`.
- `TEST_RESULTS/` & `EVIDENCE/` — Independent QA test logs and genuine application screenshots.

## Windows Quick Start
1. Ensure Ollama is running (`ollama list` shows `llama3.2:3b` and `qwen2.5:3b`).
2. Run tests:
   ```powershell
   cd AI-LOAN-PROCESSIGN-AGENT
   .\.venv\Scripts\python.exe -m pytest -v
   ```
3. Launch the Streamlit dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
