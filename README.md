# Agentic Campus Placement Data Analytics, Prediction & Student Lookup System

Production-ready, modular Python application built for **University Placement Officers**, combining:
- **3NF Relational Schema** (SQLite via SQLAlchemy 2.0, PostgreSQL-compatible SQL) with functional lowercase indexes and 4 analytical SQL views.
- **Leakage-Free AutoML & SHAP Engine** (Logistic Regression, Random Forest, XGBoost + Ridge, RF Regressor, XGBoost Regressor) with persisted artifacts for <500 ms student lookup inference.
- **Autonomous LangGraph + Local Qwen 4B (`qwen3.5:4b`)** 4-stage post-upload pipeline (Profiling → SQL EDA → AutoML/SHAP → Executive Brief), Ad-Hoc Officer SQL Q&A with 3-retry self-correction, and Student Placement Action Note generator, with graceful offline fallback.
- **Read-Only SQL Guardrail** (`sqlparse` SELECT/WITH-only validation, forbidden keyword blocking, `mode=ro`, timeout, `LIMIT 100` cap).
- **Interactive Streamlit + Plotly Dashboard** with unified student search, factor analytics, cohort risk table, and model diagnostics.

## Setup & Run

```bash
cd campus_placement_agentic
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Optional: Local Ollama Qwen 4B
```bash
ollama pull qwen3.5:4b
# Or for faster non-thinking tool calls, set OLLAMA_MODEL=qwen3:4b-instruct in .env
```

### Run Tests
```bash
pytest tests/test_system.py -v
```

### Launch Dashboard
```bash
streamlit run app.py
```
