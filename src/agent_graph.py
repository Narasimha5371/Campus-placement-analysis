"""LangGraph 4-stage autonomous pipeline, Officer Q&A agent, and Student Action Note agent."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, TypedDict

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src.agent_tools import (
    get_branch_peer_benchmarks,
    get_db_schema,
    profile_cohort_data,
    run_readonly_sql,
    train_and_evaluate_ml,
)
from src.config import check_ollama_health, get_llm
from src.sql_guardrail import SQLGuardrailError, execute_readonly_sql


class PipelineState(TypedDict):
    profile_json: str
    data_quality_summary: str
    sql_eda_findings: str
    executed_eda_queries: list[str]
    ml_metrics_json: str
    executive_brief: str
    ollama_used: bool
    warnings: list[str]


def _deterministic_eda_views() -> tuple[str, list[str]]:
    """Fallback deterministic SQL EDA using the 4 analytical views."""
    views = [
        ("Branch Summary", "SELECT * FROM vw_branch_placement_summary"),
        ("Internship Impact", "SELECT * FROM vw_internship_impact"),
        ("CGPA Bracket Impact", "SELECT * FROM vw_cgpa_bracket_impact"),
        ("Top Skills Impact", "SELECT * FROM vw_skill_impact LIMIT 10"),
    ]
    sections: list[str] = []
    queries: list[str] = []
    for title, sql in views:
        try:
            df, safe_sql = execute_readonly_sql(sql)
            queries.append(safe_sql)
            sections.append(f"### {title}\n{df.to_markdown(index=False)}")
        except Exception as exc:
            sections.append(f"### {title}\nQuery failed: {exc}")
    return "\n\n".join(sections), queries


def profiling_node(state: PipelineState) -> dict[str, Any]:
    """Node 1: Profile cohort data quality, missingness, and class balance."""
    profile_str = profile_cohort_data.invoke({})
    p = json.loads(profile_str)
    if "error" in p:
        return {
            "profile_json": profile_str,
            "data_quality_summary": p["error"],
        }

    summary = (
        f"- **Total Students:** {p['total_students']}\n"
        f"- **Placement Rate:** {p['placement_rate_pct']}% ({p['status_class_balance']})\n"
        f"- **Avg CGPA:** {p['summary_stats']['avg_cgpa']} | "
        f"**Median Placed Salary:** {p['summary_stats']['median_placed_salary']}\n"
        f"- **Missing Academic Fields:** {p['missing_academics']}\n"
        f"- **Expected NULL Salaries (Unplaced/Pending):** {p['unplaced_expected_null_salaries']} | "
        f"**Unexpected Missing Placed Salaries:** {p['placed_unexpected_missing_salaries']}\n"
        f"- **Duplicate Reg Nos:** {p['duplicate_reg_numbers']} | "
        f"**Outliers:** {p['outliers']}"
    )
    return {
        "profile_json": profile_str,
        "data_quality_summary": summary,
    }


def sql_eda_node(state: PipelineState) -> dict[str, Any]:
    """Node 2: Fast SQL EDA using the 4 analytical views (zero multi-turn LLM latency)."""
    eda_md, queries = _deterministic_eda_views()
    reachable, model_ok, _ = check_ollama_health()
    return {
        "sql_eda_findings": eda_md,
        "executed_eda_queries": queries,
        "ollama_used": bool(reachable and model_ok),
    }


def automl_node(state: PipelineState) -> dict[str, Any]:
    """Node 3: Train & evaluate ML models and compute global SHAP importance."""
    try:
        metrics_str = train_and_evaluate_ml.invoke({})
        return {"ml_metrics_json": metrics_str}
    except Exception as exc:
        warnings = list(state.get("warnings", []))
        warnings.append(f"ML training skipped: {exc}")
        return {
            "ml_metrics_json": json.dumps({"skipped": True, "reason": str(exc)}),
            "warnings": warnings,
        }


def _deterministic_executive_brief(state: PipelineState) -> str:
    p = json.loads(state["profile_json"])
    m = json.loads(state["ml_metrics_json"])
    top_drivers = ", ".join(
        f"{d['feature']} ({d['mean_abs_shap']:.3f})"
        for d in m.get("top_10_global_shap_drivers", [])[:5]
    )
    return (
        "## Placement Officer Executive Brief\n\n"
        "### 1. Cohort KPIs\n"
        f"- **Total Students:** {p.get('total_students')} | "
        f"**Placement Rate:** {p.get('placement_rate_pct')}%\n"
        f"- **Average CGPA:** {p.get('summary_stats', {}).get('avg_cgpa')} | "
        f"**Median Placed Salary:** {p.get('summary_stats', {}).get('median_placed_salary')}\n\n"
        "### 2. Top Placement & Salary Drivers (Global SHAP)\n"
        f"- **Best Classifier:** {m.get('best_classifier')} | **Best Regressor:** {m.get('best_regressor')} "
        f"(RMSE: {m.get('salary_rmse')})\n"
        f"- **Top Drivers:** {top_drivers}\n\n"
        "### 3. SQL Analytical Highlights\n"
        f"{state.get('sql_eda_findings', '')[:1800]}\n\n"
        "### 4. Priority Intervention Cohorts\n"
        "- Target `Not Placed` and `Pending` students with `< 2` internships and CGPA `< 7.5` for "
        "intensive technical skill bootcamps and mock interviews.\n"
    )


def executive_brief_node(state: PipelineState) -> dict[str, Any]:
    """Node 4: Synthesize Profiling, SQL EDA, and AutoML/SHAP into an Executive Brief."""
    reachable, model_ok, msg = check_ollama_health()
    if not (reachable and model_ok):
        return {"executive_brief": _deterministic_executive_brief(state)}

    llm = get_llm(temperature=0.3)
    prompt = (
        "You are an advisor to a University Placement Officer. Synthesize the aggregated outputs below "
        "into a crisp, actionable Markdown **Executive Brief** with these exact 6 sections:\n"
        "1. Cohort KPIs\n"
        "2. Top Placement Drivers (SHAP)\n"
        "3. Top Salary Drivers\n"
        "4. Branch Gaps & Anomalies\n"
        "5. High-ROI Skills\n"
        "6. Priority Intervention Cohorts\n\n"
        f"### Cohort Profile\n{state['profile_json']}\n\n"
        f"### SQL EDA Findings\n{state['sql_eda_findings'][:2500]}\n\n"
        f"### ML & SHAP Metrics\n{state['ml_metrics_json']}\n"
    )
    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        brief = str(resp.content or "").strip()
        if not brief:
            brief = _deterministic_executive_brief(state)
        return {"executive_brief": brief, "ollama_used": True}
    except Exception as exc:
        warnings = list(state.get("warnings", []))
        warnings.append(f"Executive Brief generated via template fallback ({exc}).")
        return {
            "executive_brief": _deterministic_executive_brief(state),
            "warnings": warnings,
        }


def build_autonomous_graph():
    """Compile the 4-stage deterministic LangGraph StateGraph."""
    graph = StateGraph(PipelineState)
    graph.add_node("profiling_node", profiling_node)
    graph.add_node("sql_eda_node", sql_eda_node)
    graph.add_node("automl_node", automl_node)
    graph.add_node("executive_brief_node", executive_brief_node)

    graph.add_edge(START, "profiling_node")
    graph.add_edge("profiling_node", "sql_eda_node")
    graph.add_edge("sql_eda_node", "automl_node")
    graph.add_edge("automl_node", "executive_brief_node")
    graph.add_edge("executive_brief_node", END)
    return graph.compile()


def run_autonomous_pipeline(
    progress_callback: Callable[[str, str], None] | None = None,
) -> PipelineState:
    """Execute the 4-stage pipeline with optional UI stage progress callbacks."""
    state: PipelineState = {
        "profile_json": "",
        "data_quality_summary": "",
        "sql_eda_findings": "",
        "executed_eda_queries": [],
        "ml_metrics_json": "",
        "executive_brief": "",
        "ollama_used": False,
        "warnings": [],
    }

    if progress_callback:
        progress_callback("profiling", "Stage 1/4: Profiling cohort data quality...")
    state.update(profiling_node(state))

    if progress_callback:
        progress_callback("sql_eda", "Stage 2/4: Running autonomous SQL EDA...")
    state.update(sql_eda_node(state))

    if progress_callback:
        progress_callback("automl", "Stage 3/4: Training ML models & computing SHAP...")
    state.update(automl_node(state))

    if progress_callback:
        progress_callback("brief", "Stage 4/4: Synthesizing Placement Officer Executive Brief...")
    state.update(executive_brief_node(state))

    return state


def _extract_sql_from_text(text_out: str) -> str:
    match = re.search(r"```sql\s*(.*?)```", text_out, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    match_generic = re.search(r"```\s*(SELECT.*?)```", text_out, flags=re.IGNORECASE | re.DOTALL)
    if match_generic:
        return match_generic.group(1).strip()
    return text_out.strip()


def run_officer_qa(question: str) -> dict[str, Any]:
    """Ad-Hoc Officer Q&A Agent: generates & self-corrects read-only SQL, returns answer + DataFrame + SQL."""
    q = (question or "").strip()
    if not q:
        return {"answer": "Please enter a question.", "sql": None, "dataframe": None, "error": None}

    reachable, model_ok, msg = check_ollama_health()
    if not (reachable and model_ok):
        return {
            "answer": (
                f"Ollama Qwen 4B is currently unavailable ({msg}). "
                "You can still explore all SQL Analytics charts in Tab 2 and Student Lookup in Tab 3."
            ),
            "sql": None,
            "dataframe": None,
            "error": msg,
        }

    schema_text = get_db_schema.invoke({})
    llm = get_llm(temperature=0.1)

    system_prompt = (
        "You are a SQLite/PostgreSQL SQL generator for a University Placement database.\n"
        "Return ONLY a single valid read-only SELECT (or WITH ... SELECT) query wrapped in ```sql ... ```.\n"
        "Use the analytical views whenever possible. Do NOT include any explanation outside the SQL block."
    )
    messages: list[Any] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Schema:\n{schema_text}\n\nQuestion: {q}"),
    ]

    last_error = ""
    executed_sql = None
    result_df: pd.DataFrame | None = None

    for attempt in range(3):
        try:
            resp = llm.invoke(messages)
            candidate_sql = _extract_sql_from_text(str(resp.content or ""))
            result_df, executed_sql = execute_readonly_sql(candidate_sql)
            last_error = ""
            break
        except (SQLGuardrailError, Exception) as exc:
            last_error = str(exc)
            messages.append(
                HumanMessage(
                    content=(
                        f"Your previous SQL failed with error: {last_error}\n"
                        "Fix the SQL query and return ONLY a valid SELECT query in ```sql ... ```."
                    )
                )
            )

    if last_error or result_df is None:
        return {
            "answer": f"Could not execute a valid SQL query after 3 attempts. Last error: {last_error}",
            "sql": executed_sql,
            "dataframe": None,
            "error": last_error,
        }

    preview_md = result_df.head(20).to_markdown(index=False) if not result_df.empty else "No rows returned."
    summary_prompt = (
        f"Question: {q}\n\nExecuted SQL:\n{executed_sql}\n\nResult Table:\n{preview_md}\n\n"
        "Answer the Placement Officer's question clearly in 2-4 concise sentences using exact numbers from the table."
    )
    try:
        ans_resp = llm.invoke([HumanMessage(content=summary_prompt)])
        answer_text = str(ans_resp.content or "").strip()
    except Exception:
        answer_text = f"Query returned {len(result_df)} row(s). See the result table below."

    return {
        "answer": answer_text,
        "sql": executed_sql,
        "dataframe": result_df,
        "error": None,
    }


def generate_student_action_note(dossier: dict[str, Any]) -> str:
    """Student Placement Action Note Agent: 2-3 concrete placement-cell recommendations."""
    profile = dossier["profile"]
    academics = dossier["academics"]
    exp = dossier["experience"]
    skills = dossier["skills"]
    ml = dossier.get("ml_prediction") or {}

    benchmarks_str = get_branch_peer_benchmarks.invoke({"branch": profile["branch"]})
    benchmarks = json.loads(benchmarks_str)

    def _deterministic_note() -> str:
        peer_skills = benchmarks.get("top_5_placed_peer_skills", [])
        missing_skills = [s for s in peer_skills if s.lower() not in {sk.lower() for sk in skills}]
        recs = []
        if missing_skills:
            recs.append(
                f"1. **Target Skill Bootcamp:** Enroll in workshops for {', '.join(missing_skills[:3])} "
                f"(top skills among placed {profile['branch']} peers)."
            )
        else:
            recs.append(
                f"1. **Advanced Portfolio:** Deepen project depth in {', '.join(skills[:3]) or 'core branch tools'} "
                "with deployed GitHub case studies."
            )
        peer_int = benchmarks.get("placed_peer_median_internships", 1)
        if exp["internship_count"] < peer_int:
            recs.append(
                f"2. **Internship Readiness:** Complete at least {peer_int - exp['internship_count']} "
                "industry/capstone internship(s) to match placed peer median."
            )
        else:
            recs.append(
                "2. **Mock Interview & Aptitude Sprint:** Schedule 2 technical + HR mock interviews "
                "to convert internship experience into final offers."
            )
        peer_cgpa = benchmarks.get("placed_peer_median_cgpa")
        if peer_cgpa and academics["cgpa"] < peer_cgpa:
            recs.append(
                f"3. **Academic & E-Test Coaching:** Focus on placement aptitude test prep (current E-Test: "
                f"{academics['etest_p']}) to offset CGPA gap vs. placed peer median ({peer_cgpa})."
            )
        return "\n".join(recs)

    reachable, model_ok, _ = check_ollama_health()
    if not (reachable and model_ok):
        return _deterministic_note()

    llm = get_llm(temperature=0.3)
    compact_student = {
        "branch": profile["branch"],
        "cgpa": academics["cgpa"],
        "etest_p": academics["etest_p"],
        "internship_count": exp["internship_count"],
        "workex_flag": exp["workex_flag"],
        "skills": skills,
        "placement_probability": ml.get("placement_probability"),
        "risk_tier": ml.get("risk_tier"),
        "top_negative_shap": ml.get("top_negative_shap", []),
    }
    prompt = (
        "You are a University Placement Officer advisor. Based on the student's profile and anonymized "
        "placed-peer benchmarks below, write 3 concise, concrete placement-cell action recommendations "
        "(skill bootcamps, internship readiness, mock interviews). Use bullet points.\n\n"
        f"Student Summary:\n{json.dumps(compact_student)}\n\n"
        f"Placed Peer Benchmarks ({profile['branch']}):\n{benchmarks_str}"
    )
    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        out = str(resp.content or "").strip()
        return out if out else _deterministic_note()
    except Exception:
        return _deterministic_note()
