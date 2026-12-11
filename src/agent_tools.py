"""Typed LangChain @tool functions bound to Qwen 4B for profiling, SQL EDA, ML, and peer benchmarks."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sqlalchemy import text

from src.db import get_engine
from src.ml_engine import load_ml_dataset, train_all_models
from src.sql_guardrail import SQLGuardrailError, execute_readonly_sql


@tool
def profile_cohort_data() -> str:
    """Profile the current 3NF cohort database: counts, missing academics vs unplaced NULL salaries, class balance, and outliers."""
    eng = get_engine()
    df = load_ml_dataset(engine=eng)
    if df.empty:
        return json.dumps({"error": "No student records found in database."})

    status_counts = df["status"].value_counts().to_dict()
    placed_df = df[df["status"] == "Placed"]
    unplaced_df = df[df["status"] != "Placed"]

    missing_academics = {
        col: int(df[col].isna().sum())
        for col in ["ssc_p", "hsc_p", "degree_p", "cgpa", "etest_p"]
    }
    unplaced_null_salaries = int(unplaced_df["salary"].isna().sum())
    placed_missing_salaries = int(placed_df["salary"].isna().sum())

    duplicate_reg = int(df["reg_no"].duplicated().sum())
    cgpa_outliers = int(((df["cgpa"] < 4.0) | (df["cgpa"] > 10.0)).sum())
    salary_outliers = 0
    if not placed_df["salary"].dropna().empty:
        q1, q3 = placed_df["salary"].quantile([0.25, 0.75])
        iqr = q3 - q1
        salary_outliers = int(
            ((placed_df["salary"] < q1 - 1.5 * iqr) | (placed_df["salary"] > q3 + 1.5 * iqr)).sum()
        )

    payload = {
        "total_students": int(len(df)),
        "branches": df["branch"].value_counts().to_dict(),
        "status_class_balance": status_counts,
        "placement_rate_pct": round(100.0 * status_counts.get("Placed", 0) / len(df), 2),
        "missing_academics": missing_academics,
        "unplaced_expected_null_salaries": unplaced_null_salaries,
        "placed_unexpected_missing_salaries": placed_missing_salaries,
        "duplicate_reg_numbers": duplicate_reg,
        "outliers": {
            "cgpa_below_4_or_above_10": cgpa_outliers,
            "salary_iqr_outliers": salary_outliers,
        },
        "summary_stats": {
            "avg_cgpa": round(float(df["cgpa"].mean()), 2),
            "median_placed_salary": (
                round(float(placed_df["salary"].median()), 2)
                if not placed_df["salary"].dropna().empty
                else None
            ),
        },
    }
    return json.dumps(payload, indent=2)


@tool
def get_db_schema() -> str:
    """Return compact schema descriptions for all 5 3NF tables and 4 analytical SQL views."""
    return (
        "TABLES:\n"
        "1. students(student_id, reg_no, student_name, gender, branch, specialization, cohort_year)\n"
        "2. academics(academic_id, student_id, ssc_p, hsc_p, degree_p, cgpa, etest_p)\n"
        "3. experience(exp_id, student_id, workex_flag, internship_count)\n"
        "4. student_skills(skill_id, student_id, skill_name)\n"
        "5. placements(placement_id, student_id, status ['Placed','Not Placed','Pending'], salary)\n\n"
        "ANALYTICAL VIEWS (preferred for aggregations):\n"
        "- vw_branch_placement_summary(branch, total_students, placed_count, placement_rate_pct, avg_cgpa, avg_salary, salary_rank)\n"
        "- vw_internship_impact(internship_tier, tier_order, total_students, placed_count, placement_rate_pct, avg_salary)\n"
        "- vw_cgpa_bracket_impact(cgpa_bracket, bracket_order, total_students, placed_count, placement_rate_pct, avg_salary)\n"
        "- vw_skill_impact(skill_name, student_count, placed_count, placement_rate_pct, avg_placed_salary)\n"
    )


@tool
def run_readonly_sql(sql_query: str) -> str:
    """Execute a validated read-only SELECT/WITH SQL query and return a compact markdown table (max 25 rows)."""
    try:
        df, safe_sql = execute_readonly_sql(sql_query)
        if df.empty:
            return f"SQL executed successfully (`{safe_sql}`), returned 0 rows."
        preview = df.head(25)
        return f"Executed SQL:\n```sql\n{safe_sql}\n```\nRows ({len(df)} total, showing up to 25):\n{preview.to_markdown(index=False)}"
    except SQLGuardrailError as exc:
        return f"SQL_GUARDRAIL_ERROR: {exc}"
    except Exception as exc:
        return f"SQL_EXECUTION_ERROR: {exc}"


@tool
def train_and_evaluate_ml() -> str:
    """Train & compare placement classifiers and salary regressors, compute SHAP rankings, and save artifacts."""
    metrics = train_all_models()
    compact = {
        "best_classifier": metrics["best_classifier"],
        "best_regressor": metrics["best_regressor"],
        "salary_rmse": metrics["salary_rmse"],
        "classifiers": metrics["classifiers"],
        "regressors": metrics["regressors"],
        "top_10_global_shap_drivers": metrics["global_shap_importance"][:10],
    }
    return json.dumps(compact, indent=2)


@tool
def get_branch_peer_benchmarks(branch: str) -> str:
    """Return anonymized median CGPA, median internships, placement rate, and top 5 skills of placed peers in a branch."""
    eng = get_engine()
    query = text(
        """
        SELECT
            a.cgpa,
            e.internship_count,
            p.status,
            p.salary
        FROM students s
        JOIN academics a ON s.student_id = a.student_id
        JOIN experience e ON s.student_id = e.student_id
        JOIN placements p ON s.student_id = p.student_id
        WHERE LOWER(s.branch) = LOWER(:branch)
        """
    )
    skills_q = text(
        """
        SELECT sk.skill_name
        FROM student_skills sk
        JOIN students s ON sk.student_id = s.student_id
        JOIN placements p ON s.student_id = p.student_id
        WHERE LOWER(s.branch) = LOWER(:branch) AND p.status = 'Placed'
        """
    )

    with eng.connect() as conn:
        df = pd.read_sql_query(query, conn, params={"branch": branch.strip()})
        skill_rows = conn.execute(skills_q, {"branch": branch.strip()}).scalars().all()

    if df.empty:
        return json.dumps({"branch": branch, "error": "No peer records found for this branch."})

    placed = df[df["status"] == "Placed"]
    top_skills = [sk for sk, _ in Counter(skill_rows).most_common(5)]

    payload = {
        "branch": branch,
        "total_branch_students": int(len(df)),
        "placed_peers_count": int(len(placed)),
        "branch_placement_rate_pct": round(100.0 * len(placed) / len(df), 2),
        "placed_peer_median_cgpa": round(float(placed["cgpa"].median()), 2) if not placed.empty else None,
        "placed_peer_median_internships": int(placed["internship_count"].median()) if not placed.empty else 0,
        "placed_peer_median_salary": (
            round(float(placed["salary"].median()), 2)
            if not placed["salary"].dropna().empty
            else None
        ),
        "top_5_placed_peer_skills": top_skills,
    }
    return json.dumps(payload, indent=2)
