"""Automated unit, 3NF constraint, merge/upsert, SQL view parity, lookup, guardrail, ML/SHAP, and PDF tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import IntegrityError

from src.db import Academic, Experience, Placement, Student, get_engine, get_session, init_db
from src.etl import get_total_student_count, ingest_uploaded_data
from src.lookup import get_student_dossier, search_students
from src.ml_engine import train_all_models
from src.report_pdf import generate_descriptive_pdf_report
from src.sql_guardrail import SQLGuardrailError, execute_readonly_sql, validate_and_prepare_sql


def _build_test_dataframe(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic test DataFrame for automated pytest verification only."""
    rng = np.random.default_rng(seed)
    branches = ["CSE", "IT", "ECE", "MECH", "MBA"]
    skills_pool = ["Python", "SQL", "Machine Learning", "AWS", "React", "Docker", "Java"]
    rows = []
    for i in range(1, n_rows + 1):
        branch = branches[i % len(branches)]
        cgpa = round(float(np.clip(6.0 + (i % 8) * 0.45, 5.2, 9.6)), 2)
        interns = i % 4
        if i <= int(n_rows * 0.6):
            status = "Placed"
            salary = round(350000.0 + cgpa * 45000.0 + interns * 35000.0, 2)
        elif i <= int(n_rows * 0.85):
            status = "Not Placed"
            salary = np.nan
        else:
            status = "Pending"
            salary = np.nan

        chosen = list(rng.choice(skills_pool, size=3, replace=False))
        rows.append(
            {
                "reg_no": f"2026{branch}{i:04d}",
                "student_name": f"Student{i:03d} Test",
                "gender": "M" if i % 2 == 0 else "F",
                "branch": branch,
                "specialization": "AI&DS" if branch in ("CSE", "IT") else "Core",
                "cohort_year": 2026,
                "ssc_p": round(65.0 + (i % 20), 2),
                "hsc_p": round(64.0 + (i % 22), 2),
                "degree_p": round(cgpa * 9.5, 2),
                "cgpa": cgpa,
                "etest_p": round(60.0 + (i % 30), 2),
                "workex": "Yes" if interns >= 2 else "No",
                "internship_count": interns,
                "skills": ", ".join(chosen),
                "status": status,
                "salary": salary,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture()
def temp_env(tmp_path: Path):
    """Create an isolated SQLite DB populated from an uploaded CSV fixture."""
    db_path = tmp_path / "test_placements.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    eng = init_db(get_engine(db_url))

    csv_path = tmp_path / "uploaded_cohort.csv"
    df = _build_test_dataframe(n_rows=40, seed=42)
    df.to_csv(csv_path, index=False)
    summary = ingest_uploaded_data(csv_path, engine=eng)

    return {
        "engine": eng,
        "db_url": db_url,
        "csv_path": csv_path,
        "df": df,
        "summary": summary,
        "artifacts_dir": tmp_path / "artifacts",
    }


def test_3nf_constraint_enforcement(temp_env):
    """Reject cgpa > 10.0, duplicate reg_no, and non-null salary when status != 'Placed'."""
    eng = temp_env["engine"]

    existing_reg = temp_env["df"].iloc[0]["reg_no"]
    with pytest.raises(IntegrityError):
        with get_session(eng) as session:
            session.add(Student(reg_no=existing_reg, student_name="Dup Student", branch="CSE"))

    with pytest.raises(IntegrityError):
        with get_session(eng) as session:
            st = Student(reg_no="2026TEST9991", student_name="Bad CGPA", branch="CSE")
            st.academics = Academic(cgpa=10.5)
            st.experience = Experience(workex_flag=False, internship_count=0)
            st.placement = Placement(status="Pending", salary=None)
            session.add(st)

    with pytest.raises(IntegrityError):
        with get_session(eng) as session:
            st = Student(reg_no="2026TEST9992", student_name="Bad Salary", branch="CSE")
            st.academics = Academic(cgpa=8.0)
            st.experience = Experience(workex_flag=False, internship_count=0)
            st.placement = Placement(status="Not Placed", salary=500000.0)
            session.add(st)


def test_sql_analytical_views_parity(temp_env):
    """Verify vw_branch_placement_summary matches Pandas groupby."""
    db_url = temp_env["db_url"]
    df = temp_env["df"]

    sql_branch, _ = execute_readonly_sql("SELECT * FROM vw_branch_placement_summary", db_url=db_url)
    ref = (
        df.groupby("branch", as_index=False)
        .agg(
            total_students=("reg_no", "count"),
            placed_count=("status", lambda s: int((s == "Placed").sum())),
            avg_cgpa=("cgpa", lambda s: round(float(s.mean()), 2)),
        )
    )
    merged = sql_branch.merge(ref, on="branch", suffixes=("_sql", "_pd"))
    assert len(merged) == len(ref)
    assert (merged["total_students_sql"] == merged["total_students_pd"]).all()
    assert (merged["placed_count_sql"] == merged["placed_count_pd"]).all()
    assert np.allclose(merged["avg_cgpa_sql"], merged["avg_cgpa_pd"], atol=0.011)


def test_student_lookup_and_disambiguation(temp_env):
    """Verify case-insensitive exact reg_no, partial name disambiguation, and missing ID."""
    eng = temp_env["engine"]
    first_row = temp_env["df"].iloc[0]

    exact = search_students(str(first_row["reg_no"]).lower(), engine=eng)
    assert len(exact) == 1
    assert exact[0]["reg_no"] == first_row["reg_no"]

    partial = search_students("Student", engine=eng)
    assert len(partial) >= 2

    assert search_students("NON_EXISTENT_REG_99999", engine=eng) == []
    assert get_student_dossier("NON_EXISTENT_REG_99999", engine=eng) is None


def test_sql_guardrail_blocks_mutations_and_stacked_queries(temp_env):
    """Block DROP, DELETE, UPDATE, stacked queries, and enforce LIMIT 100."""
    db_url = temp_env["db_url"]

    malicious_queries = [
        "DROP TABLE placements;",
        "DELETE FROM students WHERE student_id = 1;",
        "UPDATE placements SET status = 'Placed';",
        "SELECT * FROM students; DROP TABLE placements;",
        "PRAGMA table_info(students);",
    ]
    for bad_sql in malicious_queries:
        with pytest.raises(SQLGuardrailError):
            validate_and_prepare_sql(bad_sql)

    safe_sql = validate_and_prepare_sql("SELECT reg_no, branch FROM students")
    assert "LIMIT 100" in safe_sql

    capped_sql = validate_and_prepare_sql("SELECT reg_no FROM students LIMIT 500")
    assert "LIMIT 100" in capped_sql

    df_res, _ = execute_readonly_sql("SELECT * FROM vw_branch_placement_summary", db_url=db_url)
    assert not df_res.empty


def test_ml_training_and_live_shap_inference(temp_env):
    """Verify ML pipeline persists all 4 artifacts and produces valid probabilities & SHAP."""
    eng = temp_env["engine"]
    art_dir = temp_env["artifacts_dir"]

    metrics = train_all_models(engine=eng, artifacts_dir=art_dir)
    assert (art_dir / "placement_model.joblib").exists()
    assert (art_dir / "salary_model.joblib").exists()
    assert (art_dir / "feature_metadata.joblib").exists()
    assert (art_dir / "metrics.json").exists()
    assert len(metrics["classifiers"]) == 3
    assert len(metrics["regressors"]) == 3
    assert len(metrics["global_shap_importance"]) > 0

    first_reg = str(temp_env["df"].iloc[0]["reg_no"])
    dossier = get_student_dossier(first_reg, engine=eng, artifacts_dir=art_dir)
    assert dossier is not None
    ml = dossier["ml_prediction"]
    assert ml is not None
    assert 0.0 <= ml["placement_probability"] <= 100.0
    assert ml["risk_tier"] in {"High Readiness", "Moderate Risk", "High Risk"}
    assert ml["salary_range_low"] <= ml["predicted_salary"] <= ml["salary_range_high"]
    assert len(ml["top_positive_shap"]) + len(ml["top_negative_shap"]) > 0


def test_descriptive_pdf_report_generation(temp_env):
    """Verify descriptive PDF report builds valid non-empty PDF bytes."""
    pdf_bytes = generate_descriptive_pdf_report(
        executive_brief="Sample brief for testing.",
        engine=temp_env["engine"],
        db_url=temp_env["db_url"],
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_reupload_identical_file_skips_retrain_and_creates_zero_duplicates(temp_env):
    """Re-uploading the exact same file yields New=0, Updated=0, Unchanged=N, should_retrain=False."""
    eng = temp_env["engine"]
    csv_path = temp_env["csv_path"]
    n_total = len(temp_env["df"])

    second_summary = ingest_uploaded_data(csv_path, engine=eng)
    assert second_summary["new_students_added"] == 0
    assert second_summary["existing_students_updated"] == 0
    assert second_summary["unchanged_skipped"] == n_total
    assert second_summary["rejected_count"] == 0
    assert second_summary["should_retrain"] is False
    assert get_total_student_count(eng) == n_total


def test_reupload_revised_dataset_updates_in_place(temp_env, tmp_path: Path):
    """Updating 3 Not Placed students to Placed with salaries & new skills updates in place."""
    eng = temp_env["engine"]
    df = temp_env["df"].copy()
    n_total = len(df)

    not_placed_idx = df.index[df["status"] == "Not Placed"][:3]
    assert len(not_placed_idx) == 3

    target_regs = []
    for idx in not_placed_idx:
        df.loc[idx, "status"] = "Placed"
        df.loc[idx, "salary"] = 620000.0
        df.loc[idx, "skills"] = str(df.loc[idx, "skills"]) + ", Kubernetes"
        target_regs.append(str(df.loc[idx, "reg_no"]))

    revised_csv = tmp_path / "revised_cohort.csv"
    df.to_csv(revised_csv, index=False)

    summary = ingest_uploaded_data(revised_csv, engine=eng)
    assert summary["new_students_added"] == 0
    assert summary["existing_students_updated"] == 3
    assert summary["unchanged_skipped"] == n_total - 3
    assert summary["should_retrain"] is True
    assert get_total_student_count(eng) == n_total

    for reg in target_regs:
        dossier = get_student_dossier(reg, engine=eng, artifacts_dir=temp_env["artifacts_dir"])
        assert dossier is not None
        assert dossier["placement"]["status"] == "Placed"
        assert dossier["placement"]["salary"] == 620000.0
        assert "Kubernetes" in dossier["skills"]


def test_partial_update_preserves_unmentioned_students(temp_env, tmp_path: Path):
    """Uploading a partial subset updates only matching records without deleting others."""
    eng = temp_env["engine"]
    df = temp_env["df"]
    n_total = len(df)

    subset_reg = str(df.iloc[0]["reg_no"])
    untouched_reg = str(df.iloc[-1]["reg_no"])
    untouched_before = get_student_dossier(
        untouched_reg, engine=eng, artifacts_dir=temp_env["artifacts_dir"]
    )

    partial_df = pd.DataFrame(
        [
            {
                "reg_no": subset_reg.lower(),  # test case-insensitive match
                "cgpa": 9.75,
                "internship_count": 4,
                "skills": "Rust",
            }
        ]
    )
    partial_csv = tmp_path / "partial_update.csv"
    partial_df.to_csv(partial_csv, index=False)

    summary = ingest_uploaded_data(partial_csv, engine=eng)
    assert summary["new_students_added"] == 0
    assert summary["existing_students_updated"] == 1
    assert summary["unchanged_skipped"] == 0
    assert get_total_student_count(eng) == n_total

    updated_dossier = get_student_dossier(
        subset_reg, engine=eng, artifacts_dir=temp_env["artifacts_dir"]
    )
    assert updated_dossier is not None
    assert updated_dossier["academics"]["cgpa"] == 9.75
    assert updated_dossier["experience"]["internship_count"] == 4
    assert "Rust" in updated_dossier["skills"]
    # Existing non-null student_name preserved even though partial file omitted it
    assert updated_dossier["profile"]["student_name"] == str(df.iloc[0]["student_name"])

    untouched_after = get_student_dossier(
        untouched_reg, engine=eng, artifacts_dir=temp_env["artifacts_dir"]
    )
    assert untouched_after == untouched_before
