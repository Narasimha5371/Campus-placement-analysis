"""Parameterized student search and full 5-table dossier + live ML/SHAP lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import ARTIFACTS_DIR
from src.db import get_engine
from src.ml_engine import predict_and_explain_student


def search_students(
    query: str, engine: Engine | None = None, limit: int = 25
) -> list[dict[str, Any]]:
    """Search students by exact reg_no (case-insensitive) first, then parameterized substring."""
    q = (query or "").strip()
    if not q:
        return []

    eng = engine or get_engine()
    exact_sql = text(
        """
        SELECT
            s.student_id,
            s.reg_no,
            s.student_name,
            s.branch,
            p.status
        FROM students s
        JOIN placements p ON s.student_id = p.student_id
        WHERE LOWER(s.reg_no) = LOWER(:q)
        LIMIT :lim
        """
    )
    partial_sql = text(
        """
        SELECT
            s.student_id,
            s.reg_no,
            s.student_name,
            s.branch,
            p.status
        FROM students s
        JOIN placements p ON s.student_id = p.student_id
        WHERE LOWER(s.reg_no) LIKE :pat ESCAPE '\\'
           OR LOWER(s.student_name) LIKE :pat ESCAPE '\\'
        ORDER BY s.student_name ASC
        LIMIT :lim
        """
    )

    escaped = q.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"

    with eng.connect() as conn:
        rows = conn.execute(exact_sql, {"q": q, "lim": limit}).mappings().all()
        if not rows:
            rows = conn.execute(partial_sql, {"pat": pattern, "lim": limit}).mappings().all()

    return [dict(r) for r in rows]


def get_student_dossier(
    identifier: int | str,
    engine: Engine | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any] | None:
    """Fetch complete 5-table student dossier and run live persisted ML + SHAP inference."""
    eng = engine or get_engine()

    if isinstance(identifier, int):
        where_clause = "s.student_id = :ident"
        param = identifier
    else:
        where_clause = "LOWER(s.reg_no) = LOWER(:ident)"
        param = str(identifier).strip()

    dossier_sql = text(
        f"""
        SELECT
            s.student_id,
            s.reg_no,
            s.student_name,
            s.gender,
            s.branch,
            s.specialization,
            s.cohort_year,
            a.ssc_p,
            a.hsc_p,
            a.degree_p,
            a.cgpa,
            a.etest_p,
            e.workex_flag,
            e.internship_count,
            p.status,
            p.salary
        FROM students s
        JOIN academics a ON s.student_id = a.student_id
        JOIN experience e ON s.student_id = e.student_id
        JOIN placements p ON s.student_id = p.student_id
        WHERE {where_clause}
        LIMIT 1
        """
    )
    skills_sql = text(
        """
        SELECT skill_name
        FROM student_skills
        WHERE student_id = :sid
        ORDER BY skill_name ASC
        """
    )

    with eng.connect() as conn:
        row = conn.execute(dossier_sql, {"ident": param}).mappings().first()
        if row is None:
            return None
        skills_rows = conn.execute(skills_sql, {"sid": row["student_id"]}).scalars().all()

    skills = [str(sk) for sk in skills_rows]
    ml_input = {
        "cgpa": row["cgpa"],
        "ssc_p": row["ssc_p"],
        "hsc_p": row["hsc_p"],
        "degree_p": row["degree_p"],
        "etest_p": row["etest_p"],
        "internship_count": row["internship_count"],
        "workex_flag": bool(row["workex_flag"]),
        "branch": row["branch"],
        "specialization": row["specialization"],
        "gender": row["gender"],
        "skills": skills,
    }
    ml_pred = predict_and_explain_student(ml_input, artifacts_dir=artifacts_dir)

    return {
        "profile": {
            "student_id": int(row["student_id"]),
            "reg_no": row["reg_no"],
            "student_name": row["student_name"],
            "gender": row["gender"],
            "branch": row["branch"],
            "specialization": row["specialization"],
            "cohort_year": int(row["cohort_year"]),
        },
        "academics": {
            "ssc_p": row["ssc_p"],
            "hsc_p": row["hsc_p"],
            "degree_p": row["degree_p"],
            "cgpa": row["cgpa"],
            "etest_p": row["etest_p"],
        },
        "experience": {
            "workex_flag": bool(row["workex_flag"]),
            "internship_count": int(row["internship_count"]),
        },
        "skills": skills,
        "placement": {
            "status": row["status"],
            "salary": row["salary"],
        },
        "ml_prediction": ml_pred,
    }
