"""Strict uploaded-data-only CSV/Excel validation, intra-file deduplication, and atomic 3NF 3-way merge."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import selectinload

from src.db import (
    Academic,
    Experience,
    Placement,
    Student,
    StudentSkill,
    get_engine,
    get_session,
    init_db,
)

STATUS_MAP = {
    "placed": "Placed",
    "not placed": "Not Placed",
    "not_placed": "Not Placed",
    "unplaced": "Not Placed",
    "pending": "Pending",
}

COLUMN_ALIASES = {
    "specialisation": "specialization",
    "workex": "workex_flag",
    "work_ex": "workex_flag",
    "work_experience": "workex_flag",
    "name": "student_name",
    "roll_no": "reg_no",
    "registration_no": "reg_no",
    "department": "branch",
    "internships": "internship_count",
    "ctc": "salary",
}


def _read_tabular_source(source: Any, filename: str | None = None) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path, engine="openpyxl")
        return pd.read_csv(path)

    name = (filename or getattr(source, "name", "") or "").lower()
    raw_bytes = source.read() if hasattr(source, "read") else bytes(source)
    buf = io.BytesIO(raw_bytes)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf, engine="openpyxl")
    return pd.read_csv(buf)


def _is_blank(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if pd.isna(val):
        return True
    return str(val).strip() == ""


def _parse_float(val: Any, field: str, min_v: float, max_v: float | None) -> tuple[float | None, str | None]:
    if _is_blank(val):
        return None, None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"{field} must be numeric (got {val!r})"
    if np.isnan(num) or num < min_v or (max_v is not None and num > max_v):
        bound = f"[{min_v}, {max_v}]" if max_v is not None else f">= {min_v}"
        return None, f"{field} out of valid range {bound} (got {num})"
    return round(num, 4), None


def _parse_int(val: Any, field: str, min_v: int) -> tuple[int | None, str | None]:
    if _is_blank(val):
        return None, None
    try:
        fval = float(val)
        if np.isnan(fval) or not fval.is_integer():
            return None, f"{field} must be an integer (got {val!r})"
        ival = int(fval)
    except (TypeError, ValueError):
        return None, f"{field} must be an integer (got {val!r})"
    if ival < min_v:
        return None, f"{field} must be >= {min_v} (got {ival})"
    return ival, None


def _parse_workex(val: Any) -> tuple[bool | None, str | None]:
    if _is_blank(val):
        return None, None
    if isinstance(val, bool):
        return val, None
    s = str(val).strip().lower()
    if s in ("yes", "true", "1", "y"):
        return True, None
    if s in ("no", "false", "0", "n"):
        return False, None
    return None, f"workex_flag invalid boolean value (got {val!r})"


def _parse_status(val: Any) -> tuple[str | None, str | None]:
    if _is_blank(val):
        return None, None
    s = str(val).strip().lower()
    if s in STATUS_MAP:
        return STATUS_MAP[s], None
    return None, f"status must be Placed, Not Placed, or Pending (got {val!r})"


def _parse_skills(raw_skills: Any) -> list[str] | None:
    if _is_blank(raw_skills):
        return None
    seen: dict[str, str] = {}
    for token in str(raw_skills).split(","):
        cleaned = " ".join(token.strip().split())
        if cleaned:
            key = cleaned.lower()
            if key not in seen:
                seen[key] = cleaned
    return list(seen.values()) if seen else None


def parse_and_validate_upload(
    source: Any, filename: str | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Validate uploaded CSV/Excel rows and deduplicate intra-file duplicates by LOWER(TRIM(reg_no)).

    Returns:
        (deduped_records, rejected_rows, intra_file_duplicates_merged)
    """
    raw_df = _read_tabular_source(source, filename=filename)
    df = raw_df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    for old_col, new_col in COLUMN_ALIASES.items():
        if old_col in df.columns and new_col not in df.columns:
            df = df.rename(columns={old_col: new_col})

    rejected_rows: list[dict[str, Any]] = []
    merged_by_reg: dict[str, dict[str, Any]] = {}
    intra_dups = 0

    for idx, row in df.iterrows():
        row_num = int(idx) + 2  # 1-based header + 1-based data row
        raw_reg = row.get("reg_no")
        if _is_blank(raw_reg):
            rejected_rows.append({"row_number": row_num, "reg_no": "", "reason": "Missing required reg_no"})
            continue

        reg_no = " ".join(str(raw_reg).strip().split())
        reg_key = reg_no.lower()

        errors: list[str] = []

        ssc_p, err = _parse_float(row.get("ssc_p"), "ssc_p", 0.0, 100.0)
        if err:
            errors.append(err)
        hsc_p, err = _parse_float(row.get("hsc_p"), "hsc_p", 0.0, 100.0)
        if err:
            errors.append(err)
        degree_p, err = _parse_float(row.get("degree_p"), "degree_p", 0.0, 100.0)
        if err:
            errors.append(err)
        etest_p, err = _parse_float(row.get("etest_p"), "etest_p", 0.0, 100.0)
        if err:
            errors.append(err)
        cgpa, err = _parse_float(row.get("cgpa"), "cgpa", 0.0, 10.0)
        if err:
            errors.append(err)
        internship_count, err = _parse_int(row.get("internship_count"), "internship_count", 0)
        if err:
            errors.append(err)
        cohort_year, err = _parse_int(row.get("cohort_year"), "cohort_year", 1900)
        if err:
            errors.append(err)
        workex_flag, err = _parse_workex(row.get("workex_flag"))
        if err:
            errors.append(err)
        status, err = _parse_status(row.get("status"))
        if err:
            errors.append(err)
        salary, err = _parse_float(row.get("salary"), "salary", 0.0, None)
        if err:
            errors.append(err)

        if errors:
            rejected_rows.append({"row_number": row_num, "reg_no": reg_no, "reason": "; ".join(errors)})
            continue

        # Enforce NULL salary if status is explicitly Not Placed or Pending
        if status in ("Not Placed", "Pending"):
            salary = None

        rec: dict[str, Any] = {
            "row_number": row_num,
            "reg_key": reg_key,
            "reg_no": reg_no,
            "student_name": None if _is_blank(row.get("student_name")) else str(row.get("student_name")).strip(),
            "gender": None if _is_blank(row.get("gender")) else str(row.get("gender")).strip(),
            "branch": None if _is_blank(row.get("branch")) else str(row.get("branch")).strip(),
            "specialization": (
                None if _is_blank(row.get("specialization")) else str(row.get("specialization")).strip()
            ),
            "cohort_year": cohort_year,
            "ssc_p": ssc_p,
            "hsc_p": hsc_p,
            "degree_p": degree_p,
            "cgpa": cgpa,
            "etest_p": etest_p,
            "workex_flag": workex_flag,
            "internship_count": internship_count,
            "skills": _parse_skills(row.get("skills")),
            "status": status,
            "salary": salary,
        }

        if reg_key not in merged_by_reg:
            merged_by_reg[reg_key] = rec
        else:
            intra_dups += 1
            existing_rec = merged_by_reg[reg_key]
            existing_rec["row_number"] = rec["row_number"]
            for field in (
                "student_name",
                "gender",
                "branch",
                "specialization",
                "cohort_year",
                "ssc_p",
                "hsc_p",
                "degree_p",
                "cgpa",
                "etest_p",
                "workex_flag",
                "internship_count",
                "status",
            ):
                if rec[field] is not None:
                    existing_rec[field] = rec[field]

            if existing_rec.get("status") in ("Not Placed", "Pending"):
                existing_rec["salary"] = None
            elif rec["salary"] is not None:
                existing_rec["salary"] = rec["salary"]

            if rec["skills"] is not None:
                prev_skills = existing_rec.get("skills") or []
                skill_map = {s.lower(): s for s in prev_skills}
                for sk in rec["skills"]:
                    if sk.lower() not in skill_map:
                        skill_map[sk.lower()] = sk
                existing_rec["skills"] = list(skill_map.values())

    return list(merged_by_reg.values()), rejected_rows, intra_dups


def _float_diff(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return False
    if a is None or b is None:
        return True
    return abs(float(a) - float(b)) > 1e-6


def ingest_uploaded_data(
    source: Any, filename: str | None = None, engine: Engine | None = None
) -> dict[str, Any]:
    """Perform atomic 3-way merge of uploaded CSV/Excel data into the 3NF database.

    - Never synthesizes missing records.
    - Never deletes existing students absent from the upload.
    - Updates only changed fields in place and merges skills without duplicates.
    """
    records, rejected_rows, intra_dups = parse_and_validate_upload(source, filename=filename)
    eng = init_db(engine or get_engine())

    new_added = 0
    existing_updated = 0
    unchanged_skipped = 0
    updated_details: list[dict[str, str]] = []

    with get_session(eng) as session:
        # Preload existing students + related 3NF rows in one batch for O(1) lookup
        existing_rows = (
            session.execute(
                select(Student).options(
                    selectinload(Student.academics),
                    selectinload(Student.experience),
                    selectinload(Student.placement),
                    selectinload(Student.skills),
                )
            )
            .scalars()
            .all()
        )
        existing_by_reg = {st.reg_no.strip().lower(): st for st in existing_rows}

        for rec in records:
            existing = existing_by_reg.get(rec["reg_key"])

            if existing is None:
                missing_req = [
                    f for f in ("student_name", "branch", "cgpa") if rec[f] is None
                ]
                if missing_req:
                    rejected_rows.append(
                        {
                            "row_number": rec["row_number"],
                            "reg_no": rec["reg_no"],
                            "reason": f"New student missing required field(s): {', '.join(missing_req)}",
                        }
                    )
                    continue

                status_val = rec["status"] or "Pending"
                salary_val = rec["salary"] if status_val == "Placed" else None

                student = Student(
                    reg_no=rec["reg_no"],
                    student_name=rec["student_name"],
                    gender=rec["gender"],
                    branch=rec["branch"],
                    specialization=rec["specialization"],
                    cohort_year=rec["cohort_year"] if rec["cohort_year"] is not None else 2026,
                )
                student.academics = Academic(
                    ssc_p=rec["ssc_p"],
                    hsc_p=rec["hsc_p"],
                    degree_p=rec["degree_p"],
                    cgpa=float(rec["cgpa"]),
                    etest_p=rec["etest_p"],
                )
                student.experience = Experience(
                    workex_flag=bool(rec["workex_flag"]) if rec["workex_flag"] is not None else False,
                    internship_count=int(rec["internship_count"]) if rec["internship_count"] is not None else 0,
                )
                student.placement = Placement(
                    status=status_val,
                    salary=salary_val,
                )
                for sk in rec["skills"] or []:
                    student.skills.append(StudentSkill(skill_name=sk))

                session.add(student)
                new_added += 1
            else:
                changed_fields: list[str] = []

                # 1. students table (preserve existing non-null when incoming is None)
                for field in ("student_name", "gender", "branch", "specialization", "cohort_year"):
                    incoming_val = rec[field]
                    if incoming_val is not None and getattr(existing, field) != incoming_val:
                        setattr(existing, field, incoming_val)
                        changed_fields.append(field)

                # 2. academics table
                for field in ("ssc_p", "hsc_p", "degree_p", "cgpa", "etest_p"):
                    incoming_val = rec[field]
                    if incoming_val is not None and _float_diff(getattr(existing.academics, field), incoming_val):
                        setattr(existing.academics, field, float(incoming_val))
                        changed_fields.append(field)

                # 3. experience table
                if rec["workex_flag"] is not None and bool(existing.experience.workex_flag) != bool(rec["workex_flag"]):
                    existing.experience.workex_flag = bool(rec["workex_flag"])
                    changed_fields.append("workex_flag")
                if (
                    rec["internship_count"] is not None
                    and int(existing.experience.internship_count) != int(rec["internship_count"])
                ):
                    existing.experience.internship_count = int(rec["internship_count"])
                    changed_fields.append("internship_count")

                # 4. placements table
                target_status = rec["status"] if rec["status"] is not None else existing.placement.status
                if rec["status"] is not None and existing.placement.status != rec["status"]:
                    existing.placement.status = rec["status"]
                    changed_fields.append("status")

                if target_status != "Placed":
                    if existing.placement.salary is not None:
                        existing.placement.salary = None
                        changed_fields.append("salary")
                else:
                    if rec["salary"] is not None and _float_diff(existing.placement.salary, rec["salary"]):
                        existing.placement.salary = float(rec["salary"])
                        changed_fields.append("salary")

                # 5. student_skills table (merge new skills without duplicates)
                if rec["skills"]:
                    existing_skill_keys = {sk.skill_name.lower() for sk in existing.skills}
                    added_skills = []
                    for sk in rec["skills"]:
                        if sk.lower() not in existing_skill_keys:
                            existing.skills.append(StudentSkill(skill_name=sk))
                            existing_skill_keys.add(sk.lower())
                            added_skills.append(sk)
                    if added_skills:
                        changed_fields.append(f"skills(+{len(added_skills)})")

                if changed_fields:
                    existing_updated += 1
                    updated_details.append(
                        {"reg_no": existing.reg_no, "changed_fields": ", ".join(changed_fields)}
                    )
                else:
                    unchanged_skipped += 1

    return {
        "new_students_added": new_added,
        "existing_students_updated": existing_updated,
        "unchanged_skipped": unchanged_skipped,
        "rejected_count": len(rejected_rows),
        "rejected_rows": rejected_rows,
        "updated_details": updated_details,
        "intra_file_duplicates_merged": intra_dups,
        "should_retrain": (new_added + existing_updated) > 0,
    }


def get_total_student_count(engine: Engine | None = None) -> int:
    """Return total number of student records currently stored in the 3NF database."""
    eng = init_db(engine or get_engine())
    with get_session(eng) as session:
        count = session.execute(select(func.count(Student.student_id))).scalar_one()
    return int(count or 0)
