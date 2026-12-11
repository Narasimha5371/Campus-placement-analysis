"""3NF SQLAlchemy schema, functional indexes, analytical SQL views, and read-only session helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from src.config import DATABASE_URL


class Base(DeclarativeBase):
    """Base class for 3NF ORM models."""


class Student(Base):
    __tablename__ = "students"

    student_id = Column(Integer, primary_key=True, autoincrement=True)
    reg_no = Column(String(64), unique=True, nullable=False)
    student_name = Column(String(200), nullable=False)
    gender = Column(String(16), nullable=True)
    branch = Column(String(64), nullable=False)
    specialization = Column(String(64), nullable=True)
    cohort_year = Column(Integer, nullable=False, server_default=text("2026"), default=2026)

    academics = relationship(
        "Academic", back_populates="student", uselist=False, cascade="all, delete-orphan"
    )
    experience = relationship(
        "Experience", back_populates="student", uselist=False, cascade="all, delete-orphan"
    )
    skills = relationship(
        "StudentSkill", back_populates="student", cascade="all, delete-orphan"
    )
    placement = relationship(
        "Placement", back_populates="student", uselist=False, cascade="all, delete-orphan"
    )


class Academic(Base):
    __tablename__ = "academics"
    __table_args__ = (
        CheckConstraint("ssc_p IS NULL OR (ssc_p >= 0 AND ssc_p <= 100)", name="ck_ssc_p_range"),
        CheckConstraint("hsc_p IS NULL OR (hsc_p >= 0 AND hsc_p <= 100)", name="ck_hsc_p_range"),
        CheckConstraint("degree_p IS NULL OR (degree_p >= 0 AND degree_p <= 100)", name="ck_degree_p_range"),
        CheckConstraint("cgpa >= 0 AND cgpa <= 10", name="ck_cgpa_range"),
        CheckConstraint("etest_p IS NULL OR (etest_p >= 0 AND etest_p <= 100)", name="ck_etest_p_range"),
    )

    academic_id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(
        Integer, ForeignKey("students.student_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    ssc_p = Column(Float, nullable=True)
    hsc_p = Column(Float, nullable=True)
    degree_p = Column(Float, nullable=True)
    cgpa = Column(Float, nullable=False)
    etest_p = Column(Float, nullable=True)

    student = relationship("Student", back_populates="academics")


class Experience(Base):
    __tablename__ = "experience"
    __table_args__ = (
        CheckConstraint("internship_count >= 0", name="ck_internship_count_nonneg"),
    )

    exp_id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(
        Integer, ForeignKey("students.student_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    workex_flag = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    internship_count = Column(Integer, nullable=False, default=0, server_default=text("0"))

    student = relationship("Student", back_populates="experience")


class StudentSkill(Base):
    __tablename__ = "student_skills"
    __table_args__ = (UniqueConstraint("student_id", "skill_name", name="uq_student_skill"),)

    skill_id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(
        Integer, ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False
    )
    skill_name = Column(String(100), nullable=False)

    student = relationship("Student", back_populates="skills")


class Placement(Base):
    __tablename__ = "placements"
    __table_args__ = (
        CheckConstraint(
            "status IN ('Placed', 'Not Placed', 'Pending')", name="ck_placement_status"
        ),
        CheckConstraint("salary IS NULL OR salary >= 0", name="ck_salary_nonneg"),
        CheckConstraint(
            "(status = 'Placed') OR (salary IS NULL)", name="ck_salary_null_if_not_placed"
        ),
    )

    placement_id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(
        Integer, ForeignKey("students.student_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    status = Column(String(20), nullable=False, default="Pending")
    salary = Column(Float, nullable=True)

    student = relationship("Student", back_populates="placement")


INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS ix_students_reg_no_lower ON students (LOWER(reg_no))",
    "CREATE INDEX IF NOT EXISTS ix_students_name_lower ON students (LOWER(student_name))",
    "CREATE INDEX IF NOT EXISTS ix_students_branch ON students (branch)",
    "CREATE INDEX IF NOT EXISTS ix_student_skills_name_lower ON student_skills (LOWER(skill_name))",
]

VIEW_STATEMENTS = [
    "DROP VIEW IF EXISTS vw_branch_placement_summary",
    """
    CREATE VIEW vw_branch_placement_summary AS
    SELECT
        s.branch AS branch,
        COUNT(*) AS total_students,
        SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
        ROUND(
            100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
            2
        ) AS placement_rate_pct,
        ROUND(AVG(a.cgpa), 2) AS avg_cgpa,
        ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 2) AS avg_salary,
        RANK() OVER (
            ORDER BY COALESCE(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) DESC
        ) AS salary_rank
    FROM students s
    JOIN academics a ON s.student_id = a.student_id
    JOIN placements p ON s.student_id = p.student_id
    GROUP BY s.branch
    """,
    "DROP VIEW IF EXISTS vw_internship_impact",
    """
    CREATE VIEW vw_internship_impact AS
    SELECT
        CASE
            WHEN e.internship_count >= 3 THEN '3+'
            ELSE CAST(e.internship_count AS VARCHAR(10))
        END AS internship_tier,
        MIN(CASE WHEN e.internship_count >= 3 THEN 3 ELSE e.internship_count END) AS tier_order,
        COUNT(*) AS total_students,
        SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
        ROUND(
            100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
            2
        ) AS placement_rate_pct,
        ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 2) AS avg_salary
    FROM students s
    JOIN experience e ON s.student_id = e.student_id
    JOIN placements p ON s.student_id = p.student_id
    GROUP BY
        CASE
            WHEN e.internship_count >= 3 THEN '3+'
            ELSE CAST(e.internship_count AS VARCHAR(10))
        END
    ORDER BY tier_order
    """,
    "DROP VIEW IF EXISTS vw_cgpa_bracket_impact",
    """
    CREATE VIEW vw_cgpa_bracket_impact AS
    SELECT
        CASE
            WHEN a.cgpa < 6.5 THEN '<6.5'
            WHEN a.cgpa < 7.5 THEN '6.5-7.49'
            WHEN a.cgpa < 8.5 THEN '7.5-8.49'
            ELSE '>=8.5'
        END AS cgpa_bracket,
        MIN(
            CASE
                WHEN a.cgpa < 6.5 THEN 1
                WHEN a.cgpa < 7.5 THEN 2
                WHEN a.cgpa < 8.5 THEN 3
                ELSE 4
            END
        ) AS bracket_order,
        COUNT(*) AS total_students,
        SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
        ROUND(
            100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
            2
        ) AS placement_rate_pct,
        ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 2) AS avg_salary
    FROM students s
    JOIN academics a ON s.student_id = a.student_id
    JOIN placements p ON s.student_id = p.student_id
    GROUP BY
        CASE
            WHEN a.cgpa < 6.5 THEN '<6.5'
            WHEN a.cgpa < 7.5 THEN '6.5-7.49'
            WHEN a.cgpa < 8.5 THEN '7.5-8.49'
            ELSE '>=8.5'
        END
    ORDER BY bracket_order
    """,
    "DROP VIEW IF EXISTS vw_skill_impact",
    """
    CREATE VIEW vw_skill_impact AS
    SELECT
        sk.skill_name AS skill_name,
        COUNT(DISTINCT sk.student_id) AS student_count,
        SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
        ROUND(
            100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END)
            / NULLIF(COUNT(DISTINCT sk.student_id), 0),
            2
        ) AS placement_rate_pct,
        ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 2) AS avg_placed_salary
    FROM student_skills sk
    JOIN placements p ON sk.student_id = p.student_id
    GROUP BY sk.skill_name
    HAVING COUNT(DISTINCT sk.student_id) >= 5
    ORDER BY placement_rate_pct DESC, avg_placed_salary DESC
    """,
]


def _configure_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA busy_timeout=15000;")
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()


def get_engine(db_url: str | None = None) -> Engine:
    """Create SQLAlchemy engine with SQLite foreign-key enforcement."""
    url = db_url or DATABASE_URL
    connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _configure_sqlite_pragma)
    return engine


def init_db(engine: Engine | None = None) -> Engine:
    """Create all 3NF tables, functional indexes, and analytical SQL views."""
    eng = engine or get_engine()
    existing_tables = set(inspect(eng).get_table_names())
    if not {"students", "academics", "experience", "student_skills", "placements"}.issubset(existing_tables):
        Base.metadata.create_all(eng)
        with eng.begin() as conn:
            for stmt in INDEX_STATEMENTS:
                conn.execute(text(stmt))

    existing_views = set(inspect(eng).get_view_names())
    expected_views = {
        "vw_branch_placement_summary",
        "vw_internship_impact",
        "vw_cgpa_bracket_impact",
        "vw_skill_impact",
    }
    if not expected_views.issubset(existing_views):
        with eng.begin() as conn:
            for stmt in VIEW_STATEMENTS:
                conn.execute(text(stmt))
    return eng


@contextmanager
def get_session(engine: Engine | None = None) -> Iterator[Session]:
    """Context manager yielding a SQLAlchemy ORM session."""
    eng = engine or get_engine()
    SessionLocal = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False, future=True)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def resolve_sqlite_path(db_url: str | None = None) -> Path | None:
    """Extract filesystem Path for a sqlite:/// URL, or None for non-SQLite databases."""
    url = db_url or DATABASE_URL
    if not url.startswith("sqlite:///"):
        return None
    raw_path = url[len("sqlite:///") :]
    if raw_path == ":memory:":
        return None
    return Path(raw_path).resolve()


@contextmanager
def get_readonly_connection(db_url: str | None = None):
    """Yield a read-only database connection (SQLite URI mode=ro when using SQLite)."""
    url = db_url or DATABASE_URL
    sqlite_path = resolve_sqlite_path(url)
    if sqlite_path is not None:
        uri = f"file:{sqlite_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        try:
            yield conn
        finally:
            conn.close()
    else:
        eng = get_engine(url)
        with eng.connect() as conn:
            yield conn
