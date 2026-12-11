"""Generate a descriptive, officer-ready Campus Placement Analytics PDF report."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd
from fpdf import FPDF, XPos, YPos

from src.ml_engine import load_ml_dataset
from src.sql_guardrail import execute_readonly_sql


def _latin1_safe(text_val: Any) -> str:
    s = str(text_val or "")
    replacements = {
        "₹": "INR ",
        "—": "-",
        "–": "-",
        "•": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "≥": ">=",
        "≤": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    # Strip markdown bold/backticks/headings for clean PDF prose
    s = re.sub(r"[`*]", "", s)
    return s.encode("latin-1", "replace").decode("latin-1")


class _PlacementPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(30, 58, 138)
        self.cell(
            self.epw,
            8,
            "University Placement Cell - Descriptive Cohort Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            self.epw,
            10,
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} | Page {self.page_no()}",
            align="C",
        )


def _add_section_title(pdf: _PlacementPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(pdf.epw, 7, _latin1_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(51, 65, 85)


def _add_table(pdf: _PlacementPDF, df: pd.DataFrame, col_widths: list[float]) -> None:
    if df.empty:
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 6, "No data available.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        return
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(241, 245, 249)
    for col, w in zip(df.columns, col_widths):
        pdf.cell(w, 6.5, _latin1_safe(col)[:22], border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.5)
    for _, row in df.iterrows():
        pdf.set_x(pdf.l_margin)
        for col, w in zip(df.columns, col_widths):
            val = row[col]
            txt = f"{val:,.2f}" if isinstance(val, float) else str(val if pd.notna(val) else "-")
            pdf.cell(w, 6, _latin1_safe(txt)[:24], border=1)
        pdf.ln()


def generate_descriptive_pdf_report(
    executive_brief: str | None = None,
    engine=None,
    db_url: str | None = None,
) -> bytes:
    """Build a multi-section descriptive placement report PDF from live 3NF SQL views."""
    df_all = load_ml_dataset(engine=engine)
    df_branch, _ = execute_readonly_sql("SELECT * FROM vw_branch_placement_summary", db_url=db_url)
    df_intern, _ = execute_readonly_sql(
        "SELECT internship_tier, total_students, placed_count, placement_rate_pct, avg_salary FROM vw_internship_impact",
        db_url=db_url,
    )
    df_cgpa, _ = execute_readonly_sql(
        "SELECT cgpa_bracket, total_students, placed_count, placement_rate_pct, avg_salary FROM vw_cgpa_bracket_impact",
        db_url=db_url,
    )
    df_skills, _ = execute_readonly_sql(
        "SELECT skill_name, student_count, placed_count, placement_rate_pct, avg_placed_salary FROM vw_skill_impact LIMIT 10",
        db_url=db_url,
    )

    pdf = _PlacementPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # 1. Executive Cohort Overview
    _add_section_title(pdf, "1. Executive Cohort Overview")
    total_n = len(df_all)
    placed_df = df_all[df_all["status"] == "Placed"]
    not_placed_n = int((df_all["status"] == "Not Placed").sum())
    pending_n = int((df_all["status"] == "Pending").sum())
    rate_pct = (100.0 * len(placed_df) / total_n) if total_n else 0.0
    med_sal = float(placed_df["salary"].median()) if not placed_df["salary"].dropna().empty else 0.0
    avg_sal = float(placed_df["salary"].mean()) if not placed_df["salary"].dropna().empty else 0.0
    avg_cgpa = float(df_all["cgpa"].mean()) if total_n else 0.0

    overview_lines = [
        f"Total Cohort Students: {total_n} (Placed: {len(placed_df)}, Not Placed: {not_placed_n}, Pending: {pending_n})",
        f"Overall Placement Rate: {rate_pct:.1f}% | Average Cohort CGPA: {avg_cgpa:.2f}",
        f"Placed Salary - Median: INR {med_sal:,.0f} | Mean: INR {avg_sal:,.0f}",
    ]
    for line in overview_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.5, _latin1_safe(line))

    # 2. Branch-wise Placement & Salary Summary
    _add_section_title(pdf, "2. Branch-wise Placement & Salary Breakdown")
    if not df_branch.empty:
        b_disp = df_branch[["branch", "total_students", "placed_count", "placement_rate_pct", "avg_cgpa", "avg_salary", "salary_rank"]]
        b_disp.columns = ["Branch", "Total", "Placed", "Rate %", "Avg CGPA", "Avg Salary", "Rank"]
        _add_table(pdf, b_disp, [28, 18, 18, 22, 24, 34, 16])

    # 3. Academic (CGPA) & Internship Impact
    _add_section_title(pdf, "3. CGPA Bracket Impact")
    if not df_cgpa.empty:
        c_disp = df_cgpa.copy()
        c_disp.columns = ["CGPA Bracket", "Total", "Placed", "Rate %", "Avg Salary"]
        _add_table(pdf, c_disp, [38, 24, 24, 28, 38])

    _add_section_title(pdf, "4. Internship Experience Impact")
    if not df_intern.empty:
        i_disp = df_intern.copy()
        i_disp.columns = ["Internships", "Total", "Placed", "Rate %", "Avg Salary"]
        _add_table(pdf, i_disp, [38, 24, 24, 28, 38])

    # 4. High-ROI Technical Skills
    _add_section_title(pdf, "5. Top Technical Skills by Placement Rate & Salary")
    if not df_skills.empty:
        s_disp = df_skills.copy()
        s_disp.columns = ["Skill", "Students", "Placed", "Rate %", "Avg Placed Salary"]
        _add_table(pdf, s_disp, [46, 24, 24, 26, 40])

    # 6. Narrative Brief / Recommendations
    _add_section_title(pdf, "6. Placement Officer Narrative & Action Recommendations")
    if executive_brief:
        for para in executive_brief.splitlines():
            clean = para.strip()
            if clean:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(pdf.epw, 5.2, _latin1_safe(clean))
    else:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.2,
            _latin1_safe(
                f"Priority intervention should focus on the {not_placed_n + pending_n} unplaced/pending students, "
                "prioritizing technical skill bootcamps in high-ROI skills and internship readiness for students with <2 internships."
            ),
        )

    return bytes(pdf.output())
