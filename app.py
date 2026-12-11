"""Streamlit Placement Officer Dashboard for Campus Placement Analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.agent_graph import (
    generate_student_action_note,
    run_autonomous_pipeline,
    run_officer_qa,
)
from src.charts import (
    plot_branch_placement_and_salary,
    plot_cgpa_vs_salary,
    plot_correlation_heatmap,
    plot_internship_salary_box,
    plot_local_shap,
    plot_skill_salary_box,
)
from src.config import check_ollama_health
from src.db import get_engine, init_db
from src.etl import get_total_student_count, ingest_uploaded_data
from src.lookup import get_student_dossier, search_students
from src.ml_engine import batch_predict_probabilities, load_ml_dataset
from src.report_pdf import generate_descriptive_pdf_report
from src.sql_guardrail import execute_readonly_sql

st.set_page_config(
    page_title="Campus Placement Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for cleaner cards and metrics
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _init_database_schema() -> bool:
    """Initialize 3NF schema, indexes, and analytical SQL views without loading any synthetic data."""
    init_db(get_engine())
    return True


_init_database_schema()

if "selected_student_id" not in st.session_state:
    st.session_state["selected_student_id"] = None
if "qa_history" not in st.session_state:
    st.session_state["qa_history"] = []
if "pipeline_result" not in st.session_state:
    st.session_state["pipeline_result"] = None
if "last_merge_summary" not in st.session_state:
    st.session_state["last_merge_summary"] = None
if "action_notes" not in st.session_state:
    st.session_state["action_notes"] = {}

total_db_students = get_total_student_count()
has_data = total_db_students > 0


def _render_merge_summary(summary: dict) -> None:
    """Render a plain-English Upload Summary card."""
    st.markdown("### Upload Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("New Students Added", summary["new_students_added"])
    m2.metric("Existing Records Updated", summary["existing_students_updated"])
    m3.metric("Already Up to Date", summary["unchanged_skipped"])
    m4.metric("Rows with Errors", summary["rejected_count"])

    if summary.get("intra_file_duplicates_merged", 0) > 0:
        st.caption(
            f"Combined {summary['intra_file_duplicates_merged']} duplicate registration number(s) found inside your file."
        )

    if summary.get("updated_details"):
        with st.expander(f"See which students were updated ({len(summary['updated_details'])})"):
            upd_df = pd.DataFrame(summary["updated_details"])
            upd_df.columns = ["Registration No", "Updated Fields"]
            st.dataframe(upd_df, width="stretch", hide_index=True)

    if summary.get("rejected_rows"):
        with st.expander(f"See rows that could not be imported ({len(summary['rejected_rows'])})"):
            rej_df = pd.DataFrame(summary["rejected_rows"])
            rej_df.columns = ["Row #", "Registration No", "Reason"]
            st.dataframe(rej_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar: Ask Questions in Plain English
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("💬 Ask Placement Assistant")
    st.caption("Ask any question about your students in plain English.")

    if not has_data:
        st.info("Upload your student Excel or CSV file in **Tab 1** to start asking questions.")
    else:
        sample_questions = [
            "Which branch has the highest average salary for students with 2+ internships?",
            "What is the placement rate by CGPA bracket?",
            "Which top 5 skills have the highest average placed salary?",
        ]
        st.markdown("**Try asking:**")
        for idx, sq in enumerate(sample_questions):
            if st.button(sq, key=f"sample_q_{idx}", width="stretch"):
                st.session_state["pending_qa_question"] = sq

        with st.form("qa_form", clear_on_submit=True):
            user_q = st.text_input(
                "Your question:",
                placeholder="e.g. How many CSE students are placed?",
            )
            submitted_q = st.form_submit_button("Get Answer", width="stretch", type="primary")

        active_question = None
        if submitted_q and user_q.strip():
            active_question = user_q.strip()
        elif st.session_state.get("pending_qa_question"):
            active_question = st.session_state.pop("pending_qa_question")

        if active_question:
            with st.spinner("Finding the answer..."):
                qa_res = run_officer_qa(active_question)
            st.session_state["qa_history"].append({"question": active_question, **qa_res})

        for item in reversed(st.session_state["qa_history"][-6:]):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(item["answer"])
            if item.get("dataframe") is not None and not item["dataframe"].empty:
                st.dataframe(item["dataframe"].head(15), width="stretch", hide_index=True)
            if item.get("sql"):
                with st.expander("Show Technical Query (Audit)"):
                    st.code(item["sql"], language="sql")
            st.divider()


# ---------------------------------------------------------------------------
# Persistent Top Header: Title, AI Agent Status, Quick Student Search
# ---------------------------------------------------------------------------
reachable, model_ok, _ = check_ollama_health()
hdr_col1, hdr_col2 = st.columns([3.5, 1.5])
with hdr_col1:
    st.title("🎓 Campus Placement Analytics")
    st.caption(f"Placement Officer Portal  •  {total_db_students} Student(s) Loaded")
with hdr_col2:
    if reachable and model_ok:
        st.success("🟢 AI Agent: Live")
    else:
        st.warning("🟡 AI Agent: Offline")

search_col1, search_col2 = st.columns([3, 2])
with search_col1:
    search_query = st.text_input(
        "Quick Student Search",
        placeholder=(
            "🔍 Quick Search: Type a Registration No or Student Name..."
            if has_data
            else "Upload a student file below to enable Student Search..."
        ),
        disabled=not has_data,
        label_visibility="collapsed",
    )

if has_data and search_query.strip():
    matches = search_students(search_query.strip(), limit=15)
    if not matches:
        st.info(f"No students matched `{search_query.strip()}`.")
    elif len(matches) == 1:
        st.session_state["selected_student_id"] = matches[0]["student_id"]
        st.success(
            f"Found **{matches[0]['student_name']}** (`{matches[0]['reg_no']}`, "
            f"{matches[0]['branch']}, {matches[0]['status']}) — Open the **Student Lookup & Support** tab to view details."
        )
    else:
        options = {
            f"{m['reg_no']} — {m['student_name']} ({m['branch']}, {m['status']})": m["student_id"]
            for m in matches
        }
        with search_col2:
            chosen_label = st.selectbox(
                f"{len(matches)} students matched — pick one:",
                options=list(options.keys()),
                key="disambiguate_student",
            )
            if chosen_label:
                st.session_state["selected_student_id"] = options[chosen_label]

st.divider()

# ---------------------------------------------------------------------------
# 3 Clean Dashboard Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "📤 Upload & Summary Report",
        "📊 Placement Analytics",
        "🎓 Student Lookup & Support",
    ]
)

# === TAB 1: Upload & Summary Report ===
with tab1:
    st.subheader("Upload Student Placement Data")
    st.write(
        "Upload your Excel (`.xlsx`) or CSV (`.csv`) placement sheet. "
        "Re-uploading an updated sheet will safely update changed students without creating duplicates."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is not None and st.button("Import & Analyze File", type="primary"):
        with st.spinner("Checking and importing student records..."):
            merge_summary = ingest_uploaded_data(uploaded_file, filename=uploaded_file.name)
        st.session_state["last_merge_summary"] = merge_summary
        st.session_state["action_notes"] = {}

        if merge_summary["should_retrain"]:
            with st.status("Analyzing cohort trends & updating predictions...", expanded=True) as status_box:
                def _cb(_stage: str, msg: str) -> None:
                    st.write(msg)

                result = run_autonomous_pipeline(progress_callback=_cb)
                st.session_state["pipeline_result"] = result
                status_box.update(label="Analysis Complete", state="complete")
            st.rerun()
        else:
            st.info(
                "All records in this file are already up to date — no changes were needed."
            )

    if st.session_state.get("last_merge_summary"):
        _render_merge_summary(st.session_state["last_merge_summary"])
        st.divider()

    if not has_data:
        st.markdown("### How to Get Started")
        g1, g2, g3 = st.columns(3)
        with g1:
            st.info("**Step 1: Upload File**\n\nUpload your student placement CSV or Excel sheet above.")
        with g2:
            st.info("**Step 2: Explore Trends**\n\nView branch placement rates, salary trends, and download a PDF report.")
        with g3:
            st.info("**Step 3: Support Students**\n\nLook up any student to see readiness & personalized action steps.")
        with st.expander("What columns should my file have?"):
            st.markdown(
                "- **Required:** `reg_no` (Registration No), `student_name`, `branch`, `cgpa`\n"
                "- **Recommended:** `status` (`Placed`, `Not Placed`, or `Pending`), `salary`, `internship_count`, `skills` (comma-separated)\n"
                "- **Optional:** `gender`, `specialization`, `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `workex`"
            )
    else:
        res = st.session_state.get("pipeline_result")
        if res:
            for w in res.get("warnings", []):
                st.warning(w)

            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown("### Data Health Check")
                st.markdown(res["data_quality_summary"])
            with c2:
                st.markdown("### Executive Summary")
                st.markdown(res["executive_brief"])
                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    st.download_button(
                        "📄 Download PDF Report",
                        data=generate_descriptive_pdf_report(executive_brief=res["executive_brief"]),
                        file_name="campus_placement_descriptive_report.pdf",
                        mime="application/pdf",
                        width="stretch",
                        type="primary",
                    )
                with dl_c2:
                    st.download_button(
                        "📝 Download Text Summary (.md)",
                        data=res["executive_brief"],
                        file_name="placement_executive_brief.md",
                        mime="text/markdown",
                        width="stretch",
                    )
        else:
            st.download_button(
                "📄 Download Cohort PDF Report",
                data=generate_descriptive_pdf_report(),
                file_name="campus_placement_descriptive_report.pdf",
                mime="application/pdf",
                type="primary",
            )


# === TAB 2: Placement Analytics ===
with tab2:
    st.subheader("Cohort Placement Overview & Trends")
    if not has_data:
        st.info("Upload your student file in **📤 Upload & Summary Report** to view analytics.")
    else:
        df_all = load_ml_dataset()
        placed_df = df_all[df_all["status"] == "Placed"]
        total_n = len(df_all)
        rate_pct = 100.0 * len(placed_df) / total_n if total_n else 0.0
        med_sal = placed_df["salary"].median() if not placed_df["salary"].dropna().empty else 0.0
        avg_cgpa = df_all["cgpa"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Students", f"{total_n}")
        k2.metric("Placement Rate", f"{rate_pct:.1f}%")
        k3.metric("Median Placed Salary", f"₹{med_sal:,.0f}" if med_sal else "N/A")
        k4.metric("Average CGPA", f"{avg_cgpa:.2f}")

        df_branch, _ = execute_readonly_sql("SELECT * FROM vw_branch_placement_summary")
        df_skill_sal, _ = execute_readonly_sql(
            """
            SELECT sk.skill_name, p.salary
            FROM student_skills sk
            JOIN placements p ON sk.student_id = p.student_id
            WHERE p.status = 'Placed'
              AND p.salary IS NOT NULL
              AND sk.skill_name IN (SELECT skill_name FROM vw_skill_impact LIMIT 8)
            """
        )

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(plot_branch_placement_and_salary(df_branch), width="stretch")
        with r1c2:
            if not placed_df.empty:
                st.plotly_chart(plot_cgpa_vs_salary(placed_df), width="stretch")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            if not df_skill_sal.empty:
                st.plotly_chart(plot_skill_salary_box(df_skill_sal), width="stretch")
        with r2c2:
            if not placed_df.empty:
                st.plotly_chart(plot_internship_salary_box(placed_df), width="stretch")

        with st.expander("View Academic Score & Experience Correlations"):
            num_cols = ["cgpa", "ssc_p", "hsc_p", "degree_p", "etest_p", "internship_count", "skill_count", "salary"]
            st.plotly_chart(plot_correlation_heatmap(df_all[num_cols]), width="stretch")


# === TAB 3: Student Lookup & Support ===
with tab3:
    st.subheader("Individual Student Profile & Readiness")
    if not has_data:
        st.info("Upload your student file in **📤 Upload & Summary Report** to look up students.")
    else:
        df_cohort = load_ml_dataset()

        # Direct dropdown picker so non-technical users don't have to memorize reg_no
        picker_map = {
            f"{row['reg_no']} — {row['student_name']} ({row['branch']}, {row['status']})": int(row["student_id"])
            for _, row in df_cohort.iterrows()
        }
        picker_labels = list(picker_map.keys())
        current_id = st.session_state.get("selected_student_id")
        default_idx = 0
        if current_id is not None:
            for idx, lbl in enumerate(picker_labels):
                if picker_map[lbl] == int(current_id):
                    default_idx = idx
                    break

        chosen_picker = st.selectbox(
            "Select a Student to Inspect",
            options=picker_labels,
            index=default_idx,
        )
        selected_id = picker_map[chosen_picker]
        st.session_state["selected_student_id"] = selected_id

        dossier = get_student_dossier(int(selected_id))
        if dossier:
            prof = dossier["profile"]
            acad = dossier["academics"]
            exp = dossier["experience"]
            plac = dossier["placement"]
            ml = dossier.get("ml_prediction")

            d1, d2, d3 = st.columns([1.4, 1.2, 1.4])
            with d1:
                st.markdown(f"### {prof['student_name']}")
                st.markdown(
                    f"**Reg No:** `{prof['reg_no']}`  •  **Branch:** `{prof['branch']}`  •  "
                    f"**Status:** `{plac['status']}`"
                    + (f"  •  **Salary:** ₹{plac['salary']:,.0f}" if plac["salary"] else "")
                )
                st.markdown(
                    f"**CGPA:** `{acad['cgpa']}`  |  **Internships:** `{exp['internship_count']}`  |  "
                    f"**Work Experience:** `{'Yes' if exp['workex_flag'] else 'No'}`"
                )
                st.markdown(
                    f"**10th / 12th / Degree / E-Test:** "
                    f"`{acad['ssc_p']}%` / `{acad['hsc_p']}%` / `{acad['degree_p']}%` / `{acad['etest_p']}%`"
                )
                st.markdown("**Skills:** " + (" ".join(f"`{sk}`" for sk in dossier["skills"]) or "None listed"))

            with d2:
                if ml:
                    tier = ml["risk_tier"]
                    badge = "🟢 High Readiness" if tier == "High Readiness" else (
                        "🟡 Moderate Risk" if tier == "Moderate Risk" else "🔴 Needs Attention"
                    )
                    st.metric("Placement Readiness", f"{ml['placement_probability']:.1f}%", badge)
                    st.metric("Estimated Salary", f"₹{ml['predicted_salary']:,.0f}")
                    st.caption(
                        f"Typical range: ₹{ml['salary_range_low']:,.0f} – ₹{ml['salary_range_high']:,.0f}"
                    )
                else:
                    st.info("Upload at least 15 Placed/Not Placed records to enable predictions.")

            with d3:
                if ml:
                    st.plotly_chart(
                        plot_local_shap(ml["top_positive_shap"], ml["top_negative_shap"]),
                        width="stretch",
                    )

            note_key = f"note_{prof['student_id']}"
            if st.button("✨ Generate Action Plan for Student", key=f"btn_{note_key}", type="primary"):
                with st.spinner("Creating personalized recommendations..."):
                    st.session_state["action_notes"][note_key] = generate_student_action_note(dossier)
            if note_key in st.session_state["action_notes"]:
                st.info(st.session_state["action_notes"][note_key])

        st.divider()
        st.subheader("Students Needing Placement Support (Not Placed / Pending)")
        risk_df = df_cohort[df_cohort["status"].isin(["Not Placed", "Pending"])].copy()
        if not risk_df.empty:
            probs = batch_predict_probabilities(risk_df)
            if probs is not None:
                risk_df["readiness_pct"] = probs
                risk_df = risk_df.sort_values("readiness_pct", ascending=True)
            else:
                risk_df["readiness_pct"] = None

            f1, f2 = st.columns(2)
            with f1:
                branch_filter = st.multiselect(
                    "Filter by Branch",
                    options=sorted(risk_df["branch"].unique().tolist()),
                    default=sorted(risk_df["branch"].unique().tolist()),
                )
            with f2:
                status_filter = st.multiselect(
                    "Filter by Status",
                    options=sorted(risk_df["status"].unique().tolist()),
                    default=sorted(risk_df["status"].unique().tolist()),
                )

            filtered_risk = risk_df[
                risk_df["branch"].isin(branch_filter) & risk_df["status"].isin(status_filter)
            ][
                [
                    "reg_no",
                    "student_name",
                    "branch",
                    "cgpa",
                    "internship_count",
                    "skill_count",
                    "status",
                    "readiness_pct",
                ]
            ].copy()
            filtered_risk.columns = [
                "Reg No",
                "Student Name",
                "Branch",
                "CGPA",
                "Internships",
                "Skills Count",
                "Status",
                "Readiness (%)",
            ]
            st.dataframe(filtered_risk, width="stretch", hide_index=True)
            st.download_button(
                "📥 Export List as CSV",
                data=filtered_risk.to_csv(index=False),
                file_name="students_needing_support.csv",
                mime="text/csv",
            )
        else:
            st.success("All students in the current cohort are Placed!")
