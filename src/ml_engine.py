"""Leakage-free ML pipelines, model comparison, SHAP explainability, and artifact persistence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine
from xgboost import XGBClassifier, XGBRegressor

from src.config import ARTIFACTS_DIR
from src.db import get_engine

BASE_NUMERIC_FEATURES = [
    "cgpa",
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "internship_count",
    "workex_flag",
    "skill_count",
]
CATEGORICAL_FEATURES = ["branch", "specialization", "gender"]

_ARTIFACT_CACHE: dict[str, Any] = {"mtime": None, "data": None}


def _skill_col_name(skill: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in skill.lower()).strip("_")
    return f"skill_{safe}"


def load_ml_dataset(engine: Engine | None = None) -> pd.DataFrame:
    """Load joined student records and skill lists from the 3NF database."""
    eng = engine or get_engine()
    query = text(
        """
        SELECT
            s.student_id,
            s.reg_no,
            s.student_name,
            s.gender,
            s.branch,
            s.specialization,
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
        ORDER BY s.student_id
        """
    )
    skills_query = text("SELECT student_id, skill_name FROM student_skills")

    with eng.connect() as conn:
        df = pd.read_sql_query(query, conn)
        skills_df = pd.read_sql_query(skills_query, conn)

    skill_map: dict[int, list[str]] = {}
    for _, row in skills_df.iterrows():
        sid = int(row["student_id"])
        skill_map.setdefault(sid, []).append(str(row["skill_name"]))

    df["skills_list"] = df["student_id"].map(lambda sid: skill_map.get(int(sid), []))
    df["skill_count"] = df["skills_list"].map(len)
    df["workex_flag"] = df["workex_flag"].astype(int)
    return df


def extract_top_skills(df: pd.DataFrame, top_n: int = 12) -> list[str]:
    """Return top N most frequent skills across the cohort."""
    counter: Counter[str] = Counter()
    for skills in df["skills_list"]:
        for sk in set(skills):
            counter[sk] += 1
    return [sk for sk, _ in counter.most_common(top_n)]


def build_feature_dataframe(df: pd.DataFrame, top_skills: list[str]) -> pd.DataFrame:
    """Build leakage-free feature DataFrame with multi-hot top skill columns."""
    out = pd.DataFrame(index=df.index)
    for col in BASE_NUMERIC_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].fillna("Unknown").astype(str)

    skill_sets = df["skills_list"].apply(lambda lst: {str(x).lower() for x in lst})
    for sk in top_skills:
        col_name = _skill_col_name(sk)
        sk_lower = sk.lower()
        out[col_name] = skill_sets.apply(lambda s: 1 if sk_lower in s else 0)
    return out


def _make_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def _clean_feature_name(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        name = raw_name[5:]
        if name.startswith("skill_"):
            return f"Skill: {name[6:].replace('_', ' ').title()}"
        return name
    if raw_name.startswith("cat__"):
        return raw_name[5:].replace("_", " = ", 1)
    return raw_name


def _build_shap_explainer(model_pipeline: Pipeline, X_df: pd.DataFrame):
    preprocessor: ColumnTransformer = model_pipeline.named_steps["preprocessor"]
    estimator = model_pipeline.named_steps["model"]
    X_trans = preprocessor.transform(X_df)
    raw_names = list(preprocessor.get_feature_names_out())
    clean_names = [_clean_feature_name(n) for n in raw_names]

    if isinstance(estimator, (LogisticRegression, Ridge)):
        explainer = shap.LinearExplainer(estimator, X_trans)
    else:
        explainer = shap.TreeExplainer(estimator)
    return explainer, X_trans, clean_names


def _extract_shap_matrix(explainer, X_trans: np.ndarray) -> np.ndarray:
    sv = explainer.shap_values(X_trans)
    if isinstance(sv, list):
        # Binary classifier list output -> class 1
        arr = np.asarray(sv[1] if len(sv) > 1 else sv[0])
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            # (n_samples, n_features, 2) -> class 1
            arr = arr[:, :, 1]
    return arr


def train_all_models(
    engine: Engine | None = None, artifacts_dir: Path = ARTIFACTS_DIR
) -> dict[str, Any]:
    """Train & compare placement classifiers and salary regressors, compute SHAP, and persist artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = load_ml_dataset(engine=engine)
    if df.empty:
        raise ValueError("Database contains no student records to train on.")

    top_skills = extract_top_skills(df, top_n=12)
    skill_cols = [_skill_col_name(sk) for sk in top_skills]
    numeric_cols = BASE_NUMERIC_FEATURES + skill_cols

    # --- 1. Placement Classification ---
    clf_df = df[df["status"].isin(["Placed", "Not Placed"])].copy()
    if len(clf_df) < 15 or clf_df["status"].nunique() < 2:
        raise ValueError("Need at least 15 labeled Placed/Not Placed records with both classes.")

    X_clf = build_feature_dataframe(clf_df, top_skills)
    y_clf = (clf_df["status"] == "Placed").astype(int).to_numpy()

    n_splits_clf = min(5, int(np.bincount(y_clf).min()))
    n_splits_clf = max(2, n_splits_clf)
    skf = StratifiedKFold(n_splits=n_splits_clf, shuffle=True, random_state=42)

    clf_candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.08,
            n_jobs=1,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    clf_results: list[dict[str, Any]] = []
    best_clf_name = ""
    best_clf_score = -1.0
    best_clf_pipe: Pipeline | None = None
    best_cm: list[list[int]] = []
    best_roc: dict[str, list[float]] = {"fpr": [], "tpr": []}

    for name, est in clf_candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(numeric_cols, CATEGORICAL_FEATURES)),
                ("model", est),
            ]
        )
        oof_proba = cross_val_predict(pipe, X_clf, y_clf, cv=skf, method="predict_proba")[:, 1]
        oof_pred = (oof_proba >= 0.5).astype(int)

        acc = float(accuracy_score(y_clf, oof_pred))
        prec = float(precision_score(y_clf, oof_pred, zero_division=0))
        rec = float(recall_score(y_clf, oof_pred, zero_division=0))
        f1 = float(f1_score(y_clf, oof_pred, zero_division=0))
        auc = float(roc_auc_score(y_clf, oof_proba))
        cm = confusion_matrix(y_clf, oof_pred).tolist()
        fpr, tpr, _ = roc_curve(y_clf, oof_proba)

        clf_results.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
            }
        )

        composite = 0.5 * f1 + 0.5 * auc
        if composite > best_clf_score:
            best_clf_score = composite
            best_clf_name = name
            best_clf_pipe = pipe
            best_cm = cm
            best_roc = {
                "fpr": [round(float(v), 4) for v in fpr],
                "tpr": [round(float(v), 4) for v in tpr],
            }

    assert best_clf_pipe is not None
    best_clf_pipe.fit(X_clf, y_clf)

    clf_explainer, X_clf_trans, trans_feature_names = _build_shap_explainer(best_clf_pipe, X_clf)
    clf_shap_matrix = _extract_shap_matrix(clf_explainer, X_clf_trans)
    mean_abs_shap = np.abs(clf_shap_matrix).mean(axis=0)
    global_shap_importance = sorted(
        [
            {"feature": fname, "mean_abs_shap": round(float(val), 5)}
            for fname, val in zip(trans_feature_names, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # --- 2. Salary Regression ---
    reg_df = df[(df["status"] == "Placed") & (df["salary"].notna())].copy()
    if len(reg_df) < 10:
        raise ValueError("Need at least 10 placed students with non-null salary for regression.")

    X_reg = build_feature_dataframe(reg_df, top_skills)
    y_reg = reg_df["salary"].astype(float).to_numpy()

    n_splits_reg = min(5, len(reg_df))
    kf = KFold(n_splits=n_splits_reg, shuffle=True, random_state=42)

    reg_candidates = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=42),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.08,
            n_jobs=1,
            random_state=42,
        ),
    }

    reg_results: list[dict[str, Any]] = []
    best_reg_name = ""
    best_reg_rmse = float("inf")
    best_reg_pipe: Pipeline | None = None
    best_reg_scatter: dict[str, list[float]] = {"actual": [], "predicted": []}

    for name, est in reg_candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(numeric_cols, CATEGORICAL_FEATURES)),
                ("model", est),
            ]
        )
        oof_pred = cross_val_predict(pipe, X_reg, y_reg, cv=kf)
        rmse = float(root_mean_squared_error(y_reg, oof_pred))
        mae = float(mean_absolute_error(y_reg, oof_pred))
        r2 = float(r2_score(y_reg, oof_pred))

        reg_results.append(
            {
                "model": name,
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "r2": round(r2, 4),
            }
        )

        if rmse < best_reg_rmse:
            best_reg_rmse = rmse
            best_reg_name = name
            best_reg_pipe = pipe
            best_reg_scatter = {
                "actual": [round(float(v), 2) for v in y_reg],
                "predicted": [round(float(v), 2) for v in oof_pred],
            }

    assert best_reg_pipe is not None
    best_reg_pipe.fit(X_reg, y_reg)

    # --- 3. Persist Artifacts ---
    placement_model_path = artifacts_dir / "placement_model.joblib"
    salary_model_path = artifacts_dir / "salary_model.joblib"
    metadata_path = artifacts_dir / "feature_metadata.joblib"
    metrics_path = artifacts_dir / "metrics.json"

    joblib.dump(best_clf_pipe, placement_model_path)
    joblib.dump(best_reg_pipe, salary_model_path)

    metadata = {
        "top_skills": top_skills,
        "numeric_cols": numeric_cols,
        "categorical_cols": CATEGORICAL_FEATURES,
        "transformed_feature_names": trans_feature_names,
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "salary_rmse": round(best_reg_rmse, 2),
        "clf_explainer": clf_explainer,
    }
    joblib.dump(metadata, metadata_path)

    metrics_payload = {
        "dataset_rows": int(len(df)),
        "clf_training_rows": int(len(clf_df)),
        "reg_training_rows": int(len(reg_df)),
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "salary_rmse": round(best_reg_rmse, 2),
        "classifiers": clf_results,
        "regressors": reg_results,
        "confusion_matrix": best_cm,
        "roc_curve": best_roc,
        "salary_actual_vs_pred": best_reg_scatter,
        "global_shap_importance": global_shap_importance[:15],
        "top_skills": top_skills,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Bust cache
    _ARTIFACT_CACHE["mtime"] = None
    _ARTIFACT_CACHE["data"] = None
    return metrics_payload


def _load_persisted_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any] | None:
    placement_path = artifacts_dir / "placement_model.joblib"
    salary_path = artifacts_dir / "salary_model.joblib"
    metadata_path = artifacts_dir / "feature_metadata.joblib"
    if not (placement_path.exists() and salary_path.exists() and metadata_path.exists()):
        return None

    mtime = max(
        placement_path.stat().st_mtime,
        salary_path.stat().st_mtime,
        metadata_path.stat().st_mtime,
    )
    if _ARTIFACT_CACHE["data"] is not None and _ARTIFACT_CACHE["mtime"] == mtime:
        return _ARTIFACT_CACHE["data"]

    loaded = {
        "placement_model": joblib.load(placement_path),
        "salary_model": joblib.load(salary_path),
        "metadata": joblib.load(metadata_path),
    }
    _ARTIFACT_CACHE["mtime"] = mtime
    _ARTIFACT_CACHE["data"] = loaded
    return loaded


def load_metrics(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any] | None:
    """Load persisted metrics.json if available."""
    metrics_path = artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_and_explain_student(
    student_record: dict[str, Any], artifacts_dir: Path = ARTIFACTS_DIR
) -> dict[str, Any] | None:
    """Run fast persisted ML inference + local SHAP explanation for a single student."""
    artifacts = _load_persisted_artifacts(artifacts_dir=artifacts_dir)
    if artifacts is None:
        return None

    meta = artifacts["metadata"]
    clf_pipe: Pipeline = artifacts["placement_model"]
    reg_pipe: Pipeline = artifacts["salary_model"]
    top_skills: list[str] = meta["top_skills"]

    row_df = pd.DataFrame(
        [
            {
                "cgpa": student_record.get("cgpa"),
                "ssc_p": student_record.get("ssc_p"),
                "hsc_p": student_record.get("hsc_p"),
                "degree_p": student_record.get("degree_p"),
                "etest_p": student_record.get("etest_p"),
                "internship_count": student_record.get("internship_count", 0),
                "workex_flag": int(bool(student_record.get("workex_flag", False))),
                "skill_count": len(student_record.get("skills", [])),
                "branch": student_record.get("branch", "Unknown"),
                "specialization": student_record.get("specialization", "General"),
                "gender": student_record.get("gender", "M"),
                "skills_list": student_record.get("skills", []),
            }
        ]
    )

    X_row = build_feature_dataframe(row_df, top_skills)
    prob = float(clf_pipe.predict_proba(X_row)[0, 1]) * 100.0
    pred_salary = float(reg_pipe.predict(X_row)[0])
    rmse = float(meta.get("salary_rmse", 60000.0))

    if prob >= 70.0:
        risk_tier = "High Readiness"
    elif prob >= 40.0:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "High Risk"

    X_trans = clf_pipe.named_steps["preprocessor"].transform(X_row)
    shap_vals = _extract_shap_matrix(meta["clf_explainer"], X_trans)[0]
    feature_names: list[str] = meta["transformed_feature_names"]

    contributions = [
        {"feature": fname, "shap_value": round(float(val), 4)}
        for fname, val in zip(feature_names, shap_vals)
        if abs(float(val)) > 1e-4
    ]
    pos_shap = sorted(
        [c for c in contributions if c["shap_value"] > 0],
        key=lambda x: x["shap_value"],
        reverse=True,
    )[:5]
    neg_shap = sorted(
        [c for c in contributions if c["shap_value"] < 0],
        key=lambda x: x["shap_value"],
    )[:5]

    return {
        "placement_probability": round(prob, 2),
        "risk_tier": risk_tier,
        "predicted_salary": round(max(0.0, pred_salary), 2),
        "salary_range_low": round(max(0.0, pred_salary - rmse), 2),
        "salary_range_high": round(max(0.0, pred_salary + rmse), 2),
        "top_positive_shap": pos_shap,
        "top_negative_shap": neg_shap,
    }


def batch_predict_probabilities(
    df: pd.DataFrame, artifacts_dir: Path = ARTIFACTS_DIR
) -> np.ndarray | None:
    """Fast vectorized placement probability prediction for cohort risk tables."""
    artifacts = _load_persisted_artifacts(artifacts_dir=artifacts_dir)
    if artifacts is None or df.empty:
        return None
    X = build_feature_dataframe(df, artifacts["metadata"]["top_skills"])
    probs = artifacts["placement_model"].predict_proba(X)[:, 1] * 100.0
    return np.round(probs, 2)
