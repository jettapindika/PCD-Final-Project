"""Track A: Image-level pothole screening using classical PCD features + ML."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.features import extract_image_features, get_image_feature_names

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = BASE_DIR / "data" / "track_a" / "manifest.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

ALL_GROUPS = ("color", "texture", "hog", "edge_freq")


def _load_image_and_extract(args: tuple[str, bool]) -> np.ndarray:
    rel_path, enhance = args
    img = cv2.imread(str(BASE_DIR / rel_path))
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {BASE_DIR / rel_path}")
    return extract_image_features(img, enhance=enhance, groups=ALL_GROUPS)


def _compute_group_slices() -> dict[str, slice]:
    slices: dict[str, slice] = {}
    offset = 0
    for grp in ALL_GROUPS:
        dim = len(get_image_feature_names((grp,)))
        slices[grp] = slice(offset, offset + dim)
        offset += dim
    return slices


def _build_model_specs() -> list[tuple[str, Any, dict[str, Any]]]:
    return [
        (
            "SVM (RBF)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED)),
                ]
            ),
            {"clf__C": [0.5, 1.0, 3.0, 10.0], "clf__gamma": ["scale", 0.01]},
        ),
        (
            "SVM (Linear)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(class_weight="balanced", max_iter=8000, random_state=SEED),
                            cv=3,
                        ),
                    ),
                ]
            ),
            {"clf__estimator__C": [0.01, 0.1, 1.0, 5.0]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
            {"max_depth": [None, 16], "min_samples_leaf": [1, 3]},
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(random_state=SEED, max_iter=200),
            {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]},
        ),
        (
            "Logistic Regression (L2)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
                ]
            ),
            {"clf__C": [0.05, 0.2, 1.0, 5.0]},
        ),
        (
            "k-NN",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]},
        ),
    ]


def _benchmark_single_image_latency(
    model: Any,
    img_paths: list[str],
    enhance: bool,
    groups: tuple[str, ...] = ALL_GROUPS,
) -> float:
    sample_paths = img_paths[: min(30, len(img_paths))]
    imgs = [cv2.imread(str(BASE_DIR / p)) for p in sample_paths]
    t0 = time.perf_counter()
    for img in imgs:
        feat = extract_image_features(img, enhance=enhance, groups=groups).reshape(1, -1)
        _ = model.predict_proba(feat)[0, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / max(len(imgs), 1)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST_PATH)
    print(f"[Track A] Loaded {len(df)} deduplicated images from {MANIFEST_PATH}")

    t_feat0 = time.perf_counter()
    X_enh = np.vstack(
        joblib.Parallel(n_jobs=-1)(
            joblib.delayed(_load_image_and_extract)((p, True)) for p in df["image_path"]
        )
    )
    X_raw = np.vstack(
        joblib.Parallel(n_jobs=-1)(
            joblib.delayed(_load_image_and_extract)((p, False)) for p in df["image_path"]
        )
    )
    print(
        f"[Track A] Extracted {X_enh.shape[1]} PCD features (enhanced + raw) in "
        f"{time.perf_counter() - t_feat0:.2f}s"
    )

    y = df["label"].to_numpy(dtype=np.int32)
    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    X_tr, y_tr = X_enh[train_mask], y[train_mask]
    X_val, y_val = X_enh[val_mask], y[val_mask]
    X_te, y_te = X_enh[test_mask], y[test_mask]
    test_paths = df.loc[test_mask, "image_path"].tolist()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    for name, est, param_grid in _build_model_specs():
        t0 = time.perf_counter()
        gs = GridSearchCV(
            est,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        best_est = gs.best_estimator_
        fitted_models[name] = best_est

        best_idx = gs.best_index_
        cv_mean = float(gs.cv_results_["mean_test_score"][best_idx])
        cv_std = float(gs.cv_results_["std_test_score"][best_idx])

        val_pred = best_est.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))

        te_pred = best_est.predict(X_te)
        te_prob = best_est.predict_proba(X_te)[:, 1]
        test_probs_by_model[name] = te_prob

        infer_ms = _benchmark_single_image_latency(best_est, test_paths, enhance=True)

        tmp_path = MODELS_DIR / "_tmp_size_check.joblib"
        joblib.dump(best_est, tmp_path, compress=3)
        size_kb = os.path.getsize(tmp_path) / 1024.0
        tmp_path.unlink(missing_ok=True)

        row = {
            "Model": name,
            "Best_Params": str(gs.best_params_),
            "CV_F1_Mean": round(cv_mean, 4),
            "CV_F1_Std": round(cv_std, 4),
            "Val_F1": round(val_f1, 4),
            "Test_Acc": round(float(accuracy_score(y_te, te_pred)), 4),
            "Test_Precision": round(float(precision_score(y_te, te_pred, zero_division=0)), 4),
            "Test_Recall": round(float(recall_score(y_te, te_pred, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_te, te_pred, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_te, te_prob)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_te, te_prob)), 4),
            "Train_Time_s": round(train_time, 3),
            "Infer_ms_per_img": round(infer_ms, 2),
            "Model_Size_KB": round(size_kb, 1),
        }
        rows.append(row)
        print(
            f"  -> {name:<25s} | Val_F1={row['Val_F1']:.4f} | Test_F1={row['Test_F1']:.4f} "
            f"| AUC={row['Test_ROC_AUC']:.4f} | {row['Infer_ms_per_img']:.1f} ms/img"
        )

    models_df = pd.DataFrame(rows).sort_values(["Val_F1", "Test_F1", "Test_ROC_AUC"], ascending=False)
    models_df.to_csv(RESULTS_DIR / "track_a_models.csv", index=False)

    best_model_name = str(models_df.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]
    joblib.dump(
        {
            "model_name": best_model_name,
            "estimator": best_model,
            "enhance": True,
            "groups": ALL_GROUPS,
            "feature_names": get_image_feature_names(ALL_GROUPS),
        },
        MODELS_DIR / "track_a_best.joblib",
        compress=3,
    )
    print(f"[Track A] Best model selected by Val_F1: {best_model_name}")

    # Save test predictions (best + top 3 models for ROC/PR curves)
    pred_df = pd.DataFrame(
        {
            "image_path": test_paths,
            "y_true": y_te,
            "y_pred": best_model.predict(X_te),
            "y_prob_best": test_probs_by_model[best_model_name],
        }
    )
    for m_name in models_df["Model"].tolist():
        safe_col = "prob_" + "".join(ch.lower() if ch.isalnum() else "_" for ch in m_name).strip("_")
        pred_df[safe_col] = test_probs_by_model[m_name]
    pred_df.to_csv(RESULTS_DIR / "track_a_test_preds.csv", index=False)

    # Feature & Enhancement Ablation Study using both best model family and Random Forest
    slices = _compute_group_slices()
    ablation_configs = [
        ("Color only", ("color",), True),
        ("Texture (LBP+GLCM) only", ("texture",), True),
        ("HOG only", ("hog",), True),
        ("Edge+BlackHat+FFT only", ("edge_freq",), True),
        ("Full Fusion (Raw / No Enhancement)", ALL_GROUPS, False),
        ("Full Fusion + PCD Enhancement (CLAHE+Bilateral)", ALL_GROUPS, True),
    ]

    spec_lookup = {name: (est, grid) for name, est, grid in _build_model_specs()}
    ablation_rows: list[dict[str, Any]] = []
    for eval_name in dict.fromkeys([best_model_name, "Random Forest"]):
        base_est, param_grid = spec_lookup[eval_name]
        for cfg_name, grp_tuple, use_enh in ablation_configs:
            src_X = X_enh if use_enh else X_raw
            cols = np.concatenate([np.arange(slices[g].start, slices[g].stop) for g in grp_tuple])
            X_sub_tr = src_X[train_mask][:, cols]
            X_sub_val = src_X[val_mask][:, cols]
            X_sub_te = src_X[test_mask][:, cols]

            gs_ab = GridSearchCV(base_est, param_grid=param_grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
            gs_ab.fit(X_sub_tr, y_tr)
            m = gs_ab.best_estimator_

            val_pred = m.predict(X_sub_val)
            te_pred = m.predict(X_sub_te)
            te_prob = m.predict_proba(X_sub_te)[:, 1]
            ablation_rows.append(
                {
                    "Classifier": eval_name,
                    "Configuration": cfg_name,
                    "Feature_Dims": int(len(cols)),
                    "Enhanced": use_enh,
                    "Val_F1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                    "Test_Acc": round(float(accuracy_score(y_te, te_pred)), 4),
                    "Test_Precision": round(float(precision_score(y_te, te_pred, zero_division=0)), 4),
                    "Test_Recall": round(float(recall_score(y_te, te_pred, zero_division=0)), 4),
                    "Test_F1": round(float(f1_score(y_te, te_pred, zero_division=0)), 4),
                    "Test_ROC_AUC": round(float(roc_auc_score(y_te, te_prob)), 4),
                }
            )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RESULTS_DIR / "track_a_ablation.csv", index=False)

    # Feature importance (Random Forest Gini + Best Model Permutation on Val)
    feat_names = get_image_feature_names(ALL_GROUPS)
    rf_est = fitted_models["Random Forest"]
    perm = permutation_importance(
        best_model, X_val, y_val, scoring="f1", n_repeats=10, random_state=SEED, n_jobs=-1
    )

    def _feat_group(fn: str) -> str:
        if fn.startswith("color_"):
            return "Color (HSV/Lab)"
        if fn.startswith("tex_"):
            return "Texture (LBP/GLCM)"
        if fn.startswith("hog_"):
            return "Shape/Grad (HOG)"
        return "Edge/BlackHat/FFT"

    imp_df = pd.DataFrame(
        {
            "feature": feat_names,
            "group": [_feat_group(fn) for fn in feat_names],
            "rf_importance": rf_est.feature_importances_,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values("rf_importance", ascending=False)
    imp_df.to_csv(RESULTS_DIR / "track_a_feature_importance.csv", index=False)
    print("[Track A] Saved models, ablation, predictions, and feature importances.")


if __name__ == "__main__":
    main()
