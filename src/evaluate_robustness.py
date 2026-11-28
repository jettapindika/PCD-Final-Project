"""Domain degradation stress test for Classical PCD + ML pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.features import extract_image_features, extract_patch_features_from_maps
from src.preprocessing import apply_domain_degradation, precompute_image_maps
from src.proposals import generate_classical_proposals, nms
from src.train_detect import _boxes_map_to_orig, compute_voc_ap

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

TRACK_A_MODES = ["clean", "blur", "low_light", "weather", "cctv_oblique"]
TRACK_B_MODES = ["clean", "blur", "low_light", "cctv_oblique"]


def evaluate_track_a_robustness() -> list[dict[str, Any]]:
    manifest = pd.read_csv(BASE_DIR / "data" / "track_a" / "manifest.csv")
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)

    bundle = joblib.load(MODELS_DIR / "track_a_best.joblib")
    model_enh = bundle["estimator"]
    model_name = bundle["model_name"]
    groups = tuple(bundle["groups"])

    # Also fit a matching Raw-feature model of the exact same classifier family for fair Raw vs Enhanced comparison
    from sklearn.base import clone

    X_tr_raw = np.vstack(
        joblib.Parallel(n_jobs=-1)(
            joblib.delayed(
                lambda p: extract_image_features(cv2.imread(str(BASE_DIR / p)), enhance=False, groups=groups)
            )(p)
            for p in train_df["image_path"]
        )
    )
    model_raw = clone(model_enh)
    model_raw.fit(X_tr_raw, train_df["label"].to_numpy(dtype=np.int32))

    y_te = test_df["label"].to_numpy(dtype=np.int32)
    rows: list[dict[str, Any]] = []

    for mode in TRACK_A_MODES:
        for enh_flag, clf, pipe_label in [
            (False, model_raw, "Raw (No Enhancement)"),
            (True, model_enh, "PCD Enhanced (CLAHE + Bilateral)"),
        ]:

            def _feat_one(idx: int, rel_p: str) -> np.ndarray:
                img = cv2.imread(str(BASE_DIR / rel_p))
                deg_img, _ = apply_domain_degradation(img, mode=mode, seed=SEED + idx)
                return extract_image_features(deg_img, enhance=enh_flag, groups=groups)

            X_deg = np.vstack(
                joblib.Parallel(n_jobs=-1)(
                    joblib.delayed(_feat_one)(i, p) for i, p in enumerate(test_df["image_path"])
                )
            )
            preds = clf.predict(X_deg)
            probs = clf.predict_proba(X_deg)[:, 1]
            rows.append(
                {
                    "Track": "Track A (Classification)",
                    "Model": model_name,
                    "Pipeline": pipe_label,
                    "Condition": mode,
                    "Metric_Name": "F1 / ROC-AUC",
                    "Primary_Score": round(float(f1_score(y_te, preds, zero_division=0)), 4),
                    "Secondary_Score": round(float(roc_auc_score(y_te, probs)), 4),
                    "Accuracy": round(float(accuracy_score(y_te, preds)), 4),
                }
            )
            print(
                f"[Robustness Track A] {mode:<13s} | {pipe_label:<33s} | "
                f"F1={rows[-1]['Primary_Score']:.4f} | AUC={rows[-1]['Secondary_Score']:.4f}"
            )

    return rows


def evaluate_track_b_robustness() -> list[dict[str, Any]]:
    with open(BASE_DIR / "data" / "track_b" / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    test_items = [it for it in manifest if it["split"] == "test"]

    bundle = joblib.load(MODELS_DIR / "track_b_patch_best.joblib")
    clf = bundle["estimator"]
    model_name = bundle["model_name"]

    det_csv = pd.read_csv(RESULTS_DIR / "track_b_detection.csv")
    b2_row = det_csv[det_csv["Method"].str.startswith("B2:")].iloc[0]
    conf_thr = float(b2_row["Conf_Thresh"])

    rows: list[dict[str, Any]] = []
    for mode in TRACK_B_MODES:
        for enh_flag, pipe_label in [
            (False, "Raw (No Enhancement)"),
            (True, "PCD Enhanced (CLAHE + Bilateral)"),
        ]:

            def _eval_one(idx: int, it: dict[str, Any]) -> tuple[str, np.ndarray, list[tuple[np.ndarray, float]]]:
                img = cv2.imread(str(BASE_DIR / it["image_path"]))
                deg_img, deg_boxes = apply_domain_degradation(img, mode=mode, bboxes=it["boxes"], seed=SEED + idx)
                maps = precompute_image_maps(deg_img, enhance=enh_flag, max_side=480)
                cands = generate_classical_proposals(maps, max_proposals=135, nms_iou=0.68, return_orig_coords=False)
                gt_arr = np.asarray(deg_boxes, dtype=np.float32) if deg_boxes else np.zeros((0, 4), dtype=np.float32)
                if len(cands) == 0:
                    return it["image_id"], gt_arr, []
                feats = np.vstack([extract_patch_features_from_maps(maps, b, include_geom=False) for b in cands])
                probs = clf.predict_proba(feats)[:, 1].astype(np.float32)
                mask = probs >= 0.05
                if not mask.any():
                    return it["image_id"], gt_arr, []
                boxes_orig = _boxes_map_to_orig(cands[mask], maps)
                probs_filt = probs[mask]
                keep = nms(boxes_orig, probs_filt, iou_thresh=0.40)
                preds = [(boxes_orig[k], float(probs_filt[k])) for k in keep]
                return it["image_id"], gt_arr, preds

            res = joblib.Parallel(n_jobs=-1)(
                joblib.delayed(_eval_one)(i, it) for i, it in enumerate(test_items)
            )
            gts = {img_id: gt for img_id, gt, _ in res}
            preds = {img_id: plist for img_id, _, plist in res}
            ap50 = compute_voc_ap(preds, gts, iou_thresh=0.50, conf_eval_thresh=conf_thr)
            ap25 = compute_voc_ap(preds, gts, iou_thresh=0.25, conf_eval_thresh=conf_thr)
            rows.append(
                {
                    "Track": "Track B (Detection B2)",
                    "Model": model_name,
                    "Pipeline": pipe_label,
                    "Condition": mode,
                    "Metric_Name": "mAP@0.50 / mAP@0.25",
                    "Primary_Score": ap50["ap"],
                    "Secondary_Score": ap25["ap"],
                    "Accuracy": ap50["f1"],
                }
            )
            print(
                f"[Robustness Track B] {mode:<13s} | {pipe_label:<33s} | "
                f"mAP@0.50={ap50['ap']:.4f} | mAP@0.25={ap25['ap']:.4f}"
            )

    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = evaluate_track_a_robustness() + evaluate_track_b_robustness()
    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "robustness_stress_test.csv", index=False)
    print(f"[Robustness] Saved stress-test results to {RESULTS_DIR / 'robustness_stress_test.csv'}")


if __name__ == "__main__":
    main()
