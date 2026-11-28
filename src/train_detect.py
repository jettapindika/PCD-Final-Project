"""Track B: Classical PCD patch verification, Hard Negative Mining, and object localization."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import extract_patch_features_from_maps
from src.preprocessing import precompute_image_maps
from src.proposals import (
    compute_iou_matrix,
    generate_classical_proposals,
    generate_sliding_windows,
    nms,
    propose_blackhat_otsu,
)

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = BASE_DIR / "data" / "track_b" / "manifest.json"
SUMMARY_PATH = BASE_DIR / "results" / "dataset_summary.json"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"


def _boxes_orig_to_map(boxes: list[list[float]], maps: dict[str, Any]) -> np.ndarray:
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(boxes, dtype=np.float32).copy()
    arr[:, [0, 2]] *= maps["scale"]
    arr[:, [1, 3]] *= maps["scale_y"]
    return arr


def _boxes_map_to_orig(boxes: np.ndarray, maps: dict[str, Any]) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(boxes, dtype=np.float32).copy()
    arr[:, [0, 2]] /= maps["scale"]
    arr[:, [1, 3]] /= maps["scale_y"]
    arr[:, [0, 2]] = np.clip(arr[:, [0, 2]], 0.0, float(maps["orig_w"]))
    arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0.0, float(maps["orig_h"]))
    return arr


def _precompute_item(item: dict[str, Any]) -> dict[str, Any]:
    img = cv2.imread(str(BASE_DIR / item["image_path"]))
    if img is None:
        raise FileNotFoundError(f"Missing image: {BASE_DIR / item['image_path']}")
    maps = precompute_image_maps(img, enhance=True, max_side=480)
    gt_orig = np.asarray(item["boxes"], dtype=np.float32)
    gt_map = _boxes_orig_to_map(item["boxes"], maps)
    return {
        "image_id": item["image_id"],
        "image_path": item["image_path"],
        "split": item["split"],
        "img_bgr": img,
        "maps": maps,
        "gt_orig": gt_orig,
        "gt_map": gt_map,
    }


def evaluate_proposal_recall(val_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure Stage-1 multi-cue classical proposal recall on Track B val split."""
    total_gt = 0
    hits_25 = 0
    hits_50 = 0
    prop_counts: list[int] = []
    times_ms: list[float] = []

    for rec in val_items:
        t0 = time.perf_counter()
        props = generate_classical_proposals(rec["maps"], max_proposals=135, nms_iou=0.68, return_orig_coords=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        prop_counts.append(len(props))

        gt = rec["gt_map"]
        total_gt += len(gt)
        if len(props) > 0 and len(gt) > 0:
            ious = compute_iou_matrix(gt, props)
            max_ious = ious.max(axis=1)
            hits_25 += int((max_ious >= 0.25).sum())
            hits_50 += int((max_ious >= 0.50).sum())

    res = {
        "val_images": len(val_items),
        "total_gt_boxes": int(total_gt),
        "recall_iou_025": round(hits_25 / max(total_gt, 1), 4),
        "recall_iou_050": round(hits_50 / max(total_gt, 1), 4),
        "avg_proposals_per_img": round(float(np.mean(prop_counts)), 1),
        "avg_proposal_ms_per_img": round(float(np.mean(times_ms)), 2),
    }
    print(
        f"[Track B Proposals] Val Recall@0.25={res['recall_iou_025']:.4f}, "
        f"Recall@0.50={res['recall_iou_050']:.4f}, "
        f"avg_props={res['avg_proposals_per_img']}, {res['avg_proposal_ms_per_img']} ms/img"
    )
    return res


def _build_image_patches(
    rec: dict[str, Any],
    rng_seed: int,
    neg_per_pos: int = 3,
    include_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    maps = rec["maps"]
    gt_map = rec["gt_map"]
    w, h = maps["w"], maps["h"]

    feats: list[np.ndarray] = []
    labels: list[int] = []

    for box in gt_map:
        feats.append(extract_patch_features_from_maps(maps, box, include_geom=False))
        labels.append(1)

    if include_flip:
        flipped_img = cv2.flip(rec["img_bgr"], 1)
        f_maps = precompute_image_maps(flipped_img, enhance=True, max_side=480)
        for box in gt_map:
            fx1 = float(w) - float(box[2])
            fx2 = float(w) - float(box[0])
            feats.append(extract_patch_features_from_maps(f_maps, [fx1, box[1], fx2, box[3]], include_geom=False))
            labels.append(1)

    # Matched-scale random negatives (mirroring positive scale & vertical location)
    neg_boxes: list[list[float]] = []
    target_rand_negs = max(3, len(gt_map) * neg_per_pos)
    attempts = 0
    while len(neg_boxes) < target_rand_negs and attempts < target_rand_negs * 25:
        attempts += 1
        ref = gt_map[int(rng.integers(0, len(gt_map)))]
        bw = max(16.0, float(ref[2] - ref[0]) * float(rng.uniform(0.8, 1.25)))
        bh = max(12.0, float(ref[3] - ref[1]) * float(rng.uniform(0.8, 1.25)))
        if bw >= w - 2 or bh >= h - 2:
            continue
        x1 = float(rng.uniform(0.0, max(1.0, w - bw)))
        # Keep negative vertical center near positive band with jitter
        yc_ref = 0.5 * float(ref[1] + ref[3])
        yc = float(np.clip(yc_ref + rng.normal(0.0, h * 0.15), bh * 0.5, h - bh * 0.5))
        y1 = float(np.clip(yc - bh * 0.5, 0.0, h - bh))
        cand = np.asarray([[x1, y1, x1 + bw, y1 + bh]], dtype=np.float32)
        if compute_iou_matrix(cand, gt_map).max() < 0.15:
            neg_boxes.append([x1, y1, x1 + bw, y1 + bh])

    # Supplement with proposal-generated negatives (IoU < 0.15)
    props = generate_classical_proposals(maps, max_proposals=80, nms_iou=0.65, return_orig_coords=False)
    if len(props) > 0:
        prop_ious = compute_iou_matrix(props, gt_map).max(axis=1)
        bg_props = props[prop_ious < 0.15]
        if len(bg_props) > 0:
            pick_idx = rng.choice(len(bg_props), size=min(6, len(bg_props)), replace=False)
            for idx in pick_idx:
                neg_boxes.append(bg_props[int(idx)].tolist())

    for nb in neg_boxes:
        feats.append(extract_patch_features_from_maps(maps, nb, include_geom=False))
        labels.append(0)

    return np.vstack(feats).astype(np.float32), np.asarray(labels, dtype=np.int32)


def _assemble_split_patches(
    items: list[dict[str, Any]],
    seed_offset: int,
    neg_per_pos: int = 3,
    include_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    res = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_build_image_patches)(rec, SEED + seed_offset + idx, neg_per_pos, include_flip)
        for idx, rec in enumerate(items)
    )
    X = np.vstack([r[0] for r in res])
    y = np.concatenate([r[1] for r in res])
    return X, y


def compute_voc_ap(
    preds_by_img: dict[str, list[tuple[np.ndarray, float]]],
    gts_by_img: dict[str, np.ndarray],
    iou_thresh: float = 0.50,
    conf_eval_thresh: float = 0.45,
) -> dict[str, Any]:
    """Compute exact PASCAL VOC all-point interpolated AP + operating-point P/R/F1/IoU."""
    flat_preds: list[tuple[str, np.ndarray, float]] = []
    total_gt = sum(len(v) for v in gts_by_img.values())

    for img_id, plist in preds_by_img.items():
        for box, score in plist:
            flat_preds.append((img_id, box, float(score)))

    flat_preds.sort(key=lambda x: -x[2])

    matched = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in gts_by_img.items()}
    tp = np.zeros(len(flat_preds), dtype=np.float32)
    fp = np.zeros(len(flat_preds), dtype=np.float32)
    tp_ious: list[float] = []
    op_tp = 0
    op_fp = 0

    for i, (img_id, pbox, score) in enumerate(flat_preds):
        gts = gts_by_img.get(img_id, np.zeros((0, 4), dtype=np.float32))
        best_iou = 0.0
        best_gt_idx = -1
        if len(gts) > 0:
            ious = compute_iou_matrix(pbox.reshape(1, 4), gts)[0]
            best_gt_idx = int(np.argmax(ious))
            best_iou = float(ious[best_gt_idx])

        is_tp = False
        if best_iou >= iou_thresh and best_gt_idx >= 0 and not matched[img_id][best_gt_idx]:
            matched[img_id][best_gt_idx] = True
            tp[i] = 1.0
            is_tp = True
        else:
            fp[i] = 1.0

        if score >= conf_eval_thresh:
            if is_tp:
                op_tp += 1
                tp_ious.append(best_iou)
            else:
                op_fp += 1

    if len(flat_preds) == 0 or total_gt == 0:
        return {
            "ap": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_iou_tp": 0.0,
            "curve_recall": [0.0],
            "curve_precision": [0.0],
        }

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))

    op_prec = float(op_tp) / float(op_tp + op_fp) if (op_tp + op_fp) > 0 else 0.0
    op_rec = float(op_tp) / float(total_gt) if total_gt > 0 else 0.0
    op_f1 = (2.0 * op_prec * op_rec / (op_prec + op_rec)) if (op_prec + op_rec) > 0 else 0.0
    mean_iou = float(np.mean(tp_ious)) if tp_ious else 0.0

    # Downsample curve to <= 120 points for compact JSON storage
    step = max(1, len(recalls) // 120)
    return {
        "ap": round(ap, 4),
        "precision": round(op_prec, 4),
        "recall": round(op_rec, 4),
        "f1": round(op_f1, 4),
        "mean_iou_tp": round(mean_iou, 4),
        "curve_recall": [round(float(x), 4) for x in recalls[::step]],
        "curve_precision": [round(float(x), 4) for x in precisions[::step]],
    }


def _score_boxes_on_item(
    rec: dict[str, Any],
    cand_fn: Any,
    clf: Any,
    conf_floor: float = 0.05,
    nms_iou: float = 0.40,
) -> tuple[str, list[tuple[np.ndarray, float]], float]:
    t0 = time.perf_counter()
    maps = rec["maps"]
    cands = cand_fn(maps)
    if len(cands) == 0:
        return rec["image_id"], [], (time.perf_counter() - t0) * 1000.0

    feats = np.vstack([extract_patch_features_from_maps(maps, b, include_geom=False) for b in cands])
    probs = clf.predict_proba(feats)[:, 1].astype(np.float32)

    mask = probs >= conf_floor
    if not mask.any():
        return rec["image_id"], [], (time.perf_counter() - t0) * 1000.0

    cands_filt = _boxes_map_to_orig(cands[mask], maps)
    probs_filt = probs[mask]
    keep = nms(cands_filt, probs_filt, iou_thresh=nms_iou)
    preds = [(cands_filt[k], float(probs_filt[k])) for k in keep]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return rec["image_id"], preds, elapsed_ms


def _run_b1_on_item(rec: dict[str, Any], nms_iou: float = 0.45) -> tuple[str, list[tuple[np.ndarray, float]], float]:
    t0 = time.perf_counter()
    boxes, scores = propose_blackhat_otsu(rec["maps"], nms_iou=nms_iou, return_orig_coords=True)
    preds = [(boxes[i], float(scores[i])) for i in range(len(boxes))]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return rec["image_id"], preds, elapsed_ms


def _tune_operating_point(
    raw_preds: dict[str, list[tuple[np.ndarray, float]]],
    gts_by_img: dict[str, np.ndarray],
    conf_grid: list[float],
) -> tuple[float, float]:
    best_conf = conf_grid[0]
    best_f1 = -1.0
    for c in conf_grid:
        res = compute_voc_ap(raw_preds, gts_by_img, iou_thresh=0.50, conf_eval_thresh=c)
        if res["f1"] > best_f1:
            best_f1 = res["f1"]
            best_conf = c
    return best_conf, best_f1


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    min_y_frac = 0.0
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            ds_sum = json.load(f)
        gt_ymin_min = ds_sum.get("track_b", {}).get("gt_ymin_ratio_quantiles", {}).get("min", 0.0)
        min_y_frac = max(0.0, float(gt_ymin_min) - 0.04)
    print(f"[Track B] Loaded {len(manifest)} images (empirical sliding-window min_y_frac={min_y_frac:.3f})")

    t0_maps = time.perf_counter()
    all_records = joblib.Parallel(n_jobs=-1)(joblib.delayed(_precompute_item)(it) for it in manifest)
    train_items = [r for r in all_records if r["split"] == "train"]
    val_items = [r for r in all_records if r["split"] == "val"]
    test_items = [r for r in all_records if r["split"] == "test"]
    print(
        f"[Track B] Precomputed PCD maps in {time.perf_counter() - t0_maps:.2f}s "
        f"(train={len(train_items)}, val={len(val_items)}, test={len(test_items)})"
    )

    # 1. Proposal Recall audit on Val
    prop_recall = evaluate_proposal_recall(val_items)
    with open(RESULTS_DIR / "track_b_proposal_recall.json", "w", encoding="utf-8") as f:
        json.dump(prop_recall, f, indent=2)

    # 2. Build leak-free patch classification datasets
    t0_p = time.perf_counter()
    X_tr, y_tr = _assemble_split_patches(train_items, seed_offset=1000, neg_per_pos=3, include_flip=True)
    X_val, y_val = _assemble_split_patches(val_items, seed_offset=2000, neg_per_pos=3, include_flip=False)
    X_te, y_te = _assemble_split_patches(test_items, seed_offset=3000, neg_per_pos=3, include_flip=False)
    print(
        f"[Track B Patches] Built in {time.perf_counter() - t0_p:.2f}s -> "
        f"train={len(y_tr)} (pos={int(y_tr.sum())}), val={len(y_val)} (pos={int(y_val.sum())}), "
        f"test={len(y_te)} (pos={int(y_te.sum())}), dim={X_tr.shape[1]}"
    )

    # 3. Benchmark Patch-Level Classifiers
    patch_specs = [
        (
            "SVM (RBF)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", C=3.0, probability=True, class_weight="balanced", random_state=SEED)),
                ]
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=250, max_depth=18, class_weight="balanced", random_state=SEED, n_jobs=-1
            ),
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=SEED),
        ),
        (
            "Logistic Regression (L2)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=SEED)),
                ]
            ),
        ),
    ]

    patch_rows: list[dict[str, Any]] = []
    fitted_patch: dict[str, Any] = {}
    train_times_patch: dict[str, float] = {}

    for name, est in patch_specs:
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        tr_s = time.perf_counter() - t0
        train_times_patch[name] = tr_s
        fitted_patch[name] = est

        val_pred = est.predict(X_val)
        te_pred = est.predict(X_te)
        te_prob = est.predict_proba(X_te)[:, 1]
        row = {
            "Model": name,
            "Val_F1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
            "Test_Acc": round(float(accuracy_score(y_te, te_pred)), 4),
            "Test_Precision": round(float(precision_score(y_te, te_pred, zero_division=0)), 4),
            "Test_Recall": round(float(recall_score(y_te, te_pred, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_te, te_pred, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_te, te_prob)), 4),
            "Train_Time_s": round(tr_s, 3),
        }
        patch_rows.append(row)
        print(
            f"  -> Patch {name:<25s} | Val_F1={row['Val_F1']:.4f} | Test_F1={row['Test_F1']:.4f} "
            f"| AUC={row['Test_ROC_AUC']:.4f} | {row['Train_Time_s']:.2f}s"
        )

    patch_df = pd.DataFrame(patch_rows).sort_values(["Val_F1", "Test_ROC_AUC"], ascending=False)
    best_patch_name = str(patch_df.iloc[0]["Model"])
    base_patch_clf = fitted_patch[best_patch_name]
    print(f"[Track B] Top patch classifier: {best_patch_name}")

    # 4. Hard Negative Mining (1 round on train images)
    def _mine_train_item(rec: dict[str, Any]) -> list[tuple[float, np.ndarray]]:
        props = generate_classical_proposals(rec["maps"], max_proposals=100, nms_iou=0.65, return_orig_coords=False)
        if len(props) == 0:
            return []
        ious = compute_iou_matrix(props, rec["gt_map"]).max(axis=1)
        bg_mask = ious < 0.15
        if not bg_mask.any():
            return []
        bg_props = props[bg_mask]
        feats = np.vstack([extract_patch_features_from_maps(rec["maps"], b, include_geom=False) for b in bg_props])
        probs = base_patch_clf.predict_proba(feats)[:, 1]
        hard_idx = np.where(probs >= 0.45)[0]
        return [(float(probs[i]), feats[i]) for i in hard_idx]

    t0_hnm = time.perf_counter()
    mined_nested = joblib.Parallel(n_jobs=-1)(joblib.delayed(_mine_train_item)(rec) for rec in train_items)
    hard_negs = [pair for sub in mined_nested for pair in sub]
    hard_negs.sort(key=lambda x: -x[0])
    hard_negs = hard_negs[:2000]

    # Retrain fresh instance of top patch classifier with HNM
    hnm_spec = dict(patch_specs)[best_patch_name]
    # Clone via sklearn.base.clone
    from sklearn.base import clone

    hnm_clf = clone(hnm_spec)
    if hard_negs:
        X_hn = np.vstack([x[1] for x in hard_negs]).astype(np.float32)
        y_hn = np.zeros(len(X_hn), dtype=np.int32)
        X_tr_hnm = np.vstack([X_tr, X_hn])
        y_tr_hnm = np.concatenate([y_tr, y_hn])
    else:
        X_tr_hnm, y_tr_hnm = X_tr, y_tr

    hnm_clf.fit(X_tr_hnm, y_tr_hnm)
    hnm_train_s = time.perf_counter() - t0_hnm + train_times_patch[best_patch_name]

    val_pred_hnm = hnm_clf.predict(X_val)
    te_pred_hnm = hnm_clf.predict(X_te)
    te_prob_hnm = hnm_clf.predict_proba(X_te)[:, 1]
    hnm_row = {
        "Model": f"{best_patch_name} + HNM",
        "Val_F1": round(float(f1_score(y_val, val_pred_hnm, zero_division=0)), 4),
        "Test_Acc": round(float(accuracy_score(y_te, te_pred_hnm)), 4),
        "Test_Precision": round(float(precision_score(y_te, te_pred_hnm, zero_division=0)), 4),
        "Test_Recall": round(float(recall_score(y_te, te_pred_hnm, zero_division=0)), 4),
        "Test_F1": round(float(f1_score(y_te, te_pred_hnm, zero_division=0)), 4),
        "Test_ROC_AUC": round(float(roc_auc_score(y_te, te_prob_hnm)), 4),
        "Train_Time_s": round(hnm_train_s, 3),
    }
    patch_df = pd.concat([patch_df, pd.DataFrame([hnm_row])], ignore_index=True)
    patch_df.to_csv(RESULTS_DIR / "track_b_patch_models.csv", index=False)
    print(
        f"[Track B HNM] Mined {len(hard_negs)} hard negatives | "
        f"Val_F1: {patch_df.iloc[0]['Val_F1']:.4f} -> {hnm_row['Val_F1']:.4f}, "
        f"Test_F1: {patch_df.iloc[0]['Test_F1']:.4f} -> {hnm_row['Test_F1']:.4f}"
    )

    # Prevent nested joblib thread oversubscription during parallel per-image inference
    if hasattr(hnm_clf, "set_params") and "n_jobs" in hnm_clf.get_params():
        hnm_clf.set_params(n_jobs=1)

    model_path = MODELS_DIR / "track_b_patch_best.joblib"
    joblib.dump({"model_name": f"{best_patch_name} + HNM", "estimator": hnm_clf, "min_y_frac": min_y_frac}, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024.0 * 1024.0)

    # 5. End-to-End Object Localization Benchmark (B1 vs B2 vs B3)
    val_gts = {r["image_id"]: r["gt_orig"] for r in val_items}
    test_gts = {r["image_id"]: r["gt_orig"] for r in test_items}

    def _cand_b2(maps: dict[str, Any]) -> np.ndarray:
        return generate_classical_proposals(maps, max_proposals=135, nms_iou=0.68, return_orig_coords=False)

    def _cand_b3(maps: dict[str, Any]) -> np.ndarray:
        return generate_sliding_windows(
            maps,
            w_fracs=(0.14, 0.22, 0.33, 0.46),
            aspect_ratios=(1.3, 2.2),
            stride_frac=0.35,
            min_y_frac=min_y_frac,
            return_orig_coords=False,
        )

    # Tune conf threshold on Val, then evaluate on Test (sequentially for honest single-image CPU latency)
    # Wait: use parallel on val for fast tuning, then measure single-image sequential latency on 25 test images
    # and parallel evaluation on full test for exact predictions.
    det_rows: list[dict[str, Any]] = []
    pr_curves: dict[str, Any] = {}
    test_preds_store: dict[str, dict[str, list[dict[str, Any]]]] = {}

    methods = [
        ("B1: Pure PCD (Black-Hat + Otsu)", "b1", 0.0, 0.0),
        (f"B2: PCD Proposals + {best_patch_name} (+HNM)", "b2", hnm_train_s, model_size_mb),
        (f"B3: Sliding Window + {best_patch_name} (+HNM)", "b3", hnm_train_s, model_size_mb),
    ]

    for m_label, code, tr_time, sz_mb in methods:
        if code == "b1":
            val_res = joblib.Parallel(n_jobs=-1)(joblib.delayed(_run_b1_on_item)(r, 0.45) for r in val_items)
            val_preds = {img_id: plist for img_id, plist, _ in val_res}
            conf_thr, _ = _tune_operating_point(val_preds, val_gts, [0.10, 0.15, 0.22, 0.30, 0.40, 0.50])

            te_res = joblib.Parallel(n_jobs=-1)(joblib.delayed(_run_b1_on_item)(r, 0.45) for r in test_items)
            # Honest 1-CPU sequential latency on 30 test images
            lat_samples = [_run_b1_on_item(r, 0.45)[2] for r in test_items[:30]]
        else:
            cand_fn = _cand_b2 if code == "b2" else _cand_b3
            best_nms = 0.40
            best_conf = 0.50
            best_vf1 = -1.0
            for nms_cand in (0.35, 0.45):
                val_res = joblib.Parallel(n_jobs=-1)(
                    joblib.delayed(_score_boxes_on_item)(r, cand_fn, hnm_clf, 0.05, nms_cand) for r in val_items
                )
                vp = {img_id: plist for img_id, plist, _ in val_res}
                c_thr, vf1 = _tune_operating_point(vp, val_gts, [0.30, 0.40, 0.50, 0.60, 0.70])
                if vf1 > best_vf1:
                    best_vf1 = vf1
                    best_conf = c_thr
                    best_nms = nms_cand
            conf_thr = best_conf

            te_res = joblib.Parallel(n_jobs=-1)(
                joblib.delayed(_score_boxes_on_item)(r, cand_fn, hnm_clf, 0.05, best_nms) for r in test_items
            )
            lat_samples = [_score_boxes_on_item(r, cand_fn, hnm_clf, 0.05, best_nms)[2] for r in test_items[:15]]

        te_preds = {img_id: plist for img_id, plist, _ in te_res}
        cpu_ms = float(np.mean(lat_samples))

        ap50 = compute_voc_ap(te_preds, test_gts, iou_thresh=0.50, conf_eval_thresh=conf_thr)
        ap25 = compute_voc_ap(te_preds, test_gts, iou_thresh=0.25, conf_eval_thresh=conf_thr)

        pr_curves[m_label] = {
            "iou_050": {"recall": ap50["curve_recall"], "precision": ap50["curve_precision"], "ap": ap50["ap"]},
            "iou_025": {"recall": ap25["curve_recall"], "precision": ap25["curve_precision"], "ap": ap25["ap"]},
        }

        test_preds_store[code] = {
            img_id: [
                {"box": [round(float(v), 1) for v in b.tolist()], "score": round(float(s), 4)}
                for b, s in plist
                if s >= conf_thr
            ]
            for img_id, plist in te_preds.items()
        }

        det_rows.append(
            {
                "Method": m_label,
                "Domain_Dataset": "Track B (Pothole_VOC Test, 100 imgs)",
                "Conf_Thresh": conf_thr,
                "mAP@0.50": ap50["ap"],
                "mAP@0.25": ap25["ap"],
                "Precision": ap50["precision"],
                "Recall": ap50["recall"],
                "F1": ap50["f1"],
                "Mean_IoU_TP": ap50["mean_iou_tp"],
                "CPU_ms_per_img": round(cpu_ms, 2),
                "Train_Time_s": round(tr_time, 2),
                "Model_Size_MB": round(sz_mb, 3),
            }
        )
        print(
            f"[Track B Det] {m_label} | mAP@0.50={ap50['ap']:.4f} | mAP@0.25={ap25['ap']:.4f} "
            f"| P={ap50['precision']:.4f} R={ap50['recall']:.4f} F1={ap50['f1']:.4f} "
            f"| {cpu_ms:.1f} ms/img"
        )

    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(RESULTS_DIR / "track_b_detection.csv", index=False)

    with open(RESULTS_DIR / "track_b_pr_curves.json", "w", encoding="utf-8") as f:
        json.dump(pr_curves, f, indent=2)

    sample_store = {
        "test_items": [
            {
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "gt_boxes": [[round(float(v), 1) for v in b.tolist()] for b in r["gt_orig"]],
            }
            for r in test_items
        ],
        "predictions": test_preds_store,
    }
    with open(RESULTS_DIR / "track_b_sample_preds.json", "w", encoding="utf-8") as f:
        json.dump(sample_store, f, indent=2)

    print("[Track B] Saved detection benchmark, PR curves, and qualitative predictions.")


if __name__ == "__main__":
    main()
