"""Generate publication-quality figures and summary comparison tables from results/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import enhance_road_image, precompute_image_maps
from src.proposals import compute_iou_matrix, propose_blackhat_otsu

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
    }
)


def _draw_boxes(
    img_rgb: np.ndarray,
    boxes: list[list[float]],
    color: tuple[int, int, int],
    scores: list[float] | None = None,
    thickness: int = 3,
    label_prefix: str = "",
) -> np.ndarray:
    out = img_rgb.copy()
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if scores is not None:
            txt = f"{label_prefix}{scores[idx]:.2f}"
            ty = max(16, y1 - 5)
            cv2.putText(out, txt, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return out


def make_fig01_pcd_pipeline() -> None:
    with open(RESULTS_DIR / "track_b_sample_preds.json", "r", encoding="utf-8") as f:
        sample_data = json.load(f)

    items = sample_data["test_items"]
    b2_preds = sample_data["predictions"]["b2"]

    # Pick 2 clear pothole images with good B2 matches (1 single-box, 1 multi-box)
    scored_candidates: list[tuple[int, float, dict[str, Any]]] = []
    for it in items:
        preds = b2_preds.get(it["image_id"], [])
        if not preds or not it["gt_boxes"]:
            continue
        gt_arr = np.asarray(it["gt_boxes"], dtype=np.float32)
        pr_arr = np.asarray([p["box"] for p in preds], dtype=np.float32)
        ious = compute_iou_matrix(gt_arr, pr_arr)
        best_iou = float(ious.max())
        scored_candidates.append((len(it["gt_boxes"]), best_iou, it))

    scored_candidates.sort(key=lambda x: -x[1])
    single_choice = next((c[2] for c in scored_candidates if c[0] == 1), scored_candidates[0][2])
    multi_choice = next((c[2] for c in scored_candidates if c[0] >= 2 and c[2]["image_id"] != single_choice["image_id"]), scored_candidates[1][2])
    chosen = [single_choice, multi_choice]

    fig, axes = plt.subplots(2, 6, figsize=(19, 6.8), dpi=180)
    col_titles = [
        "1. Original + GT (Green)",
        "2. CLAHE (Lab-L) + Bilateral",
        "3. Multi-Scale Black-Hat",
        "4. Otsu + Morph Mask",
        "5. Sobel Edge Magnitude",
        "6. Classical PCD+ML (Blue) vs GT",
    ]

    for row_idx, it in enumerate(chosen):
        img_bgr = cv2.imread(str(BASE_DIR / it["image_path"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        enh_bgr = enhance_road_image(img_bgr)
        enh_rgb = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB)

        maps = precompute_image_maps(img_bgr, enhance=True, max_side=480)
        l_chan = maps["lab"][:, :, 0]
        k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        bh = 0.45 * cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k21) + 0.55 * cv2.morphologyEx(
            l_chan, cv2.MORPH_BLACKHAT, k41
        )
        bh_norm = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, otsu = cv2.threshold(bh_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_clean = cv2.morphologyEx(
            cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        sobel_vis = cv2.normalize(maps["sobel_mag"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        panel1 = _draw_boxes(img_rgb, it["gt_boxes"], (34, 197, 94), thickness=3)
        preds = b2_preds.get(it["image_id"], [])
        panel6 = _draw_boxes(img_rgb, it["gt_boxes"], (34, 197, 94), thickness=3)
        panel6 = _draw_boxes(
            panel6,
            [p["box"] for p in preds],
            (37, 99, 235),
            scores=[p["score"] for p in preds],
            thickness=3,
        )

        panels = [
            (panel1, None),
            (enh_rgb, None),
            (bh_norm, "inferno"),
            (otsu_clean, "gray"),
            (sobel_vis, "magma"),
            (panel6, None),
        ]
        for col_idx, (im, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(im, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"ID: {it['image_id']}\n({len(it['gt_boxes'])} GT)", fontweight="bold")

    fig.suptitle("Classical Digital Image Processing (PCD) Pipeline Stages on Real Road Images", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig01_pcd_pipeline_stages.png", dpi=180)
    plt.close(fig)


def make_fig02_track_a_comparison() -> None:
    df_m = pd.read_csv(RESULTS_DIR / "track_a_models.csv")
    df_p = pd.read_csv(RESULTS_DIR / "track_a_test_preds.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=180)

    # Panel A: Model comparison bars
    ax = axes[0, 0]
    y_pos = np.arange(len(df_m))
    h = 0.26
    ax.barh(y_pos - h, df_m["Test_F1"], height=h, label="Test F1", color="#2563eb")
    ax.barh(y_pos, df_m["Test_ROC_AUC"], height=h, label="Test ROC-AUC", color="#10b981")
    ax.barh(y_pos + h, df_m["Test_Acc"], height=h, label="Test Accuracy", color="#f59e0b")
    for idx, row in df_m.iterrows():
        ax.text(row["Test_F1"] + 0.008, idx - h, f"{row['Test_F1']:.3f}", va="center", fontsize=8)
        ax.text(row["Test_ROC_AUC"] + 0.008, idx, f"{row['Test_ROC_AUC']:.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_m["Model"])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.04)
    ax.set_xlabel("Score")
    ax.set_title("A. Classical ML Benchmark (Track A Held-Out Test, n=66)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Confusion Matrix of best model
    ax = axes[0, 1]
    cm = confusion_matrix(df_p["y_true"], df_p["y_pred"])
    best_name = str(df_m.iloc[0]["Model"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal (0)", "Pothole (1)"],
        yticklabels=["Normal (0)", "Pothole (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"B. Confusion Matrix — {best_name}", fontweight="bold")

    # Panel C & D: ROC and PR curves for top 4 models
    prob_cols = [c for c in df_p.columns if c.startswith("prob_")]
    top_models = df_m["Model"].head(4).tolist()
    colors = ["#2563eb", "#10b981", "#f59e0b", "#ef4444"]
    y_true = df_p["y_true"].to_numpy()

    ax_roc = axes[1, 0]
    ax_pr = axes[1, 1]
    for m_name, col in zip(top_models, colors):
        safe_col = "prob_" + "".join(ch.lower() if ch.isalnum() else "_" for ch in m_name).strip("_")
        if safe_col not in prob_cols:
            continue
        scores = df_p[safe_col].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = roc_auc_score(y_true, scores)
        ax_roc.plot(fpr, tpr, lw=2, color=col, label=f"{m_name} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap_val = average_precision_score(y_true, scores)
        ax_pr.plot(rec, prec, lw=2, color=col, label=f"{m_name} (AP={ap_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("C. ROC Curves (Top 4 Classical ML Models)", fontweight="bold")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)

    pos_rate = float(np.mean(y_true))
    ax_pr.axhline(pos_rate, color="k", linestyle="--", alpha=0.4, label=f"Baseline ({pos_rate:.2f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("D. Precision-Recall Curves (Top 4 Classical ML Models)", fontweight="bold")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(alpha=0.25)

    fig.suptitle("Track A: Image-Level Pothole Screening Evaluation (No Deep Learning)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig02_track_a_model_comparison.png", dpi=180)
    plt.close(fig)


def make_fig03_track_a_ablation() -> None:
    df_ab = pd.read_csv(RESULTS_DIR / "track_a_ablation.csv")
    df_imp = pd.read_csv(RESULTS_DIR / "track_a_feature_importance.csv")
    df_m = pd.read_csv(RESULTS_DIR / "track_a_models.csv")
    best_clf = str(df_m.iloc[0]["Model"])
    sub = df_ab[df_ab["Classifier"] == best_clf].copy()

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=180)

    # Panel A: Ablation study
    ax = axes[0]
    y_pos = np.arange(len(sub))
    h = 0.34
    ax.barh(y_pos - h / 2, sub["Test_F1"], height=h, label="Test F1", color="#2563eb")
    ax.barh(y_pos + h / 2, sub["Test_ROC_AUC"], height=h, label="Test ROC-AUC", color="#10b981")
    for idx, (_, row) in enumerate(sub.iterrows()):
        ax.text(row["Test_F1"] + 0.008, idx - h / 2, f"{row['Test_F1']:.3f}", va="center", fontsize=8)
        ax.text(row["Test_ROC_AUC"] + 0.008, idx + h / 2, f"{row['Test_ROC_AUC']:.3f}", va="center", fontsize=8)
    labels = [f"{r['Configuration']}\n({r['Feature_Dims']}d)" for _, r in sub.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("Score on Held-Out Test Set")
    ax.set_title(f"A. PCD Feature & Enhancement Ablation ({best_clf})", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Top 15 features
    ax = axes[1]
    top15 = df_imp.head(15).copy()
    palette = {
        "Color (HSV/Lab)": "#f59e0b",
        "Texture (LBP/GLCM)": "#10b981",
        "Shape/Grad (HOG)": "#2563eb",
        "Edge/BlackHat/FFT": "#ef4444",
    }
    bar_colors = [palette.get(g, "#6b7280") for g in top15["group"]]
    y2 = np.arange(len(top15))
    ax.barh(y2, top15["rf_importance"], color=bar_colors)
    ax.set_yticks(y2)
    ax.set_yticklabels(top15["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Random Forest Gini Importance")
    ax.set_title("B. Top-15 Most Discriminative Hand-Crafted PCD Features", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    # Custom legend for groups
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles, list(palette.keys()), loc="lower right")

    fig.suptitle("Ablation Analysis: Contribution of PCD Descriptors & Contrast Enhancement", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig03_track_a_ablation.png", dpi=180)
    plt.close(fig)


def make_fig04_track_b_detection() -> None:
    classical_df = pd.read_csv(RESULTS_DIR / "track_b_detection.csv")
    with open(RESULTS_DIR / "track_b_pr_curves.json", "r", encoding="utf-8") as f:
        pr_data = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=180)
    colors = ["#6b7280", "#2563eb", "#f59e0b"]

    # Panel A: PR curves at IoU=0.50
    ax = axes[0]
    for (m_name, curves), col in zip(pr_data.items(), colors):
        c50 = curves["iou_050"]
        short = m_name.split(":")[0]
        ax.plot(c50["recall"], c50["precision"], lw=2.2, color=col, label=f"{short} (AP@50={c50['ap']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_title("A. Precision-Recall Curves (IoU ≥ 0.50)", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Classical mAP & F1 comparison
    ax = axes[1]
    x = np.arange(len(classical_df))
    w = 0.25
    ax.bar(x - w, classical_df["mAP@0.50"], width=w, label="mAP@0.50", color="#2563eb")
    ax.bar(x, classical_df["mAP@0.25"], width=w, label="mAP@0.25", color="#10b981")
    ax.bar(x + w, classical_df["F1"], width=w, label="F1 (@tuned conf)", color="#f59e0b")

    for i, (_, r) in enumerate(classical_df.iterrows()):
        ax.text(i - w, r["mAP@0.50"] + 0.010, f"{r['mAP@0.50']:.3f}", ha="center", fontsize=8)
        ax.text(i, r["mAP@0.25"] + 0.010, f"{r['mAP@0.25']:.3f}", ha="center", fontsize=8)
        ax.text(i + w, r["F1"] + 0.010, f"{r['F1']:.3f}", ha="center", fontsize=8)

    short_labels = [m.split(":")[0] + "\n" + m.split(":")[1].strip().split("+")[0].strip() for m in classical_df["Method"]]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, max(0.48, classical_df["mAP@0.25"].max() + 0.10))
    ax.set_ylabel("Score")
    ax.set_title("B. Classical Localization Comparison (mAP & F1)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: CPU Speed vs mAP
    ax = axes[2]
    for idx, (_, r) in enumerate(classical_df.iterrows()):
        short = r["Method"].split(":")[0]
        ax.scatter(r["CPU_ms_per_img"], r["mAP@0.50"], s=140, color=colors[idx], zorder=5, label=f"{short}: {r['CPU_ms_per_img']:.0f} ms")
        ax.annotate(
            f"{short}\n({r['CPU_ms_per_img']:.0f} ms, {r['mAP@0.50']:.3f})",
            (r["CPU_ms_per_img"], r["mAP@0.50"]),
            textcoords="offset points",
            xytext=(8, 6 if idx != 2 else -18),
            fontsize=8,
        )
    ax.set_xlabel("CPU Inference Latency (ms / image)")
    ax.set_ylabel("mAP@0.50")
    ax.set_title("C. CPU Speed vs Detection Accuracy", fontweight="bold")
    ax.set_xlim(0, classical_df["CPU_ms_per_img"].max() * 1.25)
    ax.set_ylim(0, max(0.50, classical_df["mAP@0.50"].max() + 0.12))
    ax.grid(alpha=0.25)

    fig.suptitle("Track B: Classical End-to-End Object Localization Benchmark (Pothole_VOC Test, n=100)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig04_track_b_detection_comparison.png", dpi=180)
    plt.close(fig)


def make_fig05_qualitative_detections() -> None:
    with open(RESULTS_DIR / "track_b_sample_preds.json", "r", encoding="utf-8") as f:
        sample_data = json.load(f)

    items = sample_data["test_items"]
    b2_preds = sample_data["predictions"]["b2"]

    eval_records: list[dict[str, Any]] = []
    for it in items:
        gt = np.asarray(it["gt_boxes"], dtype=np.float32)
        preds = b2_preds.get(it["image_id"], [])
        pr = np.asarray([p["box"] for p in preds], dtype=np.float32) if preds else np.zeros((0, 4), dtype=np.float32)
        sc = [p["score"] for p in preds]

        if len(pr) > 0 and len(gt) > 0:
            ious = compute_iou_matrix(gt, pr)
            tp_count = int((ious.max(axis=1) >= 0.50).sum())
            fp_count = int((ious.max(axis=0) < 0.50).sum())
            max_iou = float(ious.max())
            mean_gt_iou = float(ious.max(axis=1).mean())
        else:
            tp_count = 0
            fp_count = len(pr)
            max_iou = 0.0
            mean_gt_iou = 0.0

        fn_count = len(gt) - tp_count
        eval_records.append(
            {
                "item": it,
                "preds": preds,
                "tp": tp_count,
                "fp": fp_count,
                "fn": fn_count,
                "max_iou": max_iou,
                "mean_gt_iou": mean_gt_iou,
            }
        )

    # 4 best successes (high TP, low FP) & 4 instructive failures (high FN or FP)
    successes = sorted(
        [r for r in eval_records if r["tp"] >= 1],
        key=lambda x: (x["tp"] - 0.5 * x["fp"], x["mean_gt_iou"]),
        reverse=True,
    )[:4]
    succ_ids = {r["item"]["image_id"] for r in successes}
    failures = sorted(
        [r for r in eval_records if r["item"]["image_id"] not in succ_ids and (r["fn"] > 0 or r["fp"] > 0)],
        key=lambda x: (x["fn"] + x["fp"], -x["max_iou"]),
        reverse=True,
    )[:4]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), dpi=180)
    for row_idx, group in enumerate([successes, failures]):
        for col_idx, rec in enumerate(group):
            ax = axes[row_idx, col_idx]
            it = rec["item"]
            img_bgr = cv2.imread(str(BASE_DIR / it["image_path"]))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            vis = _draw_boxes(img_rgb, it["gt_boxes"], (34, 197, 94), thickness=3)
            pr_boxes = [p["box"] for p in rec["preds"]]
            pr_scores = [p["score"] for p in rec["preds"]]
            box_color = (37, 99, 235) if row_idx == 0 else (239, 68, 68)
            vis = _draw_boxes(vis, pr_boxes, box_color, scores=pr_scores, thickness=3)

            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            tag = "SUCCESS" if row_idx == 0 else "FAILURE"
            ax.set_title(
                f"[{tag}] {it['image_id']}\nTP={rec['tp']} FP={rec['fp']} FN={rec['fn']} (maxIoU={rec['max_iou']:.2f})",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle(
        "Track B Qualitative Analysis (Green = Ground Truth | Blue/Red = B2 PCD+ML Predictions)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2)
    fig.savefig(FIG_DIR / "fig05_qualitative_detections.png", dpi=180)
    plt.close(fig)


def make_fig06_robustness() -> None:
    df_rob = pd.read_csv(RESULTS_DIR / "robustness_stress_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180)

    # Panel A: Track A
    ax = axes[0]
    sub_a = df_rob[df_rob["Track"] == "Track A (Classification)"]
    conds_a = ["clean", "blur", "low_light", "weather", "cctv_oblique"]
    x = np.arange(len(conds_a))
    w = 0.35
    raw_a = [float(sub_a[(sub_a["Condition"] == c) & (sub_a["Pipeline"].str.startswith("Raw"))]["Primary_Score"].iloc[0]) for c in conds_a]
    enh_a = [float(sub_a[(sub_a["Condition"] == c) & (sub_a["Pipeline"].str.startswith("PCD"))]["Primary_Score"].iloc[0]) for c in conds_a]
    ax.bar(x - w / 2, raw_a, width=w, label="Raw (No Enhancement)", color="#94a3b8")
    ax.bar(x + w / 2, enh_a, width=w, label="PCD Enhanced (CLAHE+Bilateral)", color="#2563eb")
    for i in range(len(conds_a)):
        ax.text(i - w / 2, raw_a[i] + 0.012, f"{raw_a[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, enh_a[i] + 0.012, f"{enh_a[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "CCTV Blur", "Low-Light", "Fog+Rain", "Oblique 0.55y"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test F1 Score")
    ax.set_title("A. Track A Classification Robustness", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Track B
    ax = axes[1]
    sub_b = df_rob[df_rob["Track"] == "Track B (Detection B2)"]
    conds_b = ["clean", "blur", "low_light", "cctv_oblique"]
    xb = np.arange(len(conds_b))
    raw_b = [float(sub_b[(sub_b["Condition"] == c) & (sub_b["Pipeline"].str.startswith("Raw"))]["Primary_Score"].iloc[0]) for c in conds_b]
    enh_b = [float(sub_b[(sub_b["Condition"] == c) & (sub_b["Pipeline"].str.startswith("PCD"))]["Primary_Score"].iloc[0]) for c in conds_b]
    ax.bar(xb - w / 2, raw_b, width=w, label="Raw (No Enhancement)", color="#94a3b8")
    ax.bar(xb + w / 2, enh_b, width=w, label="PCD Enhanced (CLAHE+Bilateral)", color="#10b981")
    for i in range(len(conds_b)):
        ax.text(i - w / 2, raw_b[i] + 0.005, f"{raw_b[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, enh_b[i] + 0.005, f"{enh_b[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Clean", "CCTV Blur", "Low-Light", "Oblique 0.55y"])
    ax.set_ylim(0, max(0.26, max(raw_b + enh_b) + 0.06))
    ax.set_ylabel("Test mAP@0.50")
    ax.set_title("B. Track B Detection (Method B2) Robustness", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Domain Degradation Stress Test: Effect of Classical PCD Preprocessing", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig06_robustness_stress_test.png", dpi=180)
    plt.close(fig)


def build_method_summary_table() -> None:
    df_a = pd.read_csv(RESULTS_DIR / "track_a_models.csv")
    df_p = pd.read_csv(RESULTS_DIR / "track_b_patch_models.csv")
    df_b = pd.read_csv(RESULTS_DIR / "track_b_detection.csv")
    best_a = df_a.iloc[0]
    best_p_f1 = df_p.sort_values("Test_F1", ascending=False).iloc[0]
    b1 = df_b[df_b["Method"].str.startswith("B1:")].iloc[0]
    b2 = df_b[df_b["Method"].str.startswith("B2:")].iloc[0]
    b3 = df_b[df_b["Method"].str.startswith("B3:")].iloc[0]

    rows = [
        {
            "Track": "Track A (Image Screening)",
            "Method": str(best_a["Model"]),
            "Dataset": "taroii/pothole-detection (437 clean imgs)",
            "Model_Capacity": f"{best_a['Model_Size_KB']} KB (448 PCD features)",
            "Hardware": "CPU only",
            "Train_Time": f"{best_a['Train_Time_s']} s",
            "Infer_Latency": f"{best_a['Infer_ms_per_img']} ms/img",
            "Key_Metric": f"F1={best_a['Test_F1']:.4f}, Precision={best_a['Test_Precision']:.4f}, PR-AUC={best_a['Test_PR_AUC']:.4f}",
            "Reproducibility": "100% Public + Seeded",
        },
        {
            "Track": "Track B Stage-2 (Patch Verification)",
            "Method": str(best_p_f1["Model"]),
            "Dataset": "Pothole_VOC Test Patches (1,603 patches)",
            "Model_Capacity": "365 patch PCD features",
            "Hardware": "CPU only",
            "Train_Time": f"{best_p_f1['Train_Time_s']} s",
            "Infer_Latency": "—",
            "Key_Metric": f"F1={best_p_f1['Test_F1']:.4f}, ROC-AUC={best_p_f1['Test_ROC_AUC']:.4f}",
            "Reproducibility": "100% Public + Seeded",
        },
        {
            "Track": "Track B (Localization B1)",
            "Method": str(b1["Method"]),
            "Dataset": "Pothole_VOC Test (100 imgs, 255 boxes)",
            "Model_Capacity": "0 parameters (pure morphology + Otsu)",
            "Hardware": "CPU only",
            "Train_Time": "0 s (training-free)",
            "Infer_Latency": f"{b1['CPU_ms_per_img']} ms/img",
            "Key_Metric": f"mAP@50={b1['mAP@0.50']:.4f}, mAP@25={b1['mAP@0.25']:.4f}",
            "Reproducibility": "100% Public + Deterministic",
        },
        {
            "Track": "Track B (Localization B2)",
            "Method": str(b2["Method"]),
            "Dataset": "Pothole_VOC Test (100 imgs, 255 boxes)",
            "Model_Capacity": f"{b2['Model_Size_MB']} MB (365 patch PCD features)",
            "Hardware": "CPU only",
            "Train_Time": f"{b2['Train_Time_s']} s",
            "Infer_Latency": f"{b2['CPU_ms_per_img']} ms/img",
            "Key_Metric": f"mAP@50={b2['mAP@0.50']:.4f}, mAP@25={b2['mAP@0.25']:.4f}, F1={b2['F1']:.4f}",
            "Reproducibility": "100% Public + Seeded",
        },
        {
            "Track": "Track B (Localization B3)",
            "Method": str(b3["Method"]),
            "Dataset": "Pothole_VOC Test (100 imgs, 255 boxes)",
            "Model_Capacity": f"{b3['Model_Size_MB']} MB (365 patch PCD features)",
            "Hardware": "CPU only",
            "Train_Time": f"{b3['Train_Time_s']} s",
            "Infer_Latency": f"{b3['CPU_ms_per_img']} ms/img",
            "Key_Metric": f"mAP@50={b3['mAP@0.50']:.4f}, mAP@25={b3['mAP@0.25']:.4f}, F1={b3['F1']:.4f}",
            "Reproducibility": "100% Public + Seeded",
        },
    ]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "method_summary.csv", index=False)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig01_pcd_pipeline()
    make_fig02_track_a_comparison()
    make_fig03_track_a_ablation()
    make_fig04_track_b_detection()
    make_fig05_qualitative_detections()
    make_fig06_robustness()
    build_method_summary_table()
    print(f"[Visualize] Generated 6 figures in {FIG_DIR} and method_summary.csv")


if __name__ == "__main__":
    main()
