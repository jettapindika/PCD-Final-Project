"""Reproducible dataset downloader and audit-clean manifest builder.

Downloads two public road-pothole datasets:
  1. Track A (Image-Level Classification): HuggingFace ``taroii/pothole-detection``
  2. Track B (Object Localization): GitHub ``bmohanprakash/Pothole_Detection_Dataset``

Performs exact MD5 deduplication across splits and writes deterministic
leak-free 70/15/15 stratified splits (``SEED = 42``) plus ``results/dataset_summary.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.model_selection import train_test_split

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def file_md5(path: Path) -> str:
    """Compute MD5 hex digest for exact image deduplication."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_track_a() -> dict[str, Any]:
    """Download, deduplicate, and split Track A (taroii/pothole-detection)."""
    track_dir = DATA_DIR / "track_a"
    raw_dir = track_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("[Track A] Downloading HuggingFace taroii/pothole-detection ...")
    snapshot_download(
        repo_id="taroii/pothole-detection",
        repo_type="dataset",
        local_dir=str(raw_dir),
    )

    records: list[dict[str, Any]] = []
    unreadable = 0
    for orig_split in ["train", "valid", "test"]:
        split_dir = raw_dir / orig_split
        if not split_dir.exists():
            continue
        for folder_name, label in [("pothole", 1), ("no pothole", 0)]:
            cls_dir = split_dir / folder_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    unreadable += 1
                    continue
                h, w = img.shape[:2]
                records.append(
                    {
                        "image_path": str(img_path.relative_to(BASE_DIR)),
                        "label": label,
                        "label_name": "pothole" if label == 1 else "normal",
                        "orig_split": orig_split,
                        "width": int(w),
                        "height": int(h),
                        "md5": file_md5(img_path),
                    }
                )

    raw_df = pd.DataFrame(records)
    raw_count = len(raw_df)

    # Detect exact MD5 duplicates and cross-split leakage in original splits
    md5_splits = raw_df.groupby("md5")["orig_split"].nunique()
    cross_split_leak_md5s = int((md5_splits > 1).sum())
    exact_duplicates_removed = int(raw_df.duplicated(subset=["md5"]).sum())

    # Check label conflicts on identical MD5 (keep first deterministic sorted row if consistent; drop conflicts)
    label_conflicts = raw_df.groupby("md5")["label"].nunique()
    conflicting_md5s = set(label_conflicts[label_conflicts > 1].index)
    clean_df = raw_df[~raw_df["md5"].isin(conflicting_md5s)].drop_duplicates(subset=["md5"], keep="first").copy()
    clean_df = clean_df.sort_values("image_path").reset_index(drop=True)

    # Deterministic 70 / 15 / 15 stratified split
    train_idx, temp_idx = train_test_split(
        clean_df.index,
        test_size=0.30,
        stratify=clean_df["label"],
        random_state=SEED,
    )
    temp_df = clean_df.loc[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_df.index,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=SEED,
    )

    clean_df["split"] = "train"
    clean_df.loc[val_idx, "split"] = "val"
    clean_df.loc[test_idx, "split"] = "test"

    manifest_path = track_dir / "manifest.csv"
    clean_df.to_csv(manifest_path, index=False)

    split_summary = {
        s: {
            "total": int((clean_df["split"] == s).sum()),
            "pothole": int(((clean_df["split"] == s) & (clean_df["label"] == 1)).sum()),
            "normal": int(((clean_df["split"] == s) & (clean_df["label"] == 0)).sum()),
        }
        for s in ["train", "val", "test"]
    }

    summary = {
        "source": "huggingface:taroii/pothole-detection",
        "raw_images": int(raw_count),
        "unreadable": int(unreadable),
        "exact_duplicates_removed": exact_duplicates_removed,
        "cross_split_leakage_hashes": cross_split_leak_md5s,
        "conflicting_label_hashes_dropped": int(len(conflicting_md5s)),
        "clean_images": int(len(clean_df)),
        "pothole_total": int((clean_df["label"] == 1).sum()),
        "normal_total": int((clean_df["label"] == 0).sum()),
        "splits": split_summary,
        "manifest": str(manifest_path.relative_to(BASE_DIR)),
    }
    print(
        f"[Track A] Raw={raw_count}, DupRemoved={exact_duplicates_removed} "
        f"(CrossSplitLeakMD5={cross_split_leak_md5s}), Clean={len(clean_df)} "
        f"-> train={split_summary['train']['total']}, val={split_summary['val']['total']}, test={split_summary['test']['total']}"
    )
    return summary


def prepare_track_b() -> dict[str, Any]:
    """Download, validate VOC boxes, deduplicate, and split Track B."""
    track_dir = DATA_DIR / "track_b"
    raw_dir = track_dir / "raw"

    if not (raw_dir / "Pothole_VOC").exists():
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        track_dir.mkdir(parents=True, exist_ok=True)
        print("[Track B] Cloning GitHub bmohanprakash/Pothole_Detection_Dataset ...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/bmohanprakash/Pothole_Detection_Dataset.git",
                str(raw_dir),
            ],
            check=True,
        )
    else:
        print("[Track B] Existing raw directory found, skipping clone.")

    voc_dir = raw_dir / "Pothole_VOC"
    xml_files = sorted(voc_dir.glob("*.xml"))

    # Build fast stem -> image lookup
    img_by_stem: dict[str, Path] = {}
    for p in sorted(voc_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            img_by_stem[p.stem] = p

    raw_items: list[dict[str, Any]] = []
    skipped_no_img = 0
    skipped_no_valid_box = 0
    dropped_degenerate_boxes = 0

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError:
            continue

        img_path = img_by_stem.get(xml_path.stem)
        if img_path is None:
            fn_node = root.find("filename")
            if fn_node is not None and fn_node.text:
                candidate = voc_dir / fn_node.text.strip()
                if candidate.exists():
                    img_path = candidate
        if img_path is None or not img_path.exists():
            skipped_no_img += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped_no_img += 1
            continue
        h, w = img.shape[:2]

        boxes: list[list[float]] = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            if name != "pothole":
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                xmin = float(bb.findtext("xmin"))
                ymin = float(bb.findtext("ymin"))
                xmax = float(bb.findtext("xmax"))
                ymax = float(bb.findtext("ymax"))
            except (TypeError, ValueError):
                continue

            # Clip to image dimensions
            xmin = max(0.0, min(xmin, float(w)))
            xmax = max(0.0, min(xmax, float(w)))
            ymin = max(0.0, min(ymin, float(h)))
            ymax = max(0.0, min(ymax, float(h)))

            if (xmax - xmin) < 8.0 or (ymax - ymin) < 8.0:
                dropped_degenerate_boxes += 1
                continue
            boxes.append([round(xmin, 2), round(ymin, 2), round(xmax, 2), round(ymax, 2)])

        if not boxes:
            skipped_no_valid_box += 1
            continue

        raw_items.append(
            {
                "image_id": xml_path.stem,
                "image_path": str(img_path.relative_to(BASE_DIR)),
                "width": int(w),
                "height": int(h),
                "md5": file_md5(img_path),
                "boxes": boxes,
                "num_boxes": len(boxes),
            }
        )

    # Deduplicate by exact image MD5
    seen_md5: set[str] = set()
    clean_items: list[dict[str, Any]] = []
    dup_removed = 0
    for item in sorted(raw_items, key=lambda x: x["image_path"]):
        if item["md5"] in seen_md5:
            dup_removed += 1
            continue
        seen_md5.add(item["md5"])
        n = item["num_boxes"]
        item["stratum"] = "1" if n == 1 else ("2-3" if n <= 3 else "4+")
        clean_items.append(item)

    indices = np.arange(len(clean_items))
    strata = [it["stratum"] for it in clean_items]
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, stratify=strata, random_state=SEED
    )
    temp_strata = [strata[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_strata, random_state=SEED
    )

    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    ymin_ratios: list[float] = []
    area_ratios: list[float] = []
    aspect_ratios: list[float] = []
    for idx, item in enumerate(clean_items):
        if idx in train_set:
            item["split"] = "train"
        elif idx in val_set:
            item["split"] = "val"
        else:
            item["split"] = "test"

        img_area = float(item["width"] * item["height"])
        for x1, y1, x2, y2 in item["boxes"]:
            ymin_ratios.append(y1 / item["height"])
            bw, bh = x2 - x1, y2 - y1
            area_ratios.append((bw * bh) / img_area)
            aspect_ratios.append(bw / max(bh, 1.0))

    manifest_path = track_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(clean_items, f, indent=2)

    split_summary = {}
    for s in ["train", "val", "test"]:
        sub = [it for it in clean_items if it["split"] == s]
        split_summary[s] = {
            "images": len(sub),
            "boxes": int(sum(it["num_boxes"] for it in sub)),
        }

    total_boxes = sum(it["num_boxes"] for it in clean_items)
    summary = {
        "source": "github:bmohanprakash/Pothole_Detection_Dataset",
        "xml_files": len(xml_files),
        "skipped_no_image": skipped_no_img,
        "skipped_no_valid_box": skipped_no_valid_box,
        "dropped_degenerate_boxes": dropped_degenerate_boxes,
        "exact_duplicates_removed": dup_removed,
        "clean_images": len(clean_items),
        "total_boxes": int(total_boxes),
        "mean_boxes_per_image": round(total_boxes / max(len(clean_items), 1), 2),
        "gt_ymin_ratio_quantiles": {
            "min": round(float(np.min(ymin_ratios)), 4),
            "p05": round(float(np.percentile(ymin_ratios, 5)), 4),
            "p50": round(float(np.percentile(ymin_ratios, 50)), 4),
            "max": round(float(np.max(ymin_ratios)), 4),
        },
        "gt_area_ratio_quantiles": {
            "p05": round(float(np.percentile(area_ratios, 5)), 4),
            "p50": round(float(np.percentile(area_ratios, 50)), 4),
            "p95": round(float(np.percentile(area_ratios, 95)), 4),
        },
        "gt_aspect_ratio_quantiles": {
            "p05": round(float(np.percentile(aspect_ratios, 5)), 3),
            "p50": round(float(np.percentile(aspect_ratios, 50)), 3),
            "p95": round(float(np.percentile(aspect_ratios, 95)), 3),
        },
        "stratum_counts": dict(Counter(strata)),
        "splits": split_summary,
        "manifest": str(manifest_path.relative_to(BASE_DIR)),
    }
    print(
        f"[Track B] XMLs={len(xml_files)}, DupRemoved={dup_removed}, Clean={len(clean_items)} imgs "
        f"({total_boxes} boxes) -> train={split_summary['train']['images']}, "
        f"val={split_summary['val']['images']}, test={split_summary['test']['images']}"
    )
    print(
        f"[Track B] GT ymin/H quantiles: min={summary['gt_ymin_ratio_quantiles']['min']}, "
        f"p05={summary['gt_ymin_ratio_quantiles']['p05']}, "
        f"p50={summary['gt_ymin_ratio_quantiles']['p50']}"
    )
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": SEED,
        "track_a": prepare_track_a(),
        "track_b": prepare_track_b(),
    }
    out_path = RESULTS_DIR / "dataset_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved dataset summary to {out_path}")


if __name__ == "__main__":
    main()
