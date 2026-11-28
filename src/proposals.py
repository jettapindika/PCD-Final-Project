"""Classical Digital Image Processing (PCD) region proposal and geometry helpers."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Class-agnostic Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []
    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores_arr)

    areas = np.maximum(0.0, boxes_arr[:, 2] - boxes_arr[:, 0]) * np.maximum(
        0.0, boxes_arr[:, 3] - boxes_arr[:, 1]
    )
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes_arr[i, 0], boxes_arr[rest, 0])
        yy1 = np.maximum(boxes_arr[i, 1], boxes_arr[rest, 1])
        xx2 = np.minimum(boxes_arr[i, 2], boxes_arr[rest, 2])
        yy2 = np.minimum(boxes_arr[i, 3], boxes_arr[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thresh]
    return keep


def _boxes_map_to_orig(boxes: np.ndarray, maps: dict[str, Any]) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes.astype(np.float32).copy()
    sx = 1.0 / maps["scale"]
    sy = 1.0 / maps["scale_y"]
    out[:, [0, 2]] *= sx
    out[:, [1, 3]] *= sy
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(maps["orig_w"]))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(maps["orig_h"]))
    return out


def _extract_contour_boxes(
    binary_mask: np.ndarray,
    img_w: int,
    img_h: int,
    min_area_ratio: float = 0.0025,
    max_area_ratio: float = 0.55,
    min_aspect: float = 0.35,
    max_aspect: float = 6.0,
    min_solidity: float = 0.30,
) -> list[list[float]]:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(img_w * img_h)
    boxes: list[list[float]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area <= 0.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 14 or bh < 10:
            continue
        box_area = float(bw * bh)
        ratio = box_area / img_area
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        aspect = float(bw) / float(bh)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 0.0 else 0.0
        if solidity < min_solidity:
            continue
        boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
    return boxes


def propose_blackhat_otsu(
    maps: dict[str, Any],
    nms_iou: float = 0.45,
    return_orig_coords: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Method B1: Pure PCD heuristic detector via Multi-Scale Black-Hat + Otsu + Morphology."""
    l_chan = maps["lab"][:, :, 0]
    w, h = maps["w"], maps["h"]

    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bh21 = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k21).astype(np.float32)
    bh41 = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k41).astype(np.float32)

    bh_comb = 0.45 * bh21 + 0.55 * bh41
    bh_norm = cv2.normalize(bh_comb, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, otsu_mask = cv2.threshold(bh_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    cleaned = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    raw_boxes = _extract_contour_boxes(
        cleaned,
        w,
        h,
        min_area_ratio=0.003,
        max_area_ratio=0.45,
        min_aspect=0.4,
        max_aspect=5.0,
        min_solidity=0.35,
    )

    if not raw_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    global_sobel = float(np.mean(maps["sobel_mag"])) + 1e-3
    scores: list[float] = []
    for x1, y1, x2, y2 in raw_boxes:
        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
        mean_bh = float(np.mean(bh_norm[yi1:yi2, xi1:xi2])) / 255.0
        edge_contrast = float(np.mean(maps["sobel_mag"][yi1:yi2, xi1:xi2])) / global_sobel
        # Normalize heuristic score smoothly into (0, 1)
        raw_score = mean_bh * (0.5 + 0.5 * min(edge_contrast, 3.0))
        scores.append(float(np.clip(raw_score, 0.01, 0.99)))

    boxes_arr = np.asarray(raw_boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    keep = nms(boxes_arr, scores_arr, iou_thresh=nms_iou)
    boxes_arr = boxes_arr[keep]
    scores_arr = scores_arr[keep]

    if return_orig_coords:
        boxes_arr = _boxes_map_to_orig(boxes_arr, maps)
    return boxes_arr, scores_arr


def generate_classical_proposals(
    maps: dict[str, Any],
    max_proposals: int = 135,
    nms_iou: float = 0.68,
    return_orig_coords: bool = False,
) -> np.ndarray:
    """Method B2 Stage-1: Multi-cue high-recall classical PCD region proposals."""
    w, h = maps["w"], maps["h"]
    l_chan = maps["lab"][:, :, 0]
    k51 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    bh51 = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k51)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    candidates: list[list[float]] = []
    cue_scores: list[float] = []

    # Cue 1: Multi-scale Black-Hat morphology at multiple percentile thresholds
    for bh_map, base_prio in [(maps["blackhat_15"], 0.85), (maps["blackhat_31"], 0.95), (bh51, 0.90)]:
        for pct in (80, 88, 94):
            thr = max(8.0, float(np.percentile(bh_map, pct)))
            mask = (bh_map >= thr).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
            for box in _extract_contour_boxes(mask, w, h, min_area_ratio=0.002, max_area_ratio=0.60, min_solidity=0.25):
                candidates.append(box)
                cue_scores.append(base_prio)

    # Cue 2: Adaptive Gaussian Thresholding (handles uneven shadows)
    for block_sz, c_val in [(31, 8), (51, 10)]:
        adapt = cv2.adaptiveThreshold(
            l_chan, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, c_val
        )
        adapt = cv2.morphologyEx(adapt, cv2.MORPH_OPEN, k3)
        adapt = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, k11)
        for box in _extract_contour_boxes(adapt, w, h, min_area_ratio=0.0025, max_area_ratio=0.55, min_solidity=0.25):
            candidates.append(box)
            cue_scores.append(0.75)

    # Cue 3: Canny Edge Density Blobs (catches water-filled / bright / fractured-rim potholes)
    k_edge_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    k_edge_cls = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 9))
    edge_blobs = cv2.dilate(maps["canny"], k_edge_dil, iterations=1)
    edge_blobs = cv2.morphologyEx(edge_blobs, cv2.MORPH_CLOSE, k_edge_cls)
    for box in _extract_contour_boxes(edge_blobs, w, h, min_area_ratio=0.0025, max_area_ratio=0.60, min_solidity=0.20):
        candidates.append(box)
        cue_scores.append(0.70)

    # Cue 4: Coarse road-plane fallback grid matching empirical median pothole aspect ratio (p50 ~ 2.05)
    for w_frac in (0.18, 0.30, 0.45):
        bw = int(round(w * w_frac))
        bh = max(12, int(round(bw / 1.95)))
        sx = max(18, int(round(bw * 0.48)))
        sy = max(14, int(round(bh * 0.48)))
        for y in range(0, max(1, h - bh + 1), sy):
            for x in range(0, max(1, w - bw + 1), sx):
                candidates.append([float(x), float(y), float(x + bw), float(y + bh)])
                cue_scores.append(0.30)

    if not candidates:
        return np.zeros((0, 4), dtype=np.float32)

    boxes_arr = np.asarray(candidates, dtype=np.float32)
    scores_arr = np.asarray(cue_scores, dtype=np.float32)

    # Boost morphological proposals with actual local edge + blackhat contrast before deduplication
    bh31 = maps["blackhat_31"]
    sob = maps["sobel_mag"]
    g_sob = float(np.mean(sob)) + 1e-3
    for idx, (x1, y1, x2, y2) in enumerate(boxes_arr):
        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
        bh_val = float(np.mean(bh31[yi1:yi2, xi1:xi2])) / 255.0
        sob_val = min(2.0, float(np.mean(sob[yi1:yi2, xi1:xi2])) / g_sob)
        scores_arr[idx] += 0.25 * bh_val + 0.10 * sob_val

    keep = nms(boxes_arr, scores_arr, iou_thresh=nms_iou)[:max_proposals]
    boxes_arr = boxes_arr[keep]

    if return_orig_coords:
        boxes_arr = _boxes_map_to_orig(boxes_arr, maps)
    return boxes_arr


def generate_sliding_windows(
    maps: dict[str, Any],
    w_fracs: Sequence[float] = (0.14, 0.22, 0.33, 0.46),
    aspect_ratios: Sequence[float] = (1.2, 2.0),
    stride_frac: float = 0.35,
    min_y_frac: float = 0.0,
    return_orig_coords: bool = False,
) -> np.ndarray:
    """Method B3 Stage-1: Multi-scale sliding window grid."""
    w, h = maps["w"], maps["h"]
    windows: list[list[float]] = []
    y_start = int(round(h * min_y_frac))

    for wf in w_fracs:
        bw = max(18, int(round(w * wf)))
        for ar in aspect_ratios:
            bh = max(14, int(round(bw / ar)))
            if bw >= w or bh >= h:
                continue
            sx = max(10, int(round(bw * stride_frac)))
            sy = max(10, int(round(bh * stride_frac)))
            xs = list(range(0, max(1, w - bw + 1), sx))
            if xs and xs[-1] != (w - bw):
                xs.append(w - bw)
            ys = list(range(y_start, max(y_start + 1, h - bh + 1), sy))
            if ys and ys[-1] != (h - bh) and (h - bh) >= y_start:
                ys.append(h - bh)
            for y in ys:
                for x in xs:
                    windows.append([float(x), float(y), float(x + bw), float(y + bh)])

    arr = np.asarray(windows, dtype=np.float32) if windows else np.zeros((0, 4), dtype=np.float32)
    if return_orig_coords and len(arr) > 0:
        arr = _boxes_map_to_orig(arr, maps)
    return arr
