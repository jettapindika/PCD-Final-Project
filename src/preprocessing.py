"""Classical Digital Image Processing (PCD) preprocessing and domain degradation utilities."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_quality_metrics(img_bgr: np.ndarray) -> dict[str, float]:
    """Compute blurriness (Laplacian variance), mean luminance, and RMS contrast."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_lum = float(np.mean(gray))
    rms_contrast = float(np.std(gray))
    return {
        "laplacian_var": lap_var,
        "mean_luminance": mean_lum,
        "rms_contrast": rms_contrast,
    }


def enhance_road_image(
    img_bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
    denoise: str = "bilateral",
) -> np.ndarray:
    """Enhance road surface contrast via Lab-space CLAHE + edge-preserving denoising.

    Applying CLAHE strictly to the CIE Lab luminance (L*) channel equalizes shadows
    and asphalt contrast without distorting chromaticity, while bilateral filtering
    suppresses sensor/JPEG noise while keeping pothole rim edges sharp.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    if denoise == "bilateral":
        enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=40, sigmaSpace=40)
    elif denoise == "median":
        enhanced = cv2.medianBlur(enhanced, 3)
    elif denoise == "gaussian":
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0.8)
    elif denoise != "none":
        raise ValueError(f"Unknown denoise mode: {denoise}")

    return enhanced


def apply_domain_degradation(
    img_bgr: np.ndarray,
    mode: str,
    bboxes: list[list[float]] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, list[list[float]] | None]:
    """Simulate realistic road camera domain degradations (CCTV blur, night, weather, oblique angle)."""
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(seed)
    out_boxes = [list(b) for b in bboxes] if bboxes is not None else None

    if mode == "clean":
        return img_bgr.copy(), out_boxes

    if mode == "blur":
        down = cv2.resize(
            img_bgr,
            (max(16, int(w * 0.5)), max(16, int(h * 0.5))),
            interpolation=cv2.INTER_LINEAR,
        )
        up = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.GaussianBlur(up, (7, 7), sigmaX=2.0)
        return out, out_boxes

    if mode == "low_light":
        gamma = 2.4
        norm = img_bgr.astype(np.float32) / 255.0
        dark = np.power(np.clip(norm, 0.0, 1.0), gamma) * 255.0
        noise = rng.normal(0.0, 12.0, size=dark.shape).astype(np.float32)
        out = np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)
        return out, out_boxes

    if mode == "weather":
        # Synthetic fog veil + diagonal rain streaks
        fog_color = np.full_like(img_bgr, (215, 220, 225), dtype=np.float32)
        fogged = cv2.addWeighted(img_bgr.astype(np.float32), 0.65, fog_color, 0.35, 0.0)
        out = np.clip(fogged, 0.0, 255.0).astype(np.uint8)
        num_drops = max(40, int((w * h) / 2500))
        dx = max(4, int(w * 0.015))
        dy = max(10, int(h * 0.04))
        for _ in range(num_drops):
            x1 = int(rng.integers(0, w))
            y1 = int(rng.integers(0, h))
            cv2.line(out, (x1, y1), (x1 + dx, y1 + dy), (225, 230, 235), thickness=1)
        return out, out_boxes

    if mode == "cctv_oblique":
        scale_y = 0.55
        shift_y = (1.0 - scale_y) * 0.5 * h
        mat = np.array([[1.0, 0.0, 0.0], [0.0, scale_y, shift_y]], dtype=np.float32)
        out = cv2.warpAffine(img_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if out_boxes is not None:
            transformed: list[list[float]] = []
            for x1, y1, x2, y2 in out_boxes:
                ny1 = max(0.0, min(float(h), y1 * scale_y + shift_y))
                ny2 = max(0.0, min(float(h), y2 * scale_y + shift_y))
                if (x2 - x1) >= 4.0 and (ny2 - ny1) >= 4.0:
                    transformed.append([x1, ny1, x2, ny2])
            out_boxes = transformed
        return out, out_boxes

    raise ValueError(f"Unsupported degradation mode: {mode}")


def precompute_image_maps(
    img_bgr: np.ndarray,
    enhance: bool = True,
    max_side: int = 480,
) -> dict[str, Any]:
    """Resize image proportionally and precompute PCD representations once per image."""
    orig_h, orig_w = img_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(orig_h, orig_w)))
    if scale < 1.0:
        new_w = max(32, int(round(orig_w * scale)))
        new_h = max(32, int(round(orig_h * scale)))
        work_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        work_bgr = img_bgr.copy()
        new_w, new_h = orig_w, orig_h

    if enhance:
        work_bgr = enhance_road_image(work_bgr)

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(gx, gy)
    canny = cv2.Canny(gray, 50, 150)

    l_chan = lab[:, :, 0]
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    blackhat_15 = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k15)
    blackhat_31 = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k31)

    return {
        "bgr": work_bgr,
        "gray": gray,
        "lab": lab,
        "hsv": hsv,
        "sobel_mag": sobel_mag,
        "canny": canny,
        "blackhat_15": blackhat_15,
        "blackhat_31": blackhat_31,
        "scale": float(new_w) / float(orig_w),
        "scale_y": float(new_h) / float(orig_h),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "w": int(new_w),
        "h": int(new_h),
    }
