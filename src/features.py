"""Hand-crafted Digital Image Processing (PCD) feature descriptors for pothole analysis."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from src.preprocessing import enhance_road_image

_HOG_DIM = 324  # 3x3 blocks * 2x2 cells * 9 orientations

_GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
_GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]


def _uniform_lbp_hist(gray: np.ndarray, p: int, r: int) -> np.ndarray:
    lbp = local_binary_pattern(gray, P=p, R=r, method="uniform")
    n_bins = p + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def _glcm_stats(gray: np.ndarray, levels: int, distances: Sequence[int]) -> np.ndarray:
    quant = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1).astype(np.uint8)
    glcm = graycomatrix(
        quant,
        distances=list(distances),
        angles=_GLCM_ANGLES,
        levels=levels,
        symmetric=True,
        normed=True,
    )
    feats: list[float] = []
    for prop in _GLCM_PROPS:
        vals = graycoprops(glcm, prop)  # shape (len(distances), len(angles))
        feats.extend(vals.mean(axis=1).tolist())
    return np.asarray(feats, dtype=np.float32)


def _fft_radial_ratios(gray: np.ndarray) -> np.ndarray:
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - np.mean(gray)))
    mag2 = np.abs(f) ** 2
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = np.sqrt(cy ** 2 + cx ** 2) + 1e-6
    r_norm = dist / max_r

    total = float(mag2.sum()) + 1e-6
    low = float(mag2[r_norm < 0.15].sum()) / total
    mid = float(mag2[(r_norm >= 0.15) & (r_norm < 0.45)].sum()) / total
    high = float(mag2[r_norm >= 0.45].sum()) / total
    return np.asarray([low, mid, high], dtype=np.float32)


def get_image_feature_names(
    groups: tuple[str, ...] = ("color", "texture", "hog", "edge_freq"),
) -> list[str]:
    """Return ordered human-readable feature names matching ``extract_image_features``."""
    names: list[str] = []
    if "color" in groups:
        for ch in ["H", "S", "V"]:
            names.extend([f"color_hsv_{ch}_bin{i}" for i in range(8)])
        for ch in ["L", "a", "b"]:
            for stat in ["mean", "std", "p10", "p50", "p90"]:
                names.append(f"color_lab_{ch}_{stat}")
        names.extend(["color_dark_cavity_global", "color_dark_cavity_lower", "color_lower_upper_L_diff"])

    if "texture" in groups:
        names.extend([f"tex_lbp_p8r1_b{i}" for i in range(10)])
        names.extend([f"tex_lbp_p16r2_b{i}" for i in range(18)])
        for cell in ["lower_left", "lower_right"]:
            names.extend([f"tex_lbp_{cell}_b{i}" for i in range(10)])
        for prop in _GLCM_PROPS:
            for d in [1, 3]:
                names.append(f"tex_glcm_d{d}_{prop}")

    if "hog" in groups:
        names.extend([f"hog_b{i}" for i in range(_HOG_DIM)])

    if "edge_freq" in groups:
        names.extend(
            [
                "edge_sobel_mean",
                "edge_sobel_std",
                "edge_sobel_p90",
                "edge_sobel_lower_mean",
                "edge_sobel_lower_upper_ratio",
                "edge_canny_density_global",
                "edge_canny_density_lower",
                "edge_canny_max_cell4x4",
                "edge_grad_hv_ratio",
                "edge_laplacian_var",
                "edge_laplacian_mean_abs",
            ]
        )
        for ksz in [15, 25]:
            names.extend(
                [
                    f"morph_blackhat{ksz}_mean",
                    f"morph_blackhat{ksz}_std",
                    f"morph_blackhat{ksz}_p90",
                    f"morph_blackhat{ksz}_active_ratio",
                ]
            )
        names.extend(["freq_fft_low", "freq_fft_mid", "freq_fft_high"])

    return names


def extract_image_features(
    img_bgr: np.ndarray,
    enhance: bool = True,
    groups: tuple[str, ...] = ("color", "texture", "hog", "edge_freq"),
) -> np.ndarray:
    """Extract global PCD feature vector (color, texture, HOG, edge/morph/FFT) from a road image."""
    resized = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    if enhance:
        resized = enhance_road_image(resized)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    parts: list[np.ndarray] = []

    if "color" in groups:
        hsv_hists = []
        for ch_idx, hi_range in [(0, 180), (1, 256), (2, 256)]:
            hist = cv2.calcHist([hsv], [ch_idx], None, [8], [0, hi_range]).ravel().astype(np.float32)
            hsv_hists.append(hist / (hist.sum() + 1e-6))
        lab_stats: list[float] = []
        for ch_idx in range(3):
            c = lab[:, :, ch_idx].astype(np.float32)
            lab_stats.extend(
                [
                    float(np.mean(c)),
                    float(np.std(c)),
                    float(np.percentile(c, 10)),
                    float(np.percentile(c, 50)),
                    float(np.percentile(c, 90)),
                ]
            )
        l_chan = lab[:, :, 0]
        dark_global = float(np.mean(l_chan < 76))
        dark_lower = float(np.mean(l_chan[64:, :] < 76))
        lu_diff = float(np.mean(l_chan[:64, :]) - np.mean(l_chan[64:, :]))
        parts.append(
            np.concatenate(
                hsv_hists + [np.asarray(lab_stats + [dark_global, dark_lower, lu_diff], dtype=np.float32)]
            )
        )

    if "texture" in groups:
        lbp_8 = _uniform_lbp_hist(gray, p=8, r=1)
        lbp_16 = _uniform_lbp_hist(gray, p=16, r=2)
        lbp_ll = _uniform_lbp_hist(gray[64:, :64], p=8, r=1)
        lbp_lr = _uniform_lbp_hist(gray[64:, 64:], p=8, r=1)
        glcm_vec = _glcm_stats(gray, levels=32, distances=[1, 3])
        parts.append(np.concatenate([lbp_8, lbp_16, lbp_ll, lbp_lr, glcm_vec]))

    if "hog" in groups:
        hog_vec = hog(
            gray,
            orientations=9,
            pixels_per_cell=(32, 32),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)
        parts.append(hog_vec)

    if "edge_freq" in groups:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        upper_sobel = float(np.mean(mag[:64, :])) + 1e-6
        lower_sobel = float(np.mean(mag[64:, :]))

        canny = (cv2.Canny(gray, 50, 150) > 0).astype(np.float32)
        # Max density across 4x4 grid cells (32x32 each)
        cell_densities = [
            float(canny[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32].mean())
            for r in range(4)
            for c in range(4)
        ]
        hv_ratio = float(np.mean(np.abs(gx))) / (float(np.mean(np.abs(gy))) + 1e-6)

        lap = cv2.Laplacian(gray, cv2.CV_32F)
        edge_scalars = [
            float(np.mean(mag)),
            float(np.std(mag)),
            float(np.percentile(mag, 90)),
            lower_sobel,
            lower_sobel / upper_sobel,
            float(canny.mean()),
            float(canny[64:, :].mean()),
            max(cell_densities),
            hv_ratio,
            float(np.var(lap)),
            float(np.mean(np.abs(lap))),
        ]

        l_chan = lab[:, :, 0]
        bh_feats: list[float] = []
        for ksz in [15, 25]:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
            bh = cv2.morphologyEx(l_chan, cv2.MORPH_BLACKHAT, k).astype(np.float32)
            bh_feats.extend(
                [
                    float(np.mean(bh)),
                    float(np.std(bh)),
                    float(np.percentile(bh, 90)),
                    float(np.mean(bh > 25.0)),
                ]
            )

        fft_vec = _fft_radial_ratios(gray)
        parts.append(np.concatenate([np.asarray(edge_scalars + bh_feats, dtype=np.float32), fft_vec]))

    vec = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_patch_features_from_maps(
    maps: dict[str, Any],
    bbox: Sequence[float],
    include_geom: bool = False,
) -> np.ndarray:
    """Extract fast PCD descriptor for a candidate bbox in ``maps`` coordinates."""
    w_img, h_img = maps["w"], maps["h"]
    x1 = max(0, min(w_img - 4, int(round(bbox[0]))))
    y1 = max(0, min(h_img - 4, int(round(bbox[1]))))
    x2 = max(x1 + 4, min(w_img, int(round(bbox[2]))))
    y2 = max(y1 + 4, min(h_img, int(round(bbox[3]))))

    gray_crop = maps["gray"][y1:y2, x1:x2]
    gray_64 = cv2.resize(gray_crop, (64, 64), interpolation=cv2.INTER_AREA)
    gray_32 = cv2.resize(gray_crop, (32, 32), interpolation=cv2.INTER_AREA)

    hog_vec = hog(
        gray_64,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    lbp_vec = _uniform_lbp_hist(gray_64, p=8, r=1)
    glcm_vec = _glcm_stats(gray_32, levels=16, distances=[2])

    lab_in = maps["lab"][y1:y2, x1:x2]
    hsv_in = maps["hsv"][y1:y2, x1:x2]
    sobel_in = maps["sobel_mag"][y1:y2, x1:x2]
    canny_in = maps["canny"][y1:y2, x1:x2]
    bh15_in = maps["blackhat_15"][y1:y2, x1:x2]
    bh31_in = maps["blackhat_31"][y1:y2, x1:x2]

    inner_stats: list[float] = []
    for ch_idx in range(3):
        c = lab_in[:, :, ch_idx].astype(np.float32)
        inner_stats.extend([float(np.mean(c)), float(np.std(c))])
    for ch_idx in [1, 2]:  # S, V
        c = hsv_in[:, :, ch_idx].astype(np.float32)
        inner_stats.extend([float(np.mean(c)), float(np.std(c))])

    # Context ring: expand box by 35% margin
    bw, bh = x2 - x1, y2 - y1
    mx, my = max(2, int(round(bw * 0.35))), max(2, int(round(bh * 0.35)))
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(w_img, x2 + mx), min(h_img, y2 + my)

    ring_mask = np.ones((cy2 - cy1, cx2 - cx1), dtype=bool)
    ring_mask[(y1 - cy1) : (y2 - cy1), (x1 - cx1) : (x2 - cx1)] = False

    l_exp = maps["lab"][cy1:cy2, cx1:cx2, 0].astype(np.float32)
    v_exp = maps["hsv"][cy1:cy2, cx1:cx2, 2].astype(np.float32)
    s_exp = maps["sobel_mag"][cy1:cy2, cx1:cx2]
    c_exp = maps["canny"][cy1:cy2, cx1:cx2]

    if ring_mask.any():
        l_ctx_vals = l_exp[ring_mask]
        v_ctx_vals = v_exp[ring_mask]
        sobel_ctx_vals = s_exp[ring_mask]
        canny_ctx_mean = float(np.mean(c_exp[ring_mask] > 0))
    else:
        l_ctx_vals = l_exp.ravel()
        v_ctx_vals = v_exp.ravel()
        sobel_ctx_vals = s_exp.ravel()
        canny_ctx_mean = float(np.mean(c_exp > 0))

    l_in_mean = inner_stats[0]
    l_in_std = inner_stats[1]
    l_ctx_mean = float(np.mean(l_ctx_vals))
    l_ctx_std = float(np.std(l_ctx_vals))
    v_ctx_mean = float(np.mean(v_ctx_vals))
    v_ctx_std = float(np.std(v_ctx_vals))
    sobel_in_mean = float(np.mean(sobel_in))
    sobel_ctx_mean = float(np.mean(sobel_ctx_vals))
    sobel_ctx_std = float(np.std(sobel_ctx_vals))
    canny_in_mean = float(np.mean(canny_in > 0))

    ctx_and_contrast = [
        l_ctx_mean,
        l_ctx_std,
        v_ctx_mean,
        v_ctx_std,
        sobel_ctx_mean,
        sobel_ctx_std,
        l_in_mean - l_ctx_mean,
        l_in_mean / (l_ctx_mean + 1.0),
        l_in_std / (l_ctx_std + 1.0),
        sobel_in_mean - sobel_ctx_mean,
        canny_in_mean - canny_ctx_mean,
        float(np.mean(bh15_in)),
        float(np.percentile(bh15_in, 90)),
        float(np.mean(bh31_in)),
        float(np.percentile(bh31_in, 90)),
    ]

    if include_geom:
        ctx_and_contrast.extend(
            [
                float(np.log(max(bw, 1) / max(bh, 1))),
                float((bw * bh) / float(w_img * h_img)),
            ]
        )

    vec = np.concatenate(
        [
            hog_vec,
            lbp_vec,
            glcm_vec,
            np.asarray(inner_stats + ctx_and_contrast, dtype=np.float32),
        ]
    ).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
