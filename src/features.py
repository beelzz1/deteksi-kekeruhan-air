"""Ekstraksi fitur pengolahan citra (warna, kontras, tepi, histogram, dan tekstur GLCM)."""

from typing import Dict, List

import cv2
import numpy as np


FEATURE_COLUMNS: List[str] = [
    "gray_mean",
    "gray_std",
    "gray_p5",
    "gray_p95",
    "hist_entropy",
    "hist_skewness",
    "michelson_contrast",
    "top_bottom_ratio",
    "center_border_diff",
    "sobel_mean",
    "sobel_p90",
    "laplacian_var",
    "r_mean",
    "g_mean",
    "b_mean",
    "b_r_ratio",
    "hsv_s_mean",
    "hsv_v_mean",
    "lab_l_mean",
    "lab_a_mean",
    "lab_b_mean",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]


def compute_glcm_features(
    gray: np.ndarray,
    levels: int = 16,
    distance: int = 2,
) -> Dict[str, float]:
    """Menghitung fitur tekstur GLCM rata-rata dari 4 arah (0, 45, 90, 135 derajat)."""
    q = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1)
    h, w = q.shape
    offsets = [(0, distance), (-distance, distance), (-distance, 0), (-distance, -distance)]

    glcm_total = np.zeros((levels, levels), dtype=np.float64)
    for dy, dx in offsets:
        y_src_start = max(0, -dy)
        y_src_end = min(h, h - dy)
        x_src_start = max(0, -dx)
        x_src_end = min(w, w - dx)

        src = q[y_src_start:y_src_end, x_src_start:x_src_end].ravel()
        dst = q[y_src_start + dy : y_src_end + dy, x_src_start + dx : x_src_end + dx].ravel()

        pair_idx = src * levels + dst
        mat = np.bincount(pair_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        mat_sym = mat + mat.T
        total = mat_sym.sum()
        if total > 0:
            glcm_total += mat_sym / total

    p_mat = glcm_total / len(offsets)
    i_idx, j_idx = np.ogrid[0:levels, 0:levels]
    diff = i_idx - j_idx

    contrast = float(np.sum(p_mat * (diff * diff)))
    homogeneity = float(np.sum(p_mat / (1.0 + (diff * diff))))
    energy = float(np.sqrt(np.sum(p_mat * p_mat)))

    mu_i = float(np.sum(i_idx * p_mat))
    mu_j = float(np.sum(j_idx * p_mat))
    sig_i = float(np.sqrt(np.sum(((i_idx - mu_i) ** 2) * p_mat)))
    sig_j = float(np.sqrt(np.sum(((j_idx - mu_j) ** 2) * p_mat)))
    correlation = float(np.sum(((i_idx - mu_i) * (j_idx - mu_j)) * p_mat) / (sig_i * sig_j + 1e-9))

    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": correlation,
    }


def extract_features(prep: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Mengubah hasil citra ter-preprocess menjadi kamus fitur numerik."""
    gray = prep["gray"]
    gray_f = gray.astype(np.float32)
    h, w = gray_f.shape

    gray_mean = float(gray_f.mean())
    gray_std = float(gray_f.std())
    p5, p95 = np.percentile(gray_f, [5, 95])
    michelson_contrast = float((p95 - p5) / (p95 + p5 + 1e-6))

    # Histogram & statistik distribusi intensitas
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-9)
    nz_prob = prob[prob > 0]
    hist_entropy = float(-np.sum(nz_prob * np.log2(nz_prob)))

    centered = gray_f - gray_mean
    hist_skewness = float(np.mean(centered ** 3) / ((gray_std ** 3) + 1e-6))

    # Fitur rasio kontras spasial (invarian terhadap orientasi atas/bawah terbalik)
    top_mean = float(gray_f[: h // 3, :].mean())
    bot_mean = float(gray_f[2 * h // 3 :, :].mean())
    top_bottom_ratio = float(abs(top_mean - bot_mean) / (top_mean + bot_mean + 1e-6))

    cy1, cy2 = h // 4, 3 * h // 4
    cx1, cx2 = w // 4, 3 * w // 4
    center_mean = float(gray_f[cy1:cy2, cx1:cx2].mean())
    border_mask = np.ones_like(gray_f, dtype=bool)
    border_mask[cy1:cy2, cx1:cx2] = False
    border_mean = float(gray_f[border_mask].mean())
    center_border_diff = float(abs(center_mean - border_mean))

    # Fitur tepi dan ketajaman
    sobel_mag = prep["sobel_mag"]
    sobel_mean = float(sobel_mag.mean())
    sobel_p90 = float(np.percentile(sobel_mag, 90))
    laplacian_var = float(prep["laplacian_abs"].var())

    # Fitur warna RGB, HSV, LAB
    roi_rgb = prep["roi_rgb"].astype(np.float32)
    r_mean = float(roi_rgb[:, :, 0].mean())
    g_mean = float(roi_rgb[:, :, 1].mean())
    b_mean = float(roi_rgb[:, :, 2].mean())
    b_r_ratio = float(b_mean / (r_mean + 1e-6))

    hsv = prep["hsv"].astype(np.float32)
    hsv_s_mean = float(hsv[:, :, 1].mean())
    hsv_v_mean = float(hsv[:, :, 2].mean())

    lab = prep["lab"].astype(np.float32)
    lab_l_mean = float(lab[:, :, 0].mean())
    lab_a_mean = float(lab[:, :, 1].mean())
    lab_b_mean = float(lab[:, :, 2].mean())

    glcm_feats = compute_glcm_features(gray)

    feats = {
        "gray_mean": gray_mean,
        "gray_std": gray_std,
        "gray_p5": float(p5),
        "gray_p95": float(p95),
        "hist_entropy": hist_entropy,
        "hist_skewness": hist_skewness,
        "michelson_contrast": michelson_contrast,
        "top_bottom_ratio": top_bottom_ratio,
        "center_border_diff": center_border_diff,
        "sobel_mean": sobel_mean,
        "sobel_p90": sobel_p90,
        "laplacian_var": laplacian_var,
        "r_mean": r_mean,
        "g_mean": g_mean,
        "b_mean": b_mean,
        "b_r_ratio": b_r_ratio,
        "hsv_s_mean": hsv_s_mean,
        "hsv_v_mean": hsv_v_mean,
        "lab_l_mean": lab_l_mean,
        "lab_a_mean": lab_a_mean,
        "lab_b_mean": lab_b_mean,
    }
    feats.update(glcm_feats)
    return feats

