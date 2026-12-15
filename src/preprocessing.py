"""Tahap preprocessing dan restorasi citra air sebelum ekstraksi fitur."""

from typing import Dict, Tuple

import cv2
import numpy as np

from src.config import ROI_MARGIN_RATIO, TARGET_SIZE


def crop_roi(image: np.ndarray, margin_ratio: float = ROI_MARGIN_RATIO) -> np.ndarray:
    """Memotong area tengah (ROI) agar artefak pinggir wadah tidak ikut terhitung."""
    h, w = image.shape[:2]
    dh = int(h * margin_ratio)
    dw = int(w * margin_ratio)
    if dh * 2 >= h or dw * 2 >= w:
        return image
    return image[dh : h - dh, dw : w - dw]


def preprocess_image(
    img_bgr: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
    margin_ratio: float = ROI_MARGIN_RATIO,
) -> Dict[str, np.ndarray]:
    """Menjalankan pipeline preprocessing citra dari mentah hingga siap ekstrak fitur.

    Tahapan:
    1. Resize ukuran seragam (244x244)
    2. Restorasi / denoising menggunakan Median Filter (k=3) & Gaussian Filter (3x3)
    3. Crop ROI bagian tengah citra
    4. Konversi ruang warna ke RGB, Grayscale, HSV, dan CIE LAB
    5. Peningkatan kontras lokal menggunakan CLAHE
    6. Deteksi tepi menggunakan operator Sobel dan Laplacian
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Citra input kosong atau gagal dibaca.")

    resized_bgr = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)

    # Restorasi noise: median menjaga tepi objek, gaussian menghaluskan noise intensitas
    median_bgr = cv2.medianBlur(resized_bgr, 3)
    gaussian_bgr = cv2.GaussianBlur(resized_bgr, (3, 3), 0)

    roi_bgr = crop_roi(median_bgr, margin_ratio=margin_ratio)

    original_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    median_rgb = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2RGB)
    gaussian_rgb = cv2.cvtColor(gaussian_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(gray)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)

    laplacian_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

    return {
        "original_rgb": original_rgb,
        "median_rgb": median_rgb,
        "gaussian_rgb": gaussian_rgb,
        "roi_rgb": roi_rgb,
        "roi_bgr": roi_bgr,
        "gray": gray,
        "clahe_gray": clahe_gray,
        "hsv": hsv,
        "lab": lab,
        "sobel_mag": sobel_mag,
        "laplacian_abs": laplacian_abs,
    }

