"""Script CLI untuk memprediksi tingkat kekeruhan 1 gambar air."""

import argparse
import json
import pathlib

import cv2
import numpy as np

from src.config import CLASS_NAMES, MODELS_DIR
from src.features import FEATURE_COLUMNS, extract_features
from src.models import predict_knn, predict_pure_dip
from src.preprocessing import preprocess_image


def predict_single_image(image_path: str, subset: str = "Clear Plastic", mode: str = "both") -> dict:
    """Memprediksi tingkat kekeruhan citra tunggal menggunakan artefak terkalibrasi."""
    img_bgr = cv2.imread(str(pathlib.Path(image_path)))
    if img_bgr is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan atau gagal dibaca: {image_path}")

    with open(MODELS_DIR / "calibration_artifacts.json", "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    if subset not in artifacts:
        raise ValueError(f"Subset tidak dikenali: {subset}. Pilihan: {list(artifacts.keys())}")

    cal = artifacts[subset]["calibration"]
    prep = preprocess_image(img_bgr)
    feats = extract_features(prep)
    X_q = np.array([[feats[c] for c in FEATURE_COLUMNS]], dtype=np.float64)

    result = {
        "image": image_path,
        "subset": subset,
        "features": {k: round(v, 4) for k, v in feats.items()},
    }

    if mode in ("pure", "both"):
        pred_p, ikc = predict_pure_dip(X_q, cal)
        result["pure_dip"] = {
            "class_id": int(pred_p[0]),
            "label": CLASS_NAMES[int(pred_p[0])],
            "ikc_score": round(float(ikc[0]), 2),
            "thresholds": {"t1": cal["t1"], "t2": cal["t2"]},
        }

    if mode in ("hybrid", "both"):
        knn_data = np.load(MODELS_DIR / "knn_reference.npz")
        safe_key = subset.lower().replace(" ", "_")
        X_ref = knn_data[f"{safe_key}__X_cal"]
        y_ref = knn_data[f"{safe_key}__y_cal"]
        mean = np.asarray(cal["mean"], dtype=np.float64)
        std = np.asarray(cal["std"], dtype=np.float64)
        pred_k, conf_k = predict_knn(X_q, X_ref, y_ref, mean, std, k=5)
        result["hybrid_knn"] = {
            "class_id": int(pred_k[0]),
            "label": CLASS_NAMES[int(pred_k[0])],
            "confidence": round(float(conf_k[0]), 4),
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediksi tingkat kekeruhan air dari gambar.")
    parser.add_argument("--image", required=True, help="Path gambar input (.jpg/.png)")
    parser.add_argument(
        "--subset",
        default="Clear Plastic",
        choices=["Clear Plastic", "Text", "Kaolin", "Formazine"],
        help="Profil kalibrasi subset yang dipakai",
    )
    parser.add_argument("--mode", default="both", choices=["pure", "hybrid", "both"], help="Mode prediksi")
    args = parser.parse_args()

    res = predict_single_image(args.image, args.subset, args.mode)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
