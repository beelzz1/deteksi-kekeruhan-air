"""Menjalankan pipeline pengolahan citra, kalibrasi threshold IKC, evaluasi KNN, dan pembuatan grafik laporan."""

import json
import pathlib
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    FEATURES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DATASET_DIR,
    SUBSETS,
    map_ntu_to_3class,
)
from src.features import FEATURE_COLUMNS, extract_features
from src.models import (
    calibrate_pure_dip,
    evaluate_predictions,
    predict_knn,
    predict_pure_dip,
)
from src.preprocessing import preprocess_image


MAX_PER_NTU = {
    "Clear Plastic": 500,
    "Text": 650,
    "Kaolin": 200,
    "Formazine": 200,
}


def collect_subset_records(subset_name: str, seed: int = 42) -> List[Dict]:
    """Mengumpulkan daftar gambar terkurasi dengan split stratifikasi 70% kalibrasi / 30% uji."""
    subset_dir = RAW_DATASET_DIR / subset_name
    if not subset_dir.exists():
        return []

    rng = np.random.default_rng(seed)
    max_n = MAX_PER_NTU.get(subset_name, 200)
    records: List[Dict] = []

    ntu_dirs = sorted(
        [d for d in subset_dir.iterdir() if d.is_dir()],
        key=lambda d: float(d.name) if d.name.replace(".", "").isdigit() else 999.0,
    )

    for ntu_dir in ntu_dirs:
        ntu_val = float(ntu_dir.name)
        class_id = map_ntu_to_3class(ntu_val)
        imgs = sorted(ntu_dir.rglob("*.jpg"))
        if not imgs:
            continue

        if len(imgs) > max_n:
            step_idx = np.linspace(0, len(imgs) - 1, max_n, dtype=int)
            imgs = [imgs[i] for i in step_idx]

        perm = rng.permutation(len(imgs))
        n_cal = max(1, int(round(0.7 * len(imgs))))
        cal_set = set(perm[:n_cal].tolist())

        for idx, img_path in enumerate(imgs):
            records.append(
                {
                    "subset": subset_name,
                    "ntu": ntu_val,
                    "ntu_str": ntu_dir.name,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "split": "calibration" if idx in cal_set else "test",
                    "rel_path": str(img_path.relative_to(RAW_DATASET_DIR)),
                    "abs_path": str(img_path),
                }
            )
    return records


def save_processed_samples(df_subset: pd.DataFrame, subset_name: str) -> Dict[int, Dict[str, np.ndarray]]:
    """Menyimpan sampel hasil olah citra tiap kelas ke data/processed/ dan mengembalikannya untuk plot."""
    samples: Dict[int, Dict[str, np.ndarray]] = {}
    safe_sub = subset_name.lower().replace(" ", "_")

    for cid in [0, 1, 2]:
        sub_df = df_subset[(df_subset["class_id"] == cid) & (df_subset["split"] == "test")]
        if sub_df.empty:
            sub_df = df_subset[df_subset["class_id"] == cid]
        if sub_df.empty:
            continue

        # Ambil sampel tengah yang representatif
        row = sub_df.iloc[len(sub_df) // 2]
        img_bgr = cv2.imread(str(RAW_DATASET_DIR / row["rel_path"]))
        prep = preprocess_image(img_bgr)
        prep["_meta_ntu"] = row["ntu_str"]
        samples[cid] = prep

        out_dir = PROCESSED_DIR / safe_sub / CLASS_SHORT_NAMES[cid].lower().replace(" ", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "01_asli.png"), cv2.cvtColor(prep["original_rgb"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_dir / "02_median_filter.png"), cv2.cvtColor(prep["median_rgb"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_dir / "03_gaussian_filter.png"), cv2.cvtColor(prep["gaussian_rgb"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_dir / "04_crop_roi.png"), prep["roi_bgr"])
        cv2.imwrite(str(out_dir / "05_grayscale.png"), prep["gray"])
        cv2.imwrite(str(out_dir / "06_clahe.png"), prep["clahe_gray"])
        sobel_vis = np.clip(prep["sobel_mag"] * 2.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / "07_tepi_sobel.png"), sobel_vis)

    return samples


def plot_preprocessing_grid(samples: Dict[int, Dict[str, np.ndarray]], subset_name: str, out_path: pathlib.Path) -> None:
    """Membuat visualisasi grid 3x6 tahapan pengolahan citra untuk 3 kelas kekeruhan."""
    fig, axes = plt.subplots(3, 6, figsize=(15, 7.8))
    fig.suptitle(f"Tahapan Pengolahan Citra — Subset {subset_name}", fontsize=13, fontweight="bold")
    col_titles = ["Citra Asli", "Median Filter", "Crop ROI", "Grayscale", "CLAHE", "Deteksi Tepi Sobel"]

    for row_idx, cid in enumerate([0, 1, 2]):
        prep = samples.get(cid)
        if prep is None:
            continue
        imgs = [
            (prep["original_rgb"], None),
            (prep["median_rgb"], None),
            (prep["roi_rgb"], None),
            (prep["gray"], "gray"),
            (prep["clahe_gray"], "gray"),
            (np.clip(prep["sobel_mag"] * 2.0, 0, 255).astype(np.uint8), "inferno"),
        ]
        for col_idx, (im, cmap) in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(im, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ntu_lbl = prep.get("_meta_ntu", "")
                ax.set_ylabel(f"{CLASS_SHORT_NAMES[cid]}\n({ntu_lbl} NTU)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_histogram_comparison(
    samples_dict: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    out_path: pathlib.Path,
) -> None:
    """Membuat grafik perbandingan histogram intensitas grayscale antar kelas kekeruhan."""
    subsets_to_plot = [s for s in ["Clear Plastic", "Text"] if s in samples_dict]
    fig, axes = plt.subplots(1, len(subsets_to_plot), figsize=(12, 4.5))
    if len(subsets_to_plot) == 1:
        axes = [axes]

    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#d62728"}
    for ax, sname in zip(axes, subsets_to_plot):
        for cid in [0, 1, 2]:
            prep = samples_dict[sname].get(cid)
            if prep is None:
                continue
            hist = cv2.calcHist([prep["gray"]], [0], None, [64], [0, 256]).ravel()
            hist = hist / (hist.sum() + 1e-9)
            ax.plot(np.linspace(0, 255, 64), hist, label=CLASS_NAMES[cid], color=colors[cid], linewidth=2)
        ax.set_title(f"Histogram Intensitas — {sname}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Intensitas Piksel (0-255)")
        ax.set_ylabel("Proporsi Piksel")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame, out_path: pathlib.Path) -> None:
    """Membuat boxplot sebaran fitur pengolahan citra pada subset Clear Plastic & Text."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    specs = [
        ("Clear Plastic", "top_bottom_ratio", "Rasio Kontras Atas-Bawah (Clear Plastic)"),
        ("Clear Plastic", "michelson_contrast", "Kontras Michelson (Clear Plastic)"),
        ("Text", "sobel_mean", "Rata-rata Kekuatan Tepi Sobel (Text)"),
        ("Text", "gray_p5", "Intensitas Persentil ke-5 / Efek Kabut (Text)"),
    ]
    palette = ["#2b8cbe", "#fe9929", "#de2d26"]

    for ax, (sub, col, title) in zip(axes.ravel(), specs):
        sub_df = df[df["subset"] == sub]
        groups = [sub_df[sub_df["class_id"] == c][col].values for c in [0, 1, 2]]
        bp = ax.boxplot(groups, tick_labels=[CLASS_SHORT_NAMES[c] for c in [0, 1, 2]], patch_artist=True)
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Sebaran Nilai Fitur Pengolahan Citra Antar Tingkat Kekeruhan", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_evaluation_comparison(summary: Dict[str, Dict], out_path: pathlib.Path) -> None:
    """Membuat grafik perbandingan akurasi dan confusion matrix Mode 1 (IKC) vs Mode 2 (KNN)."""
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # Bar chart perbandingan akurasi seluruh subset
    ax_bar = fig.add_subplot(gs[0, :])
    subsets = [s for s in SUBSETS if s in summary]
    acc_pure = [summary[s]["pure_dip"]["accuracy"] * 100 for s in subsets]
    acc_knn = [summary[s]["hybrid_knn"]["accuracy"] * 100 for s in subsets]
    x = np.arange(len(subsets))
    w = 0.34

    bars1 = ax_bar.bar(x - w / 2, acc_pure, w, label="Mode 1: Murni Pengolahan Citra (Threshold IKC)", color="#2b8cbe")
    bars2 = ax_bar.bar(x + w / 2, acc_knn, w, label="Mode 2: Hybrid (Fitur Citra + KNN)", color="#31a354")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(subsets, fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Akurasi Data Uji (%)")
    ax_bar.set_ylim(0, 122)
    ax_bar.set_title("Perbandingan Akurasi: Murni Pengolahan Citra (IKC) vs Hybrid KNN", fontsize=12, fontweight="bold")
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.legend(loc="upper center", ncol=2, frameon=True)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax_bar.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5)

    # Confusion Matrix Clear Plastic: Mode 1 vs Mode 2
    cm_target = "Clear Plastic" if "Clear Plastic" in summary else subsets[0]
    labels = [CLASS_SHORT_NAMES[c] for c in [0, 1, 2]]
    for col_idx, (mode_key, mode_title) in enumerate([
        ("pure_dip", f"Confusion Matrix {cm_target} — Mode 1 (IKC Murni)"),
        ("hybrid_knn", f"Confusion Matrix {cm_target} — Mode 2 (Hybrid KNN)"),
    ]):
        ax_cm = fig.add_subplot(gs[1, col_idx])
        cm = np.asarray(summary[cm_target][mode_key]["confusion_matrix"])
        im = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks(range(3))
        ax_cm.set_yticks(range(3))
        ax_cm.set_xticklabels(labels, fontsize=9.5)
        ax_cm.set_yticklabels(labels, fontsize=9.5)
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Aktual")
        ax_cm.set_title(mode_title, fontsize=10.5, fontweight="bold")

        thresh = cm.max() / 2.0
        for i in range(3):
            for j in range(3):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
        plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_all() -> None:
    """Eksekusi penuh ekstraksi fitur, kalibrasi, evaluasi, penyimpanan model, dan grafik."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    for subset in SUBSETS:
        recs = collect_subset_records(subset)
        print(f"Memproses {subset}: {len(recs)} citra...")
        for rec in recs:
            img_bgr = cv2.imread(rec["abs_path"])
            if img_bgr is None:
                continue
            prep = preprocess_image(img_bgr)
            feats = extract_features(prep)
            row = {
                "subset": rec["subset"],
                "ntu": rec["ntu"],
                "ntu_str": rec["ntu_str"],
                "class_id": rec["class_id"],
                "class_name": rec["class_name"],
                "split": rec["split"],
                "rel_path": rec["rel_path"],
            }
            row.update(feats)
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df["ikc_score"] = np.nan
    df["pred_pure"] = -1
    df["pred_knn"] = -1
    df["knn_conf"] = np.nan

    artifacts: Dict[str, Dict] = {}
    knn_arrays: Dict[str, np.ndarray] = {}
    summary_eval: Dict[str, Dict] = {}
    samples_for_plots: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}

    for subset in SUBSETS:
        mask_sub = df["subset"] == subset
        if not mask_sub.any():
            continue

        df_sub = df[mask_sub]
        cal_mask = mask_sub & (df["split"] == "calibration")
        test_mask = mask_sub & (df["split"] == "test")

        X_cal = df.loc[cal_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y_cal = df.loc[cal_mask, "class_id"].to_numpy(dtype=int)
        X_all = df.loc[mask_sub, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        X_test = df.loc[test_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y_test = df.loc[test_mask, "class_id"].to_numpy(dtype=int)

        # Mode 1: Murni Pengolahan Citra (IKC + Threshold)
        cal_info = calibrate_pure_dip(X_cal, y_cal, FEATURE_COLUMNS, top_k=6)
        pred_pure_all, ikc_all = predict_pure_dip(X_all, cal_info)
        pred_pure_test, _ = predict_pure_dip(X_test, cal_info)
        eval_pure = evaluate_predictions(y_test, pred_pure_test)

        # Mode 2: Hybrid Klasik (KNN di atas fitur pengolahan citra)
        mean = np.asarray(cal_info["mean"], dtype=np.float64)
        std = np.asarray(cal_info["std"], dtype=np.float64)
        pred_knn_all, conf_knn_all = predict_knn(X_all, X_cal, y_cal, mean, std, k=5)
        pred_knn_test, _ = predict_knn(X_test, X_cal, y_cal, mean, std, k=5)
        eval_knn = evaluate_predictions(y_test, pred_knn_test)

        df.loc[mask_sub, "ikc_score"] = np.round(ikc_all, 2)
        df.loc[mask_sub, "pred_pure"] = pred_pure_all
        df.loc[mask_sub, "pred_knn"] = pred_knn_all
        df.loc[mask_sub, "knn_conf"] = np.round(conf_knn_all, 4)

        artifacts[subset] = {
            "calibration": cal_info,
            "n_calibration": int(len(X_cal)),
            "n_test": int(len(X_test)),
            "eval_pure_dip": eval_pure,
            "eval_hybrid_knn": eval_knn,
        }
        summary_eval[subset] = {
            "pure_dip": eval_pure,
            "hybrid_knn": eval_knn,
        }

        safe_key = subset.lower().replace(" ", "_")
        knn_arrays[f"{safe_key}__X_cal"] = X_cal
        knn_arrays[f"{safe_key}__y_cal"] = y_cal

        samples_for_plots[subset] = save_processed_samples(df[mask_sub], subset)

        print(
            f"[{subset}] cal={len(X_cal)} test={len(X_test)} | "
            f"Pure IKC acc={eval_pure['accuracy']:.3f} (t1={cal_info['t1']:.1f}, t2={cal_info['t2']:.1f}) | "
            f"Hybrid KNN acc={eval_knn['accuracy']:.3f}"
        )

    features_csv = FEATURES_DIR / "extracted_features.csv"
    df.to_csv(features_csv, index=False)

    with open(MODELS_DIR / "calibration_artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)
    np.savez_compressed(MODELS_DIR / "knn_reference.npz", **knn_arrays)

    # Buat visualisasi laporan
    if "Clear Plastic" in samples_for_plots:
        plot_preprocessing_grid(
            samples_for_plots["Clear Plastic"],
            "Clear Plastic",
            FIGURES_DIR / "01_preprocessing_steps_clear_plastic.png",
        )
    if "Text" in samples_for_plots:
        plot_preprocessing_grid(
            samples_for_plots["Text"],
            "Text",
            FIGURES_DIR / "02_preprocessing_steps_text.png",
        )
    plot_histogram_comparison(samples_for_plots, FIGURES_DIR / "03_histogram_comparison.png")
    plot_feature_distributions(df, FIGURES_DIR / "04_feature_distributions.png")
    plot_evaluation_comparison(summary_eval, FIGURES_DIR / "05_model_evaluation_comparison.png")

    print(f"Selesai! Fitur tersimpan di {features_csv}")
    print(f"Grafik laporan tersimpan di {FIGURES_DIR}")


if __name__ == "__main__":
    run_all()
