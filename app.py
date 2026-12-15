"""Aplikasi demo interaktif Streamlit untuk deteksi tingkat kekeruhan air berbasis pengolahan citra."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    FEATURES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RAW_DATASET_DIR,
    SUBSETS,
)
from src.features import FEATURE_COLUMNS, extract_features
from src.models import predict_knn, predict_pure_dip
from src.preprocessing import preprocess_image


st.set_page_config(
    page_title="Deteksi Kekeruhan Air - Pengolahan Citra",
    page_icon="💧",
    layout="wide",
)


@st.cache_data
def load_artifacts():
    with open(MODELS_DIR / "calibration_artifacts.json", "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    df = pd.read_csv(FEATURES_DIR / "extracted_features.csv")
    return artifacts, df


@st.cache_resource
def load_knn_store():
    return np.load(MODELS_DIR / "knn_reference.npz")


def render_histogram_plot(prep: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    colors = [("r", "#d62728", 0), ("g", "#2ca02c", 1), ("b", "#1f77b4", 2)]
    roi_rgb = prep["roi_rgb"]
    for name, color, ch in colors:
        hist = cv2.calcHist([roi_rgb], [ch], None, [64], [0, 256]).ravel()
        hist /= hist.sum() + 1e-9
        ax.plot(np.linspace(0, 255, 64), hist, color=color, label=name.upper(), alpha=0.85, linewidth=1.6)

    hist_gray = cv2.calcHist([prep["gray"]], [0], None, [64], [0, 256]).ravel()
    hist_gray /= hist_gray.sum() + 1e-9
    ax.plot(np.linspace(0, 255, 64), hist_gray, color="#222222", linestyle="--", label="Grayscale", linewidth=1.8)
    ax.set_title("Histogram Intensitas ROI")
    ax.set_xlabel("Nilai Intensitas (0 - 255)")
    ax.set_ylabel("Proporsi Piksel")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def main():
    st.title("Deteksi Tingkat Kekeruhan Air — Pengolahan Citra")
    st.caption(
        "Pipeline lengkap: Restorasi (Median & Gaussian Filter) → Crop ROI → Ruang Warna (Grayscale/HSV/LAB) "
        "→ CLAHE & Sobel → Ekstraksi Fitur Kontras, Tepi, dan Tekstur GLCM"
    )

    artifacts_path = MODELS_DIR / "calibration_artifacts.json"
    if not artifacts_path.exists():
        st.error("Artefak kalibrasi belum ada. Jalankan dulu `python -m src.run_pipeline` di terminal.")
        st.stop()

    artifacts, df = load_artifacts()
    knn_store = load_knn_store()

    with st.sidebar:
        st.header("Pengaturan Uji")
        available_subsets = [s for s in SUBSETS if s in artifacts]
        subset = st.selectbox("Pilih Profil Subset Dataset", available_subsets, index=0)
        mode = st.radio(
            "Metode Klasifikasi",
            [
                "Mode 1: Murni Pengolahan Citra (Threshold IKC)",
                "Mode 2: Hybrid Klasik (Fitur Citra + KNN)",
            ],
        )
        source_opt = st.radio("Sumber Citra", ["Ambil Sampel Data Uji", "Upload Gambar Sendiri"])

    img_bgr = None
    actual_info = None

    if source_opt == "Ambil Sampel Data Uji":
        sub_test = df[(df["subset"] == subset) & (df["split"] == "test")].copy()
        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            kelas_filter = st.selectbox(
                "Filter Kelas Aktual",
                ["Semua Kelas", CLASS_NAMES[0], CLASS_NAMES[1], CLASS_NAMES[2]],
            )
        if kelas_filter != "Semua Kelas":
            sub_test = sub_test[sub_test["class_name"] == kelas_filter]

        sub_test = sub_test.reset_index(drop=True)
        with col_f2:
            sample_options = [
                f"{r['rel_path']}  |  {r['class_name']} ({r['ntu_str']} NTU)"
                for _, r in sub_test.head(80).iterrows()
            ]
            selected_idx = st.selectbox(
                "Pilih Gambar Uji",
                range(len(sample_options)),
                format_func=lambda i: sample_options[i],
            )
        chosen_row = sub_test.iloc[selected_idx]
        img_bgr = cv2.imread(str(RAW_DATASET_DIR / chosen_row["rel_path"]))
        actual_info = f"{chosen_row['class_name']} — {chosen_row['ntu_str']} NTU"
    else:
        uploaded = st.file_uploader("Upload foto sampel air (.jpg / .png)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    tab_demo, tab_eval = st.tabs(["Demo Pengolahan Citra & Prediksi", "Evaluasi & Grafik Laporan"])

    with tab_demo:
        if img_bgr is None:
            st.info("Silakan upload gambar sampel air di atas untuk mulai memproses.")
        else:
            prep = preprocess_image(img_bgr)
            feats = extract_features(prep)
            X_q = np.array([[feats[c] for c in FEATURE_COLUMNS]], dtype=np.float64)

            cal = artifacts[subset]["calibration"]
            pred_pure, ikc_arr = predict_pure_dip(X_q, cal)
            ikc_val = float(ikc_arr[0])

            safe_key = subset.lower().replace(" ", "_")
            pred_knn, conf_knn = predict_knn(
                X_q,
                knn_store[f"{safe_key}__X_cal"],
                knn_store[f"{safe_key}__y_cal"],
                np.asarray(cal["mean"], dtype=np.float64),
                np.asarray(cal["std"], dtype=np.float64),
                k=5,
            )

            is_pure = mode.startswith("Mode 1")
            active_cid = int(pred_pure[0]) if is_pure else int(pred_knn[0])
            active_label = CLASS_NAMES[active_cid]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Hasil Prediksi", CLASS_SHORT_NAMES[active_cid], active_label)
            m2.metric("Indeks Kekeruhan Citra (IKC)", f"{ikc_val:.1f} / 100", f"Batas: {cal['t1']:.1f} | {cal['t2']:.1f}")
            m3.metric(
                "Keyakinan Hybrid KNN",
                f"{float(conf_knn[0]) * 100:.1f}%",
                CLASS_SHORT_NAMES[int(pred_knn[0])],
            )
            if actual_info:
                m4.metric("Label Aktual Dataset", actual_info.split(" — ")[0], actual_info.split(" — ")[1])
            else:
                m4.metric("Profil Kalibrasi", subset, "Input Upload")

            st.subheader("1. Visualisasi Tahapan Pengolahan Citra")
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.image(prep["original_rgb"], caption="1. Citra Asli", width="stretch")
            c2.image(prep["median_rgb"], caption="2. Median Filter", width="stretch")
            c3.image(prep["roi_rgb"], caption="3. Crop ROI", width="stretch")
            c4.image(prep["gray"], caption="4. Grayscale", width="stretch", clamp=True)
            c5.image(prep["clahe_gray"], caption="5. CLAHE", width="stretch", clamp=True)
            sobel_vis = np.clip(prep["sobel_mag"] * 2.0, 0, 255).astype(np.uint8)
            c6.image(sobel_vis, caption="6. Tepi Sobel", width="stretch", clamp=True)

            st.subheader("2. Histogram & Fitur Hasil Ekstraksi")
            col_hist, col_feat = st.columns([1.15, 1.0])
            with col_hist:
                fig_h = render_histogram_plot(prep)
                st.pyplot(fig_h)
                plt.close(fig_h)

            with col_feat:
                key_feats = [
                    ("Rasio Kontras Atas-Bawah", feats["top_bottom_ratio"]),
                    ("Kontras Michelson", feats["michelson_contrast"]),
                    ("Rata-rata Tepi Sobel", feats["sobel_mean"]),
                    ("Variansi Laplacian (Ketajaman)", feats["laplacian_var"]),
                    ("Entropy Histogram", feats["hist_entropy"]),
                    ("Intensitas Persentil-5", feats["gray_p5"]),
                    ("CIE LAB Lightness (L)", feats["lab_l_mean"]),
                    ("HSV Saturation (S)", feats["hsv_s_mean"]),
                    ("GLCM Contrast", feats["glcm_contrast"]),
                    ("GLCM Homogeneity", feats["glcm_homogeneity"]),
                ]
                feat_df = pd.DataFrame(key_feats, columns=["Fitur Pengolahan Citra", "Nilai"])
                feat_df["Nilai"] = feat_df["Nilai"].round(4)
                st.dataframe(feat_df, width="stretch", hide_index=True)

            with st.expander("Lihat Aturan Kalibrasi & Bobot Fitur Indeks Kekeruhan Citra (IKC)"):
                st.write(
                    f"Aturan Threshold Murni pada `{subset}`: "
                    f"**Jernih** jika `IKC < {cal['t1']:.1f}` | "
                    f"**Agak Keruh** jika `{cal['t1']:.1f} <= IKC < {cal['t2']:.1f}` | "
                    f"**Keruh** jika `IKC >= {cal['t2']:.1f}`"
                )
                st.dataframe(pd.DataFrame(cal["top_features"]), width="stretch", hide_index=True)

    with tab_eval:
        st.subheader("Ringkasan Akurasi Seluruh Subset (Data Uji 30%)")
        summary_rows = []
        for s in available_subsets:
            info = artifacts[s]
            ep = info["eval_pure_dip"]
            ek = info["eval_hybrid_knn"]
            summary_rows.append(
                {
                    "Subset": s,
                    "Data Kalibrasi": info["n_calibration"],
                    "Data Uji": info["n_test"],
                    "Akurasi Mode 1 (Murni IKC)": f"{ep['accuracy'] * 100:.2f}%",
                    "F1 Mode 1": f"{ep['macro_f1'] * 100:.2f}%",
                    "Akurasi Mode 2 (Hybrid KNN)": f"{ek['accuracy'] * 100:.2f}%",
                    "F1 Mode 2": f"{ek['macro_f1'] * 100:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        st.subheader("Grafik Hasil Pengolahan Citra & Evaluasi (Tersimpan di outputs/figures)")
        fig_files = sorted(FIGURES_DIR.glob("*.png"))
        for fp in fig_files:
            st.image(str(fp), caption=fp.name, width="stretch")


if __name__ == "__main__":
    main()
