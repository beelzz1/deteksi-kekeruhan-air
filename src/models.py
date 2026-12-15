"""Model klasifikasi kekeruhan air: Mode 1 Murni Pengolahan Citra (IKC + Threshold) dan Mode 2 Hybrid (KNN)."""

from typing import Any, Dict, List, Tuple

import numpy as np

from src.features import FEATURE_COLUMNS


def compute_fisher_weights(X_std: np.ndarray, y: np.ndarray, top_k: int = 6) -> np.ndarray:
    """Menghitung bobot fitur berbasis Fisher Discriminant Ratio dari data kalibrasi."""
    classes = np.unique(y)
    overall_mean = X_std.mean(axis=0)
    between_var = np.zeros(X_std.shape[1], dtype=np.float64)
    within_var = np.zeros(X_std.shape[1], dtype=np.float64)

    for c in classes:
        xc = X_std[y == c]
        if len(xc) == 0:
            continue
        mc = xc.mean(axis=0)
        between_var += len(xc) * ((mc - overall_mean) ** 2)
        within_var += np.sum((xc - mc) ** 2, axis=0)

    fisher = between_var / (within_var + 1e-9)
    top_idx = np.argsort(fisher)[::-1][:top_k]

    weights = np.zeros(X_std.shape[1], dtype=np.float64)
    weights[top_idx] = fisher[top_idx]
    total = weights.sum()
    if total > 0:
        weights /= total
    else:
        weights[:] = 1.0 / X_std.shape[1]
    return weights


def compute_ikc_score(
    X_std: np.ndarray,
    weights: np.ndarray,
    polarity: np.ndarray,
    score_min: float = 0.0,
    score_max: float = 1.0,
) -> np.ndarray:
    """Menghitung Indeks Kekeruhan Citra (IKC) skala 0-100 dari fitur olah citra."""
    raw = (X_std * polarity) @ weights
    scaled = (raw - score_min) / (score_max - score_min + 1e-9) * 100.0
    return np.clip(scaled, 0.0, 100.0)


def calibrate_pure_dip(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    feature_names: List[str] = FEATURE_COLUMNS,
    top_k: int = 6,
) -> Dict[str, Any]:
    """Mengkalibrasi Indeks Kekeruhan Citra (IKC) dan 2 nilai ambang batas (t1, t2)."""
    mean = X_cal.mean(axis=0)
    std = X_cal.std(axis=0) + 1e-6
    X_std = (X_cal - mean) / std

    weights = compute_fisher_weights(X_std, y_cal, top_k=top_k)

    # Tentukan arah fitur (+1 naik saat keruh, -1 turun saat keruh)
    m0 = X_std[y_cal == 0].mean(axis=0) if np.any(y_cal == 0) else np.zeros(X_std.shape[1])
    m2 = X_std[y_cal == 2].mean(axis=0) if np.any(y_cal == 2) else np.zeros(X_std.shape[1])
    polarity = np.where(m2 >= m0, 1.0, -1.0)

    raw_scores = (X_std * polarity) @ weights
    score_min = float(np.percentile(raw_scores, 2))
    score_max = float(np.percentile(raw_scores, 98))
    if score_max <= score_min:
        score_max = score_min + 1.0

    ikc_cal = compute_ikc_score(X_std, weights, polarity, score_min, score_max)

    # Pencarian ambang batas optimal t1 (Jernih | Agak Keruh) dan t2 (Agak Keruh | Keruh)
    grid = np.linspace(5.0, 95.0, 91)
    best_score = -1.0
    best_t1, best_t2 = 33.0, 66.0
    for i, t1 in enumerate(grid[:-1]):
        for t2 in grid[i + 1 :]:
            preds = np.where(ikc_cal < t1, 0, np.where(ikc_cal < t2, 1, 2))
            ev = evaluate_predictions(y_cal, preds)
            obj = 0.65 * ev["accuracy"] + 0.35 * ev["macro_f1"]
            if obj > best_score:
                best_score = obj
                best_t1, best_t2 = float(t1), float(t2)

    top_features = [
        {
            "feature": feature_names[idx],
            "weight": round(float(weights[idx]), 4),
            "direction": "naik saat keruh" if polarity[idx] > 0 else "turun saat keruh",
        }
        for idx in np.argsort(weights)[::-1]
        if weights[idx] > 0
    ]

    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": weights.tolist(),
        "polarity": polarity.tolist(),
        "score_min": score_min,
        "score_max": score_max,
        "t1": best_t1,
        "t2": best_t2,
        "top_features": top_features,
    }


def predict_pure_dip(X: np.ndarray, cal: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Memprediksi kelas kekeruhan menggunakan aturan threshold IKC murni."""
    mean = np.asarray(cal["mean"], dtype=np.float64)
    std = np.asarray(cal["std"], dtype=np.float64)
    weights = np.asarray(cal["weights"], dtype=np.float64)
    polarity = np.asarray(cal["polarity"], dtype=np.float64)

    X_std = (X - mean) / std
    ikc = compute_ikc_score(X_std, weights, polarity, cal["score_min"], cal["score_max"])
    preds = np.where(ikc < cal["t1"], 0, np.where(ikc < cal["t2"], 1, 2))
    return preds.astype(int), ikc


def predict_knn(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    k: int = 5,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Klasifikasi Hybrid KNN berbobot jarak (pure NumPy) di atas fitur pengolahan citra."""
    Xq = (X_query - mean) / std
    Xr = (X_ref - mean) / std

    preds = np.zeros(len(Xq), dtype=int)
    confs = np.zeros(len(Xq), dtype=np.float64)
    n_classes = 3

    for start in range(0, len(Xq), batch_size):
        end = min(start + batch_size, len(Xq))
        q_chunk = Xq[start:end]
        # Jarak Euclidean
        dists = np.linalg.norm(q_chunk[:, None, :] - Xr[None, :, :], axis=2)
        nn_idx = np.argsort(dists, axis=1)[:, :k]
        nn_dists = np.take_along_axis(dists, nn_idx, axis=1)
        nn_labels = y_ref[nn_idx]
        w_nn = 1.0 / (nn_dists + 1e-6)

        for i in range(len(q_chunk)):
            scores = np.zeros(n_classes, dtype=np.float64)
            for c in range(n_classes):
                scores[c] = w_nn[i, nn_labels[i] == c].sum()
            best_c = int(np.argmax(scores))
            preds[start + i] = best_c
            confs[start + i] = float(scores[best_c] / (scores.sum() + 1e-9))

    return preds, confs


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> Dict[str, Any]:
    """Menghitung Confusion Matrix, Accuracy, Precision, Recall, dan F1-Score macro."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    precisions, recalls, f1s = [], [], []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(float(prec))
        recalls.append(float(rec))
        f1s.append(float(f1))

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix": cm.tolist(),
    }
