"""Predykcja aktywności na zsynchronizowanych danych z dwóch czujników."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .imu_pipeline import sampling_rate_hz


FEATURE_SIGNALS = [
    "wrist_acc_variability_g",
    "wrist_gyro_mean_dps",
    "lumbar_acc_variability_g",
    "lumbar_gyro_mean_dps",
    "motion_score",
]


# x_flapping zostaje tylko jako starsza nazwa. Aktualny model używa hand_flapping.
REPETITIVE_LABELS = {"hand_flapping", "rocking", "spinning", "clapping", "x_flapping"}


def display_label(label: str) -> str:
    """Zamienia techniczną etykietę modelu na czytelną nazwę w interfejsie."""
    labels = {
        "background": "brak rozpoznanej aktywności",
        "neutral": "spokojna aktywność",
        "hand_flapping": "machanie rękami",
        "x_flapping": "machanie rękami",
        "rocking": "kołysanie",
        "clapping": "klaskanie",
        "spinning": "kręcenie się",
        "walking": "zwykły chód",
        "toe_walking": "chód na palcach",
        "uncertain": "wynik niepewny",
    }
    return labels.get(label, label.replace("_", " "))


def _feature_rows(frame: pd.DataFrame, window_s: float, hop_s: float) -> pd.DataFrame:
    rate = sampling_rate_hz(frame)
    window_samples = round(window_s * rate)
    hop_samples = round(hop_s * rate)
    rows: list[dict[str, float]] = []

    # Bierzemy pełne okna. Krótszą końcówkę zapisu pomijamy.
    for start_index in range(0, len(frame) - window_samples + 1, hop_samples):
        chunk = frame.iloc[start_index : start_index + window_samples]
        row: dict[str, float] = {
            "window_start_s": float(chunk["time_s"].iloc[0]),
            "window_end_s": float(chunk["time_s"].iloc[-1]),
        }
        # Pięć statystyk z pięciu sygnałów daje 25 cech dla jednego okna.
        for signal in FEATURE_SIGNALS:
            values = chunk[signal]
            row[f"{signal}_mean"] = float(values.mean())
            row[f"{signal}_std"] = float(values.std())
            row[f"{signal}_min"] = float(values.min())
            row[f"{signal}_max"] = float(values.max())
            row[f"{signal}_energy"] = float(np.mean(np.square(values)))
        rows.append(row)
    return pd.DataFrame(rows)


def _rolling_mode(labels: pd.Series, width: int = 3) -> pd.Series:
    """Usuwa pojedyncze, krótkie przeskoki etykiety między kolejnymi oknami."""
    result: list[str] = []
    values = labels.tolist()
    half = width // 2
    for index, label in enumerate(values):
        neighbourhood = values[max(0, index - half) : min(len(values), index + half + 1)]
        mode, count = Counter(neighbourhood).most_common(1)[0]
        result.append(mode if count >= 2 else label)
    return pd.Series(result, index=labels.index)


def predict_windows(
    fused_frame: pd.DataFrame,
    model_bundle: dict,
    window_s: float = 3.0,
    hop_s: float = 1.0,
    confidence_threshold: float = 0.45,
) -> pd.DataFrame:
    """Przewiduje klasę dla kolejnych okien i zwraca 1-sekundową oś wyników."""
    windows = _feature_rows(fused_frame, window_s=window_s, hop_s=hop_s)
    if windows.empty:
        raise ValueError("Nagranie jest zbyt krótkie do wykonania predykcji (minimum 3 sekundy).")

    # Zachowujemy tę samą kolejność cech, na której model był uczony.
    feature_columns = model_bundle["feature_columns"]
    missing = set(feature_columns) - set(windows.columns)
    if missing:
        raise ValueError("Model wymaga nieobecnych cech: " + ", ".join(sorted(missing)))

    model = model_bundle["model"]
    features = windows[feature_columns]
    # Najwyższy wynik wybiera klasę. Słaby wynik oznaczamy jako uncertain.
    probabilities = model.predict_proba(features)
    prediction_indices = probabilities.argmax(axis=1)
    classes = np.asarray(model.classes_)
    windows["label"] = classes[prediction_indices]
    windows["confidence"] = probabilities.max(axis=1)
    windows.loc[windows["confidence"] < confidence_threshold, "label"] = "uncertain"
    # Głosowanie sąsiednich okien ogranicza pojedyncze przeskoki etykiet.
    # Kolumna confidence nadal przechowuje wynik sprzed tego wygładzania.
    windows["label"] = _rolling_mode(windows["label"])
    windows["display_label"] = windows["label"].map(display_label)
    windows["is_repetitive"] = windows["label"].isin(REPETITIVE_LABELS)

    # Każde okno reprezentuje następny krok (domyślnie 1 s), a nie całe
    # nakładające się okno 3-sekundowe. Dzięki temu czas nie jest liczony trzykrotnie.
    windows["segment_start_s"] = windows["window_start_s"]
    windows["segment_end_s"] = windows["segment_start_s"].shift(-1).fillna(windows["window_end_s"])
    return windows


def prediction_episodes(windows: pd.DataFrame) -> pd.DataFrame:
    """Łączy kolejne segmenty o tej samej klasie w czytelne epizody."""
    if windows.empty:
        return pd.DataFrame()
    # Nowy epizod zaczyna się przy zmianie klasy. Nie usuwamy krótkich epizodów.
    changes = windows["label"].ne(windows["label"].shift()).cumsum()
    rows: list[dict[str, object]] = []
    for _, group in windows.groupby(changes, sort=False):
        label = str(group["label"].iloc[0])
        start_s = float(group["segment_start_s"].iloc[0])
        end_s = float(group["segment_end_s"].iloc[-1])
        rows.append(
            {
                "label": label,
                "display_label": display_label(label),
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": max(0.0, end_s - start_s),
                "confidence": float(group["confidence"].mean()),
                "is_repetitive": label in REPETITIVE_LABELS,
            }
        )
    return pd.DataFrame(rows)


def activity_statistics(episodes: pd.DataFrame) -> pd.DataFrame:
    """Tworzy tabelę czasu i liczby epizodów dla każdej aktywności."""
    if episodes.empty:
        return pd.DataFrame(columns=["label", "display_label", "duration_s", "episode_count", "share_percent"])
    total = float(episodes["duration_s"].sum())
    # Sumujemy czasy epizodów, a nie długości nakładających się okien.
    stats = (
        episodes.groupby(["label", "display_label", "is_repetitive"], as_index=False)
        .agg(duration_s=("duration_s", "sum"), episode_count=("label", "size"), confidence=("confidence", "mean"))
        .sort_values("duration_s", ascending=False)
    )
    stats["share_percent"] = 100 * stats["duration_s"] / total if total else 0.0
    return stats
