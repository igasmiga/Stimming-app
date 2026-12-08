"""Tworzy sztucznie wydłużone warianty nagrania x-IMU3 do testów wydajności."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from stimalyzer.ximu_import import read_ximu_upload  # noqa: E402


TIMESTAMP = "Timestamp (us)"


def load_inertial(source: Path) -> pd.DataFrame:
    """Konwertuje .ximu3 i zwraca pełną tabelę Inertial.csv."""
    _, csv_bytes, _ = read_ximu_upload(source.read_bytes(), source.name)
    frame = pd.read_csv(BytesIO(csv_bytes))
    if TIMESTAMP not in frame.columns:
        raise ValueError(f"Brak kolumny {TIMESTAMP!r} w {source}")
    frame[TIMESTAMP] = pd.to_numeric(frame[TIMESTAMP], errors="coerce")
    frame = frame.dropna(subset=[TIMESTAMP]).sort_values(TIMESTAMP)
    frame = frame.drop_duplicates(TIMESTAMP).reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError(f"Za mało poprawnych próbek w {source}")
    frame[TIMESTAMP] = frame[TIMESTAMP].astype(np.int64)
    return frame


def extend_to_duration(frame: pd.DataFrame, duration_minutes: int) -> pd.DataFrame:
    """Zapętla próbki i ustawia dokładny czas końcowy bez duplikatów czasu."""
    target_us = int(duration_minutes * 60 * 1_000_000)
    first_timestamp = int(frame[TIMESTAMP].iloc[0])
    relative = frame[TIMESTAMP].to_numpy(dtype=np.int64) - first_timestamp
    cadence_us = int(round(float(np.median(np.diff(relative)))))
    if cadence_us <= 0:
        raise ValueError("Nieprawidłowy odstęp między próbkami.")

    # Kolejny obieg zaczyna się o jeden odstęp próbkowania za poprzednim.
    cycle_span_us = int(relative[-1] + cadence_us)
    parts: list[pd.DataFrame] = []
    cycle_offset = 0
    while cycle_offset <= target_us:
        keep = relative + cycle_offset < target_us
        if not keep.any():
            break
        part = frame.loc[keep].copy()
        part[TIMESTAMP] = first_timestamp + relative[keep] + cycle_offset
        parts.append(part)
        cycle_offset += cycle_span_us

    result = pd.concat(parts, ignore_index=True)

    # Ostatnia próbka wyznacza dokładnie żądaną długość nagrania. Powtarzamy
    # tylko wartości pomiarowe; znacznik czasu pozostaje unikalny i rosnący.
    final_row = result.iloc[[-1]].copy()
    final_row[TIMESTAMP] = first_timestamp + target_us
    result = pd.concat([result, final_row], ignore_index=True)
    return result


def validate(frame: pd.DataFrame, duration_minutes: int) -> None:
    timestamps = frame[TIMESTAMP].to_numpy(dtype=np.int64)
    expected_us = duration_minutes * 60 * 1_000_000
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError("Znaczniki czasu nie są ściśle rosnące.")
    if int(timestamps[-1] - timestamps[0]) != expected_us:
        raise ValueError("Wynik nie ma dokładnie żądanej długości.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--durations", type=int, nargs="+", default=[12, 30, 60])
    args = parser.parse_args()

    source = load_inertial(args.source)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    # Każdy wariant powstaje z tego samego źródła, nie z poprzedniego wariantu.
    for minutes in args.durations:
        result = extend_to_duration(source, minutes)
        validate(result, minutes)
        destination = args.output_directory / f"{minutes}min.csv"
        result.to_csv(destination, index=False, lineterminator="\n")
        print(f"{destination}\t{len(result)} wierszy")


if __name__ == "__main__":
    main()
