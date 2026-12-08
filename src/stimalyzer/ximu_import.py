"""Wczytywanie eksportów x-IMU3: CSV, ZIP oraz binarnych plików .ximu3."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import pandas as pd

from .imu_pipeline import read_ximu_csv


def _inertial_from_zip(contents: bytes) -> bytes:
    try:
        with ZipFile(BytesIO(contents)) as archive:
            candidates = [name for name in archive.namelist() if Path(name).name.lower() == "inertial.csv"]
            if not candidates:
                raise ValueError("W archiwum ZIP nie znaleziono pliku Inertial.csv.")
            # Jeżeli eksport zawiera kilka sesji, użytkownik powinien przesłać
            # osobny folder/ZIP dla każdego czujnika.
            # Obecna wersja wybiera pierwszy znaleziony Inertial.csv.
            return archive.read(candidates[0])
    except BadZipFile as error:
        raise ValueError("Plik ZIP jest uszkodzony albo nie jest archiwum x-IMU3.") from error


def _inertial_from_ximu3(contents: bytes, original_name: str) -> bytes:
    """Konwertuje binarne nagranie za pomocą oficjalnego API x-io."""
    try:
        import ximu3
    except ImportError as error:
        raise ValueError(
            "Brakuje biblioteki ximu3 do konwersji plików .ximu3. "
            "Zainstaluj zależności z requirements.txt."
        ) from error

    # Konwerter potrzebuje plików na dysku. Katalog tymczasowy znika po odczycie.
    with TemporaryDirectory(prefix="stimalyzer_") as directory:
        root = Path(directory)
        source = root / Path(original_name).name
        source.write_bytes(contents)
        destination = root / "converted"
        destination.mkdir()
        progress = ximu3.FileConverter.convert(str(destination), "session", [str(source)])
        if progress.status != ximu3.FILE_CONVERTER_STATUS_COMPLETE:
            raise ValueError("Oficjalny konwerter x-IMU3 nie mógł przekonwertować tego pliku .ximu3.")
        candidates = list(destination.rglob("Inertial.csv")) + list(destination.rglob("inertial.csv"))
        if not candidates:
            available = ", ".join(path.name for path in destination.rglob("*.csv")) or "brak plików CSV"
            raise ValueError(f"Po konwersji nie znaleziono Inertial.csv (znaleziono: {available}).")
        return candidates[0].read_bytes()


def read_ximu_upload(contents: bytes, original_name: str) -> tuple[pd.DataFrame, bytes, str]:
    """Czyta przesłany plik i zwraca dane, użyty CSV oraz opis źródła."""
    suffix = Path(original_name).suffix.lower()
    if suffix == ".csv":
        csv_bytes, source = contents, "Inertial.csv"
    elif suffix == ".zip":
        csv_bytes, source = _inertial_from_zip(contents), "Inertial.csv wyjęty z ZIP"
    elif suffix == ".ximu3":
        csv_bytes, source = _inertial_from_ximu3(contents, original_name), "Inertial.csv przekonwertowany z .ximu3"
    else:
        raise ValueError("Obsługiwane są pliki .ximu3, .zip oraz Inertial.csv.")
    # Każdy format przechodzi przez tę samą kontrolę kolumn i znaczników czasu.
    return read_ximu_csv(csv_bytes), csv_bytes, source
