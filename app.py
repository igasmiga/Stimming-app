"""Punkt startowy aplikacji Streamlit."""
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
# Kod aplikacji jest w src, więc dodajemy ten katalog do ścieżki importów.
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from stimalyzer import web_app  # noqa: E402


# Ten plik tylko uruchamia interfejs. Obliczenia są w modułach stimalyzer.
web_app.main()
