"""Uruchamia generator zbioru treningowego z katalogu ``src``."""
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# To krótki plik startowy. Właściwe przygotowanie cech jest w src/stimalyzer.
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from stimalyzer.build_training_dataset import main  # noqa: E402


if __name__ == "__main__":
    main()
