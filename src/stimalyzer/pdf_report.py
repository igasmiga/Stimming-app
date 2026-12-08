"""Minimalny, czarno-biały raport PDF z analizy ruchu."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from textwrap import wrap

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

PAGE_W, PAGE_H = A4
MARGIN = 42
REGULAR = "StimalyzerArial"
BOLD = "StimalyzerArialBold"


def _register_fonts() -> None:
    """Rejestruje czcionki Arial dostępne w systemie Windows."""
    # Ta wersja korzysta z Arial z Windows. Na innym systemie trzeba wskazać fonty.
    regular, bold = Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")
    if regular.exists() and bold.exists() and REGULAR not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(REGULAR, str(regular)))
        pdfmetrics.registerFont(TTFont(BOLD, str(bold)))


def _seconds(value: float) -> str:
    seconds = max(0, round(float(value)))
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def _section(canvas: Canvas, title: str, y: float) -> float:
    canvas.setFillColor(colors.black); canvas.setFont(BOLD, 11)
    canvas.drawString(MARGIN, y, title)
    canvas.setStrokeColor(colors.black); canvas.line(MARGIN, y - 5, PAGE_W - MARGIN, y - 5)
    return y - 19


def _row(canvas: Canvas, y: float, left: str, right: str) -> float:
    canvas.setFillColor(colors.black); canvas.setFont(REGULAR, 8.5)
    canvas.drawString(MARGIN + 4, y, left)
    canvas.drawRightString(PAGE_W - MARGIN - 4, y, right)
    canvas.setStrokeColor(colors.black); canvas.line(MARGIN, y - 5, PAGE_W - MARGIN, y - 5)
    return y - 18


def _note(canvas: Canvas, note: str, y: float) -> None:
    canvas.setFillColor(colors.black); canvas.setFont(REGULAR, 8.5)
    chars = 105
    lines: list[str] = []
    for paragraph in note.splitlines() or [""]:
        lines.extend(wrap(paragraph, width=chars, break_long_words=False) or [""])
    # Raport ma jedną stronę, dlatego na notatkę zostawiamy cztery linie.
    for line in lines[:4]:
        canvas.drawString(MARGIN + 4, y, line)
        y -= 12
    if len(lines) > 4:
        canvas.drawString(MARGIN + 4, y, "[notatka skrócona w raporcie]")


def build_pdf_report(result: dict, observer_note: str) -> bytes:
    """Tworzy prosty, jednokartkowy PDF bez kolorów, grafik i wykresów."""
    _register_fonts()
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=A4, pageCompression=1)
    canvas.setTitle("Raport Stimalyzer")
    episodes: pd.DataFrame = result["episodes"].copy()
    stats: pd.DataFrame = result["stats"].copy()
    # Podsumowanie liczymy z tych samych epizodów, które pokazuje aplikacja.
    total = float(episodes["duration_s"].sum())
    repetitive = episodes[episodes["is_repetitive"]]
    repetitive_time = float(repetitive["duration_s"].sum())
    share = 100 * repetitive_time / total if total else 0
    frequency = len(repetitive) / (total / 3600) if total else 0

    y = PAGE_H - MARGIN
    canvas.setFillColor(colors.black); canvas.setFont(BOLD, 18); canvas.drawString(MARGIN, y, "Raport analizy ruchu")
    y -= 18; canvas.setFont(REGULAR, 8.5); canvas.drawString(MARGIN, y, "Stimalyzer - raport pomocniczy")
    y -= 27

    y = _section(canvas, "Dane badania", y)
    y = _row(canvas, y, "Identyfikator osoby", str(result["participant_id"]))
    y = _row(canvas, y, "Data i godzina rozpoczęcia", result["start"].strftime("%Y-%m-%d, %H:%M"))
    y = _row(canvas, y, "Identyfikator sesji", str(result["session_id"]))
    y = _row(canvas, y, "Synchronizacja", f"{result['sync_method']}; offset lędźwi {result['offset']:+.2f} s")
    y -= 10

    y = _section(canvas, "Podsumowanie", y)
    y = _row(canvas, y, "Czas wspólnego zapisu", _seconds(total))
    y = _row(canvas, y, "Czas ruchów powtarzalnych wskazanych przez model", _seconds(repetitive_time))
    y = _row(canvas, y, "Udział ruchów powtarzalnych w zapisie", f"{share:.1f}%")
    y = _row(canvas, y, "Częstość", f"{len(repetitive)} epizodów; {frequency:.1f} epizodów/godz.")
    y -= 10

    y = _section(canvas, "Rozpoznane rodzaje ruchów powtarzalnych", y)
    stats = stats[stats["is_repetitive"]].sort_values("duration_s", ascending=False).head(5)
    canvas.setFont(BOLD, 8)
    canvas.drawString(MARGIN + 4, y, "Aktywność")
    canvas.drawRightString(PAGE_W - MARGIN - 160, y, "Liczba epizodów")
    canvas.drawRightString(PAGE_W - MARGIN - 4, y, "Łączny czas")
    y -= 6; canvas.setStrokeColor(colors.black); canvas.line(MARGIN, y, PAGE_W - MARGIN, y); y -= 12
    if stats.empty:
        y = _row(canvas, y, "Wynik", "Nie wskazano ruchów powtarzalnych.")
    else:
        for row in stats.itertuples():
            canvas.setFillColor(colors.black); canvas.setFont(REGULAR, 8.5)
            canvas.drawString(MARGIN + 4, y, str(row.display_label))
            canvas.drawRightString(PAGE_W - MARGIN - 160, y, str(row.episode_count))
            canvas.drawRightString(PAGE_W - MARGIN - 4, y, _seconds(row.duration_s))
            y -= 6; canvas.setStrokeColor(colors.black); canvas.line(MARGIN, y, PAGE_W - MARGIN, y); y -= 12
    y -= 8

    y = _section(canvas, "Notatka obserwatora", y)
    _note(canvas, observer_note.strip() or "Nie dodano notatki obserwatora.", y)

    canvas.setStrokeColor(colors.black); canvas.line(MARGIN, 52, PAGE_W - MARGIN, 52)
    canvas.setFillColor(colors.black); canvas.setFont(REGULAR, 7.2)
    canvas.drawString(MARGIN, 39, "Wynik jest wskazaniem eksperymentalnego modelu klasyfikacji ruchu.")
    canvas.drawString(MARGIN, 28, "Nie jest diagnozą ASD ani samodzielną opinią kliniczną; wymaga interpretacji specjalisty.")
    canvas.drawString(MARGIN, 16, "Stimalyzer - prototyp badawczy klasyfikacji ruchu z czujników x-IMU3")
    canvas.save()
    return buffer.getvalue()
