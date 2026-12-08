# Jak działa Stimalyzer — instrukcja od zera

## 1. Do czego służy aplikacja

Stimalyzer analizuje ruch z dwóch czujników x-IMU3:

- pierwszego założonego na nadgarstek,
- drugiego umieszczonego w okolicy lędźwiowej.

Aplikacja próbuje rozpoznać, co osoba robiła w kolejnych fragmentach nagrania,
np. chodziła, klaskała, kołysała się albo machała rękami. Wynik pochodzi z
eksperymentalnego modelu uczenia maszynowego. Nie jest diagnozą autyzmu ani
samodzielną opinią kliniczną.

## 2. Jak uruchomić aplikację

W PowerShell, w głównym katalogu projektu:

```powershell
.\.ml-venv\Scripts\Activate.ps1
streamlit run app.py
```

Następnie należy otworzyć adres pokazany w terminalu, zwykle:

```text
http://localhost:8501
```

`app.py` jest tylko punktem startowym. Dodaje katalog `src` do ścieżki
Pythona, importuje właściwy interfejs i wywołuje `web_app.main()`.

## 3. Co użytkownik podaje

Formularz wymaga dwóch nagrań tej samej sesji:

1. pliku z nadgarstka,
2. pliku z lędźwi.

Obsługiwane formaty:

- `.csv` — gotowy plik `Inertial.csv`,
- `.zip` — archiwum zawierające `Inertial.csv`,
- `.ximu3` — surowy plik urządzenia, konwertowany biblioteką `ximu3`.

Użytkownik podaje również datę, godzinę rozpoczęcia wspólnego pomiaru i
opcjonalny identyfikator osoby. Data i godzina służą do zamiany czasu typu
„125 sekund od początku” na normalną godzinę widoczną w raporcie.

## 4. Co musi zawierać Inertial.csv

Każdy plik musi mieć kolumny:

```text
Timestamp (us)
Accelerometer X (g)
Accelerometer Y (g)
Accelerometer Z (g)
Gyroscope X (deg/s)
Gyroscope Y (deg/s)
Gyroscope Z (deg/s)
```

`imu_pipeline.read_ximu_csv()`:

1. sprawdza obecność kolumn,
2. zamienia wartości na liczby,
3. usuwa błędne i puste wiersze,
4. sortuje próbki po czasie,
5. usuwa powtórzone znaczniki czasu,
6. przelicza mikrosekundy na sekundy od początku nagrania.

Do analizy potrzeba co najmniej 10 poprawnych próbek. Do predykcji modelu
potrzebne jest co najmniej 3 sekundy wspólnego nagrania.

## 5. Synchronizacja dwóch czujników

Czujniki mogły rozpocząć zapis w innych chwilach. Nie można więc po prostu
połączyć pierwszego wiersza z pierwszym wierszem.

Domyślnie aplikacja:

1. oblicza ogólną siłę ruchu dla obu urządzeń,
2. upraszcza sygnały do częstotliwości 10 Hz,
3. przesuwa je względem siebie,
4. wybiera przesunięcie dające największą korelację.

Automatyka szuka przesunięcia maksymalnie o 12 sekund w każdą stronę. Jeżeli
wynik jest błędny, użytkownik może podać przesunięcie ręcznie:

```text
offset lędźwi = czas ruchu na nadgarstku - czas tego samego ruchu na lędźwiach
```

Po synchronizacji zachowywany jest tylko zakres czasu dostępny jednocześnie w
obu czujnikach. Wspólny początek otrzymuje czas `0 s`.

## 6. Jak surowy ruch zamienia się w liczby dla modelu

Dla każdego czujnika aplikacja liczy:

- moduł przyspieszenia z osi X, Y i Z,
- moduł prędkości obrotowej z żyroskopu X, Y i Z,
- zmienność przyspieszenia w ruchomym oknie jednej sekundy,
- średnią prędkość obrotową w tym samym oknie.

Po połączeniu czujników powstaje pięć głównych sygnałów:

```text
wrist_acc_variability_g
wrist_gyro_mean_dps
lumbar_acc_variability_g
lumbar_gyro_mean_dps
motion_score
```

`motion_score` jest wspólnym wskaźnikiem dynamiki obu części ciała. Wartości są
skalowane odpornie na pojedyncze skrajne próbki.

## 7. Jak model wykonuje predykcję

Model jest ładowany z pliku:

```text
models/best_classical_stimming.joblib
```

Aktualny model to Extra Trees. Pakiet modelu zawiera sam model,
nazwy wymaganych cech, klasy oraz nazwę modelu.

Nagranie jest dzielone na okna:

- długość okna: 3 sekundy,
- przesunięcie kolejnego okna: 1 sekunda.

Dla każdego z pięciu sygnałów aplikacja liczy średnią, odchylenie standardowe,
minimum, maksimum i energię. Daje to 25 cech przekazywanych do modelu.

Model zwraca prawdopodobieństwo każdej klasy. Najbardziej prawdopodobna klasa
wygrywa. Jeżeli jej prawdopodobieństwo jest mniejsze niż `0.45`, wynik zostaje
oznaczony jako `uncertain`, czyli niepewny.

Następnie filtr większościowy z trzech sąsiednich wyników usuwa pojedyncze,
krótkie przeskoki klasyfikacji. Kolejne segmenty z tą samą etykietą są łączone
w dłuższe epizody.

Za ruchy powtarzalne aplikacja uznaje obecnie:

- `hand_flapping` i `x_flapping` — machanie rękami,
- `rocking` — kołysanie,
- `spinning` — kręcenie się,
- `clapping` — klaskanie.

Chodzenie, chód na palcach, spokojna aktywność, tło i wynik niepewny nie są
wliczane do sumy ruchów powtarzalnych.

## 8. Co pokazuje raport na ekranie

Po analizie aplikacja pokazuje:

- czas wspólnego zapisu,
- łączny czas ruchów powtarzalnych,
- procent nagrania zajęty przez takie ruchy,
- liczbę ich epizodów,
- czas każdej rozpoznanej aktywności,
- wykres kołowy udziału ruchów powtarzalnych,
- oś dnia z godzinami rozpoczęcia i zakończenia,
- tabelę epizodów wraz ze średnią pewnością modelu.

„Pewność modelu” jest średnią najwyższych prawdopodobieństw kolejnych okien w
danym epizodzie. Nie oznacza pewności klinicznej ani poprawności diagnozy.

## 9. Eksport danych

Użytkownik może pobrać:

- CSV ze wszystkimi epizodami i ich czasami,
- jednokartkowy PDF z podsumowaniem oraz notatką obserwatora,
- oba użyte pliki `Inertial.csv`, również gdy pochodziły z ZIP lub `.ximu3`.

Notatka obserwatora trafia do PDF, ale nie wpływa na wynik modelu.

## 10. Panel administratora

Panel administratora służy do przygotowywania danych treningowych. Pozwala:

1. ręcznie ustawić wspólny początek obu nagrań,
2. oglądać osie X/Y/Z akcelerometru i żyroskopu,
3. wybrać przedział czasu,
4. przypisać mu etykietę,
5. poprawić lub usunąć etykiety w tabeli,
6. pobrać `annotations.csv`.

Etykiety żyją w pamięci sesji Streamlit. Trzeba je pobrać przed zamknięciem lub
odświeżeniem sesji, ponieważ aplikacja nie zapisuje ich automatycznie do bazy.

## 11. Przygotowanie danych treningowych

`data/manifest.csv` opisuje, które dwa pliki tworzą jedną sesję. Najważniejsze
kolumny to identyfikator osoby, identyfikator sesji, ścieżki obu plików,
przesunięcie lędźwi i informacja, czy cała sesja została opisana.

`data/annotations.csv` zawiera początek, koniec i nazwę aktywności dla każdego
opisanego przedziału.

Polecenie:

```powershell
python scripts/build_training_dataset.py `
  --manifest data/manifest.csv `
  --annotations data/annotations.csv `
  --output data/training_windows.csv
```

buduje tabelę cech. Okno otrzymuje etykietę, jeżeli dana aktywność pokrywa co
najmniej połowę okna. Nieopisane okna w całkowicie opisanej sesji stają się
`background`; w niepełnej sesji stają się `unknown` i są pomijane.

Notebook `notebooks/training_modelu_krok_po_kroku.ipynb` służy do trenowania i
porównywania modeli oraz zapisania gotowego modelu do `models/`.

## 12. Co robi każdy katalog i plik

| Ścieżka | Rola |
|---|---|
| `app.py` | Uruchamia interfejs Streamlit. |
| `assets/` | Logo i CSS odpowiedzialny za wygląd. |
| `src/stimalyzer/web_app.py` | Formularze, dashboard, panel administratora i eksport. |
| `src/stimalyzer/ximu_import.py` | Otwiera CSV/ZIP i konwertuje `.ximu3`. |
| `src/stimalyzer/imu_pipeline.py` | Waliduje, synchronizuje i przetwarza sygnały. |
| `src/stimalyzer/model_inference.py` | Buduje cechy, uruchamia model i łączy epizody. |
| `src/stimalyzer/pdf_report.py` | Generuje raport PDF. |
| `src/stimalyzer/build_training_dataset.py` | Buduje dane do uczenia modelu. |
| `scripts/build_training_dataset.py` | Terminalowy punkt startowy generatora danych. |
| `data/` | Manifest, etykiety, szablony i lokalne dane. |
| `models/` | Wytrenowane modele `.joblib`. |
| `notebooks/` | Eksperymenty i trening modeli. |
| `reports/` | Wyniki eksperymentów. |
| `docs/` | Dokumentacja i obrazy. |

## 13. Najważniejsze ograniczenia

- Wynik zależy od jakości, położenia i synchronizacji czujników.
- Automatyczna synchronizacja może pomylić podobne ruchy.
- Model zna wyłącznie klasy obecne w danych treningowych.
- Próg `0.45` nie został tu przedstawiony jako próg kliniczny.
- Brak wykrycia nie dowodzi, że ruch nie wystąpił.
- Wykrycie nie dowodzi, że ruch jest objawem klinicznym.
- Panel administratora nie ma logowania ani trwałej bazy danych.
- Generator PDF korzysta na Windows z czcionek Arial znajdujących się w
  `C:/Windows/Fonts`.

## 14. Gdy strona się nie otwiera

1. Zatrzymaj stary proces w terminalu skrótem `Ctrl+C`.
2. Uruchom ponownie `streamlit run app.py`.
3. Otwórz dokładnie adres `Local URL` podany przez Streamlit.
4. Jeśli port jest zajęty, użyj innego:

```powershell
streamlit run app.py --server.port 8502
```

5. Jeśli brakuje biblioteki, wykonaj:

```powershell
python -m pip install -r requirements.txt
```

6. Jeśli aplikacja nie znajduje modelu, sprawdź obecność jednego z plików w
   katalogu `models/`.
