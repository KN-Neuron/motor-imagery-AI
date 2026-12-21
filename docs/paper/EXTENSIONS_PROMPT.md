# Prompt: implementacja rozszerzeń papera (TODO 5.1-5.11)

Skopiuj wszystko poniżej linii do nowej sesji Claude Code w katalogu repozytorium.

---

Jesteś inżynierem badawczym w projekcie `motor-imagery-AI` (gałąź `paper-prep`). Twoje zadanie: zaimplementować
w kodzie rozszerzenia papera z sekcji 5 pliku `docs/paper/TODO.md` (punkty 5.1-5.11), tak żeby po wynajęciu GPU
na PWr wystarczyło je uruchomić. Odpowiadasz po polsku. W tekście nie używaj myślników em/en jako łączników.

## Kontekst (przeczytaj najpierw)

- `README.md` (sekcja Reproduce), `docs/paper/TODO.md`, `docs/paper/HYPOTHESES.md`, `docs/paper/METHODS.md`,
  `docs/paper/AUDIT.md`, `docs/datasets.md`, `git log --oneline -40`.
- Teza papera: dekodery motor imagery (lewa vs prawa ręka) w ewaluacji cross-subject w dużej mierze korzystają z
  sygnału oka. Stary wynik 84% na PhysioNet spada do ok. 66,6% po usunięciu oka. Kontrole: klasyfikator na samym
  EOG, ablacje EOG w dwóch pasmach, ablacja okna 0-4 vs 0,5-4 s, kontrola ręce/stopy, 4 hipotezy konfirmacyjne.
- Infrastruktura, której używasz zamiast pisać od nowa:
  - jeden loader `src/datasets` (`load_dataset`, adaptery, `DatasetConfig`, configi YAML w `configs/unified/`);
  - runner `scripts/run_unified.py` (tryby within/LOSO, cross, pooled, session; `--resume` z checkpointami per
    fold, krzywe uczenia w `OUT/history/`, metadane w `run_meta.json`);
  - rejestr modeli `src/eval/pipelines.py` (`make_registry`; interfejs `fit(X_tr, y_tr, X_val, y_val)`,
    `predict_proba`, `uses_val`);
  - statystyka `src/eval/stats.py` i `scripts/compare_unified.py` (parowanie po `subject_uid`, Holm, rank-biserial,
    CI); hipotezy konfirmacyjne `scripts/confirmatory_tests.py`;
  - macierz eksperymentów `scripts/run_paper_night.sh` (fazy, `DRY_RUN`, `SMOKE`, `PROFILE=lean`, `JOBS` przez
    `scripts/run_queue.py`), kontrola danych `scripts/fetch_data.py`, raport `scripts/report/`.

## Twarde zasady

- **Nie uruchamiaj treningów na prawdziwych danych ani pełnej macierzy.** Wolno: `pytest`, `ruff`,
  `DRY_RUN=1 bash scripts/run_paper_night.sh`, krótkie testy na danych syntetycznych (`tests/synthetic_datasets.py`).
- **Nie pobieraj danych.** Nie uruchamiaj niczego, co może wywołać pobieranie (MOABB `data_path`, `mne.datasets`,
  kagglehub), chyba że użytkownik poda `MNE_DATA`/`DATA_DIR` z istniejącymi kopiami. Nowe zbiory (5.1) obsłuż
  w `scripts/fetch_data.py` (pobieranie na żądanie użytkownika, kontrola `--check`), ale sam ich nie pobieraj.
- **Nie zmieniaj hipotez konfirmacyjnych** (`docs/paper/HYPOTHESES.md`, `scripts/confirmatory_tests.py`) ani
  nie dodawaj testów do ich rodziny Holma. Wszystko nowe jest opisowe (średnie z CI, wielkości efektu), chyba że
  użytkownik zdecyduje inaczej. Zapytaj, zanim cokolwiek z tego zmienisz.
- **Domyślne zachowanie bez zmian**: stare configi i wyniki muszą dawać to samo. Nowe rzeczy włączaj nowym
  kluczem configu, nową flagą albo nową fazą skryptu nocnego.
- Najpierw gotowe biblioteki (MNE, braindecode, MOABB, pyRiemann, scikit-learn, scipy). Zanim użyjesz API, sprawdź
  je w zainstalowanej wersji (`.venv`, `help()`, źródła). Nową zależność dodaj tylko po sprawdzeniu, że pakiet
  istnieje i jest utrzymywany, i dopisz ją do `requirements-paper.txt` z dokładną wersją.
- Twierdzenia naukowe i wybory metod tylko ze źródeł pierwotnych; DOI sprawdzaj w Crossref, nie zgaduj. Bez
  sprawdzonego źródła napisz „do weryfikacji”.
- Każda zmiana ma testy na danych syntetycznych, w tym test, który złapałby wyciek (np. dane testowe nie trafiają
  do `fit`). Stan bazowy: wszystkie testy zielone, `ruff check src scripts tests` bez nowych błędów (porównaj
  liczbę przed i po).
- Commituj małymi krokami na `paper-prep`, bez linii `Co-Authored-By` i bez dopisków o autorstwie AI. Nie pushuj,
  nie twórz innych gałęzi, nie commituj `results/`, cache ani danych (BNCI: CC BY-ND 4.0).

## Zadania (kolejność = priorytet)

Dla każdego punktu: krótki plan, implementacja, testy, wpięcie w `scripts/run_paper_night.sh` (nowa faza albo
rozszerzenie istniejącej, z testem w `tests/test_run_paper_night.py`), wpis w `docs/paper/METHODS.md` i odhaczenie
w `docs/paper/TODO.md`. Jeśli punkt wymaga decyzji metodologicznej, której nie da się rozstrzygnąć ze źródeł,
zapytaj użytkownika zamiast zgadywać.

1. **5.2 Dekodowanie rozdzielone w czasie i w pasmach.** Trafność w przesuwanym oknie (np. 0,5 s, krok 0,1 s)
   od -0,5 do 4 s po wskazówce, na każdym zbiorze i wariancie EOG, metodą klasyczną (CSP+LDA, TS+LR) i opcjonalnie
   EEGNet; trafność w pasmach (delta, theta, mu, beta, gamma) z regresją i bez. Wykres krzywych z CI po osobach.
   Uwaga na wyciek przy oknach: normalizacja i filtr bez etykiet, foldy po osobach jak w `run_unified`.
2. **5.3 Interpretowalność.** Wzorce przestrzenne klasyfikatorów liniowych jako wzorce, nie wagi (Haufe i in. 2014,
   NeuroImage; DOI zweryfikuj), topografie dla 64 kanałów PhysioNet i 22 kanałów 2a; mapy istotności EEGNet
   (np. gradient lub integrated gradients, biblioteka do sprawdzenia). Porównanie konfiguracji „84%” (64 kanały,
   0,5-45 Hz, 0-4 s) z konfiguracją po regresji oka.
3. **5.4 Inne metody usuwania oka.** ICA z automatycznym oznaczaniem składowych ocznych (MNE `ICA`, np. ICLabel
   przez `mne-icalabel` po sprawdzeniu pakietu albo `find_bads_eog` przy kanałach EOG) i ASR (sprawdź dostępne
   implementacje); jako nowe wartości `eog` w `src/datasets/eog.py`, dopasowanie per (osoba, sesja), bez etykiet.
   Ablacja: regresja vs ICA vs ASR vs brak.
4. **5.1 Więcej zbiorów** przez MOABB: Cho2017, Lee2019 (OpenBMI), Stieger2021 (lewa/prawa ręka). Najpierw ustal
   z dokumentacji MOABB i publikacji zbiorów: kanały EOG, położenie bodźca na ekranie, sesje, licencję; zapisz to
   w `docs/datasets.md`. Adapter na wzór `src/datasets/bnci.py`, testy na syntetycznych rekordach, configi, faza
   w skrypcie nocnym, wpis w `fetch_data.py`. Bez pobierania.
5. **5.10 Statystyka dla „brak różnicy”.** Testy równoważności TOST na parach osób z granicą podaną w configu
   (np. ±2 pp; granicę ustala użytkownik, zapytaj), w `src/eval/stats.py` i jako opcja `compare_unified.py`;
   opcjonalnie model mieszany z osobą jako efektem losowym (statsmodels po sprawdzeniu).
6. **5.5 Test „ile zostaje po odjęciu oka”.** ZROBIONE (`scripts/eog_residual_test.py`, faza `residual`),
   pomiń. Opis pierwotny: czy EEG przewiduje klasę ponad predykcję z EOG: np. regresja
   logistyczna na wyjściu modelu EEG z predykcją EOG-only jako zmienną kontrolną, albo test warunkowej
   niezależności; per osoba, w protokole sesyjnym 2a/2b, gdzie jest prawdziwe EOG. Uzasadnij metodę źródłem.
7. **5.11 Wrażliwość na podział.** `--split-seed` w `run_unified` (dziś foldy mają stałe ziarno), faza powtarzająca
   N-LNSO dla kilku ziaren podziału; raport rozrzutu średniej.
8. **5.8 Krzywe uczenia i kalibracji.** Trafność w funkcji liczby osób treningowych (podzbiory w PhysioNet) i w
   funkcji liczby prób kalibracyjnych nowej osoby (dostrajanie sieci, EA z k prób; wykorzystaj `norm_fit:
   first_n` i `norm_calib_trials`).
9. **5.6 Nowoczesne i pretrenowane modele.** ATCNet, EEG-Conformer, EEG-TCNet z braindecode (sprawdź nazwy klas
   i argumenty w zainstalowanej wersji) jako nowe wpisy rejestru; modele pretrenowane (LaBraM, EEGPT): sprawdź
   dostępność wag, licencję i wymagania (kanały, częstotliwość), zaimplementuj tylko, jeśli da się to zrobić
   uczciwie, inaczej opisz ograniczenia.
10. **5.7 Scenariusz bliski online.** Filtr przyczynowy (`causal: true`), normalizacja z pierwszych prób, decyzja
    w przesuwanym oknie na ciągłym sygnale; trafność i ITR w funkcji czasu decyzji; wykrywanie MI vs spoczynek
    (PhysioNet T0) jako osobne zadanie binarne.
11. **5.9 Wykonanie ruchu** (PhysioNet runy 3, 7, 11) w nowym pipeline: config z `physionet_runs`, porównanie
    wykonania i wyobrażenia przy tych samych kontrolach.

## Na koniec

Pokaż: listę commitów, wynik pełnych testów i ruff (przed i po), `DRY_RUN=1 bash scripts/run_paper_night.sh` z
nowymi fazami, listę nowych zależności z wersjami, listę rzeczy niesprawdzonych lub wymagających decyzji
użytkownika oraz komendy do uruchomienia na GPU. Zaktualizuj `docs/paper/TODO.md`.
