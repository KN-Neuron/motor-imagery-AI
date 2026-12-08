Użyj skilla orchestrate-hard-task. Przygotuj to repo tak, żeby PhysioNet EEGMMIDB oraz BCI Competition IV 2a i 2b (motor imagery, lewa vs prawa ręka) przechodziły przez JEDEN pipeline i były traktowane dokładnie tak samo, z usuwaniem EOG od razu w preprocessingu.

# Cel i definicja "tak samo"

Jedna funkcja `load_dataset(name, cfg)` dla `physionet`, `bci_iv_2a`, `bci_iv_2b` zwraca ten sam typ:

- `X`: float32, (n_trials, n_channels, n_times), wolty, identyczna lista i kolejność kanałów w ramach wybranego montażu, identyczne sfreq i n_times we wszystkich zbiorach,
- `y`: 0 = left_hand, 1 = right_hand,
- `meta`: DataFrame z kolumnami dataset, subject (oryginalny numer), subject_uid (unikalny globalnie, np. "bci_iv_2a:03"), session, run, trial, artifact_flag,
- `info`: kanały, sfreq, okno względem cue, filtr, metoda EOG, referencja, liczba odrzuconych triali i powód.

Za tą granicą żaden kod (preprocessing, normalizacja, N-LNSO, modele, statystyki) nie rozgałęzia się po nazwie zbioru. Różnice zbiorów żyją wyłącznie w adapterach, które zwracają surowe `mne.io.Raw` z kanałami typu eeg/eog i anotacjami cue.

# Fakty o danych (zweryfikuj każdy na realnych plikach, zanim na nim oprzesz kod)

| | PhysioNet EEGMMIDB | BCI IV 2a (BNCI2014_001) | BCI IV 2b (BNCI2014_004) |
|---|---|---|---|
| Osoby | 109 | 9 | 9 |
| EEG | 64, monopolarne | 22, monopolarne, ref. lewy mastoid | 3 BIPOLARNE (C3, Cz, C4) |
| EOG | BRAK | 3 monopolarne (EOG1..3) | 3 monopolarne (EOG1..3) |
| sfreq | 160 Hz (88, 92, 100: 128 Hz) | 250 Hz | 250 Hz |
| Filtr sprzętowy | nie zakładaj | 0.5-100 Hz, notch 50 Hz | 0.5-100 Hz, notch 50 Hz |
| Sesje | runy MI L/R: 4, 8, 12 | 2 (T, E), po 288 triali, 4 klasy | 5 (3 treningowe, 2 ewaluacyjne), 1-2 bez feedbacku |
| Cue | anotacje T1 = lewa, T2 = prawa (tylko w runach 4, 8, 12) | strzałka; MOABB interval [2, 6] s | MOABB interval [3, 7.5] s |

Dodatkowo:
- W MOABB (gałąź develop) loader czyta pliki `.mat` (A01T/A01E, B01T/B01E), a nie GDF. Kody zdarzeń GDF (769, 770, 1023) nie muszą więc występować.
- W 2a przed runami z trialami są nagrania do estymacji EOG (ok. 2 min oczy otwarte, 1 min zamknięte, 1 min ruchy oczu). Dla A04T blok jest krótszy (tylko ruchy oczu). W 2b brakuje go w B0102T i B0504E. SPRAWDŹ, czy MOABB w ogóle zwraca te runy (w kodzie jest komentarz o runach bez zdarzeń).
- Reguła konkursu: kanały EOG służą do usuwania artefaktów i NIE WOLNO ich używać do klasyfikacji. Metody w konkursie musiały być kauzalne.
- Opis 2b na stronie MOABB miejscami powtarza protokół 2a ("two sessions", "6 runs of 20 trials"). Wierz publikacji i plikom.
- Dane BNCI mają licencję CC BY-ND 4.0: nie commituj danych ani cache'u.

Źródła: Tangermann et al. 2012, https://doi.org/10.3389/fnins.2012.00055 ; https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html ; https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_004.html ; https://physionet.org/content/eegmmidb/1.0.0/ ; https://mne.tools/stable/generated/mne.preprocessing.EOGRegression.html ; Gratton et al. 1983, https://doi.org/10.1016/0013-4694(83)90135-9 ; Schlögl et al. 2007, Clin Neurophysiol 118:98-104.

# Decyzje projektowe (obowiązujące)

1. **Ładowanie:** BNCI przez MOABB (nie pisz parsera). PhysioNet zostaje na obecnym loaderze (`src/data/loading.py`, `src/data/subjects.py`), żeby stare wyniki były odtwarzalne.
2. **Montaże** (w configu, nigdy zerowe wypełnianie, brak kanału = błąd):
   - `common22`: 22 kanały 2a, które istnieją też w PhysioNet. Tylko physionet i 2a.
   - `bipolar3`: wszystkie trzy zbiory. Dla 2b natywne C3, Cz, C4. Dla physionet i 2a pochodne bipolarne FC3-CP3, FCz-CPz, FC4-CP4. To PRZYBLIŻENIE (w 2b rozstaw elektrod różnił się między osobami): zapisz to w `info` i w dokumentacji.
3. **EOG:** jeden interfejs `remove_eog(raw, method)` działający na ciągłym sygnale, przed epokowaniem i przed normalizacją, bez użycia etykiet, współczynniki osobno dla osoby i sesji:
   - `regression_eog`: `mne.preprocessing.EOGRegression` na prawdziwych kanałach EOG (2a, 2b). Referencję ustaw PRZED regresją. Źródło dopasowania konfigurowalne: `calibration` (blok EOG, gdy istnieje) albo `session` (cała sesja); gdy bloku brak, fallback z logiem.
   - `regression_proxy`: dla PhysioNet, który nie ma EOG: regresja na kanałach czołowych (Fp1, Fp2, AF7, AF8, F7, F8), jak obecne `regress_out` w `src/eval/data.py`. Po regresji kanały proxy są usuwane.
   - `highpass`: sama filtracja, metoda IDENTYCZNA dla wszystkich trzech zbiorów (do uczciwego porównania).
   - `none`: kontrola.
   Po `remove_eog` kanały EOG są zawsze usuwane. Test ma gwarantować, że żaden kanał typu eog nie trafia do `X`.
   W raporcie napisz wprost, że `regression_eog` i `regression_proxy` to NIE jest ta sama metoda: proxy zawiera sygnał mózgowy i nie jest równoważne EOG. Porównania między zbiorami raportuj dla `highpass` i `none`, a wariant z regresją obok.
4. **Wspólna kolejność kroków:** Raw -> referencja -> usunięcie EOG -> wybór lub pochodne kanałów -> filtr pasmowy -> resampling do 160 Hz (z filtrem antyaliasingowym, zdarzenia przeliczone) -> epoki względem CUE -> normalizacja per (subject_uid, session) bez etykiet. Okno domyślne 0.5-4.0 s po cue, identyczne dla wszystkich. Udowodnij testem, że offset cue jest liczony poprawnie dla każdego zbioru. Filtr: osobny parametr `causal` (domyślnie false, jak dotąd), z implementacją kauzalną przez MNE.
5. **Referencja:** parametr `reference` (native | car); `car` tylko dla montaży, gdzie ma sens. Dla `bipolar3` pochodne bipolarne znoszą wspólną referencję.
6. **Klasy:** tylko left_hand i right_hand. Pozostałe klasy 2a odfiltrowane jawnie.
7. **Triale oznaczone jako artefaktowe:** domyślnie zachowane z `artifact_flag`, opcja odrzucenia, taka sama dla wszystkich zbiorów. Liczby w logu.
8. **Ewaluacja:** N-LNSO grupuje po `subject_uid`. Dodaj tryby: within-dataset (jak dziś), cross-dataset (trening na jednym zbiorze, test na innym) i pooled leave-subjects-out. Żadna statystyka z testu nie wchodzi do treningu.
9. **Kompatybilność:** wszystkie istniejące configi i skrypty działają jak dotąd, a dla PhysioNet z dotychczasowym configiem `X`, `y`, `subjects` są liczbowo identyczne (test porównawczy na syntetycznych EDF z `tests/`). Jeśli nowa ścieżka celowo różni się od starej (np. regresja na ciągłym sygnale zamiast na epokach), stara zostaje pod starym kluczem w configu.

# Jak to wykonać z orkiestrą

**Krok 0, robisz sam (nie deleguj):**
1. `git status`, nowa gałąź `unify-datasets` od `main`. Katalogu `results/` nie ruszaj.
2. Przeczytaj `src/eval/`, `src/data/`, `configs/`, `docs/results.md`, `tests/`.
3. Dodaj `moabb` do `pyproject.toml` i zainstaluj w `.venv`. Sprawdź zgodność z zainstalowanym MNE i Pythonem. API sprawdzaj w zainstalowanej wersji (`help()`, źródła), nie z pamięci.
4. Pobierz JEDNĄ osobę z 2a i 2b i wypisz: sesje, runy, nazwy i typy kanałów, jednostki (mediana odchylenia w V powinna być rzędu mikrowoltów, nie jedności), sfreq, anotacje, NaN-y, liczbę triali na klasę, obecność bloków kalibracji EOG, sposób oznaczania artefaktów. Zapisz to w `docs/datasets.md`. Jeśli coś przeczy tabeli albo decyzjom powyżej, ZATRZYMAJ SIĘ i zapytaj mnie.
5. Napisz kontrakt (dataclass wyniku, sygnatury adaptera i `remove_eog`), syntetyczne fixtury imitujące trzy zbiory (w tym kanały EOG ze znaną domieszką do EEG) i czerwone testy. Zacommituj.

**Krok 1, `run_plan`:** 4-7 zadań, każde 1-3 pliki, rozłączne, z `spec_files`, np.: kontrakt i montaże; adapter PhysioNet; adaptery BNCI; usuwanie EOG; wspólny preprocessing i epokowanie; integracja z `src/eval` i configi; dokumentacja.
- `test_cmd`: `/Users/gsk/documents/projects/motor-imagery-AI/.venv/bin/python -m pytest -q tests/<plik>.py`
- Testy workerów nie pobierają danych i nie korzystają z sieci.
- Zadania z logiką sygnału (EOG, resampling, offset cue, brak przecieku) oznacz `medium`, `parallel=2`, `review_rounds=1`.
- Jeśli zadanie jest zbyt subtelne dla taniego workera, zrób je sam.

**Krok 2, weryfikacja (sam):** przegląd diffa, pełne testy (muszą przejść wszystkie stare 102 i nowe), ruff. Potem test na prawdziwych danych, po 2-3 osoby z każdego zbioru:
- identyczne n_channels, n_times, sfreq, jednostki,
- brak kanałów EOG w `X`,
- korelacja EEG z EOG przed i po usuwaniu (2a, 2b) oraz z proxy (PhysioNet), na danych nieużytych do dopasowania tam, gdzie jest blok kalibracji,
- PSD i ERD mu/beta nad C3 i C4 dla lewej i prawej ręki jako kontrola sensu,
- CSP+LDA within-subject na 2a jako sanity check (wyraźnie powyżej 50%),
- sprawdzenie, czy etykiet nie da się odczytać z samego EOG (klasyfikator tylko na EOG, jako kontrola przecieku okulograficznego).

**Na koniec** pokaż: diff w skrócie, wyniki testów, tabelę z weryfikacji, listę rzeczy niepewnych i to, co w "tak samo" pozostaje nieusuwalnie różne (referencja, montaż 2b, brak EOG w PhysioNet, protokół cue). Zapisz wynik delegacji w `orchestra ledger`. Nie pushuj i nie merguj do `main` bez mojej zgody. Wyników w `docs/results.md` nie zmieniaj, dopóki ich nie uruchomisz ponownie.
