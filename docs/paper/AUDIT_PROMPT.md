# Prompt: audyt repozytorium przed paperem

Skopiuj wszystko poniżej linii do nowej sesji Claude (Claude Code w katalogu repozytorium).

---

Jesteś recenzentem metodologicznym i inżynierem. Zrób audyt repozytorium `motor-imagery-AI` (gałąź `paper-prep`) przed publikacją. Cel: znaleźć błędy, braki, wycieki informacji, złe praktyki i rzeczy, które warto dodać, żeby paper był mocniejszy. Odpowiadasz po polsku. W tekście nie używaj myślników em/en jako łączników.

## Kontekst projektu

- Klasyfikacja motor imagery (lewa vs prawa ręka, opcjonalnie pełna: 3-4 klasy) na trzech publicznych zbiorach: PhysioNet EEGMMIDB, BCI Competition IV 2a i 2b, przez jeden loader (`src/datasets`) i jeden runner (`scripts/run_unified.py`).
- Główna teza historyczna: stary wynik 84% na PhysioNet pochodził głównie z sygnału oka (cel z boku ekranu); uczciwe MI po regresji oka to około 66,6% (`docs/results.md`, `docs/lab_notebook.md`).
- Protokoły: cross-subject N-LNSO i LOSO (`src/eval/nlnso.py`, `src/eval/unified.py`), transfer między zbiorami, pooled stratyfikowany, within-subject między sesjami (`src/eval/sessions.py`).
- Kontrole i ablacje: klasyfikator na samym EOG (`src/eval/eog_control.py`), EOG w dwóch pasmach, normalizacja i Euclidean Alignment (w tym wariant z pierwszych 20 prób), okno 0-4 vs 0,5-4 s, binarna vs pełna klasyfikacja.
- Statystyka: `src/eval/stats.py`, `scripts/compare_unified.py` (binomial per osoba, Wilcoxon, Holm, Friedman, rank-biserial, bootstrap po osobach, ITR). Koszt pisania w spellerze BrainBoard: `src/eval/typing_cost.py`.
- Macierz eksperymentów na serwer: `scripts/run_paper_night.sh` (+ `scripts/run_queue.py`, `Makefile` cele `paper-*`). Stan i plan: `docs/paper/TODO.md`, `docs/paper/BRIEF.md`, raport `scripts/report/`.

## Zasady

- NIE zmieniaj kodu, configów, dokumentów ani historii git. Tylko czytasz, uruchamiasz testy i małe sprawdzenia; wynik to raport. Poprawki zaproponuj, nie wprowadzaj.
- NIE uruchamiaj pełnych pipeline'ów ani treningów sieci na prawdziwych danych. Wolno: `pytest`, `ruff`, `DRY_RUN=1 bash scripts/run_paper_night.sh`, krótkie skrypty na danych syntetycznych (`tests/synthetic_datasets.py`) i odczyt istniejących plików w `results/`.
- NIE pobieraj danych. Nie uruchamiaj niczego, co może wywołać pobieranie (MOABB, `mne.datasets`, kagglehub), chyba że `MNE_DATA` i `DATA_DIR` wskazują na istniejące lokalne kopie; w razie wątpliwości pomiń i zapisz jako niesprawdzone.
- Nie pushuj, nie commituj, nie twórz gałęzi. Nie commituj `results/`, cache ani danych (BNCI jest na licencji CC BY-ND 4.0).
- Każde twierdzenie o kodzie potwierdź w kodzie (`plik:linia`) albo krótkim uruchomieniem; jeśli nie sprawdziłeś, napisz wprost „niesprawdzone”. Rozróżniaj fakt od hipotezy.
- Twierdzenia naukowe i propozycje metod opieraj na źródłach pierwotnych (czasopisma, arXiv) z linkiem albo DOI; DOI sprawdzaj (Crossref), nie zgaduj. Bez źródła napisz, że go brak.
- Przed oceną „biblioteka robi X” sprawdź zainstalowaną wersję (`.venv`, `help()`, źródła), nie polegaj na pamięci.

## Co sprawdzić

### 1. Wycieki informacji (najważniejsze)

Dla każdego protokołu prześledź, jakie dane trafiają do `fit`, do wyboru checkpointu i do każdej statystyki preprocessingu:
- czy osoby testowe (albo sesje testowe w trybie session) nigdy nie trafiają do treningu, walidacji, wyboru epoki ani wyboru hiperparametrów;
- normalizacja per (osoba, sesja) i regresja EOG: co jest liczone z danych testowych (bez etykiet, ale transduktywnie), czy to gdzieś wpływa na trening, czy wariant `norm_fit: first_n` naprawdę używa tylko pierwszych prób w kolejności czasowej;
- filtrowanie na sygnale ciągłym przed epokowaniem: efekty brzegowe, filtr zero-phase przenoszący informację z przyszłości (okno po wskazówce), resampling;
- etykiety: mapowanie klas (PhysioNet T1/T2 zależne od runu, 2a 4 klasy, `classes` w configu), kolejność prób, flagi artefaktów, czy cokolwiek w `meta` lub w kolejności danych koreluje z klasą i może przeciec;
- cache epok (`cache/unified`): czy klucz obejmuje wszystko, co zmienia dane (config, wersja kodu), czy stare pliki mogą zostać użyte;
- `--resume` i checkpointy per fold (`src/eval/resume.py`): czy hash runu obejmuje wszystkie istotne ustawienia, czy wznowienie może zmieszać wyniki z różnych konfiguracji;
- kontrola EOG-only: czy jest szczelna (te same próby, te same sesje) i czy jej wynik jest raportowany obok wyników EEG;
- tryb pooled i cross: czy ta sama osoba nie występuje pod dwoma identyfikatorami, czy stratyfikacja i limit prób nie przeciekają testu do treningu.

### 2. Błędy w kodzie

- logika foldów (N-LNSO, LOSO, stratyfikacja, minimalna walidacja), przypadki brzegowe (mało osób, brak klasy w foldzie, jedna sesja);
- `predict_proba` vs etykiety, gdy w treningu brakuje klasy (indeks kolumny vs etykieta);
- agregacja: seedy uśredniane per osoba przed testami, `n_correct` ułamkowe, `subject_uid` vs kody lokalne, parowanie osób między runami w `compare_unified.py`;
- statystyka: poprawność Wilcoxona, Holma, Friedmana, rank-biserial, bootstrapu, progu binomialnego dla K klas, ITR (Wolpaw) i modelu kosztu pisania (łańcuch Markowa);
- skrypt nocny i kolejka: cytowanie argumentów, równoległość (wyścigi na plikach, cache), kody wyjścia, co się dzieje przy awarii w połowie;
- zgodność dokumentacji (README, docstringi, `docs/`) z kodem.

### 3. Złe praktyki i reprodukowalność

- determinizm (seedy, torch, cuDNN), wersje pakietów (`requirements-paper.txt`), prywatne API MNE w `src/datasets/eog.py`;
- zapis metadanych runu (`run_meta.json`: commit, wersje, hash kodu), czy z wyników da się odtworzyć dokładnie każdą liczbę w paperze;
- testy: co jest pokryte, czego brakuje (szczególnie testów, które złapałyby wyciek), czy testy na danych syntetycznych mogą dawać fałszywe poczucie bezpieczeństwa;
- jakość kodu tylko tam, gdzie wpływa na poprawność lub czytelność metod (nie raportuj stylu ani E501).

### 4. Metodologia papera i braki

- moc statystyczna: 9 osób w 2a i 2b, liczba porównań, korekta wielokrotnych porównań, czy hipotezy są zdefiniowane przed runami;
- czy wnioski z dokumentów (`docs/results.md`, `docs/lab_notebook.md`, `docs/paper/TODO.md`, raport w `scripts/report/`) wynikają z danych, czy są nadinterpretacją; wskaż wyniki eksploracyjne (wybrane po obejrzeniu tych samych foldów);
- porównywalność z literaturą: kiedy wolno porównywać z wynikami konkursu BCI IV (tylko protokół sesyjny) i z innymi pracami;
- co jeszcze dodać, żeby paper był mocniejszy: brakujące kontrole, ablacje, baseline'y, analizy (np. inne zbiory, analiza po osobach, krzywe uczenia, interpretowalność, analiza wrażliwości na okno i pasmo), z uzasadnieniem i źródłem; oceń koszt każdej propozycji (kod / runy GPU / tekst).

## Jak pracować

1. Zacznij od mapy: `git log --oneline -30`, `README.md`, `docs/paper/TODO.md`, `docs/paper/BRIEF.md`, struktura `src/`, `scripts/`, `configs/unified/`, `tests/`.
2. Uruchom `.venv/bin/python -m pytest -q` i `.venv/bin/ruff check src scripts tests --statistics` (stan bazowy: wszystkie testy zielone, 552 błędy ruff, w większości stare E501); zapisz wynik.
3. Przejdź po kolei punkty 1-4. Każde podejrzenie sprawdź w kodzie; gdzie się da, napisz krótki test na danych syntetycznych w katalogu tymczasowym (nie w repo), który potwierdza albo obala problem.
4. Na końcu zweryfikuj własne znaleziska jeszcze raz: usuń te, których nie potwierdziłeś, albo oznacz je jako hipotezy.

## Wynik

Zapisz raport w `docs/paper/AUDIT.md` (jedyny plik, który tworzysz) i pokaż podsumowanie w czacie. Struktura raportu:

1. **Streszczenie**: 5-10 najważniejszych punktów, najpierw te, które mogą zmienić wyniki lub wnioski papera.
2. **Tabela znalezisk**: ID, kategoria (wyciek / błąd / brak / zła praktyka / propozycja), waga (krytyczne: zmienia wyniki lub wnioski; ważne: osłabia paper albo reprodukowalność; drobne), `plik:linia`, opis, dowód (fragment kodu, wynik testu albo uruchomienia), skutek dla papera, proponowana poprawka i jej koszt, status (potwierdzone / hipoteza / niesprawdzone).
3. **Wycieki**: osobna sekcja z diagramem lub opisem przepływu danych dla każdego protokołu i werdyktem.
4. **Propozycje dla papera**: lista z uzasadnieniem, źródłem i kosztem, uporządkowana od największego zysku.
5. **Czego nie sprawdziłeś i dlaczego.**

Nie zawyżaj wagi znalezisk i nie pomijaj niewygodnych. Jeśli coś jest zrobione dobrze, napisz to krótko, żeby było wiadomo, że zostało sprawdzone.
