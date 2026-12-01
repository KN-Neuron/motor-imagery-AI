# Brief: doprowadzenie kodu do stanu "materiał na paper"

Użyj skilla orchestrate-hard-task i narzędzi MCP orchestra. Jesteś kontrolerem (Opus): planujesz, recenzujesz, scalasz.

## Ramy

- Gałąź robocza: `paper-prep` (od `unify-datasets`, HEAD e9a3b67). Nie pushuj, nie merguj do `main` ani `unify-datasets`.
- BEZ pełnych pipeline'ów i treningów na prawdziwych danych: nie ma na to maszyny. Wolno: testy syntetyczne, ruff, odczyt istniejących plików w `results/`, bardzo krótki smoke na danych syntetycznych.
- Nie zmieniaj liczb w `docs/results.md`. Nie commituj `results/`, cache ani danych (BNCI: CC BY-ND 4.0).
- Commity bez `Co-Authored-By` i bez dopisków o autorstwie AI.
- Stare configi i wyniki PhysioNet mają pozostać odtwarzalne; nowe zachowanie tylko pod nowym kluczem w configu.
- Nowe zależności tylko po sprawdzeniu, że pakiet istnieje i jest utrzymywany; API sprawdzaj w zainstalowanej wersji. Najpierw gotowe biblioteki (MNE, braindecode, MOABB, pyRiemann, scipy, scikit-learn).
- Twierdzenia naukowe tylko ze źródłem pierwotnym. Nie zgaduj DOI.
- Stan wyjściowy: `.venv/bin/python -m pytest -q` daje 173 passed. `ruff check src scripts tests` daje 561 błędów (384 to E501): nie rób masowego formatowania, tylko nie dodawaj nowych.

## Modele

- Planer i kontroler: Ty (Opus).
- Recenzent: `sonnet` (agent z `.orchestra/agents.toml`). Dla ryzykownych zadań (sygnał, przeciek, statystyka) `council=["sonnet","vibe"]`.
- Wykonawcy: `commandcode` (DeepSeek), `vibe-low` i `vibe` (Mistral). Trudne zadania rób sam albo własnym subagentem Claude (sonnet lub opus).

## Etap 0: porządek

Commit tego briefu, `PROMPT_unify_datasets.md` i dwóch nieśledzonych configów z `configs/unified/` (workerzy widzą tylko HEAD).

## Etap 1: rada modeli (przed implementacją)

Cel: dyskusja o zaletach, wadach i pomysłach na paper. `council` w `run_plan` recenzuje tylko diffy, więc dyskusję zrób tak:

1. Runda 1, niezależnie: DeepSeek (`delegate`, worker `commandcode`), Mistral (`delegate`, worker `vibe`), Sonnet i Opus (Twoje subagenty). Każdy pisze `docs/paper/council/r1_<model>.md`: mocne strony, słabości metodologiczne w kodzie (ze ścieżką i linią), pomysły na wkład naukowy, venue, co odrzucić. `test_cmd`: `test -s docs/paper/council/r1_<model>.md`.
2. Runda 2: każdy dostaje wszystkie opinie z rundy 1 i pisze krytykę: z czym się nie zgadza i dlaczego, ranking pomysłów (`r2_<model>.md`).
3. Synteza (Ty): `docs/paper/council/SYNTHESIS.md` z konsensusem, sporami, odrzuconymi pomysłami i planem zadań. Każdą tezę o kodzie zweryfikuj w kodzie.

Potem pokaż mi syntezę i plan w kilku punktach i dopiero po mojej zgodzie przejdź do etapu 2.

## Etap 2: implementacja (kandydaci, zweryfikuj każdy)

### Potwierdzone w kodzie

1. `eog: highpass` jest praktycznie tym samym co `eog: none` przy paśmie 7-30 Hz: różnica względna X na prawdziwych danych (2a i 2b, osoba 1) to 0,069%, na syntetycznych 0,03-0,45%. Przy paśmie 0,5-30 Hz różnica to 6-62%, więc metoda działa tylko przy niskim paśmie. Ablacja "highpass vs none" w 7-30 Hz nic nie mierzy, a dotyczy configu `bipolar3_highpass` opisanego jako uczciwe porównanie zbiorów. Potrzebna decyzja metodologiczna (np. ablacja w paśmie niskim lub szerokim, usunięcie wariantu, opis w Methods).
2. `src/eval/nlnso.py`: w trybie within `scripts/run_unified.py` zapisuje `subject` jako kody z `pd.factorize`, a `run_nlnso` robi `int(s)`. `per_subject.csv` traci `subject_uid`, więc parowanie między runami opiera się na kolejności. Zapisuj `subject_uid` (bez psucia starych skryptów).
3. `configs/unified/common22_regression.yaml` nie przejdzie dla physionet + 2a w jednym wywołaniu: `run_unified.py` stosuje jeden `ds_cfg` do wszystkich zbiorów, a `regression_eog` rzuca błąd bez kanałów EOG. Potrzebne nadpisania per dataset w configu (rozgałęzienie w configu, nie w kodzie za adapterem).
4. `run_unified.py` zapisuje CSV dopiero na końcu, więc przerwany run (EEGNet na PhysioNet) traci wszystko. Użyj `src/eval/resume.py` (checkpoint per pipeline x dataset, lepiej też per fold i seed).
5. Reprodukowalność: `run_meta.json` bez commitu git i wersji pakietów; klucz cache epok nie zależy od wersji kodu preprocessingu.
6. Brak testów parowanych między metodami dla wyników unified: `paired_wilcoxon`, `holm`, `significant` istnieją w `src/eval/stats.py`, ale nie ma skryptu, który bierze wiele `results/unified/*`, robi jedną tabelę zbiorczą, testy, próg binomialny per osoba i wykres per osoba.
7. (niski priorytet) `aggregate_trials` uśrednia `n_correct` po seedach (wartość ułamkowa). `make_report.py` zaokrągla przed `significant()`, więc różnica jest tylko na granicy (np. 33,6/45: p 0,0004 zamiast 0,0012). Wystarczy jawna reguła w nowym skrypcie statystyk i test.
8. Pooled: foldy nie są stratyfikowane po zbiorze (0-4 osoby z 2a w foldzie), a 2b to 18 z 123 osób, ale 40-49% prób treningowych (720 prób na osobę wobec 45 w PhysioNet). Potrzebne stratyfikowane foldy i opcja ważenia prób lub osób. Poboczne, kosmetyczne: `run_unified.py` skleja zbiory ręcznie zamiast przez `pool_datasets` i bierze `info` z pierwszego zbioru (montaż jest wspólny, więc kanały się zgadzają).
9. Dla 9 osób `n_outer=5, val_frac=0.15` daje 1 osobę walidacyjną do wyboru checkpointu. Dodaj opcję LOSO i minimalną liczbę osób walidacyjnych.
10. Ewaluacja within-subject (2a sesja T -> E, 2b 1-3 -> 4-5) została policzona: CSP+LDA 76,5% (2a, common22, regression_eog) i 78,5% (2b, bipolar3), `docs/datasets.md:63`. Skrypt leży jednak poza repo (scratchpad starej sesji), a `run_unified` ma tylko tryby cross-subject. Dodaj tryb within-subject (cross-session) do repo z testem, żeby te liczby były odtwarzalne. Tylko w tym protokole wolno porównywać się z konkursem i benchmarkami within-session.
11. Brak wariantu 4-klasowego dla 2a (`CLASS_NAMES`, `_EVENT_ID` i `p_last` zakładają 2 klasy).
12. `_device()` w `src/eval/pipelines.py` nie obsługuje MPS; brak ustawień determinizmu.

### Hipotezy do sprawdzenia

- (słaba) `EOGRegression` jest dopasowywana bez filtru górnoprzepustowego (`src/datasets/eog.py`). Dla 2a/2b ryzyko małe: sprzętowy filtr 0,5 Hz, a na danych nieużytych do dopasowania korelacja EEG-EOG spadła 0,38 -> 0,15 (2a) i 0,43 -> 0,11 (2b), `docs/datasets.md`. Bardziej dotyczy proxy na PhysioNet.
- Normalizacja per (osoba, sesja) i regresja EOG korzystają z całej sesji osoby testowej: bez etykiet, ale transduktywnie. To świadoma decyzja z `PROMPT_unify_datasets.md`; opisz ją w Methods, ewentualnie dodaj wariant kauzalny/kalibracyjny jako ablację.
- Ablacja alignmentu: `euclidean_alignment` jest w `NORMALIZATIONS`, brakuje configów unified.
- Kontrola przecieku okulograficznego (klasyfikator tylko na EOG) jest policzona: 2a 58,8% (49-79%), 2b 54,5% (46-81%), `docs/datasets.md:64`. Skrypt, tak jak w punkcie 10, jest poza repo: przenieś go do repo (pipeline `eog_only` lub skrypt) z testem na danych syntetycznych, bez uruchamiania na prawdziwych.

### Dokumenty

- README "Reproduce": komenda dla każdej tabeli papera (config, seedy, out). Skrypt nocny z macierzą eksperymentów (seedy 0-4) do puszczenia na mocniejszej maszynie, z wznawianiem i trybem `--dry-run`.
- `docs/paper/OUTLINE.md`: dwa warianty historii (A: artefakty oczne i uczciwa ewaluacja cross-subject, B: transfer na BrainAccess), co już ma dowody, co wymaga runów.
- Lista "do weryfikacji" z `docs/related_work.md`: weryfikuj tylko przez Crossref/arXiv.

### Uwagi do wcześniejszego audytu (nieaktualne)

Testy są zielone (nie ma 8 czerwonych), a ledger ma już wpisy dla ostatniego runu. `common22_regression.yaml` nie jest gotowy do uruchomienia (punkt 3).

## Na koniec

Pełne testy i ruff z wynikiem, diff w skrócie, wpisy w `orchestra ledger`, lista rzeczy niepewnych i lista komend do uruchomienia na maszynie z mocą obliczeniową. Odpowiadaj po polsku.
