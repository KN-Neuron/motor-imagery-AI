# Notebooki

**Zacznij od `final_report.ipynb`.** To raport końcowy: całe badanie od pytania (skąd 84%) przez dane, metodę
i hipotezy do wyników i wniosków, z najważniejszymi wykresami. Czyta tylko gotowe wyniki z `results/`, nie
potrzebuje surowych danych i wykonuje się w ok. minutę. Generator:
`python scripts/notebooks/build_final_report.py notebooks/final_report.ipynb`.

**`motor_imagery.ipynb`** to notebook szczegółowy (wszystkie analizy, także pomocnicze). Ma trzy części:

1. **Dane:** EDA trzech zbiorów (surowy sygnał, widma, lateralizacja μ/β, sygnał oka).
2. **Pipeline:** schemat przepływu, każdy krok na jednej próbie, normalizacja, protokoły, modele.
3. **Wyniki:** nocny run pod pracę (`scripts/run_paper_night.sh`), hipotezy H1–H4 i kontrole.

Liczy na kodzie z `src/` i `scripts/`, więc pokazuje te same epoki, na których uczyły się modele, i niczego nie
trenuje. Jest zapisany z wykresami, więc da się go czytać bez uruchamiania.

**Do uruchomienia potrzebne są:**
- kernel `motor-imagery (.venv)`. Rejestracja:
  `.venv/bin/pip install ipykernel && .venv/bin/python -m ipykernel install --user --name motor-imagery --display-name "motor-imagery (.venv)"`;
- dane: `MNE_DATA` (BCI IV) i `DATA_DIR` (PhysioNet EDF), domyślnie `~/data/mne` i `~/data/eegmmidb`;
- cache epok z runu (`cache/unified`) i wyniki z `results/paper`. Bez cache epoki zbudują się z surowych plików,
  co potrwa dłużej.

Pełne wykonanie trwa ok. 2–3 min:
`jupyter nbconvert --to notebook --execute --inplace notebooks/motor_imagery.ipynb`.

## `archive/`

Stare notebooki eksploracyjne sprzed obecnego pipeline'u (`src/datasets`, `src/eval`). Nie używają go, część ma
wyciek albo niezweryfikowane wyniki. **Żaden wniosek w pracy się na nich nie opiera.** Zostały jako historia:
przeniesione 2026-12-21, wcześniej leżały w `notebooks/` (git zachowuje historię plików).

| plik / katalog | autor (git) | co to | status |
|---|---|---|---|
| `leakage/` | Grzegorz | ensemble na losowym podziale epok bez grupowania po osobach | wyciek; patrz README w katalogu |
| `brain_board_EDA.ipynb`, `brain_board_EDA_JS.ipynb` | Grzegorz | pierwsze EDA PhysioNet | komórka 36 w `_JS` dopasowuje CSP przed CV (wyciek, do weryfikacji) |
| `brain_board_EDA-2.ipynb` | jszymanska14 | EDA PhysioNet | zastąpione częścią 1 `motor_imagery.ipynb` |
| `hjorth_parameters.ipynb` | xVarmondx | cechy Hjortha i kurtoza, CV w obrębie osoby | eksperyment poboczny, poza pipeline'em |
| `brain_board_augmentation.ipynb` | Grzegorz | augmentacja (`src/data/augmentation.py`) | komórka 19: `StratifiedKFold(shuffle=True)` na epokach wielu osób (wyciek, do weryfikacji) |
| `brain_board_ensemble_subject_based.ipynb` | Grzegorz | ensemble z podziałem po osobach | poza pipeline'em |
| `experiments*.ipynb`, `left-right-and-rest*.ipynb`, `mindstride_fixed_v2.ipynb`, `fbcsp_and_custom_architecture.ipynb` | Grzegorz | wcześniejsze wersje pipeline'u (`train.py`, `src/pipelines`); `Copy1`, `(7)` to kopie robocze | zastąpione przez `src/eval` |
| `models/` | Grzegorz | modele zapisane przez stare notebooki | nieużywane |
| `legacy_unverified/` | Grzegorz | wyniki sprzed przebudowy ewaluacji | nie cytować (README w katalogu) |
