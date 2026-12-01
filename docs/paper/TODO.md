# Co zostało do papera (stan 2026-12-01, gałąź `paper-prep`)

Zrobione w kodzie: protokół within-subject między sesjami, kontrola EOG-only (osobno i jako
`--eog-control`), LOSO i minimalna walidacja, foldy pooled stratyfikowane po zbiorze, limit prób na osobę,
`subject_uid` w wynikach, wznawianie, metadane runu (commit, wersje, hash kodu), `compare_unified.py`
(binomial per osoba, Wilcoxon, Friedman, Holm, rank-biserial), ablacja EOG w paśmie szerokim,
`run_paper_night.sh`, sekcja Reproduce w README.

## 1. Klasyfikacja pełna obok binarnej (kod)

Klasy w zbiorach (źródła pierwotne opisów zbiorów do dopisania w paperze):

| zbiór | klasy | binarnie | pełna | poziom losowy |
|---|---|---|---|---|
| BCI IV 2a | lewa ręka, prawa ręka, stopy, język | L/P | 4 klasy | 25% |
| BCI IV 2b | lewa ręka, prawa ręka | L/P | brak (tylko 2 klasy) | 50% |
| PhysioNet EEGMMIDB | runy 4, 8, 12: lewa/prawa pięść; runy 6, 10, 14: obie pięści/obie stopy (T1/T2 zależne od runu) | L/P | 4 klasy (L, P, obie pięści, stopy) | 25% |

Wspólny zbiór klas dla transferu i pooled: 2a ∩ PhysioNet = {L, P, stopy} (3 klasy, 33,3%). 2b tylko binarnie.

Zmiany (nowy klucz w configu, domyślnie dwie klasy, więc stare wyniki bez zmian):

- [ ] `DatasetConfig.classes` (domyślnie `("left_hand", "right_hand")`); `pipeline.py` filtruje zdarzenia
      i mapuje `y` według tej listy zamiast stałego `CLASS_NAMES` i `{1, 2}`; `info["class_names"]` z configu.
- [ ] Adapter PhysioNet: mapowanie T1/T2 zależne od runu (R04/R08/R12 -> lewa/prawa ręka, R06/R10/R14 ->
      obie pięści/stopy); `physionet_runs` dla pełnej klasyfikacji = wszystkie sześć runów wyobrażeniowych.
- [ ] Adapter BNCI 2a: stopy i język już są w adnotacjach (dziś odrzucane w `pipeline.py`).
- [ ] Ewaluacja: zamiast `p_last` zapis prawdopodobieństw wszystkich klas (albo `p_<klasa>`) w `per_trial.csv`;
      `run_meta.json` z listą klas i liczbą klas.
- [ ] Metryki: accuracy, balanced accuracy i kappa Cohena (miara konkursowa 2a,
      Tangermann i in. 2012, doi:10.3389/fnins.2012.00055; zweryfikować w Crossref);
      `sklearn.metrics.cohen_kappa_score`.
- [ ] Statystyka: poziom losowy 1/K wszędzie (binomial per osoba, Wilcoxon grupowy, kontrola EOG);
      `compare_unified.py` bierze K z `run_meta.json`, odmawia porównania runów o różnej liczbie klas.
- [ ] Montaż: 4 klasy tylko na `common22` (2a) i pełnym montażu PhysioNet; `bipolar3` (C3, Cz, C4) słabo
      rozróżnia stopy i język, w paperze tylko jako wariant binarny.
- [ ] CSP wieloklasowy: MNE 1.13.2 obsługuje >2 klasy (`component_order="mutual_info"`); sprawdzić w źródłach
      metodę i zacytować oryginał, dodać `csp_lda` z `n_components` dla 22 kanałów.
- [ ] Kontrola EOG-only dla 4 klas (2a): ta sama funkcja, `y` z listy klas.
- [ ] Testy syntetyczne: fixture z czterema klasami już istnieje (2a), dodać PhysioNet z runami R06/R10/R14.
- [ ] Macierz nocna: faza `multiclass` (2a 4 klasy session + within LOSO, PhysioNet 4 klasy within,
      transfer 3-klasowy PhysioNet -> 2a).

## 2. Pozostałe punkty briefu (kod, bez maszyny)

- [ ] Ablacja alignmentu: configi z `normalization: euclidean_alignment` (He i Wu 2020,
      doi:10.1109/TBME.2019.2913914) dla cross-subject i pooled.
- [ ] Normalizacja i regresja EOG są transduktywne (cała sesja osoby testowej, bez etykiet): opisać w Methods,
      opcjonalnie wariant kalibracyjny (statystyki tylko z sesji treningowej / pierwszych N prób) jako ablacja.
- [ ] Determinizm torch (`torch.use_deterministic_algorithms`, seedy w DataLoaderze) jako flaga.
- [ ] PhysioNet within-subject: brak sesji, możliwy podział po runach (np. R04 -> R08, R12) jako analog
      protokołu sesyjnego; decyzja, czy to potrzebne.
- [ ] `docs/datasets.md:52-63`: wyniki opisane jako `highpass` przy 7-30 Hz to w praktyce brak usuwania EOG;
      dopisać notę (liczb nie zmieniać).
- [ ] (słaba hipoteza) `EOGRegression` dopasowywana bez filtru górnoprzepustowego: sprawdzić wpływ na
      danych proxy PhysioNet.

## 3. Runy (maszyna z GPU)

- [ ] `scripts/run_paper_night.sh` (seedy 0-4); potem faza `multiclass`, gdy będzie kod.
- [ ] Przejrzeć `status.tsv`, logi kroków z błędem, `eog_control/verdict.csv`.
- [ ] Moc: przy 9 osobach (2a, 2b) Wilcoxon dwustronny nie zejdzie poniżej p = 2/512 ≈ 0,004; z korektą
      Holma przy wielu porównaniach łatwo o brak istotności. Ograniczyć liczbę testów do hipotez z Methods.

## 4. Tekst

- [ ] `docs/paper/OUTLINE.md`: wybór historii (A: artefakty oczne i uczciwa ewaluacja cross-subject,
      B: transfer na BrainAccess); co ma dowody, co wymaga runów.
- [ ] Methods: loader i kolejność kroków, protokoły (session / within / cross / pooled), dlaczego dwa pasma,
      kontrola EOG-only, statystyka (jednostka = osoba, seedy uśredniane, Holm, efekt).
- [ ] Results: tabele z `compare_unified.py` (`report.md`), wykresy per osoba.
- [ ] Related work: pozycje „do weryfikacji” z `docs/related_work.md` tylko przez Crossref/arXiv.
- [ ] Venue: decyzja (np. czasopismo metodologiczne vs konferencja BCI).
