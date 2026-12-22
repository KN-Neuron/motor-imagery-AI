# Co zostało do papera (stan 2026-12-21, gałąź `development`)

Zrobione w kodzie: protokół within-subject między sesjami, kontrola EOG-only (osobno i jako
`--eog-control`), LOSO i minimalna walidacja, foldy pooled stratyfikowane po zbiorze, limit prób na osobę,
`subject_uid` w wynikach, wznawianie, metadane runu (commit, wersje, hash kodu), `compare_unified.py`
(binomial per osoba, Wilcoxon, Friedman, Holm, rank-biserial), ablacja EOG w paśmie szerokim,
`run_paper_night.sh`, sekcja Reproduce w README.

## 0. Dlaczego binarnie: BrainBoard (kontekst do Introduction i Discussion)

Źródło: [KN-Neuron/BrainBoard](https://github.com/KN-Neuron/BrainBoard) (submoduły `BrainBoard-Keyboard`,
`motor-imagery-experiment`, to repo). Stan przejrzany 2026-12-01.

- Klawiatura ma trzy polecenia: wyobrażenie lewej ręki (ruch w lewo), prawej (w prawo) i świadome
  mrugnięcie (zatwierdzenie). Zatwierdzenie idzie przez EOG (detektor mrugnięć na Fp1/Fp2 albo BioAmp EXG),
  więc od MI potrzebne są tylko 2 klasy. To jest uzasadnienie binarnej klasyfikacji: najmniej klas
  = najwyższa trafność na decyzję przy kilkunastu kanałach suchego czepka (BrainAccess MIDI, 16 kanałów).
- Układy: Hex-O-Spell (6 sektorów × 6 liter, statyczny), Ring-O-Spell (`BigramAdaptiveLayout`: litery
  przestawiane po każdym znaku według P(następna | poprzednia) z polskich bigramów), drzewo Huffmana
  (L/R schodzi poziom w dół, liść zatwierdza literę). Gałąź `WD-simulation`: algorytm genetyczny układa
  30 znaków w 6 sektorach, minimalizując liczbę kroków (ruchy + zatwierdzenia) na fragmencie „Pana Tadeusza”.
- Braki tam: `data/language/*.json` (bigramy, słowa) są w `.gitignore`, a skryptu, który je liczy, nie ma
  w repo; GA działa na jednym akapicie i bez polskich znaków, więc układ jest dopasowany do tego tekstu.
- Domyślny model klawiatury (`data/model/final_best.pth`) to binarny EEGNet z PhysioNet, 64 kanały, 160 Hz:
  najpewniej konfiguracja z ~84%, którą to repo wskazało (dowody pośrednie) jako najpewniej głównie sygnał oka (README, wiersz 2-3).

Wnioski dla papera:

- **Wspólny wątek oka.** W PhysioNet wskazówka pojawia się z lewej lub prawej strony ekranu, a w klawiaturze
  użytkownik patrzy na sektor po lewej lub prawej. W obu przypadkach kierunek wzroku koreluje z klasą, więc
  dekoder MI może nauczyć się wzroku (HEOG). Do tego mrugnięcie jest celowym sygnałem sterującym, czyli
  artefakt oczny pojawia się w danych z założenia. Kontrola EOG-only i regresja EOG z tego repo są więc
  warunkiem uczciwego sterowania, nie tylko porządkiem w ewaluacji.
- **Binarnie vs pełna klasyfikacja: porównywać przez ITR, nie trafność.** Wolpaw i in. 2002,
  Clin Neurophysiol 113:767-791, doi:10.1016/S1388-2457(02)00057-3 (sprawdzone w Crossref). Binarnie 66,6%
  daje 0,081 bit/próbę; tyle samo daje 49,6% przy 3 klasach i 40,3% przy 4. Binarnie 83,5% (z okiem)
  to 0,354 bit, odpowiednik 58,0% przy 4 klasach. Pełna klasyfikacja może więc dać więcej informacji
  na decyzję mimo niższej trafności, ale klawiatura z 3 poleceniami potrzebuje tylko 2 klas MI.
- **Od trafności do szybkości pisania** (`src/eval/typing_cost.py`, `scripts/typing_cost.py`, dokładny
  łańcuch Markowa na pierścieniach spellera, założenia w docstringu). Układ statyczny 5×6 BrainBoard,
  litery równo ważone, 4 s na akcję: bez błędów 4,7 akcji/znak (3,19 znaku/min); 83,5% -> 5,72 akcji
  (2,62/min); 66,6% -> 7,66 akcji (1,96/min). Wyciek oka zawyża szybkość pisania o około 1/3, a ITR
  4,4× (0,354 vs 0,081 bit): dwa mrugnięcia na znak i krótkie pierścienie tłumią wpływ błędów MI.
  Wcześniejsze przybliżenie 1/(2P-1) (~2×) dotyczyło jednego kroku i przeszacowywało efekt.

Zadania z tego wynikające:

- [x] Ten paper: ITR (Wolpaw) w `compare_unified.py` i koszt znaku w spellerze BrainBoard per osoba
      (`scripts/typing_cost.py`, faza `typing` w nocnym skrypcie). Do Discussion, z założeniami.
- [ ] Ten paper: częstości znaków z polskiego korpusu (`--text`) zamiast równych wag; korpus z licencją.
- [ ] Osobny paper: porównanie układów (Ring z bigramami, Hex, Huffman, układ z GA) na polskim korpusie,
      najlepiej z danymi online z BrainAccess; odtworzyć skrypt bigramów, GA na dużym korpusie z polskimi
      znakami i ocena na odłożonym tekście. Uwaga dla BrainBoard: w sektorze litery stoją w kolejności
      rankingu, a kursor chodzi po pierścieniu, więc ułożenie naprzemienne wokół pozycji 0 jest tańsze.
- [ ] Hex-O-Spell: źródło pierwotne (Blankertz i in., Berlin BCI) do weryfikacji w Crossref
      (zapytanie z 2026-12-01 odrzucone przez limit API).
- [ ] Protokół `motor-imagery-experiment`: wskazówka i okno MI na środku ekranu, fiksacja przez całe okno
      MI, nagrywany EOG; sprawdzić, czy obraz wskazówki nie stoi z boku ekranu.

## 1. Klasyfikacja pełna obok binarnej (kod)

Stan 2026-12-01: zrobione poza zapisem pełnych prawdopodobieństw i cytowaniem CSP wieloklasowego.
Źródło znaczenia T1/T2: strona PhysioNet EEGMMIDB (doi:10.13026/C28G6P), tabela runów w dokumentacji
`mne.datasets.eegbci.load_data`; cytować też Schalk i in. 2004, IEEE TBME 51(6):1034-1043 (DOI do weryfikacji).

Klasy w zbiorach (źródła pierwotne opisów zbiorów do dopisania w paperze):

| zbiór | klasy | binarnie | pełna | poziom losowy |
|---|---|---|---|---|
| BCI IV 2a | lewa ręka, prawa ręka, stopy, język | L/P | 4 klasy | 25% |
| BCI IV 2b | lewa ręka, prawa ręka | L/P | brak (tylko 2 klasy) | 50% |
| PhysioNet EEGMMIDB | runy 4, 8, 12: lewa/prawa pięść; runy 6, 10, 14: obie pięści/obie stopy (T1/T2 zależne od runu) | L/P | 4 klasy (L, P, obie pięści, stopy) | 25% |

Wspólny zbiór klas dla transferu i pooled: 2a ∩ PhysioNet = {L, P, stopy} (3 klasy, 33,3%). 2b tylko binarnie.

Zmiany (nowy klucz w configu, domyślnie dwie klasy, więc stare wyniki bez zmian):

- [x] `DatasetConfig.classes` (domyślnie `("left_hand", "right_hand")`); `pipeline.py` filtruje zdarzenia
      i mapuje `y` według tej listy zamiast stałego `CLASS_NAMES` i `{1, 2}`; `info["class_names"]` z configu.
- [x] Adapter PhysioNet: mapowanie T1/T2 zależne od runu (R04/R08/R12 -> lewa/prawa ręka, R06/R10/R14 ->
      obie pięści/stopy); `physionet_runs` dla pełnej klasyfikacji = wszystkie sześć runów wyobrażeniowych.
- [x] Adapter BNCI 2a: stopy i język już są w adnotacjach (dziś odrzucane w `pipeline.py`).
- [ ] (otwarte) Ewaluacja: zamiast `p_last` zapis prawdopodobieństw wszystkich klas (albo `p_<klasa>`) w `per_trial.csv`;
      `run_meta.json` z listą klas i liczbą klas.
- [x] Metryki: accuracy, balanced accuracy i kappa Cohena (miara konkursowa 2a,
      Tangermann i in. 2012, doi:10.3389/fnins.2012.00055; zweryfikować w Crossref);
      `sklearn.metrics.cohen_kappa_score`.
- [x] Statystyka: poziom losowy 1/K wszędzie (binomial per osoba, Wilcoxon grupowy, kontrola EOG);
      `compare_unified.py` bierze K z `run_meta.json`, odmawia porównania runów o różnej liczbie klas.
- [x] Montaż: 4 klasy tylko na `common22` (2a) i pełnym montażu PhysioNet; `bipolar3` (C3, Cz, C4) słabo
      rozróżnia stopy i język, w paperze tylko jako wariant binarny.
- [ ] CSP wieloklasowy: MNE 1.13.2 obsługuje >2 klasy (`component_order="mutual_info"`); sprawdzić w źródłach
      metodę i zacytować oryginał, dodać `csp_lda` z `n_components` dla 22 kanałów.
- [x] Kontrola EOG-only dla 4 klas (2a): ta sama funkcja, `y` z listy klas.
- [x] Testy syntetyczne: fixture z czterema klasami już istnieje (2a), dodać PhysioNet z runami R06/R10/R14.
- [x] Macierz nocna: faza `multiclass` (2a 4 klasy session + within LOSO, PhysioNet 4 klasy within,
      transfer 3-klasowy PhysioNet -> 2a).

## 2. Pozostałe punkty briefu (kod, bez maszyny)

- [x] Ablacja alignmentu (faza `norm`, configi `bipolar3_norm_*`): configi z `normalization: euclidean_alignment` (He i Wu 2020,
      doi:10.1109/TBME.2019.2913914) dla cross-subject i pooled.
- [x] (normalizacja: wariant `norm_fit: first_n`, 20 prób; regresja EOG w 2b nadal z całej sesji, opisać) Normalizacja i regresja EOG są transduktywne (cała sesja osoby testowej, bez etykiet): opisać w Methods,
      opcjonalnie wariant kalibracyjny (statystyki tylko z sesji treningowej / pierwszych N prób) jako ablacja.
- [x] Determinizm torch (`torch.use_deterministic_algorithms`, seedy w DataLoaderze) jako flaga.
      Zrobione: `--deterministic`, `DETERMINISTIC=1` w skrypcie nocnym (AUDIT F11).
- [ ] PhysioNet within-subject: brak sesji, możliwy podział po runach (np. R04 -> R08, R12) jako analog
      protokołu sesyjnego; decyzja, czy to potrzebne.
- [x] `docs/datasets.md:52-63`: wyniki opisane jako `highpass` przy 7-30 Hz to w praktyce brak usuwania EOG;
      dopisać notę (liczb nie zmieniać).
- [ ] (słaba hipoteza) `EOGRegression` dopasowywana bez filtru górnoprzepustowego: sprawdzić wpływ na
      danych proxy PhysioNet.

## 3. Runy (maszyna z GPU)

- [x] Pod GPU: równoległe runy (`JOBS`), dane na urządzeniu raz, atomowy cache i `--prepare-only`, early stopping (`--patience`), L2 (`--weight-decay`), checkpointy per (fold, seed), profil `PROFILE=lean`.
- [x] Ablacja okna 0-4 s vs 0,5-4 s (faza `window`): test hipotezy bocznego bodźca w PhysioNet.

- [x] `scripts/run_paper_night.sh` (seedy 0-4), uruchomione 2026-12-21 z `paper-frozen-v2`; faza `multiclass` nadal bez kodu.
- [x] Przejrzeć `status.tsv`, logi kroków z błędem, `eog_control/verdict.csv`. Zrobione 2026-12-22: 152 kroki,
      wszystkie rc 0, brak błędów w logach; kontrola EOG ma `summary.csv` zamiast `verdict.csv`.
- [x] Moc: przy 9 osobach (2a, 2b) Wilcoxon dwustronny nie zejdzie poniżej p = 2/512 ≈ 0,004; z korektą
      Holma przy wielu porównaniach łatwo o brak istotności. Zrobione: cztery hipotezy w docs/paper/HYPOTHESES.md.

## 4. Tekst

- [ ] `docs/paper/OUTLINE.md`: wybór historii (A: artefakty oczne i uczciwa ewaluacja cross-subject,
      B: transfer na BrainAccess); co ma dowody, co wymaga runów.
- [ ] Methods: loader i kolejność kroków, protokoły (session / within / cross / pooled), dlaczego dwa pasma,
      kontrola EOG-only, statystyka (jednostka = osoba, seedy uśredniane, Holm, efekt).
- [ ] Results: tabele z `compare_unified.py` (`report.md`), wykresy per osoba.
- [ ] Related work: pozycje „do weryfikacji” z `docs/related_work.md` tylko przez Crossref/arXiv.
- [ ] Venue: decyzja (np. czasopismo metodologiczne vs konferencja BCI).

## 5. Rozszerzenia papera (plan z 2026-12-03, bez ograniczeń obliczeniowych: GPU z PWr)

Kolejność według zysku dla głównej tezy (zakłócenie oczne i uczciwa ewaluacja). Rdzeń papera: 5.1-5.4 i 5.10;
5.6 i 5.7 to materiał na magisterkę albo drugi artykuł; 5.8 i 5.9 to dodatki.

- [x] **5.1 Więcej zbiorów** z prawdziwym EOG i różnym położeniem bodźca, przez MOABB (już w zależnościach):
      kandydaci Cho2017, Lee2019 (OpenBMI), Stieger2021. Do sprawdzenia w opisach zbiorów: kanały EOG,
      położenie bodźca, sesje, licencja. Zysk: moc (dziesiątki osób zamiast 9) i ogólność wniosku o oku.
      Zrobione: Dreyer2023 (80 osób, prawdziwe EOG, plan D1-D4 w HYPOTHESES.md przed danymi). Lee2019 bez EOG,
      Cho2017, Shin2017A, Liu2024 odrzucone; Stieger2021 bez EOG, kandydat do
      powtórzenia H4 (HYPOTHESES.md, przegląd kandydatów).
- [x] **5.2 Dekodowanie rozdzielone w czasie i w pasmach**: trafność w przesuwanym oknie po wskazówce dla każdego
      zbioru i wariantu EOG (szczyt w 0-0,5 s w PhysioNet, a nie w 2a/2b, wzmacnia H3); trafność w pasmach
      (delta, theta, mu, beta, gamma), z regresją i bez; gamma jako kontrola mięśni.
      Częściowo: przebieg w czasie EOG-only z filtrem przyczynowym (2a, 2b, Dreyer2023, notebook 3.11).
      Zrobione też dla EEG: `scripts/eeg_time_band.py` (przebieg 7–30 Hz z filtrem przyczynowym, pięć pasm
      bez i z usuwaniem oka), notebook 3.11e. Wynik uboczny: naprzemienne klasy w PhysioNet (75%).
- [x] **5.3 Interpretowalność**: wzorce przestrzenne klasyfikatorów liniowych (wzorce, nie wagi; Haufe i in. 2014,
      DOI do weryfikacji w Crossref) i mapy istotności EEGNet; czołowe vs ruchowe w konfiguracji „84%” i po regresji.
      Zrobione: wzorce modeli liniowych (`scripts/spatial_patterns.py`, METHODS 5.7, notebook 3.11c),
      Haufe 2014 sprawdzony w Crossref. Mapy istotności EEGNet nie.
- [x] **5.4 Inne metody usuwania oka**: ICA z automatycznym oznaczaniem składowych ocznych (np. ICLabel),
      ASR, regresja; czy wniosek nie zależy od metody.
      Zrobione: `ica_eog` (FastICA, składowe po korelacji z EOG; ICLabel niedostępny), 2a i Dreyer2023, równoważne
      z brakiem usuwania (HYPOTHESES.md); kontrola jakości regresji (`scripts/eog_regression_qc.py`). ASR nie.
- [x] **5.5 Test „ile zostaje po odjęciu oka”**: czy EEG przewiduje klasę ponad predykcję z EOG (predykcja EOG
      jako zmienna kontrolna albo test warunkowej niezależności); poszlaka zamieniona w wynik ilościowy.
      Zrobione: `scripts/eog_residual_test.py` (LRT regresji logistycznej per osoba, suma χ² po osobach,
      test odwrotny), faza `residual` w skrypcie nocnym, METHODS 5.5. Wymaga per_trial z kolumnami
      `session`, `trial` (stare przebiegi uruchomić ponownie z `--resume`).
- [ ] **5.6 Nowoczesne modele**: ATCNet, EEG-Conformer, EEG-TCNet oraz modele pretrenowane (LaBraM, EEGPT;
      w braindecode jest moduł EEGPT, wag i licencji nie sprawdzono); czy duże modele też uczą się oka.
- [ ] **5.7 Scenariusz bliski online**: filtr przyczynowy, normalizacja z pierwszych prób, decyzja w przesuwanym
      oknie na ciągłym sygnale; trafność i ITR w funkcji czasu decyzji; wykrywanie MI vs spoczynek (PhysioNet T0).
- [ ] **5.8 Krzywe uczenia i kalibracji**: trafność vs liczba osób treningowych (10-100, PhysioNet) i vs liczba
      prób kalibracyjnych nowej osoby (dostrajanie, EA).
- [ ] **5.9 Wykonanie ruchu w nowym pipeline** (PhysioNet runy 3, 7, 11): wykonanie vs wyobrażenie przy tych
      samych kontrolach oka i mięśni.
- [x] **5.10 Statystyka dla „brak różnicy”**: testy równoważności (TOST) z granicą ustaloną przed runami
      (np. ±2 pp) dla par typu EA vs z-score, highpass vs none; model mieszany z osobą jako efektem losowym.
      Zrobione: `scripts/equivalence_tests.py` (TOST ±2 pp, Holm, MDE hipotez, efekty zbiorcze per osoba
      zamiast modelu mieszanego, który się nie zbiegał).
- [x] **5.11 Wrażliwość na podział**: N-LNSO powtórzone z kilkoma ziarnami podziału na foldy (nie tylko treningu).
      Zrobione: `scripts/split_sensitivity.py`, 10 ziaren, rozrzut średnich 0,65–1,42 pp, H3/H4 bez zmian.
