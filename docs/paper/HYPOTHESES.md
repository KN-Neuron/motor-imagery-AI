# Hipotezy konfirmacyjne (ustalone 2026-12-02, przed runami na serwerze)

Cztery hipotezy główne, sześć testów, korekta Holma na całej rodzinie, α = 0,05. Liczy je
`scripts/confirmatory_tests.py` (faza `confirm` w `scripts/run_paper_night.sh`). Wszystkie pozostałe
porównania (normalizacja i EA, porównanie modeli, transfer PhysioNet → 2a/2b, pooled, 2 vs 4 klasy przez
ITR, koszt pisania, ablacja w szerokim paśmie, inne modele w H2 i H3) są opisowe: średnie z CI, bez
wniosków z p. Ten plik i konfiguracja są zamrażane tagiem `paper-frozen-*` przed runami (F10 w
`docs/paper/AUDIT.md`); zmiana po tagu wymaga nowego tagu i opisu w paperze.

Jednostka analizy: osoba (trafność uśredniona po seedach). Model główny w H2 i H3: EEGNet
(Lawhern i in. 2018, doi:10.1088/1741-2552/aace8c), wybrany przed runami.

| | Hipoteza | Runy | Test | Zbiory |
|---|---|---|---|---|
| H1 | Klasyfikator na samych kanałach EOG daje trafność powyżej losowej, czyli w 2a/2b jest informacja o klasie w sygnale oka. | `eog_control_loso` (cross-subject LOSO, 0,5-30 Hz, regresja logistyczna) | Wilcoxon jednostronny, trafność > 0,5 | 2a, 2b (2 testy) |
| H2 | Regresja EOG obniża trafność MI, czyli część wyniku bez regresji pochodzi z oka. | `session_bipolar3_no_eog` vs `session_bipolar3_regression_eog` (protokół sesyjny, 7-30 Hz, EEGNet) | Wilcoxon parowany jednostronny, none > regresja | 2a, 2b (2 testy) |
| H3 | Wycięcie 0-0,5 s po wskazówce kosztuje więcej w PhysioNet (cel z boku ekranu) niż w 2a/2b (wskazówka na środku). | spadek na osobę: `window0_*` (0-4 s) minus baza 0,5-4 s, cross-subject (PhysioNet 5 foldów, 2a/2b LOSO), EEGNet | Mann-Whitney jednostronny, spadek PhysioNet > spadek 2a+2b | PhysioNet vs 2a+2b (1 test) |
| H4 | Poziomy proxy oka (F7 - F8, 0,5-4 Hz, 0-4 s) dekoduje lewo/prawo lepiej niż ręce/nogi u tych samych osób. | `hands_feet_control`, `heog_lda` | Wilcoxon parowany jednostronny, lewo/prawo > ręce/nogi | PhysioNet (1 test) |

Wielkość efektu: średnia różnica trafności z 95% CI (przedział t na osobach, w H3 przedział Welcha) i
korelacja rangowo-dwuseryjna (Kerby 2014, doi:10.2466/11.IT.3.1).

## Kontrola zerowa (opisowa, dodana przed runami, tag `paper-frozen-v2`)

Faza `null` w `scripts/run_paper_night.sh`: te same protokoły (session 2a/2b, within PhysioNet 5 foldów,
LOSO 2a/2b, pooled) z etykietami treningowymi i walidacyjnymi losowo permutowanymi
(`run_unified.py --shuffle-train-labels`, CSP+LDA i EEGNet); etykiety testowe bez zmian. Oczekiwana
trafność = poziom losowy. `scripts/null_control_report.py` podaje średnią z 95% CI, odsetek osób powyżej
progu dwumianowego (oczekiwane ok. 5%) i dwustronny Wilcoxon względem 0,5. CI w całości powyżej 0,5 przy
p < 0,05 oznacza wyciek informacji z testu do treningu, wyboru modelu albo preprocessingu, a wtedy
pozostałe wyniki tego protokołu są niewiarygodne. Nie wchodzi do rodziny Holma.

**Zmiana po runie (2026-12-21, post-hoc, jawna).** Kryterium wyżej oznaczyło dwie z 16 komórek (CSP+LDA:
pooled PhysioNet 51,3%, LOSO 2b 52,0%). Po obejrzeniu wyników zmieniliśmy kryterium na trzy warunki naraz:
- poziom losowy = odsetek częstszej klasy w teście danej osoby (testy PhysioNet są lekko niezrównoważone,
  częstsza klasa daje 51,6%);
- korekta Holma na wszystkie komórki;
- nadwyżka dodatnia w każdym z 5 seedów, bo jedna permutacja jest wspólna dla wszystkich foldów seeda.

Pod nowym kryterium żadna komórka nie wskazuje wycieku. Oba kryteria są raportowane
(`null_control.csv`: `leak` i `leak_nominal`), a wynik starego kryterium jest zachowany w
`results/paper/null_control_prerun_criterion/`.

## Co wynik znaczy

- H1 i H2 razem odpowiadają na pytanie, czy w 2a/2b oko może zawyżać wynik. H1 bez H2: informacja o
  klasie w EOG jest, ale dekoder EEG jej nie używa (albo regresja jej nie usuwa).
- H3 testuje wyjaśnienie z PhysioNet (boczny bodziec i sakkada) na zbiorach z centralną wskazówką.
  Kierunek jednostronny wynika z tej hipotezy; spadek w PhysioNet jest już znany z eksploracji
  (`docs/results.md`), nowa jest tylko część 2a/2b i różnica.
- H4 jest jedynym testem tezy o oku w PhysioNet na danych, których nikt nie oglądał (runy 6, 10, 14).
  Wynik pozytywny wzmacnia tezę, ale nie dowodzi jej: F7 i F8 rejestrują też czołowe EEG.

## Ograniczenia mocy

W 2a i 2b jest po 9 osób. Najmniejsze możliwe p jednostronnego Wilcoxona to 1/512 ≈ 0,002; po Holmie
dla 6 testów pierwszy test musi mieć p < 0,0083, więc efekt musi wystąpić u prawie wszystkich 9 osób.
Brak istotności w H1 lub H2 nie znaczy braku efektu; raportujemy wtedy efekt z CI i wynik per osoba.

## Analizy dodane po runie (2026-12-21, post hoc)

Nie należą do rodziny konfirmacyjnej i nie zmieniają jej wyniku. Kod: `scripts/equivalence_tests.py`
(faza `equivalence`), wyniki: `results/paper/equivalence/`.

- **Równoważność (TOST, Schuirmann 1987, doi:10.1007/BF01068419; Lakens 2017,
  doi:10.1177/1948550617697177).** Margines ±2 pp ustalony po obejrzeniu wyników, więc raportujemy też
  granicę, przy której równoważność by zachodziła (największy moduł końca przedziału 90%), niezależną od
  wyboru marginesu. Liczona per porównanie (Holm na całej tabeli) i dla każdej decyzji po uśrednieniu
  różnic osoby po modelach i protokołach (Holm na tabeli decyzji).
- **Minimalny wykrywalny efekt** testów H1–H4 przy mocy 0,8 (t sparowany jako przybliżenie Wilcoxona),
  dla α = 0,05 i dla pierwszego kroku Holma (α/6).
- **Transfer PhysioNet → 2a/2b i protokół sesyjny wobec LOSO** na tych samych osobach (tabele
  `compare_transfer_*`). LOSO i transfer testują wszystkie próby osoby, protokół sesyjny tylko
  późniejszą sesję, więc zbiory testowe nie są identyczne.

## Rozszerzenie: Dreyer2023 (plan zapisany przed pobraniem danych, 2026-12-21)

Eksploracyjne względem `paper-frozen-v2`: osobna rodzina testów, nie zmienia wyniku H1–H4. Cel: H1
w 2a/2b ma 9 osób i za małą moc (minimalny wykrywalny efekt ok. 10 pp). Dreyer i in. 2023 (Sci Data
10:580, doi:10.1038/s41597-023-02445-z) to 87 osób z prawdziwym EOG (3 elektrody przy jednym oku).

Sprawdzone w artykule, ważne dla projektu:
- strzałka na środku ekranu od 0 do 1,25 s po wskazówce, potem pasek informacji zwrotnej;
- pasek jest po stronie zadania: w runach 1–2 (kalibracja, sham) zawsze po stronie instruowanej
  ręki, w runach 3–6 z klasyfikatora, tylko pozytywny.

Do 1,25 s bodziec jest więc centralny, jak w 2a/2b, a po 1,25 s jest boczny i związany z klasą, jak
w PhysioNet.

Dane i podział (ustalone teraz):
- **Osoby:** 80, czyli bez 7 wskazanych przez autorów jako zaszumione (A04, A09, A17, A29, A41, B78,
  B79). Wszystkie 87 tylko jako analiza wrażliwości.
- **Protokół główny:** w obrębie osoby, runy 1–2 → runy 3–6 (kalibracja, potem użycie, jak 2a T → E).
- **Protokół drugi (opisowy):** między osobami, N-LNSO, 5 foldów. Elektroda boczna EOG jest przy
  prawym oku w części A i przy lewym w części B, więc znak sygnału poziomego zmienia się między
  osobami. Dlatego EOG między osobami jest tylko opisowe.
- **Pasmo EOG:** 0,5–30 Hz.
- **Cechy i klasyfikator EOG:** jak w H1 (`src/eval/eog_control.py`).

Testy (jednostronne, Holm na rodzinie 4 testów, α = 0,05; jednostka = osoba, seedy uśrednione):

| | Hipoteza | Test |
|---|---|---|
| D1 | EOG-only powyżej losowego w oknie centralnym 0–1,25 s (odpowiednik H1) | Wilcoxon vs 0,5 |
| D2 | EOG-only powyżej losowego w oknie z paskiem 1,25–4 s (kontrola pozytywna) | Wilcoxon vs 0,5 |
| D3 | EOG-only lepszy w oknie 1,25–4 s niż 0–1,25 s | Wilcoxon sparowany |
| D4 | regresja EOG obniża trafność EEGNet (`bipolar3`, 7–30 Hz, 0,5–4 s; odpowiednik H2) | Wilcoxon sparowany, none > regresja |

Do D4 opisowo: TOST ±2 pp, CSP+LDA, TS+LR i ShallowNet, protokół między osobami. Trening jak
w runie pracy: 5 seedów, maks. 50 epok, patience 10, weight decay 1e-4.

Co wynik znaczy:
- D1 pozytywne: w danych z centralną wskazówką oko niesie informację o klasie, czyli to, czego H1
  przy 9 osobach nie rozstrzygnęło.
- D2 pozytywne przy negatywnym D1: test EOG wykrywa przeciek, kiedy bodziec jest boczny (kontrola
  czułości metody).
- D4: czy usunięcie oka zmienia dekodowanie EEG, gdy przeciek z paska istnieje.

### Dreyer2023: problem z regresją EOG i analizy post hoc (2026-12-21, po runie)

Wyniki planu (80 osób, `results/dreyer2023/tests/`):

| | efekt | 95% CI | p Holm |
|---|---|---|---|
| D1 EOG-only 0–1,25 s | 58,6% | 56,6–60,7% | 9·10⁻¹¹ |
| D2 EOG-only 1,25–4 s | 54,1% | 52,7–55,5% | 3·10⁻⁷ |
| D3 okno z paskiem > okno centralne | −4,5 pp (odwrotnie niż przewidywano) | | 1,0 |
| D4 EEGNet: none > regresja | +1,1 pp | 0,4–1,8 pp | 0,0009 |

Przy D4 regresja obniża też trafność pozostałych modeli o 3–8 pp, w obu protokołach.

Po runie sprawdziłem współczynniki regresji (`EOGRegression`, kanały FC3, CP3, FC4, CP4):
- maks. |współczynnik| wynosi 2,4–6,0 w Dreyer2023, wobec 0,04–0,07 w 2b i 0,2–0,3 w 2a;
- nie spadają do wartości fizjologicznych ani po filtrze górnoprzepustowym 0,5 Hz, ani w paśmie
  0,5–30 Hz, ani przy pochodnych bipolarnych EOG;
- kanały EEG mają u części osób szerokopasmowe artefakty (np. 50–140 µV/√Hz przy 2–10 Hz), wspólne
  z kanałami okołoocznymi;
- regresja usuwa je razem z sygnałem: moc FC3−CP3 w 7–30 Hz spada do 11–85%;
- spadek trafności po regresji nie koreluje z trafnością EOG-only danej osoby (|ρ| ≤ 0,21).

**Wniosek:** w tym zbiorze regresja EOG nie jest korektą oka, więc D4 i spadki 3–8 pp nie mówią nic
o przecieku. Dodane opcje: `eog_fit_highpass` (domyślnie brak, jak dotąd) i `eog_derivation:
bipolar` (Dreyer2023).

Analizy dodane po runie (opisowe), żeby sprawdzić, czy D1 to oko, a nie wspólna referencja:
- EOG-only na pochodnych bipolarnych (VEOG, HEOG; referencja się znosi), w obu oknach i między osobami;
- przebieg w czasie: EOG-only bipolarny w oknach 0,25–1 s od 0 do 4 s. Szczyt ok. 0,2–0,5 s po
  strzałce wskazywałby na sakkadę.

Zastrzeżenie do D3: okna mają różną długość (1,25 s i 2,75 s), a cechy to wariancja i średnia
w oknie, więc krótkie zdarzenie (sakkada) waży więcej w krótszym oknie.

Wyniki post hoc (EOG-only, VEOG i HEOG, kalibracja → online, 80 osób):
- **Pochodne bipolarne, okno 0–1,25 s:** 56,9% (CI 55,0–58,8%) przy filtrze zero-fazowym i 62,1%
  (59,8–64,6%) przy filtrze przyczynowym. D1 nie wynika ze wspólnej referencji.
- **Przebieg w czasie, filtr przyczynowy:** 49–50% przed strzałką i do 0,25 s po niej, 63–64%
  w 0,25–0,75 s (opóźnienie sakkady), 54–56% w 0,75–1,25 s, 60–61% w 1,25–2 s (po pojawieniu się
  paska), 52–54% po 2 s.
- **Filtr zero-fazowy** daje 57–63% już przed strzałką. To artefakt: jądro filtra 0,5–30 Hz ma 6,6 s
  i rozmazuje sakkadę w obie strony w czasie.

Konsekwencja dla H3: domyślny filtr EEG (7–30 Hz, jądro 1,65 s) też jest zero-fazowy, więc wycięcie
0–0,5 s nie musi usuwać śladu sakkady z okna 0,5–4 s. To możliwe wyjaśnienie wyniku zerowego H3,
do sprawdzenia filtrem przyczynowym (`causal: true`).

### H1 i H3 z filtrem przyczynowym (post hoc, 2026-12-21)

Powód: filtr zero-fazowy rozmazuje sygnał w czasie (Dreyer2023 powyżej). Te same analizy z filtrem
minimalnofazowym (`scripts/run_h1_causal.sh`, `scripts/run_h3_causal.sh`, wyniki
`results/h1_causal`, `results/h3_causal`). Wyniki nie zastępują testów konfirmacyjnych: są analizą
wrażliwości, a p-wartości nie są skorygowane na rodzinę.

| | filtr zero-fazowy (plan) | filtr przyczynowy |
|---|---|---|
| H1 2a, EOG-only LOSO 0,5–4 s | 59,1%, p = 0,051 | 66,0% (CI 58,4–73,6), 9/9 osób > 50%, p = 0,002 |
| H1 2b | 48,2%, p = 0,88 | 54,9% (CI 48,5–61,3), p = 0,15 |
| H3, różnica spadków PhysioNet − BCI IV (EEGNet) | +0,35 pp, p = 0,28 | +0,9 pp (CI −0,2…2,0), p = 0,10 |

Przebieg EOG-only w czasie (LOSO, filtr przyczynowy):
- 2a: 50–51% przed wskazówką, 54% w 0–0,25 s, 73% w 0,25–0,5 s, potem 61–73% do 4 s;
- 2b: 50% przed wskazówką, ok. 60% po 0,25 s, zaszumione przy 9 osobach;
- z filtrem zero-fazowym już przed wskazówką jest 54–56%.

Wnioski:
- W 2a wzrok niesie informację o klasie od ok. 0,25 s po centralnej strzałce, jak w Dreyer2023.
  Filtr zero-fazowy osłabiał ten wynik, bo mieszał okno z sąsiednimi próbami.
- H3 pozostaje zerowe także z filtrem przyczynowym. Okno 0–4 s zamiast 0,5–4 s zmienia trafność
  o −1,7 do +2,9 pp w każdym zbiorze. W paśmie 7–30 Hz na trzech kanałach bipolarnych pierwsze pół
  sekundy po wskazówce prawie nic nie wnosi, niezależnie od filtra.

### ICA jako druga metoda usuwania oka (post hoc, 2026-12-21)

Powód: regresja EOG nie przechodzi kontroli jakości w Dreyer2023 (159 ze 160 rekordów ma
współczynnik > 1, `scripts/eog_regression_qc.py`), więc porównanie z regresją nie mówi tam nic o oku.
Metoda `ica_eog` (`src/datasets/eog.py`):
- FastICA na EEG sesji, dopasowana na kopii 1–40 Hz;
- bez 2-sekundowych segmentów o amplitudzie ponad 5× mediany;
- składowe wybrane przez korelację z kanałami EOG (MNE `find_bads_eog`; w Dreyer2023 bipolarne
  VEOG/HEOG);
- wymaga ≥ 16 kanałów EEG, więc bez 2b.

Run: `scripts/run_ica_eog.sh`, protokół sesyjny, 7–30 Hz, bipolar3, wyniki w `results/ica_eog`.
Usunięte składowe: 1–3 na rekord.

| zbiór | brak usuwania → ICA (5 modeli) | równoważność ±2 pp (TOST, Holm na 10) | regresja dla porównania |
|---|---|---|---|
| 2a (9 osób) | −0,1 do +0,8 pp, wszystkie CI obejmują 0 | EEGNet tak (granica 0,7 pp); pozostałe nierozstrzygnięte przy 9 osobach | −1,0 do +2,4 pp |
| Dreyer2023 (80) | −0,7 do +0,2 pp | wszystkie 5 modeli (granica 0,4–1,4 pp, p_holm ≤ 0,006) | −1,1 do −7,3 pp |

Wnioski:
- Usunięcie oka metodą, która w Dreyer2023 działa poprawnie, nie zmienia trafności EEG o więcej niż
  1,4 pp.
- Spadek o 3–8 pp z regresją był więc efektem złej regresji, nie utratą informacji ocznej.
- Wynik H2 z 2a/2b (regresja nie obniża trafności) potwierdza się drugą metodą.
- Oko niesie informację o klasie (D1, H1 z filtrem przyczynowym), ale dekodery EEG w 7–30 Hz na
  kanałach ruchowych z niej praktycznie nie korzystają. Zgadza się to z testem warunkowym: EOG
  dodaje informację ponad EEG u 41–44 z 80 osób.

### Wzorce przestrzenne dekoderów (post hoc, 2026-12-21)

`scripts/spatial_patterns.py`, wyniki `results/spatial_patterns`, METHODS 5.7, notebook 3.11c.
Wzorce aktywacji (Haufe i in. 2014) dwóch modeli liniowych na wszystkich kanałach: średnie
amplitudy w 8 przedziałach czasu + LDA oraz CSP + LDA. Modele uczone na wszystkich osobach naraz,
trafność z 5-krotnej walidacji po osobach.

| zbiór, warunek | średnie ampl.: trafność, największe wagi | CSP: trafność, największe wagi |
|---|---|---|
| PhysioNet 0,5–45 Hz, 0–4 s („84%”) | 76%; T9, FT7, F7, T7 | 56%; F7, FT7, AF7 |
| PhysioNet 7–30 Hz, 0,5–4 s | 53% | 62%; CP4, CP6, C4, C3 |
| Dreyer2023 0,5–45 Hz, 0,5–4 s | 70%; FC5, FC6, C5, C6 | 52% |
| Dreyer2023 0,5–45 Hz, ICA | 60% | 53% |
| Dreyer2023 7–30 Hz | 53% | 64%; C4, C3, CP4, CP3 |

Wnioski:
- W konfiguracji „84%” prosty model liniowy patrzy na skrajne kanały czołowo-boczne, czyli tam,
  gdzie dochodzi poziomy ruch oczu. W 7–30 Hz CSP patrzy na korę ruchową.
- W Dreyer2023 ICA obniża trafność modelu na średnich amplitudach z 69,8% do 59,6%: różnica
  10,2 pp (CI 8,1–12,4), p = 5·10⁻¹³, 80 osób. To pierwszy bezpośredni dowód w tym projekcie, że
  szerokopasmowy dekoder międzyosobowy korzysta z oka. Wcześniejsze dowody były pośrednie (EOG-only,
  okno, hands/feet).
- W 2a model na średnich amplitudach osiąga 65% (0,5–45 Hz), a regresja EOG zmienia to o 2,9 pp
  (CI −4,9…10,7, 9 osób): nierozstrzygnięte.
- Wskaźnik udziału kanałów czołowych ustalony przed analizą okazał się mało czuły (sygnał jest na
  krawędziach bocznych, a nie z przodu na linii środkowej); nie jest interpretowany.

### Przegląd kandydatów na dodatkowe zbiory (TODO 5.1)

Sprawdzone po opisach w MOABB i w artykułach źródłowych, bez pobierania danych (poza Dreyer2023):

| zbiór | osoby | decyzja | powód |
|---|---|---|---|
| Dreyer2023 | 87 (80 po wykluczeniach autorów) | użyty | prawdziwe EOG (3 kanały), centralna strzałka, sesja kalibracyjna i online, CC BY 4.0 |
| Lee2019 (OpenBMI) | 54 | odrzucony | brak kanałów EOG |
| Cho2017 | 52 | odrzucony | brak EOG, jedna sesja |
| Shin2017A | 29 | odrzucony | dane w MOABB po usunięciu EOG przez ICA |
| Liu2024 | – | odrzucony | pacjenci po udarze, dane już przetworzone |
| Stieger2021 | 62, 7–11 sesji | bez EOG; kandydat tylko do H4 | sprawdzony plik S39 sesja 3 (md5 zgodne z figshare): 62 kanały EEG (z Fp1, Fp2, F7, F8, FT7, FT8, CB1, CB2), żadnego EOG. Kursor sterowany online do celów na brzegach ekranu; w każdej sesji bloki lewo/prawo, góra/dół i 2D, 450 prób, zapisana pozycja kursora. 377 GB, 1000 Hz, CC BY-NC 4.0 |

## Stieger2021: plan zapisany przed analizą danych (2026-12-22)

Zbiór: Stieger, Engel i He 2021, Sci Data 8:98, doi:10.1038/s41597-021-00883-1 (figshare 13123148,
CC BY-NC 4.0). 62 osoby, 62 kanały EEG, brak EOG. Używamy **tylko sesji 1** każdej osoby. Przed
zapisaniem planu obejrzano strukturę jednego pliku (S39, sesja 3: nazwy kanałów, pola prób), bez
żadnych analiz.

Projekt próby: cel pojawia się na brzegu ekranu w chwili −2 s, kursor rusza w chwili 0 i jest
sterowany online przez moc alfa nad C3/C4. Bloki: lewo/prawo (LR: wyobrażenie lewej / prawej ręki,
cel z lewej / prawej) i góra/dół (UD: obie ręce / spoczynek, cel u góry / u dołu); bloki 2D pomijamy.
Analizujemy **okno −2…0 s**: cel jest widoczny, kursora jeszcze nie ma. Po chwili 0 oczy śledzą kursor
sterowany przez EEG, więc informacja oczna byłaby skutkiem dekodowania, a nie jego źródłem.

Przetwarzanie: próby z `artifact == 0`, okno −2…0 s, kanały oznaczone jako zaszumione
(`chaninfo.noisechan`) interpolowane, resampling do 160 Hz, z-score per osoba i kanał. W plikach próby
są zapisane osobno (sklejone bez przerw międzypróbowych), więc **pasmo 0,5–4 Hz z H4 nie jest możliwe**
bez filtrowania przez sklejenia. Zamiast niego od każdej próby odejmujemy średnią z pierwszych 0,1 s
(przed możliwą sakkadą), a średnie w 8 przedziałach czasu działają jak filtr dolnoprzepustowy.
Ewaluacja jak w H4: między osobami, N-LNSO 5 foldów, trafność per osoba.

Testy (jednostronne Wilcoxony per osoba, Holm na S1–S2):
- **S1 (powtórzenie H4).** Poziomy wskaźnik oka F7 − F8 (`heog_lda`) dekoduje LR lepiej niż UD.
- **S2.** Pionowy wskaźnik oka, średnia Fp1, Fpz, Fp2 w 8 przedziałach + LDA, dekoduje UD lepiej niż LR.
  Zastrzeżenie: zależy od referencji, której opis zbioru nie podaje.

Opisowo, bez testu w rodzinie:
- **S3.** Model na 22 kanałach ruchowych (`ts_lr`, `COMMON22`, 7–30 Hz w obrębie okna) w obu blokach.
- **S4.** Przebieg w czasie wskaźnika poziomego w oknach 0,25 s od −2 s: przed sakkadą
  (−2…−1,75 s) oczekiwany poziom losowy.

Przewidywania: S1 tak, jeśli boczny cel wywołuje sakkadę w stronę celu (jak w PhysioNet); S2 słabsze
niż S1 z powodu referencji. Brak S1 przy 62 osobach osłabiłby interpretację H4.

### Stieger2021: wyniki (2026-12-22)

62 osoby, sesja 1, okno −2…0 s (cel widoczny, bez kursora), N-LNSO między osobami.
`scripts/run_stieger_control.py`, wyniki `results/stieger2021/`.

| model | lewo/prawo | góra/dół |
|---|---|---|
| poziomy wskaźnik oka F7 − F8 (`heog_lda`) | 60,1% (CI 58,6–61,6) | 49,1% (47,9–50,3) |
| pionowy wskaźnik Fp1, Fpz, Fp2 (`veog_lda`) | 55,1% (53,8–56,4) | 51,8% (50,6–52,9) |
| 22 kanały ruchowe, 7–30 Hz (`ts_lr`) | 51,3% (50,4–52,1) | 49,1% (48,2–49,9) |

- **S1 potwierdzone:** F7 − F8 dekoduje lewo/prawo o 11,0 pp lepiej niż góra/dół (CI 9,2–12,8),
  korelacja rangowa 0,97, p_holm < 10⁻¹⁰. To powtórzenie H4 na 62 osobach z innego laboratorium.
- **S2 niepotwierdzone (odwrotnie):** wskaźnik pionowy dekoduje lewo/prawo lepiej niż góra/dół.
  Kanały Fp przy nieznanej referencji niosą też poziomy ruch oczu; pionowego ruchu nie da się tu
  odróżnić bez EOG.
- **S3:** model ruchowy między osobami jest w oknie wskazówki na poziomie losowym, więc 60% wskaźnika
  oka nie pochodzi z wyobrażenia ruchu odbitego w kanałach czołowych.
- **S4:** w pierwszych 0,25 s po pojawieniu się celu 50,5%, potem stopniowy wzrost do 59–60%
  w ostatniej sekundzie przed ruszeniem kursora; w bloku góra/dół cały czas 49–50%. Uśrednione
  w osobach i próbach: wzrost odpowiada sakkadzie do bocznego celu w zmiennym czasie po jego
  pojawieniu się.

### EEG w czasie i w pasmach (TODO 5.2, post hoc, 2026-12-22)

`scripts/eeg_time_band.py`, wyniki `results/eeg_time_band/`. Bipolar3, csp_lda_k2 i ts_lr, protokoły
z głównej analizy (sesyjny dla 2a, 2b, Dreyer2023; N-LNSO dla PhysioNet), 7–30 Hz, okna 0,5 s.

Przebieg w czasie (filtr przyczynowy, ts_lr):

| zbiór | −0,5…0 s | 0…0,5 s | 0,5…1 s | 1…1,5 s | 3,5…4 s |
|---|---|---|---|---|---|
| PhysioNet | 52,1% | 57,0% | 62,2% | 59,1% | 54,8% |
| 2a | 49,6% | 54,7% | 67,9% | 67,2% | 52,5% |
| 2b | 51,2% | 52,3% | 67,6% | 69,7% | 62,9% |
| Dreyer2023 | 49,9% | 53,1% | 56,3% | 56,1% | 54,8% |

- Szczyt EEG przypada na 0,5–1,5 s we wszystkich zbiorach. Filtr zero-fazowy daje prawie te same
  liczby; w 7–30 Hz rozmycie (±0,8 s) nie zmienia obrazu przebiegu EEG.
- **Przed wskazówką** EEG jest na poziomie losowym w 2a, 2b i Dreyer2023, ale **nie w PhysioNet:
  52,1%, p_holm = 0,03** (oba modele).
- Wyjaśnienie: w runach PhysioNet klasa kolejnej próby jest **przeciwna niż poprzedniej w 75,5%
  przypadków** (4407 par kolejnych prób; 2a: 56%, Dreyer2023: 57%). Klasa jest więc częściowo
  przewidywalna przed wskazówką z poprzedniej próby, przez jej ślad w EEG albo oczekiwanie badanego
  (także oczekiwanie wzrokowe: osoba może spojrzeć na stronę następnego celu przed jego pokazaniem).
  To dodatkowe źródło informacji niezwiązanej z wyobrażeniem ruchu w PhysioNet; wymaga opisu
  w Methods i Discussion.

Pasma (okno 0,5–4 s, TS+LR; usuwanie oka: regresja w 2a/2b, ICA w Dreyer2023):

| zbiór | delta | theta | mu | beta | gamma |
|---|---|---|---|---|---|
| PhysioNet | 51,3 | 53,6 | 61,7 | 63,0 | 55,6 |
| 2a bez / z usuwaniem | 56,2 / 55,0 | 60,0 / 59,5 | 70,1 / 69,4 | 68,8 / 69,3 | 55,8 / 54,2 |
| 2b bez / z usuwaniem | 57,6 / 52,5 | 55,9 / 56,0 | 77,3 / 77,4 | 77,1 / 77,6 | 62,9 / 62,2 |
| Dreyer2023 bez / z ICA | 53,9 / 51,5 | 53,7 / 52,2 | 62,1 / 61,4 | 59,8 / 59,5 | 52,5 / 51,3 |

- Mu i beta niosą większość informacji i nie zależą od usuwania oka (różnice < 1 pp).
- Delta traci na usuwaniu oka: Dreyer2023 −2,4 pp (CI 1,3–3,6, p_holm = 0,011), 2b −5,0 pp
  (nieistotne przy 9 osobach). Tam leży sygnał oka.
- Gamma 51–56%, poza 2b (63%); usuwanie oka jej nie zmienia, więc to nie potencjał sakkadowy
  (mięśnie albo wysoka beta; bez EMG nierozstrzygnięte).

### Naprzemienność klas w PhysioNet: plan kontroli (post hoc, zapisany przed analizą, 2026-12-22)

Problem: w runach PhysioNet klasa kolejnej próby jest przeciwna niż poprzedniej w ~75% par. Model,
który rozpoznaje klasę **poprzedniej** próby (ślad w EEG, wzrok pozostawiony po stronie poprzedniego
celu) i odwraca ją, dostaje część trafności bez informacji o bieżącej próbie. Pytanie: czy to
zawyża wyniki PhysioNet, w tym konfigurację „84%”. `scripts/class_alternation.py`, wyniki
`results/class_alternation/`.

Para kolejnych prób = dwie próby tego samego runu z kolejnymi numerami (w 2a pary przerwane próbą
stopy lub języka i próby odrzucone nie liczą się). Próba „naprzemienna” ma klasę inną niż poprzednia,
„powtórzona” taką samą.

- **A0 (opis):** P(ta sama klasa co poprzednia) na osobę i zbiór; trafność strategii „odwróć
  poprzednią klasę” = 1 − P.
- **A1:** EEG w oknie −0,5…0 s (filtr przyczynowy, bipolar3, csp_lda_k2 i ts_lr, protokoły z 5.2)
  rozpoznaje klasę poprzedniej próby powyżej 50%. Jednostronny test powyżej poziomu losowego, Holm
  w rodzinie (zbiór × model). Opisowo: przebieg w czasie (−0,5…4 s) klasy bieżącej i poprzedniej
  na tych samych próbach.
- **A2:** w wynikach PhysioNet trafność na próbach naprzemiennych > na powtórzonych (jednostronny
  sparowany Wilcoxon po osobach, Holm w rodzinie). Wyniki: główny bipolar3 (N-LNSO,
  `results/paper/within_bipolar3_highpass_physionet`, 5 modeli, 5 ziaren) oraz konfiguracja „84%”
  (64 kanały, 0,5–45 Hz, 0–4 s, N-LNSO; binned-mean LDA, csp_lda_k2, ts_lr). Model bez wpływu
  poprzedniej próby ma obie trafności równe.
- Miara skutku: trafność zrównoważona względem przejść = średnia trafności na próbach naprzemiennych
  i powtórzonych (próby obu typów ważą po połowie, jak przy losowej kolejności klas). Zawyżenie =
  trafność surowa − zrównoważona, na tych samych próbach.

### Naprzemienność klas: wyniki (2026-12-22)

A0, P(ta sama klasa co poprzednia próba), pary kolejnych prób w runie:

| zbiór | osoby | pary | P(ta sama) | strategia „odwróć poprzednią” |
|---|---|---|---|---|
| PhysioNet | 105 | 4407 | 0,245 (0,12–0,38) | 75,5% |
| 2a | 9 | 1176 | 0,432 | 56,8% |
| 2b | 9 | 6475 | 0,496 | 50,4% |
| Dreyer2023 | 80 | 18634 | 0,427 | 57,3% |

A1, klasa poprzedniej próby z EEG przed wskazówką (−0,5…0 s, filtr przyczynowy, bipolar3):

| zbiór | csp_lda_k2 | ts_lr | p_holm (ts_lr) |
|---|---|---|---|
| PhysioNet | 53,6% | 54,4% | < 0,001 |
| 2a | 58,6% | 58,2% | 0,035 |
| 2b | 51,9% | 52,5% | 0,059 |
| Dreyer2023 | 51,4% | 51,3% | 0,059 |

- **A1 potwierdzona w PhysioNet i 2a.** Ślad poprzedniej próby jest w EEG jeszcze przed kolejną
  wskazówką (w 2a prawdopodobnie odbicie beta po wyobrażeniu; przerwa między próbami jest krótka).
- Trafność klasy bieżącej przed wskazówką w PhysioNet (52,4%) wynika w całości z tego śladu
  i naprzemienności: 0,755 · 54,4% + 0,245 · 45,6% = 52,3%. W 2a (9 osób, słabsza
  naprzemienność) klasa bieżąca przed wskazówką ma 46%; kierunek się zgadza, wielkość nie jest
  rozstrzygnięta. Wyjaśnia to wynik PhysioNet przed wskazówką z 5.2.
- Po wskazówce klasa poprzednia „dekoduje się” na 55–56% w PhysioNet tylko dlatego, że jest
  odwrotnością bieżącej w 75% (0,755 · 62,6% + 0,245 · 37,4% = 56,4%).

A2, trafność na próbach naprzemiennych vs powtórzonych (PhysioNet, N-LNSO, 105 osób):

| konfiguracja | model | surowa | naprzemienne | powtórzone | zrównoważona | zawyżenie (CI) |
|---|---|---|---|---|---|---|
| bipolar3 7–30 Hz 0,5–4 s | csp_lda_k2 | 63,1 | 63,2 | 63,1 | 63,2 | −0,04 (−0,9…0,8) pp |
| | ts_lr | 63,4 | 63,5 | 63,7 | 63,6 | −0,2 (−1,0…0,6) pp |
| | fbcsp_mu_beta | 59,2 | 59,9 | 57,1 | 58,5 | +0,7 (−0,2…1,5) pp |
| | eegnet | 65,2 | 65,7 | 63,4 | 64,5 | +0,6 (−0,1…1,3) pp |
| | shallow | 64,0 | 64,6 | 62,4 | 63,5 | +0,5 (−0,1…1,2) pp |
| „84%”: 64 kan., 0,5–45 Hz, 0–4 s | binned-mean LDA | 76,1 | 73,7 | 83,6 | 78,6 | −2,5 (−3,3…−1,7) pp |
| | csp_lda_k2 | 50,7 | 50,3 | 51,6 | 51,0 | −0,3 pp |
| | ts_lr | 62,6 | 62,2 | 63,2 | 62,7 | −0,1 pp |

- **A2 nie potwierdzona** (wszystkie p_holm ≥ 0,46). Naprzemienność **nie zawyża** wyników MI
  w PhysioNet: zawyżenie poniżej 1 pp, wszystkie przedziały obejmują 0. Wyniki główne stoją.
- **Model oka w konfiguracji „84%” działa odwrotnie:** na próbach powtórzonych 83,6%, na
  naprzemiennych 73,7% (różnica 10,0 pp, CI 6,8–13,1, dwustronny Wilcoxon p = 9·10⁻⁸, 76 z 105 osób).
  Gdy cel zmienia stronę, początek okna (od 0 s) nadal niesie położenie oka z poprzedniej próby
  i myli model; gdy strona się powtarza, ten sam ślad mu pomaga. To kolejny, niezależny dowód, że
  ten model czyta położenie wzroku (wolny sygnał, który przenosi się między próbami), a nie
  wyobrażenie ruchu. Przy kolejności losowej (zrównoważona) miałby 78,6% zamiast 76,1%.

Uzupełnienie planu A2 (przed wynikiem): do konfiguracji „84%” dochodzi EEGNet (ziarna 0–2, trening
jak w głównych runach: 50 epok, patience 10, weight decay 1e-4), bo to on dał pierwotne ~84%
(`results/legacy_wideband`, 83,5%). Test w tej samej rodzinie Holma co reszta A2.

### Wrażliwość na podział na foldy (TODO 5.11, plan przed analizą, 2026-12-22)

N-LNSO losuje przydział osób do 5 foldów jednym ziarnem (`split_seed = 0` we wszystkich runach).
Sprawdzamy, czy liczby i wnioski zależą od tego losowania: ziarna podziału 0–9, ziarno treningu 0.
`scripts/split_sensitivity.py`, wyniki `results/split_sensitivity/`. Tylko PhysioNet i Stieger2021
używają N-LNSO; 2a, 2b i Dreyer2023 mają podział sesyjny albo LOSO, bez losowania.

- **Średnie grupowe** PhysioNet bipolar3 7–30 Hz 0,5–4 s (csp_lda_k2, ts_lr, eegnet) i „84%”
  (binned-mean LDA, ts_lr): rozrzut średniej między ziarnami (min–max, SD) na tle 95% CI po osobach.
  Kryterium (ustalone teraz): wniosek stabilny, jeśli rozrzut min–max średniej < 2 pp.
- **Na osobę:** SD trafności osoby między ziarnami (część wariancji per osoba, która pochodzi z doboru
  osób treningowych, a nie z danych testowych).
- **H3 i H4 przy każdym ziarnie:** H3 (EEGNet, spadek PhysioNet z okna 0–4 s na 0,5–4 s vs 2a/2b;
  część 2a/2b z LOSO bez zmian) i H4 (heog_lda, left/right vs hands/feet, 0,5–4 Hz, 0–4 s).
  Wniosek stabilny, jeśli decyzja (istotne / nieistotne przy p < 0,05 bez korekty i przy
  najostrzejszym progu Holma w rodzinie głównej, 0,05/6) jest taka sama przy wszystkich 10 ziarnach.

### Naprzemienność klas: EEGNet w konfiguracji „84%” (2026-12-22)

EEGNet, 64 kanały, 0,5–45 Hz, 0–4 s, N-LNSO, ziarna 0–2: **83,0%**, czyli pierwotne ~84%
odtworzone w nowym pipeline. Próby powtórzone 88,6%, naprzemienne 81,1% (różnica 7,5 pp, CI 4,8–10,2,
dwustronny Wilcoxon p = 8·10⁻⁷, 68 ze 105 osób); zrównoważona 84,8%, zawyżenie −1,8 pp (CI −2,6…−1,1).
A2 (jednostronnie naprzemienne > powtórzone) niepotwierdzona, p_holm = 1. Ten sam wzorzec co u
modelu liniowego na średnich amplitudach: model „84%” korzysta z położenia wzroku, które przenosi
się z poprzedniej próby, a naprzemienność klas w PhysioNet obniża, a nie zawyża jego wynik.

### Wrażliwość na podział na foldy: wyniki (2026-12-22)

PhysioNet, ziarna podziału 0–9, ziarno treningu 0 (`results/split_sensitivity/`):

| ustawienie | model | średnia | min–max | rozrzut | ½ CI po osobach | SD osoby między podziałami (mediana) |
|---|---|---|---|---|---|---|
| bipolar3 7–30 Hz 0,5–4 s | csp_lda_k2 | 62,9% | 62,5–63,4 | 0,85 pp | 2,4 pp | 1,8 pp |
| | ts_lr | 63,1% | 62,8–63,5 | 0,70 pp | 2,5 pp | 1,8 pp |
| | eegnet | 65,0% | 64,6–65,9 | 1,27 pp | 2,8 pp | 3,2 pp |
| bipolar3 7–30 Hz 0–4 s | eegnet | 65,9% | 65,4–66,3 | 0,85 pp | 2,6 pp | 3,1 pp |
| „84%” 64 kan. 0,5–45 Hz 0–4 s | śr. amplitud LDA | 76,5% | 76,0–77,4 | 1,42 pp | 2,4 pp | 3,3 pp |
| | ts_lr | 61,5% | 60,9–62,3 | 1,33 pp | 2,1 pp | 5,3 pp |
| H4: F7−F8 0,5–4 Hz 0–4 s | lewo/prawo | 77,1% | 76,8–77,4 | 0,65 pp | 2,3 pp | 1,6 pp |
| | ręce/stopy | 49,9% | 49,3–50,7 | 1,35 pp | 1,5 pp | 5,4 pp |

- **Kryterium spełnione:** rozrzut średniej między podziałami wynosi 0,65–1,42 pp, wszędzie
  < 2 pp i mniej niż połowa przedziału ufności po osobach. Wyniki grupowe nie zależą od losowania
  foldów.
- **H4 istotna przy każdym z 10 ziaren:** efekt 26,7–28,1 pp, p ≤ 2·10⁻¹⁸ (próg 0,05/6). Przy ziarnie 0
  wynik jest identyczny z testem konfirmacyjnym (27,64 pp), co potwierdza zgodność kodu.
- **H3 nieistotna przy każdym ziarnie:** efekt −0,5…+0,3 pp, p = 0,15–0,82.
- Trafność pojedynczej osoby zmienia się między podziałami o ok. 2–5 pp (SD), więcej przy EEGNet
  i przy klasach słabo dekodowanych. Wyniki per osoba trzeba czytać z tym rozrzutem.
