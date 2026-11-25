# Klasyfikacja wyobrażonego ruchu lewej i prawej ręki z EEG u nowych osób

Projekt z eksploracji danych (przedmiot "Hurtownie i eksploracja danych", Politechnika Wrocławska)

Autor: Grzegorz Szczepanek. Projekt powstał w KN Neuron.
**[DO UZUPEŁNIENIA]** numer indeksu, grupa, prowadzący, data, skład zespołu projektowego.

Liczby pochodzą z [`results.md`](results.md) (pełny bieg od zera, 2026-10-10). Fragmenty oznaczone **[DO UZUPEŁNIENIA]** wymagają dopisania lub policzenia.

## 1. Cel

Klasyfikacja nadzorowana, binarna: na podstawie kilku sekund sygnału EEG rozpoznać, czy osoba wyobraża sobie ruch lewej, czy prawej pięści. Model ma działać na osobach, których nie widział w treningu. Poziom losowy to 50%.

Pytania badawcze:

1. Czy wynik około 84% z pierwszej wersji pipeline'u odtwarza się przy ocenie na wszystkich osobach?
2. Z jakiego sygnału ten wynik pochodzi?
3. Jaką dokładność da się uzyskać po usunięciu wpływu ruchów oczu i który algorytm jest najlepszy?
4. Czy strojenie hiperparametrów poprawia wynik?

## 2. Dane

Zbiór [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (EEGMMIDB), zarejestrowany systemem BCI2000 (Schalk i in. 2004, [doi:10.1109/TBME.2004.827072](https://doi.org/10.1109/TBME.2004.827072)).

| Cecha | Wartość |
|---|---|
| Osoby | 109, w analizie 106 |
| Kanały | 64 EEG, brak kanału EOG |
| Częstotliwość próbkowania | 160 Hz |
| Wyobrażenie ruchu (główne zadanie) | przebiegi R04, R08, R12, znaczniki T1 i T2 |
| Ruch wykonany (porównanie) | przebiegi R03, R07, R11 |
| Liczba prób | około 45 na osobę |
| Klasy | lewa pięść, prawa pięść |

Jednym obiektem (próbą) jest macierz kanały × czas wycięta po bodźcu.

**Wykluczenia.** W głównych eksperymentach (`exclude: none`) odpadają osoby, których nagrania nie mają 160 Hz. W pierwszym benchmarku dodatkowo wykluczono osobę 089 (N = 105), którą literatura wskazuje jako błędnie oznaczoną (Köllőd i in. 2023, [arXiv:2302.08797](https://arxiv.org/abs/2302.08797); nie zweryfikowałem tego w tekście pracy). **[DO UZUPEŁNIENIA]** potwierdzić z logów listę trzech odrzuconych osób i uzasadnić pozostawienie osoby 089 w wynikach z N = 106.

### 2.1 Eksploracyjna analiza danych

**[DO UZUPEŁNIENIA]** wykresy i tabele z własnej analizy:

- liczba prób na osobę i na klasę (balans klas),
- przykładowy sygnał surowy i po filtracji,
- widmo mocy (PSD) na kanałach C3 i C4 dla obu klas,
- średni przebieg F7 minus F8 dla obu klas (motywacja do rozdziału 6.2),
- rozkład dokładności po osobach.

Punkt wyjścia: [`notebooks/brain_board_EDA.ipynb`](../notebooks/brain_board_EDA.ipynb) (sprawdzić autorstwo i aktualność przed użyciem).

## 3. Przygotowanie danych

Kolejność kroków (kod: [`src/eval/data.py`](../src/eval/data.py), [`src/data/preprocessing.py`](../src/data/preprocessing.py)):

1. Wybór kanałów.
2. Filtr pasmowoprzepustowy FIR (MNE-Python) na sygnale ciągłym.
3. Wycięcie okna czasowego względem bodźca.
4. Regresja kanałów czołowych (zastępcze EOG): osobno dla każdej osoby usuwana jest liniowa projekcja kanałów Fp1, Fp2, AF7, AF8, F7, F8 z kanałów ruchowych, po czym kanały czołowe są odrzucane.
5. Normalizacja osobno dla każdej osoby.

Kroki 4 i 5 nie korzystają z etykiet ani z danych innych osób.

Ustawienie główne: 21 kanałów nad korą ruchową (FC, C, CP), pasmo 7-30 Hz (rytmy mu i beta), okno 0,5-4 s po bodźcu.

| Normalizacja | Opis |
|---|---|
| none | brak |
| zscore | z-score dla każdego kanału i osoby |
| EA | Euclidean Alignment (He i Wu 2020, [doi:10.1109/TBME.2019.2913914](https://doi.org/10.1109/TBME.2019.2913914)) |
| EMS | wykładnicza standaryzacja krocząca (Schirrmeister i in. 2017, [doi:10.1002/hbm.23730](https://doi.org/10.1002/hbm.23730)) |

## 4. Algorytmy

| Algorytm | Opis | Ustawienia domyślne |
|---|---|---|
| CSP + LDA | filtry przestrzenne maksymalizujące różnicę wariancji między klasami, logarytm wariancji, liniowa analiza dyskryminacyjna | 6 komponentów, kowariancja Ledoit-Wolf |
| TS + LR | macierze kowariancji, rzut na przestrzeń styczną (geometria Riemanna), regresja logistyczna | kowariancja OAS, C = 1 |
| EEGNet (Lawhern i in. 2018, [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c)) | mała sieć konwolucyjna: filtry czasowe, przestrzenne i separowalne | f1 = 8, d = 2, jądro czasowe 80, dropout 0,5 |
| EEGNet max-norm | jak wyżej, z ograniczeniem normy wag | 1,0 i 0,25 |
| ShallowConvNet (Schirrmeister i in. 2017) | płytka sieć konwolucyjna (braindecode) | 40 filtrów, dropout 0,5 |
| Deep ConvNet (jak wyżej) | głęboka sieć konwolucyjna (braindecode), tylko w pierwszym benchmarku | domyślne |
| EEGNet-Transformer | przestrzenne EEGNet z warstwami transformera | 2 warstwy, dropout 0,5 |

Trening sieci: Adam, lr = 0,001, harmonogram kosinusowy, batch 64, 50 epok, funkcja straty cross-entropy, wybierana epoka z najniższą stratą walidacyjną.

## 5. Plan eksperymentu

### 5.1 Walidacja

Nested Leave-N-Subjects-Out (N-LNSO, Del Pup i in. 2025, [arXiv:2505.13021](https://arxiv.org/abs/2505.13021)):

- podział po osobach wykonywany przed jakimkolwiek przetwarzaniem,
- 5 foldów zewnętrznych po około 21 osób testowych, każda osoba testowana dokładnie raz,
- około 15% osób treningowych służy wyłącznie do wyboru epoki,
- 3 ziarna losowe, wyniki uśredniane dla osoby przed statystyką.

Podział po osobach jest konieczny, bo przy podziale po próbach model może rozpoznawać osobę albo nagranie zamiast zadania (Brookshire i in. 2024, [doi:10.3389/fnins.2024.1373515](https://doi.org/10.3389/fnins.2024.1373515)).

### 5.2 Przestrzeń hiperparametrów

Wybór odbywa się wewnątrz osób treningowych każdego folda: 3 grupy osób, kandydat uczony na dwóch i oceniany na trzeciej. Najlepszy jest uczony ponownie na wszystkich osobach treningowych ([`configs/mi_tuned.yaml`](../configs/mi_tuned.yaml)).

| Model | Przestrzeń | Liczba sprawdzonych kombinacji |
|---|---|---|
| CSP + LDA | n_components ∈ {2, 4, 6, 8, 10} | 5 z 5 (pełna siatka) |
| TS + LR | C ∈ {0,01; 0,1; 1; 10} | 4 z 4 (pełna siatka) |
| EEGNet | lr ∈ {0,005; 0,001; 0,0005; 0,0001}, dropout ∈ {0,25; 0,5}, f1 ∈ {4, 8, 16}, d ∈ {1, 2, 4}, jądro czasowe ∈ {32, 64, 80, 128} | 40 z 288 (random search) |
| ShallowConvNet | lr ∈ {0,001; 0,0005}, dropout ∈ {0,25; 0,5}, filtry ∈ {20, 40} | 8 z 8 (pełna siatka) |
| EEGNet-Transformer | lr ∈ {0,001; 0,0005}, dropout ∈ {0,25; 0,5}, warstwy ∈ {1, 2} | 8 z 8 (pełna siatka) |

### 5.3 Miary i testy

- Dokładność na nowych osobach: średnia po osobach z 95% przedziałem ufności (bootstrap po osobach, 10 000 losowań).
- Dokładność zbalansowana w zadaniu 5-klasowym (replikacja).
- Test Wilcoxona dla par (te same osoby) z korektą Holma.
- Próg istotności dla jednej osoby przy 45 próbach: 64,4% (test dwumianowy, p < 0,05; Combrisson i Jerbi 2015, [doi:10.1016/j.jneumeth.2015.01.010](https://doi.org/10.1016/j.jneumeth.2015.01.010)).

**[DO UZUPEŁNIENIA]** macierze pomyłek, czułość, swoistość, F1, ROC i AUC (z `per_trial.csv`: kolumny `y`, `pred`, `p_last`); test Friedmana z post-hoc Nemenyi dla porównania modeli. Osoby są tu blokami z jednego zbioru, a nie osobnymi zbiorami danych, co trzeba zaznaczyć przy interpretacji.

### 5.4 Definicja ukończenia

Kryteria spisane **po** wykonaniu eksperymentów, więc służą do opisu, a nie potwierdzenia hipotez. **[DO UZUPEŁNIENIA]** zaakceptować lub zmienić:

- model działa, jeśli dolna granica 95% CI dokładności przekracza 50%,
- różnica między modelami jest znacząca, jeśli p po korekcie Holma < 0,05 i różnica średnich wynosi co najmniej 2 punkty procentowe,
- podajemy też odsetek osób powyżej progu istotności (64,4%). **[DO UZUPEŁNIENIA]** policzyć dla modelu głównego.

## 6. Wyniki

Wszystkie wartości to dokładność w %, w nawiasach 95% CI.

### 6.1 Pierwszy pipeline i jego odtworzenie

| Eksperyment | Podział | Wynik |
|---|---|---|
| pipeline 4-way (`train.py`), 5 ziaren | po osobach 60/20/10/10, holdout około 10 osób | 84,3 ± 2,8 (holdout) |
| stare ustawienie (64 kanały, 0,5-45 Hz, 0-4 s), EEGNet | N-LNSO, N = 106 | 83,5 [81,5; 85,5] |

Wynik się odtwarza.

### 6.2 Źródło wyniku (wyobrażenie ruchu, N = 106, EEGNet zscore, jeśli nie podano inaczej)

| Kanały | Pasmo (Hz) | Okno (s) | Wynik |
|---|---|---|---|
| 64 | 0,5-45 | 0-4 | 83,5 [81,5; 85,5] |
| 64 | 7-30 | 0-4 | 81,8 [79,7; 84,0] |
| 64 | 7-30 | 0,5-4 | 65,1 [62,6; 67,7] |
| 21 ruchowych | 0,5-45 | 0-4 | 81,0 [78,6; 83,2] |
| 10 czołowych | 0,5-45 | 0-4 | 81,5 [79,3; 83,7] |
| 9 potylicznych | 0,5-45 | 0-4 | 69,1 [67,1; 71,0] |
| tylko F7 i F8 | 0,5-4 | 0-4 | 81,3 [79,1; 83,4] |
| F7 minus F8, LDA | 0,5-4 | 0-4 | 77,4 [75,1; 79,7] |
| 21 ruchowych po regresji czołowych | 0,5-45 | 0-4 | 69,7 [67,6; 71,8] |

Dwa kanały przy oczach, poniżej 4 Hz, dają prawie tyle, co wszystkie 64.

### 6.3 Porównanie algorytmów po usunięciu wpływu oczu (21 kanałów, N = 106)

| Model i normalizacja | 7-30 Hz, 0-4 s | 7-30 Hz, 0,5-4 s (**główne**) | 0,5-45 Hz, 0,5-4 s |
|---|---|---|---|
| EEGNet zscore | 68,8 [66,4; 71,3] | **66,6 [64,2; 69,1]** | 67,0 [64,9; 69,2] |
| EEGNet max-norm zscore | 68,5 | 66,5 | 66,5 |
| ShallowConvNet zscore | 68,0 | 64,1 | 62,9 |
| CSP + LDA, EA | 67,2 | 66,2 | 57,9 |
| TS + LR, EA | 65,9 | 64,5 | 59,4 |
| EEGNet bez normalizacji | 64,9 | 62,9 | 62,1 |

Kontrola reszty poniżej 4 Hz (EEGNet, 0,5-4 Hz, 0-4 s): 80,8 bez regresji, 62,1 [60,4; 63,8] po regresji.

**[DO UZUPEŁNIENIA]** testy parowane i średnie rangi dla kolumny głównej.

### 6.4 Testy statystyczne w pierwszym benchmarku

Ustawienie: 64 kanały, 4-40 Hz, 0,5-2,5 s, N = 105. Odniesienie: EEGNet z EA. Wartości z biegu opisanego w sekcji 3.3 [`lab_notebook.md`](lab_notebook.md), średnie mogą różnić się od pełnego biegu o kilka dziesiątych punktu.

| Porównanie z EEGNet + EA | Różnica (pp) | p (Holm) |
|---|---|---|
| EEGNet zscore | +6,5 | < 0,0001 |
| EEGNet max-norm EA | +2,9 | 0,0001 |
| CSP + LDA EA | +2,5 | 0,032 |
| EEGNet EMS | +2,4 | 0,026 |

Ten benchmark zawiera kanały czołowe, więc jego wyniki obejmują sygnał oczny. **[DO UZUPEŁNIENIA]** sprawdzić wartości w `summary_all.txt` z pełnego biegu.

### 6.5 Strojenie hiperparametrów (ustawienie główne)

| Model | Stałe hiperparametry | Po strojeniu |
|---|---|---|
| EEGNet zscore | 66,6 [64,2; 69,1] | 66,4 [63,8; 68,9] |
| CSP + LDA EA | 66,2 | 66,4 [63,5; 69,4] |
| TS + LR EA | 64,5 | 65,7 [62,8; 68,7] |
| ShallowConvNet zscore | 64,1 | 64,4 [62,0; 66,7] |
| EEGNet-Transformer zscore | brak | 63,9 [61,5; 66,3] |

Zmiany od -0,2 do +1,2 pp mieszczą się w przedziałach ufności. W pierwszym biegu strojenia wybierane parametry EEGNet były niestabilne między foldami przy podobnych wynikach wewnętrznych, co wskazuje na płaską powierzchnię wyników.

### 6.6 Ruch wykonany a wyobrażony (N = 106)

| Ustawienie | Wyobrażenie | Ruch |
|---|---|---|
| stare ustawienie, EEGNet | 83,5 | 85,0 [83,1; 86,8] |
| F7 i F8 poniżej 4 Hz, EEGNet | 81,3 | 78,8 [76,2; 81,2] |
| główne, EEGNet zscore | 66,6 | 64,7 [62,7; 66,8] |
| główne, CSP + LDA EA | 66,2 | 69,4 [66,7; 72,0] |
| główne, TS + LR EA | 64,5 | 69,8 [67,0; 72,4] |

**[DO UZUPEŁNIENIA]** test Wilcoxona dla różnicy wyobrażenie kontra ruch (funkcja jest w [`scripts/make_figures.py`](../scripts/make_figures.py)).

### 6.7 Wpływ sposobu podziału danych (replikacja)

Odtworzenie z opisu modelu CNN-GRU (Bouchane i in. 2025, [Sensors 25(5):1399](https://www.mdpi.com/1424-8220/25/5/1399)), 3 ziarna.

| Osoby | Zadanie | Podział | Dokładność zbalansowana |
|---|---|---|---|
| 7 | 5 klas | losowe przykłady | 80,2 |
| 7 | 5 klas | całe próby po jednej stronie | 20,9 |
| 7 | 5 klas | po osobach | 20,7 |
| 103 | lewa/prawa | losowe przykłady | 69,8 |
| 103 | lewa/prawa | po osobach | 51,3 |

Praca nie opisuje podziału dla głównych tabel i nie udostępnia kodu. Replikacja pokazuje, że wysoki wynik pojawia się tu tylko przy podziale z przeciekiem, a nie dowodzi, że autorzy taki podział zastosowali.

## 7. Wnioski

1. Wynik około 84% odtwarza się (83,5%) i nie wynika z przecieku między osobami.
2. Najprostsze wyjaśnienie tego wyniku to ruchy oczu w stronę bodźca, a nie wyobrażenie ruchu. Dowód jest poszlakowy, bo zbiór nie ma kanału EOG, a wolnych potencjałów ruchowych nie da się tu oddzielić.
3. Po usunięciu wpływu oczu wyobrażenie ruchu lewej i prawej ręki u nowych osób rozpoznawane jest z dokładnością około 67% (EEGNet, 66,6 [64,2; 69,1]). CSP + LDA i TS + LR są blisko. **[DO UZUPEŁNIENIA]** wniosek o istotności różnic po testach.
4. Strojenie hiperparametrów i bardziej złożony model (transformer) nie dały poprawy.
5. Dla ruchu wykonanego lepsze są metody kowariancyjne (około 70%).
6. Sposób podziału danych zmienia wynik bardziej niż wybór algorytmu.

## 8. Ograniczenia

- Konfigurację główną (kanały, pasmo, okno) wybrano po obejrzeniu wyników na tych samych foldach, więc liczby są eksploracyjne.
- Brak kanału EOG; regresja liniowa na kanałach czołowych może zostawiać część sygnału ocznego albo usuwać część sygnału mózgowego.
- Jeden zbiór danych.
- Pierwszy pipeline nie został uruchomiony od początku po refaktoryzacji.

## 9. Reprodukcja

```bash
poetry install
make test
make all
```

`make all` uruchamia wszystkie eksperymenty (GPU, kilka godzin) i zapisuje wyniki w `results/final/`. Kod: Python, MNE-Python, PyTorch, braindecode, pyRiemann, scikit-learn.
