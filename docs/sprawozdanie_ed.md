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

**Wykluczenia.** W głównych eksperymentach (`exclude: none`) odpadają osoby 088, 092 i 100, bo ich nagrania nie mają 160 Hz (sprawdzane w nagłówku EDF, [`logs/subjects.txt`](logs/subjects.txt)). Zostaje 106 osób. W pierwszym benchmarku dodatkowo wykluczono osobę 089 (N = 105), którą literatura wskazuje jako błędnie oznaczoną (Köllőd i in. 2023, [arXiv:2302.08797](https://arxiv.org/abs/2302.08797); nie zweryfikowałem tego w tekście pracy). **[DO UZUPEŁNIENIA]** uzasadnić pozostawienie osoby 089 w wynikach z N = 106.

### 2.1 Eksploracyjna analiza danych

Analiza opisowa przebiegów wyobrażenia ruchu (pasmo 0,5-45 Hz, okno 0-4 s). Korzysta ze wszystkich osób i etykiet, więc nie służyła do wyboru konfiguracji. Kod: [`scripts/make_eda.py`](../scripts/make_eda.py), liczby: [`logs/eda.md`](logs/eda.md).

| Cecha | Wartość |
|---|---|
| Osoby | 106 |
| Próby | 4748 (lewa 2396, prawa 2352) |
| Próby na osobę | od 42 do 45, mediana 45; 10 osób ma inną liczbę niż 45 |
| Udział klasy większościowej | 50,5% |

![Rys. E1. Liczba prób na osobę i klasę](figures/eda_1_liczba_prob.png)

*Rys. E1. Liczba prób na osobę i klasę*

Klasy są prawie zbalansowane, więc zwykła dokładność jest sensowną miarą, a poziom losowy to około 50%.

![Rys. E2. Widmo mocy na C3 i C4](figures/eda_2_psd_c3_c4.png)

*Rys. E2. Widmo mocy na C3 i C4, okno 0,5-4 s (średnia po osobach, pas to ±1 błąd standardowy)*

W średniej po osobach widać wzniesienie w paśmie mu (około 10 Hz), a różnice między klasami są małe i pasy w większości się pokrywają. Nie testowałem ich statystycznie.

![Rys. E3. F7 minus F8 poniżej 4 Hz](figures/eda_3_f7_f8.png)

*Rys. E3. Różnica F7 minus F8 w paśmie 0,5-4 Hz (średnia po osobach, pas to ±1 błąd standardowy)*

Różnica F7 minus F8 rozdziela klasy wyraźnie: największe wychylenia, około ±30 µV o przeciwnych znakach, przypadają na 0,3-0,6 s po bodźcu. Około 1,1 s znak się odwraca. Średnia z okna 0,5-4 s (prawa minus lewa) wynosi -2,9 µV [-3,8; -2,1], a 84,0% osób ma znak zgodny ze średnią. Przebieg przed 0,2 s może być częściowo skutkiem filtra o zerowej fazie i braku korekcji linii bazowej. Obraz jest zgodny z ruchami oczu w stronę bodźca, ale bez kanału EOG tego nie dowodzi.

**[DO UZUPEŁNIENIA]** rozkład dokładności po osobach (wymaga wyników per osoba).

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

Macierze pomyłek, czułość, swoistość, F1 i AUC dla CSP + LDA i TS + LR są w rozdziale 6.9. **[DO UZUPEŁNIENIA]** te same miary dla sieci oraz test Friedmana z post-hoc Nemenyi (wymaga co najmniej trzech modeli). Osoby są tu blokami z jednego zbioru, a nie osobnymi zbiorami danych, co trzeba zaznaczyć przy interpretacji.

### 5.4 Definicja ukończenia

Kryteria spisane **po** wykonaniu eksperymentów, więc służą do opisu, a nie potwierdzenia hipotez. **[DO UZUPEŁNIENIA]** zaakceptować lub zmienić:

- model działa, jeśli dolna granica 95% CI dokładności przekracza 50%,
- różnica między modelami jest znacząca, jeśli p po korekcie Holma < 0,05 i różnica średnich wynosi co najmniej 2 punkty procentowe,
- podajemy też odsetek osób istotnie powyżej szansy (próg 64,4% przy 45 próbach); dla modelu głównego 52,8% (rozdział 6.4).

## 6. Wyniki

Wszystkie wartości to dokładność w %, w nawiasach 95% CI.

### 6.1 Pierwszy pipeline i jego odtworzenie

| Eksperyment | Podział | Wynik |
|---|---|---|
| pipeline 4-way (`train.py`), 5 ziaren | po osobach 60/20/10/10, holdout około 10 osób | 84,3 ± 2,8 (holdout) |
| stare ustawienie (64 kanały, 0,5-45 Hz, 0-4 s), EEGNet | N-LNSO, N = 106 | 83,5 [81,5; 85,5] |

Wynik się odtwarza.

Kontrole wstępne na 105 osobach (TS + LR i CSP + LDA, 64 kanały):

| Ustawienia | W obrębie osoby: CSP + LDA | W obrębie osoby: TS + LR | Między osobami (N-LNSO): TS + LR |
|---|---|---|---|
| 4-40 Hz, 0,5-2,5 s | 57,7 | 54,7 | 63,6 |
| 8-30 Hz, 0,5-3,5 s | 59,0 | 57,3 | 64,7 |

Trening na innych osobach daje lepszy wynik niż trening na około 45 próbach jednej osoby. Próbny bieg na 15 osobach dawał wyniki na poziomie losowym, co wskazuje, że przy około 10 osobach treningowych danych jest za mało.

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

![Rys. 1. Dokładność dla różnych kanałów, pasm i okien (95% CI)](figures/01_zrodlo_sygnalu.png)

*Rys. 1. Dokładność dla różnych kanałów, pasm i okien (95% CI)*

Obserwacje:

- Pasmo 7-30 Hz i okno 0-4 s na 64 kanałach nadal daje 81,8. Dopiero pominięcie pierwszych 0,5 s obniża wynik do 65,1.
- W paśmie 7-30 Hz kanały czołowe dają 77,5 (EEGNet zscore, [`lab_notebook.md`](lab_notebook.md), 3.6), więc samo odcięcie niskich częstotliwości nie usuwa sygnału ocznego.
- Ograniczenie do kanałów ruchowych nie wystarcza w szerokim paśmie (81,0), bo potencjały oczne rozchodzą się po głowie.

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

![Rys. 2. Porównanie algorytmów w trzech ustawieniach (95% CI tylko dla EEGNet zscore, pozostałych brak w tabelach)](figures/02_algorytmy.png)

*Rys. 2. Porównanie algorytmów w trzech ustawieniach (95% CI tylko dla EEGNet zscore, pozostałych brak w tabelach)*

Obserwacje (opisowe, różnic w tej tabeli nie testowano parami):

- **Normalizacja:** w ustawieniu głównym EEGNet z z-score ma 66,6, a bez normalizacji 62,9.
- **Okno:** pominięcie pierwszych 0,5 s kosztuje na 21 kanałach od 1,0 do 3,9 pp, zależnie od modelu.
- **Pasmo:** rozszerzenie do 0,5-45 Hz szkodzi metodom kowariancyjnym (CSP + LDA 57,9 wobec 66,2; TS + LR 59,4 wobec 64,5), a dla EEGNet prawie nic nie zmienia.
- **Algorytm:** EEGNet, EEGNet max-norm i CSP + LDA różnią się w ustawieniu głównym o mniej niż 0,5 pp.

**[DO UZUPEŁNIENIA]** testy parowane i średnie rangi dla kolumny głównej.

### 6.4 Rozkład wyników między osobami (ustawienie główne, N = 106)

Źródło: [`logs/summary_all.txt`](logs/summary_all.txt). Próg istotności jednej osoby: dwumianowy, p < 0,05.

| Model | Wyobrażenie: średnia [95% CI] | mediana | % osób powyżej szansy | % osób ≥ 70 | Ruch: średnia [95% CI] | mediana | % osób powyżej szansy | % osób ≥ 70 |
|---|---|---|---|---|---|---|---|---|
| EEGNet zscore | 66,6 [64,2; 69,1] | 63,7 | 52,8 | 34,9 | 64,7 [62,7; 66,8] | 63,3 | 50,0 | 25,5 |
| EEGNet max-norm zscore | 66,5 [64,0; 69,0] | 64,1 | 50,9 | 35,8 | 65,2 [63,0; 67,4] | 63,6 | 50,9 | 29,2 |
| CSP + LDA, EA | 66,2 [63,3; 69,1] | 64,0 | 50,9 | 34,0 | 69,4 [66,7; 72,0] | 69,0 | 65,1 | 49,1 |
| TS + LR, EA | 64,5 [61,7; 67,3] | 62,2 | 48,1 | 36,8 | 69,8 [67,0; 72,4] | 71,1 | 63,2 | 50,9 |
| ShallowConvNet zscore | 64,1 [61,9; 66,5] | 61,5 | 45,3 | 28,3 | 64,5 [62,5; 66,5] | 64,4 | 52,8 | 24,5 |
| EEGNet bez normalizacji | 62,9 [60,5; 65,3] | 60,7 | 43,4 | 24,5 | 59,5 [57,7; 61,2] | 57,8 | 23,6 | 10,4 |

![Rys. 3. Odsetek osób powyżej szansy i z dokładnością co najmniej 70%](figures/07_osoby.png)

*Rys. 3. Odsetek osób powyżej szansy i z dokładnością co najmniej 70% (ustawienie główne, wyobrażenie)*

Obserwacje:

- Dla EEGNet zscore tylko 52,8% osób przekracza próg istotności, a 34,9% osiąga co najmniej 70%. U prawie połowy nowych osób model nie jest istotnie lepszy od zgadywania.
- Mediana (63,7) jest niższa od średniej (66,6), więc średnią podnosi grupa osób z wysokimi wynikami.
- Przy ruchu wykonanym metodami kowariancyjnymi odsetek osób powyżej szansy rośnie do 63,2-65,1%.

### 6.5 Testy statystyczne w pierwszym benchmarku

Ustawienie: 64 kanały, 4-40 Hz, 0,5-2,5 s, N = 105. Odniesienie: EEGNet z EA. Wartości z biegu opisanego w sekcji 3.3 [`lab_notebook.md`](lab_notebook.md).

| Porównanie z EEGNet + EA | Różnica (pp) | p (Holm) |
|---|---|---|
| EEGNet zscore | +6,5 | < 0,0001 |
| EEGNet max-norm EA | +2,9 | 0,0001 |
| CSP + LDA EA | +2,5 | 0,032 |
| EEGNet EMS | +2,4 | 0,026 |

![Rys. 4. Wszystkie modele i normalizacje pierwszego benchmarku (Deep ConvNet bez CI w tabeli)](figures/05_pierwszy_benchmark.png)

*Rys. 4. Wszystkie modele i normalizacje pierwszego benchmarku (Deep ConvNet bez CI w tabeli)*

Przy odniesieniu EEGNet + EA odchylenie standardowe różnic między osobami wynosiło 8,6 pp. Z analizy mocy wynika, że do wykrycia różnicy 5 pp potrzeba 26 osób, a 2 pp 149 osób. To uzasadnia próg 2 pp w definicji ukończenia tylko częściowo: przy 106 osobach tak małe różnice mogą pozostać niewykryte.

Deep ConvNet nie nauczył się (50,5); w notatniku jako powód wskazano jądra zmniejszone przy krótkim oknie (321 próbek).

Ten benchmark zawiera kanały czołowe, więc jego wyniki obejmują sygnał oczny. Średnie z pełnego biegu ([`logs/summary_all.txt`](logs/summary_all.txt)) różnią się od notatnika najwyżej o 0,1 pp. Wartości p pochodzą z notatnika, bo w odzyskanych logach ich nie ma.

### 6.6 Strojenie hiperparametrów (ustawienie główne)

| Model | Stałe hiperparametry | Po strojeniu |
|---|---|---|
| EEGNet zscore | 66,6 [64,2; 69,1] | 66,4 [63,8; 68,9] |
| CSP + LDA EA | 66,2 | 66,4 [63,5; 69,4] |
| TS + LR EA | 64,5 | 65,7 [62,8; 68,7] |
| ShallowConvNet zscore | 64,1 | 64,4 [62,0; 66,7] |
| EEGNet-Transformer zscore | brak | 63,9 [61,5; 66,3] |

Zmiany od -0,2 do +1,2 pp mieszczą się w przedziałach ufności. W pierwszym biegu strojenia wybierane parametry EEGNet były niestabilne między foldami przy podobnych wynikach wewnętrznych, co wskazuje na płaską powierzchnię wyników: wyniki wewnętrzne mieściły się między 0,645 a 0,687. Dla EEGNet-Transformer rozrzut był większy (0,567-0,649), co sugeruje niestabilny trening.

![Rys. 5. Stałe i strojone hiperparametry (CI dla stałych tylko dla EEGNet)](figures/04_strojenie.png)

*Rys. 5. Stałe i strojone hiperparametry (CI dla stałych tylko dla EEGNet)*

### 6.7 Ruch wykonany a wyobrażony (N = 106)

| Ustawienie | Wyobrażenie | Ruch |
|---|---|---|
| stare ustawienie, EEGNet | 83,5 | 85,0 [83,1; 86,8] |
| F7 i F8 poniżej 4 Hz, EEGNet | 81,3 | 78,8 [76,2; 81,2] |
| główne, EEGNet zscore | 66,6 | 64,7 [62,7; 66,8] |
| główne, CSP + LDA EA | 66,2 | 69,4 [66,7; 72,0] |
| główne, TS + LR EA | 64,5 | 69,8 [67,0; 72,4] |

![Rys. 6. Ruch wykonany i wyobrażony (CI w tabeli tylko dla ruchu)](figures/03_ruch_vs_wyobrazenie.png)

*Rys. 6. Ruch wykonany i wyobrażony (CI w tabeli tylko dla ruchu)*

Kontrola poniżej 4 Hz dla ruchu: 81,9 bez regresji i 66,9 [65,3; 68,5] po regresji (wyobrażenie: 80,8 i 62,1). Większa reszta przy ruchu zgadza się z silniejszymi wolnymi potencjałami ruchowymi, ale mogą to też być resztki sygnału oczu lub mięśni.

**[DO UZUPEŁNIENIA]** test Wilcoxona dla różnicy wyobrażenie kontra ruch (funkcja jest w [`scripts/make_figures.py`](../scripts/make_figures.py)).

### 6.8 Wpływ sposobu podziału danych (replikacja)

Odtworzenie z opisu modelu CNN-GRU (Bouchane i in. 2025, [Sensors 25(5):1399](https://www.mdpi.com/1424-8220/25/5/1399)), 3 ziarna.

| Osoby | Zadanie | Podział | Dokładność zbalansowana |
|---|---|---|---|
| 7 | 5 klas | losowe przykłady | 80,2 |
| 7 | 5 klas | całe próby po jednej stronie | 20,9 |
| 7 | 5 klas | po osobach | 20,7 |
| 103 | lewa/prawa | losowe przykłady | 69,8 |
| 103 | lewa/prawa | po osobach | 51,3 |

![Rys. 7. Wpływ sposobu podziału na dokładność zbalansowaną](figures/06_sposob_podzialu.png)

*Rys. 7. Wpływ sposobu podziału na dokładność zbalansowaną*

Dla 7 osób i 5 klas wynik spada o 59,3 pp po zatrzymaniu wszystkich par kanałów jednej próby po jednej stronie podziału, jeszcze bez rozdzielania osób. Model rozpoznaje więc próbę, a nie zadanie. Nie odtworzyliśmy około 99% z pracy.

Praca nie opisuje podziału dla głównych tabel i nie udostępnia kodu. Replikacja pokazuje, że wysoki wynik pojawia się tu tylko przy podziale z przeciekiem, a nie dowodzi, że autorzy taki podział zastosowali.

### 6.9 Metryki klasyfikacji i macierze pomyłek (CSP + LDA, TS + LR)

Ustawienie główne, wyobrażenie ruchu, N = 106, przeliczone lokalnie z danych PhysioNet. Klasa pozytywna to prawa pięść. Miary liczone dla każdej osoby i uśrednione po osobach ([`logs/metrics_mi_sklearn.md`](logs/metrics_mi_sklearn.md)).

| Model | Dokładność | Czułość | Swoistość | F1 | AUC |
|---|---|---|---|---|---|
| CSP + LDA, EA | 66,2 | 65,6 | 66,8 | 65,7 | 0,706 |
| TS + LR, EA | 64,5 | 63,2 | 65,9 | 63,5 | 0,693 |

![Rys. 8. Macierze pomyłek](figures/08_macierze_pomylek.png)

*Rys. 8. Macierze pomyłek (wszystkie próby, normalizacja po klasie rzeczywistej)*

Dokładność zgadza się z pełnym biegiem na GPU (66,2 i 64,5). Oba modele nieco częściej rozpoznają poprawnie lewą pięść niż prawą. Różnica dokładności CSP + LDA minus TS + LR wynosi 1,7 pp [0,5; 2,8], test Wilcoxona dla par: p = 0,006 (jedno porównanie, bez korekty). Dla sieci neuronowych tych miar nie policzono.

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

Wykresy w tym sprawozdaniu powstają z tabel w dokumentacji:

```bash
python scripts/make_report_figures.py
```

Metryki klasyfikacji, macierze pomyłek i testy Friedmana z Nemenyi liczy skrypt wymagający surowych wyników biegu:

```bash
python scripts/report_stats.py --run results/final/mi_reg_mu_beta_nocue
```

Cały projekt od początku:

```bash
poetry install
make test
make all
```

`make all` uruchamia wszystkie eksperymenty (GPU, kilka godzin) i zapisuje wyniki w `results/final/`. Kod: Python, MNE-Python, PyTorch, braindecode, pyRiemann, scikit-learn.
