# BrainBoard: kierunki rozwoju i demo (notatka z 2026-12-02)

Projekt: [KN-Neuron/BrainBoard](https://github.com/KN-Neuron/BrainBoard) (submoduły: `BrainBoard-Keyboard`,
`motor-imagery-experiment`, to repozytorium). Notatka zbiera ustalenia z rozmowy o zgłoszeniu demo na
IEEE PerCom 2027 i o tym, co w BrainBoard może być realnym wkładem.

## 1. Okazja: PerCom 2027, ścieżka demo

Źródło: [Call for Demo Papers](https://percom.org/call-for-demo-papers/), [Dates](https://percom.org/dates/)
(odczyt 2026-12-02).

- Termin: **8 grudnia 2026 AoE**; wyniki 8 stycznia 2027; wersja finalna 24 stycznia 2027.
- Tekst: najwyżej **3 strony łącznie z bibliografią**, szablony IEEE, recenzja single-blind (nazwiska i afiliacje
  w tekście). Tekst ma pokazać „the research contribution of the demo, the practical setup, and the technical
  requirements”. Wideo nie jest wymagane. Zgłoszenie: https://percom2027-demo.hotcrp.com/
- Konferencja: 8-12 marca 2027, Goa (Indie), tylko stacjonarnie. Co najmniej jeden autor musi wykupić pełną
  rejestrację i pokazać demo osobiście („present their demo in person”). Forma pokazu nie jest opisana; w 2026 demo
  były w jednej sali w trakcie przyjęcia powitalnego (format stoiska), według programu 2026.
- Kryteria oceny: (1) prototyp z nowymi ideami lub nowym zastosowaniem, (2) związek z PerCom, (3) wpływ na
  odbiorców, (4) jakość i wykonalność implementacji, (5) jakość prezentacji. Jest nagroda Best Demo Award.
- Publikacja: tom „Workshops and other Affiliated Events of PerCom proceedings”; strona nie mówi, czy w IEEE Xplore.
  **Do sprawdzenia**, czy taki tekst dostaje punkty z ministerialnego wykazu konferencji (200 pkt dotyczy listy
  konferencji, nie wiadomo, czy tomu z demo).
- Poziom: na PerCom 2026 przyjęto 20 demo i 32 prace WiP (smart ring do sterowania muzyką, długość posiłku z dźwięku
  smartfona, rehabilitacja po udarze kamerą, HeartAuth: EKG ze smartwatcha z PWr). Żadna z 52 prac nie dotyczyła
  BCI ani EEG. Poziom BrainBoard jest porównywalny; wyróżniałby się tematem.

## 2. Ocena „jak jury” (stan na dziś, demo samego MI)

| kryterium | ocena 1-5 | uzasadnienie |
|---|---|---|
| prototyp, nowość | 2,5 | speller MI to nic nowego (Hex-O-Spell, BBCI ok. 2006); nowe: tani suchy czepek, polskie bigramy, model kosztu pisania, uczciwa ewaluacja |
| związek z PerCom | 3,5 | czujnik ubieralny, interakcja |
| wpływ na odbiorców | 4 | BCI przyciąga ludzi do stoiska |
| wykonalność | 1,5 | brak walidacji online na BrainAccess; model w klawiaturze to stary EEGNet z PhysioNet (konfiguracja z ~84%, w dużej mierze sygnał oka); uczciwe MI między osobami ~66%; suche elektrody, hałas, obcy ludzie |

Wniosek: **samo MI na żywo u przypadkowych osób się nie uda.** Potrzebny jest plan, w którym MI jest jednym z trybów.

## 3. Kanały sterowania: co działa na żywo

1. **EOG**: spojrzenie w lewo/prawo przesuwa kursor, mrugnięcie zatwierdza. Działa u prawie każdego w minutę. BrainBoard
   ma detektor mrugnięć i obsługę BioAmp EXG. Pewniak demo.
2. **SSVEP**: patrzenie na migające pole, dekoder CCA, bez treningu. W KN Neuron są repozytoria `SSVEPSpeller`
   i `NeuroSpeller` (stanu nie sprawdzano). Wymaga ostrzeżenia o padaczce fotogennej.
3. **Zaciśnięcie szczęki (EMG)** jako zatwierdzenie (jest w protokole artefaktów `motor-imagery-experiment`).
4. **Wykonanie ruchu** zamiast wyobrażenia (zaciśnięcie pięści); łatwiejsze, ale w dużej części EMG, nazwać uczciwie.
5. **MI na żywo tylko u osoby z zespołu** po kalibracji i treningu na tym czepku.
6. **Odtwarzanie nagranego EEG** (driver `playback`) przez cały pipeline, oznaczone jako nagranie: ostatnia deska ratunku.

Spójność z paperem: paper pokazuje, że dekodery MI po cichu czytają oko; demo robi z oka jawny, uczciwy kanał
sterowania, a MI pokazuje jako trudniejszy tryb.

## 4. Nowy wkład: komunikator obrazkowy i układy pod błędy dekodera

### 4.1 Tryb obrazkowy (AAC)

Zamiast pisać słowa, osoba wybiera piktogram potrzeby: picie, jedzenie, toaleta, ból, tak/nie, pomoc. To dziedzina
wspomagającej i alternatywnej komunikacji (AAC); tablice potrzeb nie są nowe, w BCI mają ogromny sens praktyczny.

Koszt wyboru z modelu spellera BrainBoard (`src/eval/typing_cost.py`: kursory na pierścieniach startują od 0,
mrugnięcie zatwierdza, błędy dekodera niezależne, 4 s na akcję), wybór równomierny:

| dokładność dekodera | 6 obrazków (1 pierścień) | 12 obrazków (2 sektory po 6) | słowo z 5 liter + spacja (układ 5x6) |
|---|---|---|---|
| 100% | 2,5 akcji, ok. 10 s | 4,0 akcji, ok. 16 s | ok. 1,9 min |
| 83,5% | 3,1 akcji, ok. 12 s | 4,6 akcji, ok. 18 s | ok. 2,3 min |
| 66,6% (uczciwe MI) | 4,3 akcji, ok. 17 s | 5,8 akcji, ok. 23 s | ok. 3,1 min |

Przy uczciwej dokładności „chcę pić” zajmuje ok. 17 s zamiast ok. 3 min pisania: słaby dekoder + dobry interfejs =
użyteczne narzędzie.

### 4.2 Optymalizacja układów pod błędy dekodera

- Same układy (Hex, Ring, drzewo Huffmana, przewidywanie słów) istnieją w literaturze BCI i AAC: „nowy układ” nie
  wystarczy jako wkład.
- Nowe: **optymalizacja pod rzeczywistą trafność p**. Algorytm genetyczny z gałęzi `WD-simulation`
  (BrainBoard-Keyboard) minimalizuje liczbę kroków przy bezbłędnym sterowaniu; przy p ~ 0,67 krok dalej od startu
  kosztuje nieproporcjonalnie dużo. Funkcja celu: oczekiwany czas na znak lub komunikat z łańcucha Markowa
  (`src/eval/typing_cost.py`).
- Szybka poprawka: najczęstsze elementy naprzemiennie wokół pozycji startowej (0, +1, -1, +2, -2, 3) zamiast po kolei;
  dziś `BigramAdaptiveLayout` układa po kolei, więc pozycja 5 jest za daleko.
- Adaptacja: częstsze potrzeby i litery bliżej startu, uczenie z historii użytkownika (jak bigramy).
- Częstości liter z dużego polskiego korpusu z licencją (dziś `polish_bigrams.json` nie ma w repozytorium, a GA działa
  na jednym akapicie bez polskich znaków).

## 5. Proponowana forma demo

„Adaptacyjny komunikator BCI: obrazki i litery, wymienne kanały sterowania, układy optymalizowane pod błędy dekodera.”
Na stoisku: tryb obrazkowy i literowy; przełączanie kanału (oczy, SSVEP, MI u osoby z zespołu); na ekranie na żywo
sygnał, pewność dekodera i czas na komunikat, układ zwykły vs zoptymalizowany.

Ocena „jak jury” w tym wariancie: nowość 2,5 -> 3,5, wykonalność 1,5 -> 3,5 (tryb oczny działa zawsze).

## 6. Zastrzeżenia

- Tablice obrazkowe nie są nowe: nowością ma być optymalizacja pod błędy i adaptacja.
- Bez badań z pacjentami „dla osób z niepełnosprawnością” to motywacja, nie wynik; badania z pacjentami wymagają zgody
  komisji etycznej.
- U części osób w zespole zamknięcia słabną też ruchy oczu: stąd wymienne kanały.
- Piktogramy z gotowych zestawów (np. ARASAAC) mają licencje: sprawdzić przed użyciem.
- Koszt wyjazdu (rejestracja, lot do Goa, wiza) i finansowanie (uczelnia, koło) do ustalenia przed złożeniem.

## 7. Następne kroki

1. Decyzja: składamy demo do 8 grudnia czy celujemy w późniejszy termin (kto jedzie, finansowanie, punkty).
2. Tryb oczny (EOG) w pętli online na BrainAccess (Fp1/Fp2) albo z BioAmp: to musi działać przed złożeniem tekstu.
3. Tryb obrazkowy w BrainBoard-Keyboard (nowy `SpellerLayout` z piktogramami) i układ naprzemienny wokół startu.
4. Optymalizacja układu pod p (funkcja celu z `typing_cost.py`), porównanie z GA bez błędów.
5. Do marca: kalibracja i trening MI dla osoby z zespołu, test SSVEP, nagrania do trybu `playback`.
6. Tekst 3 strony: wkład (optymalizacja pod błędy, tryb obrazkowy, uczciwe kanały), stanowisko, wymagania techniczne.
