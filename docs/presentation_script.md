# Scenariusz prezentacji: motor imagery na EEGMMIDB

Czas: około 20 minut + pytania. Każdy slajd ma: **na slajdzie** (co pokazać) i **mówię** (tekst do powiedzenia własnymi słowami). Liczby z `docs/results.md` (pełny bieg od zera, `results/final/summary_all.txt`).

---

## 1. Tytuł i po co to wszystko (1 min)

**Na slajdzie:** tytuł, imię, KN Neuron. Jedno zdanie: "Czy klasyfikator EEG naprawdę czyta wyobrażony ruch?"

**Mówię:** Przez kilka miesięcy badałem klasyfikację lewa kontra prawa ręka z EEG, na zbiorze PhysioNet EEGMMIDB (109 osób). Zaczęło się od modelu, który dawał około 84%. Skończyło się na pytaniu, czy ten wynik cokolwiek mówi o mózgu. O tym jest ta prezentacja.

## 2. Czym jest motor imagery (2 min)

**Na slajdzie:** schemat: osoba wyobraża sobie ruch lewą lub prawą ręką, czapka EEG, kora ruchowa (C3, C4), spadek rytmu mu/beta po stronie przeciwnej (ERD).

**Mówię:** Motor imagery to wyobrażenie ruchu bez jego wykonania. Kora ruchowa reaguje podobnie jak przy prawdziwym ruchu: zmienia się moc w pasmach mu (8 do 13 Hz) i beta (13 do 30 Hz), po stronie przeciwnej do ręki. Zastosowanie to interfejsy mózg-komputer: sterowanie protezą, wózkiem, kursorem. Cel: z kilku sekund EEG odgadnąć, którą rękę sobie wyobrażono. Szansa to 50%.

## 3. Dane i problem z oceną (2 min)

**Na slajdzie:** EEGMMIDB: 64 kanały, 160 Hz, 109 osób (106 po wykluczeniach), runy R04, R08, R12 (wyobrażenie) i R03, R07, R11 (ruch wykonany). Obok: różnica między podziałem po próbach a po osobach.

**Mówię:** Kluczowe pytanie: na kim testujemy? Jeśli ta sama osoba jest w treningu i w teście, model może uczyć się cech osoby, nie cech zadania. Ja wymagam, żeby osoba testowa nigdy nie była w treningu. Dlatego cały projekt opiera się na podziale po osobach.

## 4. Metodologia: N-LNSO (2 min)

**Na slajdzie:** diagram z README: 5 foldów zewnętrznych po około 21 osób testowych, z puli treningowej około 15% osób do wyboru epoki, 3 seedy, każda osoba testowana raz.

**Mówię:** Nested leave-N-subjects-out. Każda z 106 osób jest raz osobą testową, oceniana przez model, który jej nigdy nie widział. Wybór epoki robię na osobnych osobach walidacyjnych z puli treningowej. Normalizacje są per osoba i bez etykiet. Wyniki podaję jako średnią po osobach z 95% przedziałem bootstrapowym po osobach. Test używam raz.

## 5. Punkt wyjścia: pipeline 4-way i 84% (2 min)

**Na slajdzie:** diagram `train.py`: TRAIN 60 / VAL 20 / DEV 10 / HOLDOUT 10 osób. Wynik: **Holdout 84.3 ± 2.8** (5 seedów, 20.03.2026).

**Mówię:** Pierwszy pipeline podzielił osoby na cztery grupy przed jakimkolwiek preprocessingiem. Siatki hiperparametrów (288 kombinacji EEGNet) na TRAIN+VAL, jedna ocena na holdoucie. Wynik 84%. To nie był przeciek: podział był po osobach. Holdout to jednak około 10 osób, więc wynik jest niestabilny. Zapytałem: czy to się odtwarza na wszystkich osobach?

## 6. Odtworzenie i pierwszy zwrot akcji (2 min)

**Na slajdzie:** tabela: stary setting, 64 kanały, 0.5 do 45 Hz, okno 0 do 4 s: **83.5 [81.5, 85.5]**. Pasmo 7 do 30 Hz: 81.8. Bez pierwszych 0.5 s: **65.1**. Tylko kanały ruchowe 7 do 30 Hz: 68.3.

**Mówię:** Tak, 83.5% odtwarza się w N-LNSO. Ale wystarczyło wyciąć pierwsze pół sekundy albo zostawić tylko kanały ruchowe w paśmie mu/beta, i wynik spadał do około 65 do 68%. Coś w pierwszych sekundach i w niskich częstotliwościach niosło dużo informacji, a nie była to kora ruchowa.

## 7. Dowód: to głównie oczy (3 min)

**Na slajdzie:** tabela: kanały czołowe (Fp, AF, F7, F8), 0.5 do 45 Hz: **81.5**. Tylko F7 i F8 poniżej 4 Hz: **81.3 [79.1, 83.4]**. Kanały potyliczne: 69.1. Prosta różnica F7 minus F8 + LDA: 77.4.

**Mówię:** Dwa kanały czołowe poniżej 4 Hz, bez żadnej kory ruchowej, dają 81%. To sygnał ruchu gałek ocznych (HEOG): cel pojawia się po lewej albo prawej stronie ekranu, więc oczy idą w tę stronę. Po regresji sześciu czołowych kanałów referencyjnych z kanałów ruchowych dokładność spada z około 81% do około 69%. **Zastrzeżenie:** zbiór nie ma kanału EOG, więc dowód jest poszlakowy. Nie umiem tu rozstrzygnąć, czy reszta poniżej 4 Hz to niewycięty sygnał oczu, czy wolne potencjały ruchowe.

## 8. Uczciwy wynik MI po regresji oczu (2 min)

**Na slajdzie:** tabela z `docs/results.md` sekcja 2. Główny: EEGNet zscore **66.6 [64.2, 69.1]**. CSP+LDA EA 66.2. TS+LR EA 64.5. EEGNet bez normalizacji 62.9.

**Mówię:** To jest wiarygodny poziom wyobrażenia ruchu między osobami na tym zbiorze: około 66 do 70%, nie 84%. Konfigurację (pasmo, okno, regresja) wybrałem po obejrzeniu wyników na tych samych foldach, więc te liczby są eksploracyjne. Normalizacja per osoba ma znaczenie: bez niej około 3 punkty gorzej.

## 9. Ruch wykonany kontra wyobrażony (1 min)

**Na slajdzie:** tabela sekcji 3. Po regresji oczu: TS+LR EA wyobrażenie 64.5, ruch **69.8 [67.0, 72.4]**. CSP+LDA EA 66.2 kontra 69.4.

**Mówię:** Dla metod kowariancyjnych prawdziwy ruch daje około 3 do 5 punktów więcej. Dla EEGNet różnicy nie ma. Testów sparowanych jeszcze nie robiłem.

## 10. Strojenie hiperparametrów nie pomaga (1 min)

**Na slajdzie:** tabela sekcji 4. EEGNet: 66.6 po 66.4 po strojeniu. CSP+LDA 66.2 po 66.4. Transformer EEGNet: 63.9, najsłabszy.

**Mówię:** Strojenie w wewnętrznej pętli (bez dotykania osób testowych) zmienia wynik o -0.2 do +1.2 punktu, wszystko w przedziałach ufności. Sufit jest po stronie danych i różnic między osobami, nie hiperparametrów. Zwracam uwagę: wcześniej mój wybór epoki w CV był optymistyczny (maksimum po epokach na ocenianym foldzie). Holdout nie był dotknięty, ale Dev Acc jest zawyżony.

## 11. Replikacja pracy z literatury (3 min)

**Na slajdzie:** tabela sekcji 5. Praca: Bouchane i in. 2025 (Sensors 25(5):1399), 5 klas, SMOTE, CNN-GRU. Wyniki: random instances (7 osób) **80.2 balanced acc**; podział po próbach 20.9; po osobach **20.7** (szansa 20%); 103 osoby, lewa vs prawa po osobach **51.2 [50.4, 52.1]**.

**Mówię:** Odtworzyłem model z opisu w artykule, nie z kodu autorów. Wysoki wynik pojawia się tylko wtedy, gdy okna tej samej próby (sześć par kanałów jednego okna) trafiają po obu stronach podziału. Po podziale po osobach i po próbach wynik to poziom szansy. Uwaga: artykuł nie podaje wprost, jakiego podziału używa w głównych tabelach. Pokazuję więc, że takie liczby da się dostać tylko z przeciekiem, a nie że autorzy go popełnili. Przy okazji sam popełniłem błąd: najpierw wyszło mi "przeciek, więc szansa", a przyczyną był wybór epoki po val-loss przy SMOTE. Po poprawce na zbalansowaną dokładność wnioski się potwierdziły.

## 12. Błędy własne i czego się nauczyłem (2 min)

**Na slajdzie:** lista:
- siatka liczyła tylko ostatnią kombinację po refaktorze (błąd wcięcia; stare wyniki z marca były poprawne, bo powstały przed refaktorem; test pilnuje teraz liczby kombinacji),
- etap CSP+ML w `train.py` używał domyślnych hiperparametrów zamiast wybranych,
- wybór epoki przy SMOTE,
- 102 testy, test przed każdą zmianą.

**Mówię:** Najwięcej nauczyły mnie błędy, które wyłapał test. Ocena bez przecieku wymaga dyscypliny: podział po osobach, normalizacja bez etykiet, test raz. Nie wolno wybierać konfiguracji po wynikach testowych i nazywać tego wynikiem końcowym.

## 13. Wnioski (1 min)

**Na slajdzie:** trzy punkty:
1. Stare 84% odtwarza się, ale w dużej mierze to ruchy oczu.
2. Uczciwy poziom: około 66 do 70% między osobami.
3. Wysokie wyniki z literatury trzeba sprawdzać pod kątem podziału (przeciek).

**Mówię:** Nie twierdzę, że klasyfikacja MI jest niemożliwa. Twierdzę, że na tym zbiorze bez kontroli oczu i bez podziału po osobach łatwo dostać zawyżony wynik.

## 14. Co dalej (1 min)

**Na slajdzie:** plan:
- zebranie danych BrainAccess z kanałem EOG i protokołem z centralnym bodźcem i fiksacją (rozstrzygnie pytanie o oczy),
- ablacja pasm częstotliwości,
- kodowanie pozycyjne czas/częstotliwość,
- fine-tuning modelu foundation EEG w N-LNSO (sprawdzić, czy EEGMMIDB jest w jego pretrainingu).

**Mówię:** Chcę pójść w artykuł. Najpierw trzeba uzgodnić listę autorów i opis użycia narzędzi AI w pracy.

## 15. Podziękowania i repo (30 s)

**Na slajdzie:** link do repo, licencja MIT, KN Neuron, podziękowania dla osób, które zrobiły wczesne eksploracje (Julia, Paweł).

---

## Pytania, które mogą paść (krótkie odpowiedzi)

- **"Dlaczego trening-val na 80% osób, a testowanie na wszystkich, to nie wyciek?"** Każda osoba jest testowana przez model, który jej nigdy nie widział. W pięciu foldach zewnętrznych każdy fold ma inne osoby testowe, a wybór epoki robię na osobach z puli treningowej.
- **"Skąd wiesz, że to oczy, skoro nie ma EOG?"** Nie wiem na pewno. Poszlaki: 2 kanały czołowe poniżej 4 Hz dają 81%, regresja czołowych kanałów obniża wynik o około 12 punktów, cel jest po lewej lub prawej. Rozstrzygnie to protokół z EOG.
- **"Czy 66% to dużo czy mało?"** Dla klasyfikacji między osobami bez kalibracji to typowy poziom. Z kalibracją na osobę bywa wyżej.
- **"Czy replikacja jest wiarygodna?"** Z opisu artykułu, nie z kodu autorów. Pokazuje wpływ podziału, nie dowodzi błędu autorów.
- **"Co zrobiłeś sam?"** Pierwszy pipeline 4-way, siatki hiperparametrów, wybór pytań i interpretacja. Przebudowę ewaluacji, analizy i część kodu zrobiłem z asystentem AI i to będzie opisane w artykule.

## Uwagi do wystąpienia

- Zacznij od motywacji (slajdy 1 i 2), potem od razu pokaż pytanie o ocenę (3 i 4).
- Slajdy 6 do 8 to rdzeń. Jeśli brakuje czasu, skróć 9, 10 i 12.
- Wykresy są w `results/final/figures/`, a tabele w `docs/results.md`.
- Przed wystąpieniem sprawdź liczby w `results/final/summary_all.txt`.
